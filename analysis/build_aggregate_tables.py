#!/usr/bin/env python
"""Build the deposited supplementary-table CSVs from the manuscript source.

Every value is PARSED from the supplement's LaTeX, never retyped, so the CSVs
cannot drift from the manuscript. validate_aggregates.py re-parses the same
LaTeX and compares the result cell by cell.

This is the tool that produced the tables in the Zenodo deposit. It needs the
manuscript source, which is not part of this repository, so it is here to
document and allow re-checking how the deposit was built rather than to be run
from a fresh clone.

    python analysis/build_aggregate_tables.py --supplement path/to/supplementary.tex \
                                              --out-dir path/to/supplementary_tables
"""
import argparse, csv, os, re, sys

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--supplement', required=True,
                help="the supplement's LaTeX source, the sole source of every value")
ap.add_argument('--out-dir', required=True, help='where the CSVs are written')
args = ap.parse_args()

MS = args.supplement
OUT = args.out_dir
os.makedirs(OUT, exist_ok=True)

SRC = open(MS).read()


def table(label):
    """Return the rows of one table environment as lists of raw cells."""
    i = SRC.index('\\label{' + label + '}')
    cands = [(SRC.rfind('\\begin{table', 0, i), 'table'),
             (SRC.rfind('\\begin{longtable', 0, i), 'longtable')]
    s, env = max(cands)
    e = SRC.index('\\end{' + env + '}', i)
    return SRC[s:e]


def datarows(label, ncols):
    """Rows that carry data: right number of &-separated cells, no multicolumn."""
    body = table(label)
    # drop the caption so its prose cannot be mistaken for a row
    body = re.sub(r'\\caption\{.*?\n\s*\\label', r'\\label', body, flags=re.S)
    out = []
    for line in body.split('\n'):
        t = line.strip()
        if not (t.endswith('\\\\') or t.endswith('\\\\*')):
            continue
        if 'multicolumn' in t or t.startswith('%'):
            continue
        t = re.sub(r'\\\\\*?$', '', t).strip()
        cells = t.split('&')
        if len(cells) == ncols and _isdata(cells):
            out.append([c.strip() for c in cells])
    return out


def groups(label, ncols):
    """Rows plus the most recent \\multicolumn group header above each."""
    body = table(label)
    body = re.sub(r'\\caption\{.*?\n\s*\\label', r'\\label', body, flags=re.S)
    cur, out = '', []
    for line in body.split('\n'):
        t = line.strip()
        if 'multicolumn' in t and ('textit' in t or 'textbf' in t):
            if 'continued' in t:
                continue
            g = re.sub(r'.*?multicolumn\{\d+\}\{[^}]*\}\{', '', t)
            cur = clean(re.sub(r'\}\\\\\*?$', '', g))
            continue
        if not (t.endswith('\\\\') or t.endswith('\\\\*')) or t.startswith('%'):
            continue
        if 'multicolumn' in t:
            continue
        t = re.sub(r'\\\\\*?$', '', t).strip()
        cells = t.split('&')
        if len(cells) == ncols and _isdata(cells):
            out.append((cur, [c.strip() for c in cells]))
    return out


def _isdata(cells):
    n = 0
    for c in cells:
        if re.match(r'^[-+]?\d', clean(c)):
            n += 1
    return n >= 2


def clean(c):
    """LaTeX cell -> plain text."""
    c = re.sub(r'\\cite\{[^}]*\}', '', c)
    # digit grouping first, so \textbf{1{,}921} becomes unwrappable
    c = c.replace('{,}', '')
    for _ in range(4):
        c2 = re.sub(r'\\(?:textbf|mathbf|textit|emph|texttt)\{([^{}]*)\}', r'\1', c)
        if c2 == c:
            break
        c = c2
    c = c.replace('$\\times$', ' x ')
    c = c.replace('\\%', '%').replace('\\times', '')
    c = c.replace('$\\to$', '-to-').replace('\\to', '-to-')
    c = c.replace('\\quad', ' ').replace('\\,', ' ').replace('\\ ', ' ')
    c = c.replace('$^{\\S}$', '').replace('^{\\S}', '').replace('\\S', '')
    c = c.replace('$\\times$', ' x ')
    c = c.replace('$', '').replace('{', '').replace('}', '')
    c = c.replace('\\dagger', '').replace('\\quad', '')
    return re.sub(r'\s+', ' ', c).strip()


def num(c):
    """Cell -> number as printed, bold and asterisks stripped."""
    t = clean(c).replace('%', '').replace('+', '').replace('^', '')
    t = re.sub(r'\s*\bx\b\s*', '', t)          # the fold marker only, never a letter in a word
    t = t.replace('*', '').strip()
    if t and not re.fullmatch(r'-?\d+(\.\d+)?M?', t):
        raise ValueError('cell %r did not reduce to a number: %r' % (c, t))
    return t


def marker(c):
    m = re.findall(r'\*+', c)
    return m[0] if m else ''


def bold(c):
    return 'textbf' in c or 'mathbf' in c


def ci(c):
    """'$0.615$ [0.611, 0.620]' -> ('0.615','0.611','0.620')."""
    s = clean(c)
    m = re.match(r'^([-\d.]+)\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]$', s)
    if not m:
        raise ValueError('no CI in %r' % c)
    return m.groups()


def write(name, header, rows):
    p = os.path.join(OUT, name)
    with open(p, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)
    print('%-52s %3d rows' % (name, len(rows)))


# dataset_id lookup, keyed by the construct label the tables print
DSID = {
    'BE3': 'BE3_498063', 'CBE (BE3)': 'BE3_498063', 'BE3 (498063)': 'BE3_498063',
    'ABEmax (565401)': 'ABEmax_565401', 'ABE (ABEmax)': 'ABEmax_565401',
    'ABE (ABE8e)': 'ABE8e_811343', 'ABE8e (811343)': 'ABE8e_811343',
    'ABE (ABE9)': 'ABE9_811343', 'ABE9 (811343)': 'ABE9_811343',
    'ABE (ABE9.1)': 'ABE9.1_811343', 'ABE9.1 (811343)': 'ABE9.1_811343',
    'MCP-ADAR1dd': 'MCP-ADAR1dd_1393754', 'MCP-ADAR1dd (1393754)': 'MCP-ADAR1dd_1393754',
    'REPAIRv1': 'REPAIRv1_414340', 'REPAIRv1 (414340)': 'REPAIRv1_414340',
    'ADAR2DD-E488Q': 'ADAR2DD-E488Q_1112529',
    'ADAR2DD-E488Q (1112529)': 'ADAR2DD-E488Q_1112529',
    'BE4max-A3A(Y130F) (660112)': 'BE4max-A3A_660112',
    'BE4max-A3A (660112)': 'BE4max-A3A_660112',
    'BE4max (660112)': 'BE4max_660112',
    'ABEmax (660112)': 'ABEmax_660112',
    'ABE8e (1086170)': 'ABE8e_1086170',
    'miniABEmax-V82G (565401)': 'miniABEmax-V82G_565401',
    'miniABEmax-V82G': 'miniABEmax-V82G_565401',
    'ABEmax-E59A/V106W (660634)': 'ABEmax-E59A-V106W_660634',
    'ABEmax-E59A/V106W': 'ABEmax-E59A-V106W_660634',
    'ABEmax 565401': 'ABEmax_565401', 'ABEmax 660112': 'ABEmax_660112',
    'ABE8e 811343': 'ABE8e_811343', 'ABE8e 1086170': 'ABE8e_1086170',
    'ABE9 811343': 'ABE9_811343', 'ABE9.1 811343': 'ABE9.1_811343',
    'BE3 498063': 'BE3_498063', 'BE4max 660112': 'BE4max_660112',
    'BE4max-A3A 660112': 'BE4max-A3A_660112',
    'ABEmax-E59A/V106W 660634': 'ABEmax-E59A-V106W_660634',
    'miniABEmax-V82G 565401': 'miniABEmax-V82G_565401',
    'ABE (ABEmax, 565401)': 'ABEmax_565401', 'CBE (BE3, 498063)': 'BE3_498063',
}


def ds(label):
    k = clean(label)
    if k in DSID:
        return DSID[k]
    raise KeyError(k)


# ---------------------------------------------------------------- S2
rows = []
for grp, c in groups('tab:extractval', 7):
    cls = 'DNA base editor' if 'DNA base editors' in grp else 'ADAR editor'
    val = clean(c[6])
    v = re.match(r'^([\d.]+)', val).group(1)
    kind = ('treated_to_control_index_ratio' if 'vs. control' in val
            else 'delta_editing_index_enrichment')
    rows.append([ds(c[0]), clean(c[0]), clean(c[1]), clean(c[2]), cls,
                 num(c[3]), num(c[4]), num(c[5]), v, kind])
write('table_S02_conversion_channels.csv',
      ['dataset_id', 'construct_label', 'study_accession', 'deaminase_family',
       'editor_class', 'on_channel_index_percent', 'off_channel_index_percent',
       'on_off_index_ratio', 'editor_specific_validation_value',
       'editor_specific_validation_type'], rows)

# ---------------------------------------------------------------- S4
rows = []
for grp, c in groups('tab:endosources', 5):
    model = grp.split(',')[0].strip()
    applied = grp.split('applied to', 1)[1].strip() if 'applied to' in grp else ''
    src = clean(c[0])
    kind = ('compiled_catalogue' if 'compiled catalogue' in src
            else 'after_universe_restriction' if 'after removing' in src
            else 'source_study')
    rows.append([model, applied, src, clean(c[1]), kind,
                 num(c[2]), num(c[3]), num(c[4])])
# S4's APOBEC1 study pair is printed over two physical lines; the first carries no data
rows = [r for r in rows if any(r[5:])]
rows[0][2] = 'Rosenberg et al. 2011, Blanc et al. 2014'
write('table_S04_endogenous_catalogues.csv',
      ['transfer_model', 'applied_to_constructs', 'source_study', 'source_enzyme',
       'row_type', 'edited_sites', 'matched_unedited_sites',
       'catalogue_total_positions'], rows)

# ---------------------------------------------------------------- S6
rows = []
for grp, c in groups('tab:kmer', 7):
    lo, hi = re.match(r'^\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]$', clean(c[6])).groups()
    rows.append([ds(c[0]), grp.replace('Cytosine: ', '').replace('Adenine: ', ''),
                 num(c[1]), clean(c[2]), num(c[3]), num(c[4]), num(c[5]), lo, hi])
write('table_S06_model_free_preferences.csv',
      ['dataset_id', 'deaminase_group', 'global_editing_index_percent',
       'top_trinucleotide_context', 'pentanucleotide_enrichment_top_0.1pct',
       'be_rnamap_enrichment_top_0.1pct', 'hairpin_enrichment',
       'hairpin_ci_lower', 'hairpin_ci_upper'], rows)

# ---------------------------------------------------------------- S7 (long)
rows = []
for c in datarows('tab:characterization', 5):
    d = ds(c[0])
    for pct, cell in zip(('0.1', '0.5', '1.0'), c[1:4]):
        med, mn = re.match(r'^([\d.]+)\s*\[\s*([\d.]+)\s*\]$',
                           clean(cell).replace(' x ', ' ').replace('  ', ' ')).groups()
        rows.append([d, 'within_decile_index_enrichment_median', pct, med])
        rows.append([d, 'within_decile_index_enrichment_min', pct, mn])
    rows.append([d, 'phylop_partial_spearman_given_coverage', '', num(c[4])])
write('table_S07_expression_strata.csv',
      ['dataset_id', 'metric', 'panel_percent', 'reported_value'], rows)

# ---------------------------------------------------------------- S9
rows = []
for c in datarows('tab:external', 7):
    rows.append([ds(c[0]), clean(c[0]), num(c[1]), num(c[2]), num(c[3]),
                 num(c[4]), num(c[5]), num(c[6])])
write('table_S09_published_hotspot_agreement.csv',
      ['dataset_id', 'editor_label', 'published_hotspot_genes', 'shared_genes',
       'model_recovery_percent', 'coverage_recovery_percent',
       'chance_recovery_percent', 'index_agreement_spearman'], rows)

# ---------------------------------------------------------------- S10
rows = []
for c in datarows('tab:xferoof', 11):
    rows.append([ds(c[0]), ds(c[1]), clean(c[2]), num(c[3]).replace('M', ''),
                 num(c[4]), num(c[5]), num(c[6]), num(c[7]), num(c[8]),
                 num(c[9]), num(c[10])])
write('table_S10_cross_construct_transfer.csv',
      ['source_dataset_id', 'target_dataset_id', 'relationship',
       'n_eligible_positions_millions', 'transfer_auroc', 'coverage_auroc',
       'target_trained_auroc', 'transfer_panel_enrichment',
       'target_trained_panel_enrichment', 'relative_enrichment_percent',
       'coverage_enrichment'], rows)

# ---------------------------------------------------------------- S11
rows = []
for c in datarows('tab:orpairs', 6):
    a, b = clean(c[0]).split(' x ')
    rows.append([ds(a), ds(b), clean(c[1]), clean(c[2]),
                 'yes' if '\\S' in c[0] else 'no',
                 num(c[3]), num(c[4]), num(c[5])])
write('table_S11_observed_overlap.csv',
      ['dataset_id_a', 'dataset_id_b', 'deaminase', 'relationship',
       'same_study', 'gene_odds_ratio', 'site_shared_percent',
       'coverage_null_fold'], rows)

# ---------------------------------------------------------------- S13
rows = []
for c in datarows('tab:ablate_stop', 6):
    rows.append([clean(c[0]), num(c[1]), num(c[2]), marker(c[2]),
                 num(c[3]), marker(c[3]), num(c[4]), marker(c[4]),
                 num(c[5]), marker(c[5])])
write('table_S13_premature_stop_models.csv',
      ['model_name', 'panel_enrichment_top_0.1pct',
       'burden_captured_top_1pct_percent', 'burden_significance_marker',
       'spearman_edited_positions', 'spearman_significance_marker',
       'auroc', 'auroc_significance_marker', 'auprc',
       'auprc_significance_marker'], rows)

# ---------------------------------------------------------------- S14
rows = []
for grp, c in groups('tab:offchan', 5):
    fam = grp.split()[0]
    exp = re.search(r'expected ([ACGT]-to-[ACGT])', grp).group(1)
    alt = re.findall(r'([ACGT]-to-[ACGT])', grp.split('alternatives')[1])
    rows.append([ds(c[0]), fam, exp, alt[0], alt[1],
                 num(c[1]), num(c[2]), num(c[3]), num(c[4])])
write('table_S14_channel_specificity.csv',
      ['dataset_id', 'deaminase_family', 'expected_conversion',
       'alternative_1_conversion', 'alternative_2_conversion',
       'on_channel_enrichment', 'alternative_1_enrichment',
       'alternative_2_enrichment', 'on_off_enrichment_ratio'], rows)

# ---------------------------------------------------------------- S15
rows = []
for grp, c in groups('tab:rnaoffscan', 5):
    d = ds(re.match(r'^([^ ]+ \([0-9]+\))', grp).group(1))
    a, al, ah = ci(c[2])
    e1, e1l, e1h = ci(c[3])
    e2, e2l, e2h = ci(c[4])
    best = 'yes' if (bold(c[2]) or bold(c[3]) or bold(c[4])) else 'no'
    rows.append([d, clean(c[0]), clean(c[1]), a, al, ah,
                 e1, e1l, e1h, e2, e2l, e2h,
                 'yes' if bold(c[2]) else 'no',
                 'yes' if bold(c[3]) else 'no',
                 'yes' if bold(c[4]) else 'no'])
write('table_S15_external_model_comparison.csv',
      ['dataset_id', 'prediction_model', 'training_data_relationship',
       'auroc', 'auroc_ci_lower', 'auroc_ci_upper',
       'enrichment_top_0.1pct', 'enrichment_top_0.1pct_ci_lower',
       'enrichment_top_0.1pct_ci_upper',
       'enrichment_top_1pct', 'enrichment_top_1pct_ci_lower',
       'enrichment_top_1pct_ci_upper',
       'best_auroc_excluding_target_trained',
       'best_enrichment_top_0.1pct_excluding_target_trained',
       'best_enrichment_top_1pct_excluding_target_trained'], rows)

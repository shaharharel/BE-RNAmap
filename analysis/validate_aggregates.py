#!/usr/bin/env python
"""Validate the deposited aggregate results against the manuscript.

Every deposited number is compared with the specific LaTeX cell it came from, by
position, so a dropped value, an altered digit and a reordered row all fail. The
cell-to-column maps below are written from the printed tables, independently of
build_aggregate_tables.py, so the two tools can disagree.

It needs the manuscript source, which is not part of this repository. Point
--package at an extracted copy of the Zenodo archive and --supplement at the
supplement's LaTeX:

    python analysis/validate_aggregates.py --package path/to/BE-RNAmap-research-data \
                                          --supplement path/to/supplementary.tex

The Figure 3 section checks that the deposited transfer summary carries all
nine group-and-metric rows with no empty cells. It does not recompute the
medians: the original script loaded three figure artifacts here and never used
them, and those loads are dropped rather than carried, which changes no check.

Exit status is 0 when every check passes and 1 otherwise.
"""
import argparse, csv, os, re, sys

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--package', required=True,
                help='an extracted copy of the research-data archive')
ap.add_argument('--supplement', required=True, help="the supplement's LaTeX source")
args = ap.parse_args()

PKG = args.package
MS = args.supplement
SRC = open(MS).read()
fails, checks = [], 0


def ck(cond, msg):
    global checks
    checks += 1
    if not cond:
        fails.append(msg)


def strip(c):
    c = re.sub(r'\\cite\{[^}]*\}', '', c).replace('{,}', '')
    for _ in range(4):
        c2 = re.sub(r'\\(?:textbf|mathbf|textit|emph|texttt|mathrm)\{([^{}]*)\}', r'\1', c)
        if c2 == c:
            break
        c = c2
    return c


NUM = re.compile(r'-?\d+(?:\.\d+)?')


def cellnums(c):
    """Numbers printed in one cell, in order, with markup and units removed."""
    c = strip(c)
    c = re.sub(r'\$?\^\{?\*+\}?\$?', '', c)     # significance asterisks
    c = re.sub(r'\$?\^\{?\\?S\}?\$?', '', c)    # same-study dagger
    c = c.replace('\\times', '').replace('\\%', '').replace('95\\% CI', '')
    c = re.sub(r'\b95\b(?=\s*%)', '', c)
    return NUM.findall(c)


def canon(x):
    return ('%.6f' % float(x)).rstrip('0').rstrip('.')


def texrows(label, ncols):
    """(group header, cells) for every data row of a table environment."""
    i = SRC.index('\\label{' + label + '}')
    s, env = max([(SRC.rfind('\\begin{table', 0, i), 'table'),
                  (SRC.rfind('\\begin{longtable', 0, i), 'longtable')])
    body = SRC[s:SRC.index('\\end{' + env + '}', i)]
    body = re.sub(r'\\caption\{.*?\n\s*\\label', r'\\label', body, flags=re.S)
    cur, out, in_head = '', [], False
    for line in body.split('\n'):
        t = line.strip()
        if t.startswith('%'):
            continue
        # column headings live between \toprule and the \midrule that follows it
        if t.startswith('\\toprule'):
            in_head = True
            continue
        if t.startswith('\\midrule') or t.startswith('\\bottomrule'):
            in_head = False
            continue
        if in_head:
            continue
        if 'multicolumn' in t and 'continued' not in t and (
                'textit' in t or 'textbf' in t):
            g = re.sub(r'^.*?multicolumn\{\d+\}\{[^}]*\}\{', '', t)
            cur = strip(re.sub(r'\}\\\\\*?$', '', g))
            continue
        if not (t.endswith('\\\\') or t.endswith('\\\\*')) or 'multicolumn' in t:
            continue
        cells = re.sub(r'\\\\\*?$', '', t).strip().split('&')
        if len(cells) != ncols:
            continue
        # a data row starts at least two of its cells with a number
        if sum(1 for c in cells
               if re.match(r'-?\d', strip(c).replace('$', '').strip())) < 2:
            continue
        out.append((cur, [c.strip() for c in cells]))
    return out


def rows_of(p):
    return list(csv.DictReader(open(os.path.join(PKG, p))))


def check_table(name, label, ncols, path, spec, per=1, group=None, order=None):
    """spec: list of (latex_cell_index, csv_column or tuple of columns).

    per: CSV rows per LaTeX row. order: for per>1, the csv column holding the
    sub-row key, checked against the spec order.
    """
    tex = texrows(label, ncols)
    got = rows_of(path)
    ck(len(got) == per * len(tex),
       '%s: %d CSV rows for %d LaTeX rows at %d per row' % (name, len(got), len(tex), per))
    if len(got) != per * len(tex):
        return
    for n, (hdr, cells) in enumerate(tex):
        block = got[per * n:per * (n + 1)]
        for idx, cols in spec:
            vals = cellnums(cells[idx])
            cols = (cols,) if isinstance(cols, str) else cols
            ck(len(vals) == len(cols),
               '%s row %d cell %d: %d numbers for %d columns (%r)'
               % (name, n + 1, idx, len(vals), len(cols), cells[idx]))
            for v, col in zip(vals, cols):
                if per == 1:
                    have = block[0].get(col, '<absent>')
                else:
                    r, c = col
                    have = block[r].get(c, '<absent>')
                    if order:
                        ck(block[r][order[0]] == order[1][r],
                           '%s row %d sub-row %d: %s is %r, expected %r'
                           % (name, n + 1, r, order[0], block[r][order[0]], order[1][r]))
                ck(have != '' and canon(have) == canon(v),
                   '%s row %d: %s is %r, LaTeX prints %s'
                   % (name, n + 1, col, have, v))
        if group:
            for pat, col in group:
                m = re.search(pat, hdr)
                ck(m is not None, '%s row %d: no %r in header %r' % (name, n + 1, pat, hdr))
                if m:
                    ck(canon(block[0][col]) == canon(m.group(1)),
                       '%s row %d: %s is %r, header prints %s'
                       % (name, n + 1, col, block[0][col], m.group(1)))


print('== every deposited number against its LaTeX cell ==')

# ---- S1 / figure_02 (longtable; global index comes from the group header)
check_table('S1->figure_02', 'tab:panel', 6,
            'source_data/figure_02_panel_enrichment.csv',
            [(0, 'panel_percent'), (1, 'n_positions'),
             (2, 'panel_editing_index_percent'), (3, 'control_editing_index_percent'),
             (4, 'panel_enrichment'), (5, 'control_enrichment')],
            group=[(r'global index \$?([\d.]+)', 'global_editing_index_percent')])

# ---- S2
check_table('S2', 'tab:extractval', 7,
            'supplementary_tables/table_S02_conversion_channels.csv',
            [(3, 'on_channel_index_percent'), (4, 'off_channel_index_percent'),
             (5, 'on_off_index_ratio'), (6, 'editor_specific_validation_value')])

# ---- S3 / figure_05
check_table('S3->figure_05', 'tab:translate', 6,
            'source_data/figure_05_endogenous_transfer.csv',
            [(2, ('mean_enrichment', 'fold_range_min', 'fold_range_max')),
             (3, 'coverage_baseline_enrichment'), (4, 'target_trained_enrichment'),
             (5, 'mean_auroc')])

# ---- S4
check_table('S4', 'tab:endosources', 5,
            'supplementary_tables/table_S04_endogenous_catalogues.csv',
            [(2, 'edited_sites'), (3, 'matched_unedited_sites')])
# catalogue_total_positions is printed only where the table gives it
tex = texrows('tab:endosources', 5)
got = rows_of('supplementary_tables/table_S04_endogenous_catalogues.csv')
for n, ((_, cells), g) in enumerate(zip(tex, got), 1):
    v = cellnums(cells[4])
    ck((g['catalogue_total_positions'] == '' and not v) or
       (v and canon(g['catalogue_total_positions']) == canon(v[0])),
       'S4 row %d: catalogue_total_positions is %r, LaTeX prints %s' % (n, g['catalogue_total_positions'], v))

# ---- S5 / figure_08
check_table('S5->figure_08', 'tab:ablate14', 4,
            'source_data/figure_08_model_comparison.csv',
            [(2, ('panel_enrichment', 'panel_enrichment_ci_lower',
                  'panel_enrichment_ci_upper')), (3, 'auroc')])

# ---- S6
check_table('S6', 'tab:kmer', 7,
            'supplementary_tables/table_S06_model_free_preferences.csv',
            [(1, 'global_editing_index_percent'),
             (3, 'pentanucleotide_enrichment_top_0.1pct'),
             (4, 'be_rnamap_enrichment_top_0.1pct'),
             (5, 'hairpin_enrichment'),
             (6, ('hairpin_ci_lower', 'hairpin_ci_upper'))])

# ---- S7 (7 CSV rows per construct)
S7 = [(0, 'within_decile_index_enrichment_median'),
      (1, 'within_decile_index_enrichment_min'),
      (2, 'within_decile_index_enrichment_median'),
      (3, 'within_decile_index_enrichment_min'),
      (4, 'within_decile_index_enrichment_median'),
      (5, 'within_decile_index_enrichment_min'),
      (6, 'phylop_partial_spearman_given_coverage')]
check_table('S7', 'tab:characterization', 5,
            'supplementary_tables/table_S07_expression_strata.csv',
            [(1, ((0, 'reported_value'), (1, 'reported_value'))),
             (2, ((2, 'reported_value'), (3, 'reported_value'))),
             (3, ((4, 'reported_value'), (5, 'reported_value'))),
             (4, ((6, 'reported_value'),))],
            per=7, order=('metric', [m for _, m in S7]))

# ---- S8 / figure_07 (10 CSV rows per construct)
S8 = ['global_editing_index', 'stop_generating', 'missense',
      'alphamissense_mean_score_panel', 'alphamissense_mean_score_reference',
      'clinvar_pathogenic_or_likely_pathogenic', 'gnomad_common_variant',
      'tumour_suppressor_oncokb', 'tumour_suppressor_cgc', 'cosmic_cmc_recurrent']
check_table('S8->figure_07', 'tab:consequence14', 9,
            'source_data/figure_07_functional_annotation.csv',
            [(1, ((0, 'reported_value'),)),
             (3, ((2, 'reported_value'),)),
             (4, ((3, 'reported_value'), (4, 'reported_value'))),
             (5, ((5, 'reported_value'),)),
             (6, ((6, 'reported_value'),)),
             (7, ((7, 'reported_value'), (8, 'reported_value'))),
             (8, ((9, 'reported_value'),))],
            per=10, order=('annotation_category', S8))

# ---- S9
check_table('S9', 'tab:external', 7,
            'supplementary_tables/table_S09_published_hotspot_agreement.csv',
            [(1, 'published_hotspot_genes'), (2, 'shared_genes'),
             (3, 'model_recovery_percent'), (4, 'coverage_recovery_percent'),
             (5, 'chance_recovery_percent'), (6, 'index_agreement_spearman')])

# ---- S10
check_table('S10', 'tab:xferoof', 11,
            'supplementary_tables/table_S10_cross_construct_transfer.csv',
            [(3, 'n_eligible_positions_millions'), (4, 'transfer_auroc'),
             (5, 'coverage_auroc'), (6, 'target_trained_auroc'),
             (7, 'transfer_panel_enrichment'),
             (8, 'target_trained_panel_enrichment'),
             (9, 'relative_enrichment_percent'), (10, 'coverage_enrichment')])

# ---- S11
check_table('S11', 'tab:orpairs', 6,
            'supplementary_tables/table_S11_observed_overlap.csv',
            [(3, 'gene_odds_ratio'), (4, 'site_shared_percent'),
             (5, 'coverage_null_fold')])

# ---- S12 / study_metadata
check_table('S12->study_metadata', 'tab:data', 6,
            'metadata/study_metadata.csv',
            [(3, 'covered_positions_millions'),
             (4, ('n_treated_libraries', 'n_control_libraries'))])

# ---- S13
check_table('S13', 'tab:ablate_stop', 6,
            'supplementary_tables/table_S13_premature_stop_models.csv',
            [(1, 'panel_enrichment_top_0.1pct'),
             (2, 'burden_captured_top_1pct_percent'),
             (3, 'spearman_edited_positions'), (4, 'auroc'), (5, 'auprc')])

# ---- S14
check_table('S14', 'tab:offchan', 5,
            'supplementary_tables/table_S14_channel_specificity.csv',
            [(1, 'on_channel_enrichment'), (2, 'alternative_1_enrichment'),
             (3, 'alternative_2_enrichment'), (4, 'on_off_enrichment_ratio')])

# ---- S15
check_table('S15', 'tab:rnaoffscan', 5,
            'supplementary_tables/table_S15_external_model_comparison.csv',
            [(2, ('auroc', 'auroc_ci_lower', 'auroc_ci_upper')),
             (3, ('enrichment_top_0.1pct', 'enrichment_top_0.1pct_ci_lower',
                  'enrichment_top_0.1pct_ci_upper')),
             (4, ('enrichment_top_1pct', 'enrichment_top_1pct_ci_lower',
                  'enrichment_top_1pct_ci_upper'))])
print('   %d checks, %d failures' % (checks, len(fails)))

# ---------------------------------------------------------------- annotations
print('== labels, significance markers and non-numeric fields ==')
base = checks
# S8 asterisks and the not-applicable stop cells
tex = texrows('tab:consequence14', 9)
got = rows_of('source_data/figure_07_functional_annotation.csv')
MARK = {1: 0, 3: 2, 5: 5, 6: 6, 8: 9}
for n, (_, cells) in enumerate(tex):
    blk = got[10 * n:10 * n + 10]
    for idx, r in MARK.items():
        star = '*' in cells[idx]
        ck((blk[r]['reported_significance'] == '95pct_CI_excludes_1') == star,
           'S8 row %d %s: marker %r for LaTeX %r'
           % (n + 1, blk[r]['annotation_category'], blk[r]['reported_significance'], cells[idx]))
    na = '--' in cells[2]
    ck((blk[1]['reported_significance'] == 'not_applicable_A_to_I_editor') == na,
       'S8 row %d: stop cell %r vs %r' % (n + 1, cells[2], blk[1]['reported_significance']))
    ck((blk[1]['reported_value'] == '') == na,
       'S8 row %d: stop value should be blank iff LaTeX prints --' % (n + 1))

# S13 asterisk markers
tex = texrows('tab:ablate_stop', 6)
got = rows_of('supplementary_tables/table_S13_premature_stop_models.csv')
for (_, cells), g in zip(tex, got):
    for idx, col in ((2, 'burden_significance_marker'), (3, 'spearman_significance_marker'),
                     (4, 'auroc_significance_marker'), (5, 'auprc_significance_marker')):
        want = (re.findall(r'\*+', cells[idx]) or [''])[0]
        ck(g[col] == want, 'S13 %s %s: %r vs LaTeX %r' % (g['model_name'], col, g[col], want))
        # one significance level only: the caption defines nominal P < 0.05 and nothing else
        ck(g[col] in ('', '*'), 'S13 %s %s: %r is not a single-asterisk marker'
           % (g['model_name'], col, g[col]))

# S15 bold flags
tex = texrows('tab:rnaoffscan', 5)
got = rows_of('supplementary_tables/table_S15_external_model_comparison.csv')
for (_, cells), g in zip(tex, got):
    for idx, col in ((2, 'best_auroc_excluding_target_trained'),
                     (3, 'best_enrichment_top_0.1pct_excluding_target_trained'),
                     (4, 'best_enrichment_top_1pct_excluding_target_trained')):
        want = 'yes' if ('mathbf' in cells[idx] or 'textbf' in cells[idx]) else 'no'
        ck(g[col] == want, 'S15 %s %s %s: %r vs %r'
           % (g['dataset_id'], g['prediction_model'], col, g[col], want))
# exactly one best per dataset per metric, and never the target-trained row
for col in ('best_auroc_excluding_target_trained',
            'best_enrichment_top_0.1pct_excluding_target_trained',
            'best_enrichment_top_1pct_excluding_target_trained'):
    for d in {r['dataset_id'] for r in got}:
        blk = [r for r in got if r['dataset_id'] == d]
        ck(sum(r[col] == 'yes' for r in blk) == 1, 'S15 %s %s: not exactly one best' % (d, col))
        ck(not any(r[col] == 'yes' and 'target-trained' in r['prediction_model'] for r in blk),
           'S15 %s %s: target-trained marked best' % (d, col))

# S12 accessions and S11 same-study flags
tex = texrows('tab:data', 6)
got = rows_of('metadata/study_metadata.csv')
for (_, cells), g in zip(tex, got):
    a = re.search(r'PRJNA\d+', cells[1]).group(0)
    ck(g['study_accession'] == a, 'S12: accession %r vs %r' % (g['study_accession'], a))
tex = texrows('tab:orpairs', 6)
got = rows_of('supplementary_tables/table_S11_observed_overlap.csv')
for (_, cells), g in zip(tex, got):
    want = 'yes' if '\\S' in cells[0] else 'no'
    ck(g['same_study'] == want, 'S11 %s x %s: same_study %r vs %r'
       % (g['dataset_id_a'], g['dataset_id_b'], g['same_study'], want))
print('   %d checks, %d failures so far' % (checks - base, len(fails)))

# ---------------------------------------------------------------- figure 3
print('== figure 3, deposited transfer summary ==')
base = checks
got = {(r['comparison_group'], r['metric']): r for r in
       rows_of('source_data/figure_03_transfer_summary.csv')}
ck(len(got) == 9, 'figure_03: %d distinct group-metric rows' % len(got))
for (grp, met), r in sorted(got.items()):
    ck(r['median'] != '' and r['n_comparisons'] != '',
       'figure_03 %s/%s: empty cell' % (grp, met))
print('   %d checks, %d failures so far' % (checks - base, len(fails)))

# ---------------------------------------------------------------- schema
print('== schema, manifest, ids and conventions ==')
base = checks
dic = rows_of('DATA_DICTIONARY.csv')
documented = {}
for d in dic:
    documented.setdefault(d['file_name'], set()).add(d['column_name'])
    ck(d['description'].strip() != '', 'dictionary: %s/%s has no description'
       % (d['file_name'], d['column_name']))
    ck(d['missing_value_definition'].strip() != '',
       'dictionary: %s/%s has no missing-value definition' % (d['file_name'], d['column_name']))

files = ['metadata/study_metadata.csv'] + \
        ['source_data/' + f for f in sorted(os.listdir(PKG + '/source_data'))] + \
        ['supplementary_tables/' + f for f in sorted(os.listdir(PKG + '/supplementary_tables'))]
for p in files:
    bn = os.path.basename(p)
    cols = set(rows_of(p)[0].keys())
    doc = documented.get(bn, set())
    ck(not (cols - doc), '%s: undocumented columns %s' % (bn, cols - doc))
    ck(not (doc - cols), '%s: dictionary entries for absent columns %s' % (bn, doc - cols))
ck(set(documented) == {os.path.basename(p) for p in files},
   'dictionary file set mismatch: %s' % (set(documented) ^ {os.path.basename(p) for p in files}))

man = rows_of('MANIFEST.csv')
for m in man:
    if m['file_path']:
        ck(os.path.exists(os.path.join(PKG, m['file_path'])),
           'MANIFEST: missing file %s' % m['file_path'])
    ck(m['description'].strip() != '', 'MANIFEST: %r has no description' % m['manuscript_reference'])
    ck(m['availability_status'] in ('deposited_source_data', 'aggregate_summary_only',
                                   'in_manuscript_supplementary_information',
                                   'conceptual_no_underlying_data',
                                   'outside_public_archive_scope'),
       'MANIFEST: unknown status %r' % m['availability_status'])
refs = {m['manuscript_reference'] for m in man}
for n in range(1, 9):
    ck('Figure %d' % n in refs, 'MANIFEST: Figure %d unaccounted' % n)
for n in range(1, 5):
    ck('Supplementary Figure S%d' % n in refs, 'MANIFEST: Supp Figure S%d unaccounted' % n)
for n in range(1, 16):
    ck('Supplementary Table S%d' % n in refs, 'MANIFEST: Supp Table S%d unaccounted' % n)
listed = {m['file_path'] for m in man if m['file_path']}
for p in files + ['README.md', 'MANIFEST.csv', 'DATA_DICTIONARY.csv']:
    ck(p in listed, 'MANIFEST: %s not listed' % p)

known = {m['dataset_id'] for m in rows_of('metadata/study_metadata.csv')}
used = set()
for p in files:
    for r in rows_of(p):
        for k, v in r.items():
            if k == 'dataset_id' or k.startswith('dataset_id_') or k.endswith('_dataset_id'):
                if v:
                    used.add(v)
                    ck(v in known, '%s: unknown dataset_id %r' % (os.path.basename(p), v))
ck(not (known - used), 'unused dataset_id: %s' % (known - used))

for p in files:
    rr = list(rows_of(p))
    for n, r in enumerate(rr, 2):
        for k, v in r.items():
            ck(v.strip().lower() not in ('na', 'n/a', 'null', 'nan', 'none', '-', '--'),
               '%s line %d: placeholder %r in %s' % (os.path.basename(p), n, v, k))
    tup = [tuple(r.values()) for r in rr]
    ck(len(tup) == len(set(tup)), '%s: duplicate rows' % os.path.basename(p))
    ck(all(len(r) == len(rr[0]) for r in rr), '%s: ragged rows' % os.path.basename(p))

readme = open(os.path.join(PKG, 'README.md')).read()
for f in files:
    ck(os.path.basename(f) in readme or 'supplementary_tables/' in readme,
       'README: %s not mentioned' % f)
print('   %d checks, %d failures' % (checks - base, len(fails)))

print()
print('TOTAL: %d checks, %d failures' % (checks, len(fails)))
for f in fails[:60]:
    print('  FAIL', f)
if len(fails) > 60:
    print('  ... and %d more' % (len(fails) - 60))
sys.exit(1 if fails else 0)

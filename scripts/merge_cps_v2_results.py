#!/usr/bin/env python3
"""merge_cps_v2_results.py - fold the re-run CPSformer_v2 (evaluated checkpoint) results
into the canonical result CSVs of results/.

The re-run outputs (server: revision/results_cps_v2_rerun/, copied to
results/cps_v2_rerun/) hold the rows produced from the clinical features of the
`full_v2` checkpoint (extract_cps_clinical.py).  This script replaces the
CPSformer_v2 rows of the canonical files, drops the rows of the earlier model
(CPSformer_v1) and TITAN, backs up the previous versions to results/_pre_cps_v2_fix/
and merges the per-endpoint survival files.

Usage: python merge_cps_v2_results.py [results_dir] [rerun_dir] [--survival-only]
"""
import os
import shutil
import sys

import pandas as pd

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
RER = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RES, 'cps_v2_rerun')
BAK = os.path.join(RES, '_pre_cps_v2_fix')
DROP = ('CPSformer_v1', 'TITAN')
os.makedirs(BAK, exist_ok=True)


def backup(name):
    src = os.path.join(RES, name)
    if os.path.exists(src) and not os.path.exists(os.path.join(BAK, name)):
        shutil.copy2(src, os.path.join(BAK, name))


def merge(name, new_df, key):
    """Replace CPSformer_v2 rows of results/<name> with new_df (same schema)."""
    old = pd.read_csv(os.path.join(RES, name))
    old = old[~old.model.isin(DROP)]
    old = old[old.model != 'CPSformer_v2']
    both = [c for c in old.columns if c in new_df.columns]
    out = pd.concat([old, new_df[both]], ignore_index=True)[old.columns.tolist()]
    out = out.sort_values(key, kind='stable').reset_index(drop=True)
    backup(name)
    out.to_csv(os.path.join(RES, name), index=False)
    print(f'{name}: {len(old)} kept + {len(new_df)} new CPSformer_v2 rows; models = {sorted(out.model.unique())}')


if '--survival-only' not in sys.argv:
    c = pd.read_csv(os.path.join(RER, 'results_classify_crossmodel.csv'))
    c = c[c.setting == 'TCGA_5fold']
    merge('results_classify_merged.csv', c, ['model', 'metric'])
    m = pd.read_csv(os.path.join(RER, 'results_mutation_canonical_shard0.csv'))
    merge('results_mutation_merged.csv', m, ['model', 'cohort', 'gene', 'classifier'])
    f = pd.read_csv(os.path.join(RER, 'results_fusion_mutation.csv'))
    backup('results_fusion_mutation.csv')
    f.to_csv(os.path.join(RES, 'results_fusion_mutation.csv'), index=False)
    print(f'results_fusion_mutation.csv: replaced with the re-run ({len(f)} rows, configs {sorted(f.config.unique())})')

for ep in ('dss', 'os'):
    fp = os.path.join(RER, f'results_survival_{ep}.csv')
    if not os.path.exists(fp):
        print(f'survival {ep}: not available yet')
        continue
    s = pd.read_csv(fp)
    s = s[s.model == 'CPSformer_v2']
    if len(s) == 0:
        print(f'survival {ep}: file exists but has no CPSformer_v2 rows yet')
        continue
    name = f'results_survival_threeway_{ep}.csv'
    old = pd.read_csv(os.path.join(RES, name))
    n_prev = int((old.model == 'CPSformer_v2').sum())
    new_df = pd.concat([old[old.model != 'CPSformer_v2'], s], ignore_index=True)
    new_df = new_df[~new_df.model.isin(DROP)]
    backup(name)
    new_df.to_csv(os.path.join(RES, name), index=False)
    print(f'{name}: replaced {n_prev} CPSformer_v2 rows with {len(s)}; models = {sorted(new_df.model.unique())}')

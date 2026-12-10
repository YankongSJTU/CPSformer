#!/usr/bin/env python3
"""write_clinical_text.py - print the ranking strings and statistics quoted in
Section 5.6 of the manuscript, from results/clinical_summary.csv and
results/clinical_facts.json (both written by make_fig5_clinical.py).

Usage: python write_clinical_text.py [results_dir]
"""
import json
import os
import sys

import pandas as pd

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
S = pd.read_csv(os.path.join(RES, 'clinical_summary.csv'))
F = json.load(open(os.path.join(RES, 'clinical_facts.json'), encoding='utf-8'))
NAME = {'CPSformer_v2': 'CPSformer', 'ResNet50': 'ResNet-50'}


def ranking(bench, feed=None, dec=3):
    rows = S[S.benchmark == bench].set_index('model')
    if feed:
        rows = pd.concat([rows, S[S.benchmark == feed].set_index('model')])
    rows = rows[~rows.index.duplicated()]
    out = []
    for m, r in rows.sort_values('value', ascending=False).iterrows():
        if m == 'Clinical':
            continue
        out.append(f"{NAME.get(m, m)} {r.value:.{dec}f} [{r.lo:.{dec}f}, {r.hi:.{dec}f}]")
    return ' > '.join(out)


def fmt_p(p):
    if p < 1e-3:
        import math
        e = math.floor(math.log10(p))
        m = p / 10 ** e
        return f'{m:.1f}×10^{e}' if round(m, 1) != 1.0 else f'10^{e}'
    return f'{p:.3f}' if p >= 0.001 else f'{p:.1e}'


for ep in ('dss', 'os'):
    f = F[f'survival_{ep}']
    print(f'--- survival {ep.upper()} (image-only, {f["n_cohorts"]} cohorts)')
    print('   ranking      :', ' > '.join(f'{NAME.get(k, k)} {v:.3f}' for k, v in f['ranking'].items()))
    print('   with CI      :', ranking(f'survival_{ep}'))
    print(f'   clinical only: {f["clinical_only"]:.3f}')
    print(f'   CPS top in   : {f["cps_top_in"]}  | bottom in: {f["cps_bottom_in"]} ({len(f["cps_bottom_in"])}/{f["n_cohorts"]})')
    print(f'   CPS - UNI2   : {f["cps_minus_uni2_mean"]:+.4f}, Wilcoxon p = {fmt_p(f["cps_vs_uni2_wilcoxon_p"])}; CPS - clinical: {f["cps_minus_clinical_mean"]:+.4f}')
    inc = f['fused_minus_clinical']
    print('   fused - clinical (mean Δ, p):', {NAME.get(k, k): (v['mean_delta'], None if v['wilcoxon_p'] is None else round(v['wilcoxon_p'], 3)) for k, v in inc.items()})
    print('   per-cohort top:', {k: f'{v[0]} {v[1]:.3f}' for k, v in f['per_cohort_top'].items()})

f = F['mutation']
print('--- mutation')
print('   ranking (CI) :', ranking('mutation'))
print(f'   n pairs {f["n_pairs"]}, n range {f["n_min"]}-{f["n_max"]}; CPS - UNI2 {f["cps_minus_uni2_mean"]:+.4f}, p = {fmt_p(f["cps_vs_uni2_wilcoxon_p"])}')
print('   UNI2 top tasks:', f['uni2_top_tasks'])

print('--- classification')
c = S[S.benchmark == 'classification'].sort_values('value', ascending=False)
print('   ranking      :', ' > '.join(f"{NAME.get(m, m)} {v:.3f}" for m, v in zip(c.model, c.value)),
      '| CPS SD over folds ±%.3f' % float(c[c.model == 'CPSformer_v2']['value'].iloc[0] - c[c.model == 'CPSformer_v2']['lo'].iloc[0]))

if 'drug' in F:
    f = F['drug']
    print('--- drug')
    print('   ranking (CI) :', ranking('drug'))
    print(f'   CPS below UNI2 on {f["cps_below_uni2"]}/{f["n_drugs"]} compounds; mean Δ {f["cps_minus_uni2_mean"]:+.4f}, p = {fmt_p(f["cps_vs_uni2_wilcoxon_p"])}')

if 'fusion' in F:
    f = F['fusion']
    print('--- fusion')
    print(f'   UNI2 {f["uni2"]:.4f} vs UNI2+CPS {f["uni2_plus_cps"]:.4f}: Δ {f["delta"]:+.4f}, p = {fmt_p(f["wilcoxon_p"])}, fusion wins {f["wins"]}/{f["n_pairs"]}')

if 'msi' in F:
    print('--- MSI (pooled OOF AUROC [patient bootstrap CI])')
    for arm in ('UNI2/svm', 'CONCH/svm', 'GigaPATH/svm', 'CHIEF/svm', 'ResNet50/svm', 'CPSformer_v2/svm',
                'UNI2/lr', 'CONCH/lr', 'GigaPATH/lr', 'CHIEF/lr', 'ResNet50/lr', 'CPSformer_v2/lr'):
        if arm in F['msi']:
            r = F['msi'][arm]
            print(f"   {arm:22s} n={r['n']:3d}  {r['auc']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]  seed mean {r['seed_mean']:.4f} ± {r['seed_sd']:.4f}")
    for arm in ('CPSformer_E_frozen/svm', 'CPSformer_E_frozen/lr', 'UNI2_cellmean/svm', 'UNI2_cellmean/lr'):
        if arm in F['msi']:
            r = F['msi'][arm]
            print(f"   {arm:22s} n={r['n']:3d}  {r['auc']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]")
    for arm, r in F['msi'].items():
        if arm.split('/')[0] in ('e3_skip', 'e1_noskip', 'nogat_skip'):
            print(f"   {arm:22s} n={r['n']:3d}  {r['auc']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]")
    for var, r in F.get('msi_supervised_folds', {}).items():
        print(f"   folds {var}: n={r['n_folds']} test direct {r['test_direct_mean']:.3f} svm {r['test_svm_mean']:.3f} lr {r['test_lr_mean']:.3f} | "
              f"train {r['train_direct_mean']:.3f} | mismatched mean {r['mismatched_mean']:.3f} (range {r['mismatched_min']:.3f}-{r['mismatched_max']:.3f}) | inner {r['inner_val_mean']:.3f}")

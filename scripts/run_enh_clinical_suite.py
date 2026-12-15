#!/usr/bin/env python3
"""
run_enh_clinical_suite.py — run the canonical, leak-free clinical benchmarks on the
five UNI2-hosted cell-crop libraries produced by extract_enh_clinical.py:

  CPSformer_E           (features_cpsformer_enh)          : 6.8M full stack, SAC + 0.8 L_cls
  CPSformer_E_app_only  (features_cpsformer_enh_app_only) : 3.4M Mean+MLP, SAC + 0.8 L_cls
  CPSformer_E_pure_sac  (features_cpsformer_enh_pure_sac) : 3.4M Mean+MLP, pure SAC (delta=0)
  CPSformer_E_no_cls    (features_cpsformer_enh_no_cls)   : 6.8M full stack, pure SAC (delta=0)
  cellmean_uni2         (features_cellmean_uni2)          : untrained UNI2 cell-crop mean

Imports the canonical benchmark modules directly so folds, seeds, scaling, and
hyperparameters match Table 2 / Figure 5 bit-for-bit.  Writes all outputs under
./results_enh_clinical/ (or ./results_enh_clinical_fullcells/ for --phase B).

Usage:
  CUDA_VISIBLE_DEVICES=0 ../python_wrapper.sh run_enh_clinical_suite.py --phase A --task msi
  ../python_wrapper.sh run_enh_clinical_suite.py --phase A --task drug --n_jobs 12
  ../python_wrapper.sh run_enh_clinical_suite.py --phase A --task classify
  ../python_wrapper.sh run_enh_clinical_suite.py --phase A --task survival_dss
  ../python_wrapper.sh run_enh_clinical_suite.py --phase A --task survival_os
  CUDA_VISIBLE_DEVICES=0 ../python_wrapper.sh run_enh_clinical_suite.py --phase A --task mutation
  ../python_wrapper.sh run_enh_clinical_suite.py --phase A --task fusion
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

NEW = os.environ.get('CPS_FEATURE_ROOT', '/export/home/kongyan/project/newcellformer')
MODELS = [
    ('CPSformer_E',          'features_cpsformer_enh'),
    ('CPSformer_E_app_only', 'features_cpsformer_enh_app_only'),
    ('CPSformer_E_pure_sac', 'features_cpsformer_enh_pure_sac'),
    ('CPSformer_E_no_cls',   'features_cpsformer_enh_no_cls'),
    ('cellmean_uni2',        'features_cellmean_uni2'),
]


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def model_dir_map(suffix=''):
    return {name: f'{NEW}/{folder}{suffix}' for name, folder in MODELS}


def run_msi(m_dirs, out_dir):
    import msi_clean_benchmark as msi
    msi.OUT_DIR = os.path.join(out_dir, 'msi')
    os.makedirs(msi.OUT_DIR, exist_ok=True)
    msi.FEATURE_DIRS.update(m_dirs)
    msi.LABELS.update(msi.load_labels())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log(f'[msi] device={device} models={list(m_dirs)} out={msi.OUT_DIR}')
    msi.run_part_a(device, list(m_dirs.keys()))
    msi.run_summary()


def run_drug(m_dirs, out_dir, n_jobs=12):
    import drug_clean_benchmark as dcb
    dcb.MODEL_DIRS.update(m_dirs)
    odir = os.path.join(out_dir, 'drug')
    os.makedirs(odir, exist_ok=True)
    summ_fp = os.path.join(odir, 'summary.csv')
    prev = pd.read_csv(summ_fp) if os.path.exists(summ_fp) else pd.DataFrame()
    for m in m_dirs:
        if len(prev) and (prev.model == m).any():
            log(f'[drug] {m} already done, skipping')
            continue
        s = dcb.run_model(m, odir, n_jobs)
        prev = pd.concat([prev, pd.DataFrame([s])], ignore_index=True)
        prev.to_csv(summ_fp, index=False)
    print(prev.sort_values('mean_scc', ascending=False).to_string(
        index=False, float_format=lambda v: f'{v:.4f}'))


def run_classify(m_dirs, out_dir):
    import classify_crossmodel as cc
    cc.MODELS.update(m_dirs)
    rows = []
    for m in m_dirs:
        tcga = cc.load_block(m_dirs[m], cc.COHORTS)
        if tcga is None:
            log(f'[classify] {m}: no features')
            continue
        fcols = [c for c in tcga.columns if c not in ('samplename', 'cohort')]
        le = cc.LabelEncoder().fit(tcga['cohort'])
        y_all = le.transform(tcga['cohort'])
        X_all = tcga[fcols].values
        tops, top5s = [], []
        skf = cc.StratifiedKFold(5, shuffle=True, random_state=42)
        for tr, te in skf.split(X_all, y_all):
            t1, t5 = cc.probe(X_all[tr], y_all[tr], X_all[te], y_all[te])
            tops.append(t1)
            top5s.append(t5)
        rows.append(dict(model=m, setting='TCGA_5fold', metric='bal_acc',
                         value=float(np.mean(tops)), std=float(np.std(tops))))
        rows.append(dict(model=m, setting='TCGA_5fold', metric='top5',
                         value=float(np.mean(top5s)), std=float(np.std(top5s))))
        log(f'[classify] {m}: bal_acc={np.mean(tops):.4f} +- {np.std(tops):.4f}  top5={np.mean(top5s):.4f}')
    out_fp = os.path.join(out_dir, 'results_classify_enh.csv')
    pd.DataFrame(rows).to_csv(out_fp, index=False)
    log(f'[classify] saved {out_fp}')


def run_survival(m_dirs, out_dir, endpoint):
    import survival_threeway as st
    st.MODEL_DIRS.update(m_dirs)
    out_fp = os.path.join(out_dir, f'results_survival_threeway_{endpoint}_enh.csv')
    sys.argv = [
        'survival_threeway.py',
        '--endpoint', endpoint,
        '--models', ','.join(m_dirs.keys()),
        '--out', out_fp,
    ]
    log(f'[survival_{endpoint}] running -> {out_fp}')
    st.main()


def run_mutation(m_dirs, out_dir):
    import mutation_canonical as mc
    mc.MODEL_DIRS.update(m_dirs)
    for m in m_dirs:
        out_fp = os.path.join(out_dir, f'results_mutation_{m}.csv')
        if os.path.exists(out_fp) and os.path.getsize(out_fp) > 200:
            log(f'[mutation] {m} already done ({out_fp}), skipping')
            continue
        sys.argv = ['mutation_canonical.py', '--model', m, '--out', out_fp]
        log(f'[mutation] running {m} -> {out_fp}')
        mc.main()
    parts = [pd.read_csv(os.path.join(out_dir, f'results_mutation_{m}.csv'))
             for m in m_dirs if os.path.exists(os.path.join(out_dir, f'results_mutation_{m}.csv'))]
    if parts:
        df = pd.concat(parts, ignore_index=True)
        merged_fp = os.path.join(out_dir, 'results_mutation_enh.csv')
        df.to_csv(merged_fp, index=False)
        log(f'[mutation] merged {len(df)} rows -> {merged_fp}')


def run_fusion(m_dirs, out_dir):
    import fusion_test as ft
    for key in ('CPSformer_E', 'CPSformer_E_pure_sac'):
        out_fp = os.path.join(out_dir, f'results_fusion_mutation_{key}.csv')
        if os.path.exists(out_fp) and os.path.getsize(out_fp) > 200:
            log(f'[fusion] {key} already done, skipping')
            continue
        rows = []
        blocks_cfg = {'UNI2': f'{NEW}/features_UNI2', 'CPS': m_dirs[key]}
        for cohort in ft.COHORTS:
            mut = ft.load_mut(cohort)
            if mut is None:
                continue
            blocks = {n: ft.load_block(d, cohort) for n, d in blocks_cfg.items()}
            if any(b is None for b in blocks.values()):
                continue
            common = sorted(set(blocks['UNI2'].index) & set(blocks['CPS'].index) & set(mut.columns))
            if len(common) < 20:
                continue
            genes = [g for g in mut.index if g in ft.DRIVER]
            for gene in genes:
                y = mut.loc[gene, common].values.astype(float)
                if y.sum() < 5 or y.mean() < 0.05 or y.mean() > 0.95:
                    continue
                X_u = blocks['UNI2'].loc[common].values
                X_c = blocks['CPS'].loc[common].values
                X_f = np.hstack([X_u, X_c])
                for arm, X in (('UNI2', X_u), (key, X_c), (f'UNI2+{key}', X_f)):
                    m, s = ft.svm_cv(X, y)
                    rows.append(dict(cohort=cohort, gene=gene, model=arm,
                                     mean_auc=m, std_auc=s, n=len(common), n_pos=int(y.sum())))
        df = pd.DataFrame(rows)
        df.to_csv(out_fp, index=False)
        log(f'[fusion] {key}: saved {len(df)} rows -> {out_fp}')
        if len(df):
            print(df.groupby('model')['mean_auc'].agg(['mean', 'count']).to_string(float_format='%.4f'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', default='A', choices=['A', 'B'])
    ap.add_argument('--task', required=True,
                    choices=['msi', 'drug', 'classify', 'survival_dss', 'survival_os',
                             'mutation', 'fusion'])
    ap.add_argument('--n_jobs', type=int, default=12)
    args = ap.parse_args()

    suffix = '' if args.phase == 'A' else '_fullcells'
    out_dir = os.path.join(HERE, 'results_enh_clinical' + suffix)
    os.makedirs(out_dir, exist_ok=True)
    m_dirs = model_dir_map(suffix)

    if args.task == 'msi':
        run_msi(m_dirs, out_dir)
    elif args.task == 'drug':
        run_drug(m_dirs, out_dir, n_jobs=args.n_jobs)
    elif args.task == 'classify':
        run_classify(m_dirs, out_dir)
    elif args.task == 'survival_dss':
        run_survival(m_dirs, out_dir, 'dss')
    elif args.task == 'survival_os':
        run_survival(m_dirs, out_dir, 'os')
    elif args.task == 'mutation':
        run_mutation(m_dirs, out_dir)
    elif args.task == 'fusion':
        run_fusion(m_dirs, out_dir)
    log(f'TASK_DONE phase={args.phase} task={args.task}')


if __name__ == '__main__':
    main()

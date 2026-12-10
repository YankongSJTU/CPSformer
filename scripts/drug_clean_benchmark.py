#!/usr/bin/env python3
"""
drug_clean_benchmark.py — drug-sensitivity regression (TCGA-BRCA) under a leak-free protocol.

Why this script exists
----------------------
The earlier drug table had two defects.  (1) The attention-pooled MIL arm trained its
pooling network on 80 % of the patients and then cross-validated the per-drug SVR on
the embeddings of *all* patients, so the cross-validated patients had been seen by
the encoder (train/CV overlap; every encoder was inflated by 0.10-0.14).  (2) The
mean-pooling arm standardised the features with the mean and standard deviation of
all patients before cross-validation.  Neither is used here.

Protocol
--------
Frozen region features -> patient-level mean.  For every compound: patients with a
response value, 5-fold cross-validation (KFold, shuffle, seed 42); inside each fold
the features are standardised on the training patients and an RBF support-vector
regressor (C = 1, scikit-learn defaults otherwise) is fitted; the score is the
Spearman correlation between predicted and recorded response on the held-out
patients, averaged over the 5 folds and then over compounds (percentile bootstrap
95 % CI over compounds, 2,000 resamples).

The response table is a complete patient x compound matrix of imputed sensitivities
(935 TCGA-BRCA patients, 427 compounds), so every compound is scored on the same
patients.

Usage (CPU):
  ../python_wrapper.sh drug_clean_benchmark.py --models UNI2,CONCH,ResNet50,CHIEF,GigaPATH,CPSformer_v2
Output: results_drug_clean/<Model>_drug_mean.csv and results_drug_clean/summary.csv
"""
import os
import sys
import time
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from joblib import Parallel, delayed

NEW = '/export/home/kongyan/project/newcellformer'
DRUG_CSV = '/export/home/kongyan/project/cellformer/data/drug_sence_2/drug.csv'
MODEL_DIRS = {
    'UNI2': f'{NEW}/features_UNI2',
    'CONCH': f'{NEW}/features_CONCH',
    'ResNet50': f'{NEW}/features_ResNet50',
    'CHIEF': f'{NEW}/features_CHIEF',
    'GigaPATH': '/export/home/kongyan/features_GigaPATH',
    'CPSformer_v2': f'{NEW}/features_cpsformer_v2',      # extract_cps_clinical.py (full_v2)
}
N_BOOT, SEED, N_FOLDS = 2000, 42, 5


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def load_patient_mean(model, cohort='BRCA'):
    fp = None
    for suf in ('.cps_feature.csv', '.fm_feature.csv'):
        for pre in ('', '1'):
            c = os.path.join(MODEL_DIRS[model], f'{cohort}{pre}{suf}')
            if os.path.exists(c):
                fp = c
                break
        if fp:
            break
    if fp is None:
        raise FileNotFoundError(f'{model}: no feature file for {cohort}')
    df = pd.read_csv(fp)
    fcols = [c for c in df.columns if c not in ('samplename', 'imgname')]
    X = df[fcols].to_numpy(np.float64)
    ok = np.isfinite(X).all(1)
    df, X = df[ok], X[ok]
    agg = pd.DataFrame(X).groupby(df['samplename'].astype(str).str[:12].values).mean()
    return agg


def eval_drug(x, y):
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    scc = []
    for tr, te in kf.split(x):
        sc = StandardScaler().fit(x[tr])
        svr = SVR(kernel='rbf', C=1.0).fit(sc.transform(x[tr]), y[tr])
        r = spearmanr(y[te], svr.predict(sc.transform(x[te])))[0]
        if np.isfinite(r):
            scc.append(r)
    return (float(np.mean(scc)), float(np.std(scc)), len(scc)) if scc else (np.nan, np.nan, 0)


def run_model(model, out_dir, n_jobs):
    agg = load_patient_mean(model)
    drug = pd.read_csv(DRUG_CSV)
    drug.iloc[:, 0] = drug.iloc[:, 0].astype(str).str[:12]
    drug = drug.set_index(drug.columns[0])
    common = sorted(set(agg.index) & set(drug.index))
    X_all = agg.loc[common].values
    rows = []
    tasks = []
    for d in drug.columns:
        y = drug.loc[common, d].values.astype(float)
        tasks.append((d, y))
    # fork-based backend: the cluster Python needs its glibc loader, which loky's
    # fresh interpreter launches do not inherit
    out = Parallel(n_jobs=n_jobs, backend='multiprocessing')(delayed(eval_drug)(X_all, y)
                                                            for _, y in tasks)
    for (d, y), (m, s, k) in zip(tasks, out):
        rows.append(dict(drug=d, mean_scc=m, std_scc=s, n_samples=int(np.isfinite(y).sum()),
                         n_folds=k, Model=model, aggregation='mean'))
    res = pd.DataFrame(rows).dropna(subset=['mean_scc'])
    res.to_csv(os.path.join(out_dir, f'{model}_drug_mean.csv'), index=False)
    v = res.mean_scc.values
    rng = np.random.RandomState(SEED)
    boots = np.array([rng.choice(v, len(v)).mean() for _ in range(N_BOOT)])
    summ = dict(model=model, n_patients=len(common), n_drugs=len(res), mean_scc=v.mean(),
                ci_lo=np.percentile(boots, 2.5), ci_hi=np.percentile(boots, 97.5),
                median_scc=float(np.median(v)))
    log(f'{model}: patients={len(common)} drugs={len(res)} mean SCC={v.mean():.4f} '
        f'[{summ["ci_lo"]:.4f}, {summ["ci_hi"]:.4f}]')
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='UNI2,CONCH,ResNet50,CHIEF,GigaPATH,CPSformer_v2')
    ap.add_argument('--out_dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     'results_drug_clean'))
    ap.add_argument('--n_jobs', type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    summ_fp = os.path.join(args.out_dir, 'summary.csv')
    prev = pd.read_csv(summ_fp) if os.path.exists(summ_fp) else pd.DataFrame()
    for m in args.models.split(','):
        m = m.strip()
        if len(prev) and (prev.model == m).any():
            log(f'{m}: already in summary.csv, skipping')
            continue
        try:
            s = run_model(m, args.out_dir, args.n_jobs)
        except FileNotFoundError as e:
            log(f'{m}: skipped ({e})')
            continue
        prev = pd.concat([prev, pd.DataFrame([s])], ignore_index=True)
        prev.to_csv(summ_fp, index=False)
    print(prev.sort_values('mean_scc', ascending=False).to_string(index=False,
          float_format=lambda v: f'{v:.4f}'))


if __name__ == '__main__':
    main()

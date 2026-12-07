#!/usr/bin/env python3
"""
mutation_canonical.py — Reviewer 1.3 re-analysis.

Single canonical driver-mutation benchmark replacing the two inconsistent
versions in the submission.  Fixes relative to 0716revise/downstream_mutation_driver.py:
  * the NN classifier no longer selects the best epoch on the test set
    (early stopping now uses an inner validation split carved from train)
  * one fixed configuration per classifier family — no best-of-7 setting
    selection on test data
  * reports bootstrap 95% CIs and a paired comparison (CPSformer vs UNI2)
    over matched gene-cohort pairs

Usage:
    ../python_wrapper.sh mutation_canonical.py            # all models
    ../python_wrapper.sh mutation_canonical.py --model UNI2
"""
import os, sys, argparse, warnings
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
warnings.filterwarnings('ignore')
torch.set_num_threads(4)

PROJECT_DIR = '/export/home/kongyan/project/newcellformer'
MUTATION_DIR = '/export/home/kongyan/project/cellformer/data/HCmuta'

MODEL_DIRS = {
    'CPSformer_v1': f'{PROJECT_DIR}/features_cpsformer',
    'CPSformer_v2': f'{PROJECT_DIR}/features_cpsformer_v2',
    'CONCH':        f'{PROJECT_DIR}/features_CONCH',
    'TITAN':        f'{PROJECT_DIR}/features_TITAN',
    'UNI2':         f'{PROJECT_DIR}/features_UNI2',
    'ResNet50':     f'{PROJECT_DIR}/features_ResNet50',
    'CHIEF':        f'{PROJECT_DIR}/features_CHIEF',
    'GigaPATH':     '/export/home/kongyan/features_GigaPATH',
}

DRIVER_GENES = {
    'TP53', 'PTEN', 'RB1', 'APC', 'BRCA1', 'BRCA2', 'NF1', 'NF2',
    'VHL', 'WT1', 'CDKN2A', 'SMAD4', 'FBXW7', 'ARID1A', 'BAP1',
    'SETD2', 'KDM6A', 'KMT2C', 'KMT2D', 'ATRX', 'IDH1', 'IDH2',
    'CDH1', 'RNF43', 'PBRM1', 'B2M',
    'KRAS', 'NRAS', 'HRAS', 'BRAF', 'EGFR', 'ERBB2', 'PIK3CA',
    'FGFR3', 'MET', 'RET', 'ALK', 'ROS1', 'NTRK1', 'MAP2K1',
    'CTNNB1', 'GNAS', 'JAK2', 'MYD88', 'FGFR2', 'DDR2',
    'AKT1', 'MTOR', 'SPOP', 'GTF2I', 'NOTCH1',
}

ALL_COHORTS = [
    'BLCA', 'BRCA', 'CESC', 'COAD', 'DLBC', 'ESCA', 'GBM', 'HNSC',
    'KIRC', 'KIRP', 'LGG', 'LIHC', 'LUAD', 'LUSC', 'OV',
    'PAAD', 'PRAD', 'READ', 'STAD', 'THCA', 'THYM', 'UCEC'
]


class MutNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 1),
        )
    def forward(self, x):
        return self.net(x)


def load_features(features_dir, cohort):
    df = None
    for s in ['.cps_feature.csv', '1.cps_feature.csv', '.fm_feature.csv']:
        fpath = os.path.join(features_dir, f'{cohort}{s}')
        if os.path.exists(fpath):
            _df = pd.read_csv(fpath)
            df = _df if df is None else pd.concat([df, _df], ignore_index=True)
    if df is None:
        return None
    feature_cols = [c for c in df.columns if c not in ('samplename', 'imgname')]
    agg = df.groupby('samplename')[feature_cols].mean().reset_index()
    agg['samplename'] = agg['samplename'].str.replace('-', '.')
    return agg


def load_mutation_data(cohort):
    for suffix in ['.all', '1.all']:
        fpath = os.path.join(MUTATION_DIR, f'{cohort}{suffix}')
        if os.path.exists(fpath):
            df = pd.read_csv(fpath, sep='\t').set_index('gene')
            df.columns = df.columns.str.replace('-', '.')
            return df
    return None


def svm_cv(X, y, seeds=(42, 43, 44, 45, 46)):
    aucs = []
    for seed in seeds:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            sc = StandardScaler()
            Xtr, Xte = sc.fit_transform(X[tr]), sc.transform(X[te])
            clf = SVC(kernel='rbf', probability=True, class_weight='balanced')
            clf.fit(Xtr, y[tr])
            aucs.append(roc_auc_score(y[te], clf.predict_proba(Xte)[:, 1]))
    aucs = np.array(aucs)
    return aucs.mean(), aucs.std(), aucs


def nn_cv(X, y, device, seeds=(42, 43, 44), epochs=60, patience=10):
    """5x5 CV; early stopping on an inner 80/20 split of the training fold."""
    aucs = []
    for seed in seeds:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            sc = StandardScaler()
            Xtr, Xte = sc.fit_transform(X[tr]), sc.transform(X[te])
            # inner split for early stopping
            from sklearn.model_selection import train_test_split
            Xtr_in, Xva_in, ytr_in, yva_in = train_test_split(
                Xtr, y[tr], test_size=0.2, stratify=y[tr], random_state=seed)
            pos_w = (ytr_in == 0).sum() / max((ytr_in == 1).sum(), 1)
            model = MutNN(Xtr.shape[1]).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
            crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w]).to(device))
            ds = TensorDataset(torch.FloatTensor(Xtr_in).to(device),
                               torch.FloatTensor(ytr_in).to(device))
            loader = DataLoader(ds, batch_size=32, shuffle=True)
            Xva_t = torch.FloatTensor(Xva_in).to(device)
            yva = yva_in
            best_va, bad, best_state = -1, 0, None
            for ep in range(epochs):
                model.train()
                for xb, yb in loader:
                    opt.zero_grad()
                    crit(model(xb).squeeze(-1), yb).backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    p = torch.sigmoid(model(Xva_t).squeeze(-1)).cpu().numpy()
                try:
                    va = roc_auc_score(yva, p)
                except ValueError:
                    va = 0.5
                if va > best_va:
                    best_va, bad = va, 0
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= patience:
                        break
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                p = torch.sigmoid(model(torch.FloatTensor(Xte).to(device)).squeeze(-1)).cpu().numpy()
            aucs.append(roc_auc_score(y[te], p))
    aucs = np.array(aucs)
    return aucs.mean(), aucs.std(), aucs


def bootstrap_ci(aucs, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    aucs = np.asarray(aucs)
    if len(aucs) < 3:
        return (np.nan, np.nan)
    means = [rng.choice(aucs, size=len(aucs), replace=True).mean()
             for _ in range(n_boot)]
    return (np.percentile(means, 2.5), np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=None, choices=list(MODEL_DIRS))
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--cpu', action='store_true', help='force CPU (NN classifier)')
    ap.add_argument('--shard', default='0/1',
                    help='i/n — run the i-th of n model shards (parallelism)')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    if not args.cpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = 'cuda' if (torch.cuda.is_available() and not args.cpu) else 'cpu'
    print('device:', device)

    models = [args.model] if args.model else list(MODEL_DIRS)
    i, n = map(int, args.shard.split('/'))
    models = models[i::n]
    out = args.out or f'./results_mutation_canonical_shard{i}.csv'
    rows = []
    for model_name in models:
        fdir = MODEL_DIRS[model_name]
        print(f'\n===== {model_name} =====', flush=True)
        for cohort in tqdm(ALL_COHORTS, desc=model_name, leave=False):
            feat = load_features(fdir, cohort)
            mut = load_mutation_data(cohort)
            if feat is None or mut is None:
                continue
            common = sorted(set(feat['samplename']) & set(mut.columns))
            if len(common) < 20:
                continue
            genes = [g for g in mut.index if g in DRIVER_GENES]
            fcols = [c for c in feat.columns if c != 'samplename']
            X = feat[feat['samplename'].isin(common)][fcols].values
            for gene in genes:
                y = mut.loc[gene, common].values.astype(float)
                n_pos, n_tot = int(y.sum()), len(y)
                rate = n_pos / n_tot
                if n_pos < 5 or n_tot < 20 or rate < 0.05 or rate > 0.95:
                    continue
                m, s, aucs = svm_cv(X, y)
                lo, hi = bootstrap_ci(aucs)
                rows.append(dict(model=model_name, cohort=cohort, gene=gene,
                                 classifier='SVM', mean_auc=m, std_auc=s,
                                 ci_lo=lo, ci_hi=hi, n=n_tot, n_pos=n_pos))
                m, s, aucs = nn_cv(X, y, device)
                lo, hi = bootstrap_ci(aucs)
                rows.append(dict(model=model_name, cohort=cohort, gene=gene,
                                 classifier='NN', mean_auc=m, std_auc=s,
                                 ci_lo=lo, ci_hi=hi, n=n_tot, n_pos=n_pos))
        pd.DataFrame(rows).to_csv(out, index=False)
        done = [r for r in rows if r['model'] == model_name]
        if done:
            print(f'  {model_name}: {len(done)//2} gene-cohort pairs, '
                  f'SVM mean AUC = {np.mean([r["mean_auc"] for r in done if r["classifier"]=="SVM"]):.4f}',
                  flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f'\nsaved {args.out}')

    print('\n=== summary (mean AUC per model/classifier) ===')
    print(df.groupby(['classifier', 'model'])['mean_auc'].agg(['mean', 'count'])
          .to_string(float_format='%.4f'))

    # paired comparison over matched pairs (each model vs UNI2, SVM)
    piv = df[df.classifier == 'SVM'].pivot_table(
        values='mean_auc', index=['cohort', 'gene'], columns='model')
    if 'UNI2' in piv.columns:
        from scipy.stats import wilcoxon
        print('\n=== paired vs UNI2 (SVM, matched gene-cohort pairs) ===')
        for m in piv.columns:
            if m == 'UNI2':
                continue
            d = (piv[m] - piv['UNI2']).dropna()
            if len(d) >= 10:
                try:
                    _, p = wilcoxon(d)
                except Exception:
                    p = np.nan
                print(f'  {m:<16} Δ={d.mean():+.4f}  n={len(d)}  Wilcoxon p={p:.2e}')


if __name__ == '__main__':
    main()

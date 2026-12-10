#!/usr/bin/env python3
"""
msi_clean_benchmark.py — leak-free MSI-H (TCGA-COAD/READ) benchmark.

Why this script exists
----------------------
The legacy MSI table (0716revise/experiments, July 2026) had two defects that
inflated the supervised "CPSformer (Enhanced)" arm:

1. Fold mismatch / label leakage (graph arms E1/E3).  Patient folds were built
   from ``list(set(patient_ids))``.  Python randomises str hashing per process
   (PYTHONHASHSEED is unset on the cluster), so training (one process per fold)
   and evaluation (a separate process) used *different* patient partitions:
   ~80 % of every "validation" fold had been in the corresponding checkpoint's
   training set.  Symptom in the legacy logs: checkpoint val AUC 0.62-0.70 vs
   "evaluation" AUC 0.77-0.93 on the same fold index.
2. Best-epoch selection on the test fold (every NN / ABMIL head, and the graph
   checkpoints themselves): the epoch with the highest *test*-fold AUC was
   reported.

What this script does (all splits deterministic: sorted patient ids)
-------------------------------------------------------------------
Part A   frozen region features (feature library; ~60 regions/patient, 481
         patients, 7 encoders): patient-mean features -> SVM / LR / deep-MLP /
         ABMIL heads.
Part B1  cell-feature protocol on the E3 regions (<=100 cells, ~2 regions per
         patient, 450 patients): frozen controls — UNI2 cell-mean, and the
         pre-trained CPSformer-E (Enhanced backbone) region embedding.
Part B2  supervised graph aggregation on UNI2 cell features (legacy
         FM-CPSformer-MSI architecture; variants e3_skip / e1_noskip /
         nogat_skip) under nested CV, plus a "mismatched-fold" evaluation that
         reproduces the legacy leakage to quantify its size.

Protocol common to every learned head / model: 3 seeds x 5 outer folds
(patient-level, stratified); an inner validation split (15 % of the training
patients) selects the early-stopping epoch; the model is then refit on the
full training fold for that many epochs and scored once on the test fold.
SVM and LR have no epoch selection.

Outputs (./results_msi_clean/):
  A_folds.csv / A_oof.csv           Part A per-fold AUCs and out-of-fold scores
  B1_folds.csv / B1_oof.csv         Part B1
  B2_<variant>_folds.csv / _oof.csv / _mismatch.csv
  summary.csv                       (``--summary``) pooled OOF AUC + bootstrap CIs

Usage (set the GPU in the shell — CUDA_VISIBLE_DEVICES must precede Python):
  ../python_wrapper.sh msi_clean_benchmark.py --part A
  ../python_wrapper.sh msi_clean_benchmark.py --part B2 --variant e3_skip
  ../python_wrapper.sh msi_clean_benchmark.py --summary
"""

import os
import sys
import argparse
import pickle
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EXP = '/export/home/kongyan/project/newcellformer/0716revise/experiments'
sys.path.insert(0, EXP)

NEW = '/export/home/kongyan/project/newcellformer'
MSI_FILE = '/export/home/kongyan/project/cellformer/data/COADREAD.info'
COHORTS = ['COAD', 'READ']
SEEDS = [42, 123, 456]
N_FOLDS = 5
INNER_FRAC = 0.15
N_BOOT = 2000

FEATURE_DIRS = {
    'UNI2': f'{NEW}/features_UNI2',
    'GigaPATH': '/export/home/kongyan/features_GigaPATH',
    'CONCH': f'{NEW}/features_CONCH',
    'CHIEF': f'{NEW}/features_CHIEF',
    'ResNet50': f'{NEW}/features_ResNet50',
    'CPSformer_v2': f'{NEW}/features_cpsformer_v2',
    'CPSformer_v1': f'{NEW}/features_cpsformer',
}
SUFFIXES = ['.fm_feature.csv', '1.fm_feature.csv', '.cps_feature.csv', '1.cps_feature.csv']

COAD_PKL = f'{EXP}/data/uni2_cells_coadread_100.pkl'
READ_PKL = f'{EXP}/data/uni2_cells_read_100.pkl'
ENH_CKPT = os.path.join(HERE, 'checkpoints_revision', 'full_v2_enh', 'best_model.pth')

OUT_DIR = os.path.join(HERE, 'results_msi_clean')

LABELS = {}          # patient bar-code -> 0 (MSS) / 1 (MSI-H); set in main()
SMOKE = False       # --smoke: tiny epoch budgets / model subset for a pipeline check


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


# ───────────────────────────── labels / splits ─────────────────────────────

def load_labels():
    """MSI-H (1) vs MSS (0); MSI-L and unknown statuses are dropped."""
    df = pd.read_csv(MSI_FILE, sep='\t', header=None, names=['patient_id', 'msi_status'])
    pid = df['patient_id'].str.strip()
    st = df['msi_status'].str.strip().str.lower()
    keep = st.isin(['msi-h', 'mss'])
    return {p: int(v == 'msi-h') for p, v in zip(pid[keep], st[keep])}


def outer_folds(y, seed):
    """Deterministic patient-level stratified folds over positional indices."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    return [(k, tr, te) for k, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y))]


def inner_split(y_tr, seed):
    tr, va = train_test_split(np.arange(len(y_tr)), test_size=INNER_FRAC,
                              stratify=y_tr, random_state=seed)
    return tr, va


# ───────────────────────────── simple heads ─────────────────────────────

def head_svm(X_tr, y_tr, X_te, seed):
    """Same protocol as driver-mutation inference: RBF-SVM on mean features."""
    sc = StandardScaler().fit(X_tr)
    clf = SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced',
              random_state=seed).fit(sc.transform(X_tr), y_tr)
    return clf.decision_function(sc.transform(X_te))


def head_lr(X_tr, y_tr, X_te, seed):
    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced',
                             random_state=seed).fit(sc.transform(X_tr), y_tr)
    return clf.decision_function(sc.transform(X_te))


class DeepMLP(nn.Module):
    """Legacy 'deep_nn' head (512-256-128 with BatchNorm)."""

    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class ABMIL(nn.Module):
    """Gated-free attention MIL (legacy definition)."""

    def __init__(self, in_dim, hidden=256, attn_hidden=128):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(in_dim, attn_hidden), nn.Tanh(),
                                       nn.Linear(attn_hidden, 1))
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 1))

    def forward(self, x, mask):
        a = self.attention(x).squeeze(-1).masked_fill(mask == 0, -1e9)
        w = torch.softmax(a, dim=1).unsqueeze(-1)
        return self.classifier((w * x).sum(1)).squeeze(-1)


def _bce(y_tr, device):
    pos_w = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(pos_w)], device=device))


def _pad_bags(bags):
    n = max(b.shape[0] for b in bags)
    x = torch.zeros(len(bags), n, bags[0].shape[1], device=bags[0].device)
    m = torch.zeros(len(bags), n, device=bags[0].device)
    for i, b in enumerate(bags):
        x[i, :b.shape[0]] = b
        m[i, :b.shape[0]] = 1
    return x, m


def _fit_head(kind, tr, y_tr, seed, device, epochs, ev=None, y_ev=None):
    """Train one MLP/ABMIL head for a fixed number of epochs.

    tr      : standardised training inputs — array [n, d] (mlp) or list of
              tensors (abmil); ev / y_ev optional validation inputs scored
              after every epoch.  Returns (model, list of validation AUCs).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if kind == 'mlp':
        model = DeepMLP(tr.shape[1]).to(device)
        xt = torch.from_numpy(np.asarray(tr, np.float32)).to(device)
    else:
        model = ABMIL(tr[0].shape[1]).to(device)
        xt = tr
    yt = torch.from_numpy(np.asarray(y_tr, np.float32)).to(device)
    crit = _bce(np.asarray(y_tr), device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    g = torch.Generator().manual_seed(seed)
    aucs = []
    for _ in range(max(epochs, 1)):
        model.train()
        order = torch.randperm(len(yt), generator=g).to(device)
        for s in range(0, len(order), 32):
            b = order[s:s + 32]
            if b.numel() <= 1:
                continue
            opt.zero_grad()
            if kind == 'mlp':
                out = model(xt[b])
            else:
                x, m = _pad_bags([xt[i] for i in b.tolist()])
                out = model(x, m)
            loss = crit(out, yt[b])
            loss.backward()
            opt.step()
        if ev is not None:
            model.eval()
            with torch.no_grad():
                if kind == 'mlp':
                    p = torch.sigmoid(model(ev)).cpu().numpy()
                else:
                    ps = []
                    for s in range(0, len(ev), 256):
                        x, m = _pad_bags(ev[s:s + 256])
                        ps.append(torch.sigmoid(model(x, m)).cpu().numpy())
                    p = np.concatenate(ps)
            aucs.append(roc_auc_score(y_ev, p))
    return model, aucs


def _score_head(model, kind, x, device):
    model.eval()
    with torch.no_grad():
        if kind == 'mlp':
            return torch.sigmoid(model(x)).cpu().numpy()
        ps = []
        for s in range(0, len(x), 256):
            xb, mb = _pad_bags(x[s:s + 256])
            ps.append(torch.sigmoid(model(xb, mb)).cpu().numpy())
        return np.concatenate(ps)


def head_mlp(X_tr, y_tr, X_te, seed, device, max_epochs=200):
    """Deep MLP with inner-validation early stopping, then refit on the fold."""
    itr, iva = inner_split(y_tr, seed)
    sc = StandardScaler().fit(X_tr[itr])
    _, aucs = _fit_head('mlp', sc.transform(X_tr[itr]), y_tr[itr], seed, device,
                        max_epochs, torch.from_numpy(sc.transform(X_tr[iva]).astype(np.float32)).to(device), y_tr[iva])
    best = int(np.argmax(aucs)) + 1
    sc = StandardScaler().fit(X_tr)
    model, _ = _fit_head('mlp', sc.transform(X_tr), y_tr, seed, device, best)
    return _score_head(model, 'mlp', torch.from_numpy(sc.transform(X_te).astype(np.float32)).to(device), device)


def head_abmil(bags_tr, y_tr, bags_te, seed, device, max_epochs=100):
    """Attention MIL over the region features of a patient (inner-validated)."""
    itr, iva = inner_split(y_tr, seed)
    sc = StandardScaler().fit(np.concatenate([bags_tr[i] for i in itr], 0))
    to_t = lambda bags: [torch.from_numpy(sc.transform(b).astype(np.float32)).to(device) for b in bags]
    _, aucs = _fit_head('abmil', to_t([bags_tr[i] for i in itr]), y_tr[itr], seed, device,
                        max_epochs, to_t([bags_tr[i] for i in iva]), y_tr[iva])
    best = int(np.argmax(aucs)) + 1
    sc = StandardScaler().fit(np.concatenate(bags_tr, 0))
    model, _ = _fit_head('abmil', to_t(bags_tr), y_tr, seed, device, best)
    return _score_head(model, 'abmil', to_t(bags_te), device)


def cv_head(y, fit_predict, tag, arm):
    """Run one head over seeds x outer folds. Returns (fold rows, {seed: oof})."""
    rows, oof = [], {}
    for seed in SEEDS:
        o = np.full(len(y), np.nan)
        for k, tr, te in outer_folds(y, seed):
            s = fit_predict(tr, te, seed)
            o[te] = s
            rows.append(dict(part=tag, arm=arm, seed=seed, fold=k, n_train=len(tr),
                             n_test=len(te), auc=roc_auc_score(y[te], s)))
        oof[seed] = o
    return rows, oof


# ───────────────────────────── Part A ─────────────────────────────

def load_region_bags(name, labels, universe=None):
    """Patient-mean matrix and per-patient bags of region features.  Regions with
    non-finite features are dropped.  If `universe` is given (sorted patient ids),
    exactly those patients are returned."""
    parts = []
    for coh in COHORTS:
        for suf in SUFFIXES:
            fp = os.path.join(FEATURE_DIRS[name], f'{coh}{suf}')
            if os.path.exists(fp):
                parts.append(pd.read_csv(fp))
                break
        else:
            raise FileNotFoundError(f'{name}: no feature file for {coh}')
    df = pd.concat(parts, ignore_index=True)
    meta = ('samplename', 'imgname', 'cohort')
    fcols = [c for c in df.columns if c not in meta]
    pids = np.array([str(s)[:12] for s in df['samplename'].values])
    X = df[fcols].to_numpy(np.float32)
    del df
    X, pids = X[np.isfinite(X).all(1)], pids[np.isfinite(X).all(1)]
    up = sorted(set(pids) & set(labels)) if universe is None else list(universe)
    missing = [p for p in up if p not in set(pids)]
    if missing:
        raise RuntimeError(f'{name}: {len(missing)} patients of the universe have no finite '
                           f'region (e.g. {missing[:5]})')
    idx = {p: i for i, p in enumerate(up)}
    bags = [[] for _ in up]
    for j, p in enumerate(pids):
        if p in idx:
            bags[idx[p]].append(X[j])
    bags = [np.stack(b) if b else np.zeros((0, X.shape[1]), np.float32) for b in bags]
    X_mean = np.stack([b.mean(0) if len(b) else np.zeros(X.shape[1], np.float32) for b in bags])
    y = np.array([labels[p] for p in up])
    return up, y, X_mean, bags


def universe_of(name, labels):
    """Labelled patients that have regions in encoder `name`'s library (ids only)."""
    pids = []
    for coh in COHORTS:
        for suf in SUFFIXES:
            fp = os.path.join(FEATURE_DIRS[name], f'{coh}{suf}')
            if os.path.exists(fp):
                pids += [str(s)[:12] for s in pd.read_csv(fp, usecols=['samplename'])['samplename']]
                break
    return sorted(set(pids) & set(labels))


def _merge_replace(tag, models, fold_rows, oof_rows):
    """Replace the rows of `models` in the existing <tag>_folds/_oof CSVs."""
    for suffix, new in (('folds', fold_rows), ('oof', oof_rows)):
        fp = os.path.join(OUT_DIR, f'{tag}_{suffix}.csv')
        if os.path.exists(fp):
            old = pd.read_csv(fp)
            old = old[~old.arm.str.split('/').str[0].isin(models)]
            new = pd.concat([old, pd.DataFrame(new)], ignore_index=True)
        pd.DataFrame(new).to_csv(fp, index=False)


def run_part_a(device, models=None):
    """Frozen region features -> patient-mean features -> SVM / LR / deep-MLP / ABMIL.
    Every encoder is scored on the same patients (the universe of the first one)."""
    labels = load_labels()
    names = (['CONCH'] if SMOKE else list(FEATURE_DIRS)) if models is None else list(models)
    universe = None if models is None else universe_of('UNI2', labels)   # same patients as the full run
    for name in names:
        t0 = time.time()
        pids, y, X_mean, bags = load_region_bags(name, labels, universe)
        universe = universe or pids
        ep_mlp, ep_abmil = (5, 3) if SMOKE else (200, 100)
        nb = np.array([len(b) for b in bags])
        log(f'[A] {name}: {len(y)} patients (MSI-H={y.sum()}), dim={X_mean.shape[1]}, '
            f'regions/patient median={int(np.median(nb))} max={nb.max()} ({time.time() - t0:.0f}s)')
        heads = {
            'svm': lambda tr, te, s: head_svm(X_mean[tr], y[tr], X_mean[te], s),
            'lr': lambda tr, te, s: head_lr(X_mean[tr], y[tr], X_mean[te], s),
            'mlp': lambda tr, te, s: head_mlp(X_mean[tr], y[tr], X_mean[te], s, device, ep_mlp),
            'abmil': lambda tr, te, s: head_abmil([bags[i] for i in tr], y[tr],
                                                  [bags[i] for i in te], s, device, ep_abmil),
        }
        fold_rows, oof_rows = [], []
        for hname, fn in heads.items():
            rows, oof = cv_head(y, fn, 'A', f'{name}/{hname}')
            fold_rows += rows
            for seed, o in oof.items():
                oof_rows += [dict(part='A', arm=f'{name}/{hname}', seed=seed, patient=p,
                                  y=int(yy), score=float(sc))
                             for p, yy, sc in zip(pids, y, o)]
            m = np.mean([r['auc'] for r in rows])
            log(f'[A]   {name}/{hname}: mean fold AUC={m:.4f}')
        if models is None:
            _save('A', fold_rows, oof_rows)
        else:
            _merge_replace('A', [name], fold_rows, oof_rows)


def _save(tag, fold_rows, oof_rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(os.path.join(OUT_DIR, f'{tag}_folds.csv'), index=False)
    pd.DataFrame(oof_rows).to_csv(os.path.join(OUT_DIR, f'{tag}_oof.csv'), index=False)


# ───────────────────────────── Part B data ─────────────────────────────

def restrict(D, keep):
    """Keep only the labelled, non-empty regions so that every index used
    afterwards is a position in `keep` (labels are aligned with it)."""
    D['feat'] = [D['feat'][i] for i in keep]
    D['pos'] = [D['pos'][i] for i in keep]
    D['pid'] = D['pid'][keep]
    return D


def load_cell_pkl():
    with open(COAD_PKL, 'rb') as f:
        c = pickle.load(f)
    with open(READ_PKL, 'rb') as f:
        r = pickle.load(f)
    D = {k: c[k] + r[k] for k in ('x_uni2_feat', 'x_nucpatch_pos', 'x_samplename')}
    D['pid'] = np.array([str(s)[:12] for s in D['x_samplename']])
    D['feat'] = [np.asarray(f, np.float32) for f in D['x_uni2_feat']]
    D['pos'] = [np.asarray(p, np.float32) for p in D['x_nucpatch_pos']]
    del D['x_uni2_feat'], D['x_nucpatch_pos'], D['x_samplename']
    return D


def cell_graph_batch(D, idxs, device):
    n_max = max(len(D['feat'][i]) for i in idxs)
    x = np.zeros((len(idxs), n_max, D['feat'][idxs[0]].shape[1]), np.float32)
    p = np.zeros((len(idxs), n_max, 2), np.float32)
    m = np.zeros((len(idxs), n_max), np.float32)
    for j, i in enumerate(idxs):
        n = len(D['feat'][i])
        x[j, :n] = D['feat'][i]
        p[j, :n] = D['pos'][i]
        m[j, :n] = 1.0
    return (torch.from_numpy(x).to(device), torch.from_numpy(p).to(device),
            torch.from_numpy(m).to(device))


def patient_mean(vals, pids, universe):
    """Mean of per-region rows per patient -> array aligned with `universe`."""
    out = np.zeros((len(universe), vals.shape[1]), np.float32)
    cnt = np.zeros(len(universe))
    idx = {p: i for i, p in enumerate(universe)}
    for j, p in enumerate(pids):
        if p in idx:
            out[idx[p]] += vals[j]
            cnt[idx[p]] += 1
    ok = cnt > 0
    out[ok] /= cnt[ok, None]
    return out


def run_part_b1(device):
    """Frozen controls on the E3 regions: UNI2 cell-mean and CPSformer-E."""
    try:
        from models import MILCellModelV2          # repository layout
    except ImportError:
        from models_v2 import MILCellModelV2        # server layout (revision/models_v2.py)
    labels = load_labels()
    D = load_cell_pkl()
    keep = np.where(np.isin(D['pid'], list(labels)) & np.array([len(f) > 0 for f in D['feat']]))[0]
    n_keep = len(keep)
    D = restrict(D, keep)
    all_idx = np.arange(n_keep)
    pids = sorted(set(D['pid']))
    y = np.array([labels[p] for p in pids])
    nreg = np.array([np.sum(D['pid'] == p) for p in pids])
    log(f'[B1] {len(pids)} patients (MSI-H={y.sum()}), {n_keep} regions, '
        f'regions/patient median={int(np.median(nreg))} max={nreg.max()}')

    # UNI2 cell-mean: every cell of every region of the patient averaged
    cm = np.stack([f.mean(0) for f in D['feat']])
    X_cellmean = patient_mean(cm, D['pid'], pids)

    ck = torch.load(ENH_CKPT, map_location=device, weights_only=False)
    enh = MILCellModelV2(num_classes=ck.get('num_classes', 22), distilled_path=None,
                         node_input='uni2_cached').to(device)
    matched = enh.load_state_dict(ck['model_state_dict'], strict=True)
    enh.eval()
    emb = np.zeros((len(keep), 1024), np.float32)
    with torch.no_grad():
        for s in range(0, n_keep, 64):
            idxs = [int(i) for i in all_idx[s:s + 64]]
            x, p, m = cell_graph_batch(D, idxs, device)
            f, _, _ = enh(x, p, m)
            emb[s:s + len(idxs)] = f.float().cpu().numpy()
    X_enh = patient_mean(emb, D['pid'], pids)
    log(f'[B1] CPSformer-E checkpoint loaded strictly ({len(matched.missing_keys)=}, '
        f'{len(matched.unexpected_keys)=}); region embeddings finite: {np.isfinite(emb).all()}')

    fold_rows, oof_rows = [], []
    for arm, X in (('UNI2_cellmean', X_cellmean), ('CPSformer_E_frozen', X_enh)):
        for hname, fn0 in (('svm', head_svm), ('lr', head_lr)):
            rows, oof = cv_head(y, lambda tr, te, s, fn=fn0, XX=X: fn(XX[tr], y[tr], XX[te], s),
                                'B1', f'{arm}/{hname}')
            fold_rows += rows
            for seed, o in oof.items():
                oof_rows += [dict(part='B1', arm=f'{arm}/{hname}', seed=seed, patient=p,
                                  y=int(yy), score=float(sc)) for p, yy, sc in zip(pids, y, o)]
            log(f'[B1]   {arm}/{hname}: mean fold AUC={np.mean([r["auc"] for r in rows]):.4f}')
    _save('B1', fold_rows, oof_rows)


# ───────────────────────────── Part B2 (nested, supervised) ─────────────────────────────

VARIANTS = {
    # legacy FM-CPSformer-MSI aggregation stack (models_fm_cpsformer_msi.py)
    'e3_skip': dict(use_gat=True, use_skip=True),     # the legacy "Enhanced" arm
    'e1_noskip': dict(use_gat=True, use_skip=False),  # legacy E1
    'nogat_skip': dict(use_gat=False, use_skip=True),  # transformer + pooling + skip
}
G_KW = dict(input_dim=1536, d_model=256, hidden_dim=1024, num_heads=2, num_layers=2,
            output_dim=1024, num_gat_layers=2, sparsity_factor=0.3)
G_EPOCHS, G_PATIENCE, G_BS, G_LR, G_WD, G_SMOOTH = 50, 10, 16, 1e-4, 1e-3, 0.1


def graph_epoch(model, D, idxs, y_pat, device, opt=None, sched=None, seed=0):
    """One pass over region indices. Training when `opt` is given; else returns
    per-region P(MSI-H)."""
    train = opt is not None
    model.train(train)
    y = y_pat[idxs]
    order = np.random.RandomState(seed).permutation(len(idxs)) if train else np.arange(len(idxs))
    crit = nn.CrossEntropyLoss(label_smoothing=G_SMOOTH)
    probs, tot, seen = np.zeros(len(idxs)), 0.0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for s in range(0, len(order), G_BS):
            b = order[s:s + G_BS]
            if train and len(b) <= 1:
                continue
            x, p, m = cell_graph_batch(D, [int(i) for i in idxs[b]], device)
            _, logits = model(x, p, m)
            if train:
                loss = crit(logits, torch.from_numpy(y[b]).long().to(device))
                if torch.isnan(loss):
                    continue
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                tot += loss.item() * len(b)
                seen += len(b)
            else:
                probs[b] = torch.softmax(logits, 1)[:, 1].cpu().numpy()
    return (tot / max(seen, 1)) if train else probs


def graph_embed(model, D, idxs, device, bs=64):
    model.eval()
    out = np.zeros((len(idxs), G_KW['output_dim']), np.float32)
    with torch.no_grad():
        for s in range(0, len(idxs), bs):
            b = [int(i) for i in idxs[s:s + bs]]
            x, p, m = cell_graph_batch(D, b, device)
            out[s:s + len(b)] = model(x, p, m)[0].float().cpu().numpy()
    return out


def graph_train(model, D, idxs, y_pat, device, seed, epochs, val_idx=None):
    """Train for `epochs` epochs (cosine schedule). If val_idx is given, tracks
    the inner-validation patient-level AUC (early stopping after G_PATIENCE
    epochs without improvement). Returns (best_epoch, best_inner_auc)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=G_LR, weight_decay=G_WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best_auc, best_ep, bad = -1.0, 0, 0
    val_pids = sorted(set(D['pid'][val_idx])) if val_idx is not None else None
    ym = np.array([LABELS[p] for p in val_pids]) if val_idx is not None else None
    for ep in range(1, epochs + 1):
        loss = graph_epoch(model, D, idxs, y_pat, device, opt, sched, seed * 1000 + ep)
        sched.step()
        if val_idx is None:
            continue
        pv = graph_epoch(model, D, val_idx, y_pat, device)
        pm = patient_mean(pv[:, None], D['pid'][val_idx], val_pids)[:, 0]
        auc = roc_auc_score(ym, pm)
        if auc > best_auc:
            best_auc, best_ep, bad = auc, ep, 0
        else:
            bad += 1
        if ep % 5 == 0 or bad == 0:
            log(f'      ep {ep:3d} loss={loss:.4f} inner-val AUC={auc:.4f} (best {best_auc:.4f} @ {best_ep})')
        if bad >= G_PATIENCE:
            break
    return best_ep, best_auc


def run_part_b2(variant, device):
    from models_fm_cpsformer_msi import FM_CPSformer_MSI_Agg
    labels = load_labels()
    D = load_cell_pkl()
    keep = np.where(np.isin(D['pid'], list(labels)) & np.array([len(f) > 0 for f in D['feat']]))[0]
    D = restrict(D, keep)
    all_idx = np.arange(len(keep))
    pids = sorted(set(D['pid']))
    y = np.array([labels[p] for p in pids])
    y_reg = np.array([labels[p] for p in D['pid']])       # region label = patient label
    fold_rows, oof_rows, mis_rows = [], [], []
    log(f'[B2:{variant}] {len(pids)} patients (MSI-H={y.sum()}), {len(keep)} regions')

    for seed in SEEDS:
        o_direct = np.full(len(pids), np.nan)
        o_svm = np.full(len(pids), np.nan)
        o_lr = np.full(len(pids), np.nan)
        for k, tr, te in (outer_folds(y, seed)[:1] if SMOKE else outer_folds(y, seed)):
            t0 = time.time()
            tr_set, te_set = set(pids[i] for i in tr), set(pids[i] for i in te)
            reg_tr = all_idx[np.isin(D['pid'], list(tr_set))]
            reg_te = all_idx[np.isin(D['pid'], list(te_set))]
            # ── stage 1: early-stopping epoch on an inner validation split ──
            itr, iva = inner_split(y[tr], seed * 100 + k)
            itr_set = set(pids[tr[i]] for i in itr)
            iva_set = set(pids[tr[i]] for i in iva)
            reg_itr = reg_tr[np.isin(D['pid'][reg_tr], list(itr_set))]
            reg_iva = reg_tr[np.isin(D['pid'][reg_tr], list(iva_set))]
            torch.manual_seed(seed * 100 + k)
            model = FM_CPSformer_MSI_Agg(**G_KW, **VARIANTS[variant]).to(device)
            best_ep, best_auc = graph_train(model, D, reg_itr, y_reg, device, seed * 100 + k,
                                            2 if SMOKE else G_EPOCHS, reg_iva)
            del model
            # ── stage 2: refit on the full training fold for best_ep epochs ──
            torch.manual_seed(seed * 100 + k)
            model = FM_CPSformer_MSI_Agg(**G_KW, **VARIANTS[variant]).to(device)
            if best_ep > 0:
                graph_train(model, D, reg_tr, y_reg, device, seed * 100 + k, best_ep)
            model.eval()
            pv = graph_epoch(model, D, reg_te, y_reg, device)
            direct = patient_mean(pv[:, None], D['pid'][reg_te], pids)[:, 0]
            emb = graph_embed(model, D, all_idx, device)
            X = patient_mean(emb, D['pid'], pids)
            o_direct[te] = direct[te]
            o_svm[te] = head_svm(X[tr], y[tr], X[te], seed)
            o_lr[te] = head_lr(X[tr], y[tr], X[te], seed)
            # ── legacy-style leakage check: score on a *different* random fold ──
            pa = graph_epoch(model, D, all_idx, y_reg, device)
            pall = patient_mean(pa[:, None], D['pid'], pids)[:, 0]
            mm = []
            for d in range(2 if SMOKE else 20):
                _, sub = train_test_split(np.arange(len(pids)), test_size=0.2, stratify=y,
                                          random_state=seed * 1000 + k * 100 + d)
                mm.append(roc_auc_score(y[sub], pall[sub]))
            row = dict(variant=variant, seed=seed, fold=k, best_epoch=best_ep,
                       inner_val_auc=best_auc, auc_direct=roc_auc_score(y[te], direct[te]),
                       auc_svm=roc_auc_score(y[te], o_svm[te]), auc_lr=roc_auc_score(y[te], o_lr[te]),
                       auc_train_direct=roc_auc_score(y[tr], pall[tr]),
                       auc_mismatched_fold_mean=float(np.mean(mm)),
                       secs=round(time.time() - t0, 1))
            for key in ('direct', 'svm', 'lr'):
                fold_rows.append(dict(part=f'B2:{variant}', arm=f'{variant}/{key}', seed=seed, fold=k,
                                      n_train=len(tr), n_test=len(te), auc=row[f'auc_{key}']))
            mis_rows.append(row)
            log(f'[B2:{variant}] seed {seed} fold {k}: best_ep={best_ep} inner={best_auc:.3f} | '
                f'test direct={row["auc_direct"]:.3f} svm={row["auc_svm"]:.3f} lr={row["auc_lr"]:.3f} | '
                f'train={row["auc_train_direct"]:.3f} mismatched={row["auc_mismatched_fold_mean"]:.3f} '
                f'({row["secs"]}s)')
            _save(f'B2_{variant}', fold_rows, oof_rows)
            pd.DataFrame(mis_rows).to_csv(os.path.join(OUT_DIR, f'B2_{variant}_mismatch.csv'), index=False)
        for hname, o in (('direct', o_direct), ('svm', o_svm), ('lr', o_lr)):
            oof_rows += [dict(part=f'B2:{variant}', arm=f'{variant}/{hname}', seed=seed, patient=p,
                              y=int(yy), score=float(sc)) for p, yy, sc in zip(pids, y, o)]
        _save(f'B2_{variant}', fold_rows, oof_rows)


# ───────────────────────────── summary ─────────────────────────────

def _auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def run_summary():
    files = [f for f in os.listdir(OUT_DIR) if f.endswith('_oof.csv')]
    oof = pd.concat([pd.read_csv(os.path.join(OUT_DIR, f)) for f in files], ignore_index=True)
    rng = np.random.RandomState(0)
    rows = []
    for arm, g in oof.groupby('arm'):
        # average the out-of-fold scores of the seeds per patient
        s = g.groupby('patient').agg(y=('y', 'first'), score=('score', 'mean'))
        y, sc = s.y.values, s.score.values
        boots = np.empty(N_BOOT)
        for b in range(N_BOOT):
            i = rng.randint(0, len(y), len(y))
            boots[b] = _auc(y[i], sc[i])
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        per_seed = [roc_auc_score(gg.y.values, gg.score.values) for _, gg in g.groupby('seed')]
        rows.append(dict(arm=arm, n=len(y), n_msih=int(y.sum()), auc_pooled=_auc(y, sc),
                         auc_lo=lo, auc_hi=hi, auc_seed_mean=np.mean(per_seed),
                         auc_seed_sd=np.std(per_seed)))
    out = pd.DataFrame(rows).sort_values('auc_pooled', ascending=False)
    out.to_csv(os.path.join(OUT_DIR, 'summary.csv'), index=False)
    print(out.to_string(index=False, float_format=lambda v: f'{v:.4f}'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=['A', 'B1', 'B2', 'summary'])
    ap.add_argument('--variant', default='e3_skip', choices=list(VARIANTS))
    ap.add_argument('--models', default=None,
                    help='Part A only: comma-separated encoders (rows are merged into A_*.csv)')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    global SMOKE
    SMOKE = args.smoke
    torch.set_num_threads(8)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    LABELS.update(load_labels())
    log(f'device={device}; {len(LABELS)} labelled patients')
    if args.part == 'A':
        run_part_a(device, [m.strip() for m in args.models.split(',')] if args.models else None)
    elif args.part == 'B1':
        run_part_b1(device)
    elif args.part == 'B2':
        # one variant per result file: a second launch of the same variant
        # (e.g. on another node) exits instead of racing on the CSVs
        os.makedirs(OUT_DIR, exist_ok=True)
        lock = os.path.join(OUT_DIR, f'B2_{args.variant}.lock')
        import socket
        if os.path.exists(lock):
            host, _, pid = open(lock).read().partition(' ')
            alive = True
            if host == socket.gethostname():            # same node: check the pid
                try:
                    os.kill(int(pid), 0)
                except OSError:
                    alive = False
            if alive:
                sys.exit(f'[B2:{args.variant}] {lock} is held by {host} pid {pid} - '
                         'already running elsewhere; exiting')
            log(f'removing stale lock {lock} ({host} pid {pid})')
        with open(lock, 'w') as f:
            f.write(f'{socket.gethostname()} {os.getpid()}')
        try:
            run_part_b2(args.variant, device)
        finally:
            os.remove(lock)
    else:
        run_summary()


if __name__ == '__main__':
    main()

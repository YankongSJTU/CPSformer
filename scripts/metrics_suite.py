"""
metrics_suite.py — compute the canonical metric suite from eval_suite.py caches.

Outputs (./results_revision/):
  task3_metrics.csv   : per model × scale — R@1/5/10, mAP, AvgCos, pos-neg margin,
                        bootstrap 95% CIs
  task5_metrics.csv   : per model × perturbation level — mean similarity + CI
  taskB_metrics.csv   : per model (and per cohort) — Topology/Appearance Fidelity + CI
  taskD_metrics.csv   : per model — SAR, Gap_Str + CI
  paired_tests.csv    : paired model comparisons (Wilcoxon over queries / cohorts)

Usage:  ../python_wrapper.sh metrics_suite.py
"""
import os, glob, re, json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CACHE = './feat_cache'
OUT = './results_revision'
RNG = np.random.default_rng(42)
N_BOOT = 2000


def load_records(path):
    """npz with keys '{i}__{key}' -> dict of dicts."""
    z = np.load(path, allow_pickle=False)
    recs = {}
    meta = {}
    for k in z.files:
        m = re.match(r'(\d+)__(.+)', k)
        if not m:
            meta[k] = str(z[k])
            continue
        i, key = int(m.group(1)), m.group(2)
        recs.setdefault(i, {})[key] = z[k]
    return [recs[i] for i in sorted(recs)], meta


def boot_ci(vals, stat=np.mean, n=N_BOOT):
    vals = np.asarray(vals, dtype=float)
    if len(vals) < 3:
        return (np.nan, np.nan)
    idx = RNG.integers(0, len(vals), size=(n, len(vals)))
    stats = vals[idx].mean(axis=1)
    return (float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5)))


# ────────────────────────── task3: retrieval metrics ──────────────────────────

def retrieval_metrics(q_feats, g_feats):
    """q[i] should match g[i]. Returns per-query dict."""
    sim = q_feats @ g_feats.T
    n = sim.shape[0]
    rows = []
    order = np.argsort(-sim, axis=1)
    for i in range(n):
        rank_of_true = int(np.where(order[i] == i)[0][0])
        row = {
            'r1': float(rank_of_true == 0),
            'r5': float(rank_of_true < 5),
            'r10': float(rank_of_true < 10),
            'ap': 1.0 / (rank_of_true + 1),           # standard MRR-style mAP for 1 relevant
            'cos_pos': float(sim[i, i]),
            'margin': float(sim[i, i] - max(np.delete(sim[i], i))),
        }
        rows.append(row)
    return rows


def _eval_task3_family(prefix):
    rows = []
    for path in sorted(glob.glob(f'{CACHE}/{prefix}__*.npz')):
        name = re.search(prefix + r'__(.+)\.npz$', path).group(1)
        recs, _ = load_records(path)
        scales = sorted({int(k[1:]) for r in recs for k in r if k.startswith('s')})
        for s in scales:
            q, g = [], []
            for r in recs:
                if f's{s}' in r and 'global' in r:
                    q.append(r[f's{s}']); g.append(r['global'])
            if len(q) < 5:
                continue
            per = retrieval_metrics(np.stack(q), np.stack(g))
            df = pd.DataFrame(per)
            agg = {}
            for col in df.columns:
                m = df[col].mean()
                lo, hi = boot_ci(df[col].values)
                agg[col] = m; agg[col + '_lo'] = lo; agg[col + '_hi'] = hi
            rows.append(dict(model=name, scale=s, n=len(df), **agg))
    return pd.DataFrame(rows)


def eval_task3():
    return _eval_task3_family('task3')


def eval_task3_cptac():
    return _eval_task3_family('task3_cptac')


# ────────────────────────── task5: robustness ──────────────────────────

def eval_task5():
    rows = []
    for path in sorted(glob.glob(f'{CACHE}/task5__*.npz')):
        name = re.search(r'task5__(.+)\.npz$', path).group(1)
        recs, _ = load_records(path)
        kinds = sorted({k for r in recs for k in r if k not in ('clean',)})
        for kind in kinds:
            sims = [float(r[kind] @ r['clean'])
                    for r in recs if kind in r and 'clean' in r]
            if len(sims) < 5:
                continue
            lo, hi = boot_ci(sims)
            m = re.match(r'(stain|pos)([\d.]+)', kind)
            rows.append(dict(model=name,
                             perturbation=('stain' if m.group(1) == 'stain' else 'coord_jitter'),
                             level=float(m.group(2)),
                             n=len(sims), mean_sim=np.mean(sims),
                             lo=lo, hi=hi))
    return pd.DataFrame(rows)


# ────────────────────────── taskB: permutation control ──────────────────────────

def eval_taskB():
    rows = []
    for path in sorted(glob.glob(f'{CACHE}/taskB__*.npz')):
        name = re.search(r'taskB__(.+)\.npz$', path).group(1)
        recs, _ = load_records(path)
        per = []
        for r in recs:
            if all(k in r for k in ('original', 'tsas', 'tfas')):
                af = float(r['original'] @ r['tsas'])
                tf = float(r['original'] @ r['tfas'])
                per.append(dict(tumor=r.get('tumor', 'unk'), af=af, tf=tf,
                                sens=tf - af))
        df = pd.DataFrame(per)
        if not len(df):
            continue
        for col in ('af', 'tf', 'sens'):
            lo, hi = boot_ci(df[col].values)
            rows.append(dict(model=name, scope='overall', metric=col,
                             mean=df[col].mean(), lo=lo, hi=hi, n=len(df)))
        for tumor, gdf in df.groupby('tumor'):
            lo, hi = boot_ci(gdf['tf'].values)
            rows.append(dict(model=name, scope=tumor, metric='tf',
                             mean=gdf['tf'].mean(), lo=lo, hi=hi, n=len(gdf)))
    return pd.DataFrame(rows)


# ────────────────────────── taskD: clinical alignment ──────────────────────────

def eval_taskD():
    rows = []
    for path in sorted(glob.glob(f'{CACHE}/taskD__*.npz')):
        name = re.search(r'taskD__(.+)\.npz$', path).group(1)
        recs, _ = load_records(path)
        ok = [r for r in recs if all(k in r for k in ('query', 'pos', 'neg'))]
        if not ok:
            continue
        sar = np.array([float(r['query'] @ r['pos'] > r['query'] @ r['neg']) for r in ok])
        gap = np.array([float(r['query'] @ r['pos'] - r['query'] @ r['neg']) for r in ok])
        for label, vals in (('SAR', sar), ('Gap_Str', gap)):
            lo, hi = boot_ci(vals)
            rows.append(dict(model=name, metric=label, mean=vals.mean(),
                             lo=lo, hi=hi, n=len(vals)))
    return pd.DataFrame(rows)




def eval_taskC(prefix='taskC'):
    """Hard-negative retrieval: Top-k same-type accuracy + HardNeg_FPR with CIs."""
    rows = []
    for path in sorted(glob.glob(f'{CACHE}/{prefix}__*.npz')):
        name = re.search(rf'{prefix}__(.+)\.npz$', path).group(1)
        z = np.load(path, allow_pickle=False)
        n_g, n_q = int(z['n_g']), int(z['n_q'])
        G = np.stack([z[f'g{j}'] for j in range(n_g)])
        GL = np.array([str(z[f'gl{j}']) for j in range(n_g)])
        Q = np.stack([z[f'q{i}'] for i in range(n_q)])
        QL = np.array([str(z[f'ql{i}']) for i in range(n_q)])
        sim = Q @ G.T
        hn_idx, hn_off = z['hn_idx'], z['hn_off']
        per = []
        for i in range(n_q):
            same = np.where(GL == QL[i])[0]
            if not len(same):
                continue
            order = np.argsort(-sim[i])
            rank_same = min(int(np.where(order == g)[0][0]) for g in same)
            med_same = float(np.median(sim[i][same]))
            hns = hn_idx[hn_off[i]:hn_off[i + 1]]
            fpr = float(np.mean([sim[i][h] > med_same for h in hns])) if len(hns) else np.nan
            per.append(dict(top1=float(rank_same == 0), top5=float(rank_same < 5),
                            ap=1.0 / (rank_same + 1), fpr=fpr))
        df = pd.DataFrame(per)
        agg = {}
        for col in df.columns:
            v = df[col].dropna().values
            m = v.mean(); lo, hi = boot_ci(v)
            agg[col] = m; agg[col + '_lo'] = lo; agg[col + '_hi'] = hi
        rows.append(dict(model=name, n=len(df), **agg))
    return pd.DataFrame(rows)

# ────────────────────────── paired tests ──────────────────────────

def paired_task3():
    """Wilcoxon over per-query AP between each pair of models at each scale."""
    rows = []
    files = sorted(glob.glob(f'{CACHE}/task3__*.npz'))
    for path_a in files:
        for path_b in files:
            if path_a >= path_b:
                continue
            na = re.search(r'task3__(.+)\.npz$', path_a).group(1)
            nb = re.search(r'task3__(.+)\.npz$', path_b).group(1)
            recs_a, _ = load_records(path_a)
            recs_b, _ = load_records(path_b)
            scales = sorted({int(k[1:]) for r in recs_a for k in r if k.startswith('s')}
                            & {int(k[1:]) for r in recs_b for k in r if k.startswith('s')})
            for s in scales:
                qa = {i: r[f's{s}'] for i, r in enumerate(recs_a) if f's{s}' in r and 'global' in r}
                qb = {i: r[f's{s}'] for i, r in enumerate(recs_b) if f's{s}' in r and 'global' in r}
                common = sorted(set(qa) & set(qb))
                if len(common) < 10:
                    continue
                ia = [i for i in common]
                pa = retrieval_metrics(np.stack([recs_a[i][f's{s}'] for i in ia]),
                                       np.stack([recs_a[i]['global'] for i in ia]))
                pb = retrieval_metrics(np.stack([recs_b[i][f's{s}'] for i in ia]),
                                       np.stack([recs_b[i]['global'] for i in ia]))
                d = np.array([a['ap'] - b['ap'] for a, b in zip(pa, pb)])
                try:
                    _, p = wilcoxon(d)
                except Exception:
                    p = np.nan
                rows.append(dict(task='task3', scale=s, model_a=na, model_b=nb,
                                 delta_ap=float(d.mean()), n=len(d), p=p))
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    for fn, name in [(eval_task3, 'task3_metrics.csv'),
                     (lambda: _eval_task3_family('task3_cptac'), 'task3_cptac_metrics.csv'),
                     (lambda: _eval_task3_family('task6'), 'task6_metrics.csv'),
                     (eval_taskC, 'taskC_metrics.csv'),
                     (lambda: eval_taskC('taskC_cptac'), 'taskC_cptac_metrics.csv'),
                     (eval_task5, 'task5_metrics.csv'),
                     (eval_taskB, 'taskB_metrics.csv'),
                     (eval_taskD, 'taskD_metrics.csv'),
                     (paired_task3, 'paired_tests.csv')]:
        df = fn()
        if len(df):
            df.to_csv(os.path.join(OUT, name), index=False)
            print(f'{name}: {len(df)} rows')


if __name__ == '__main__':
    main()

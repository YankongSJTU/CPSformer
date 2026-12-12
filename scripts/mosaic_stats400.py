"""
mosaic_stats400.py — statistics of the paired mosaic run (mosaic_test.py).

Inputs : results_mosaic_paired.csv  (model, condition, anchor, sim)
         optional --emb mosaic_emb.npz (model__COND -> [n_anchors, dim]) from
         mosaic_test.py --save_emb, for the centred-cosine robustness analysis.
Outputs: results_mosaic400_stats.csv   per model: SAME / MIXED / MIXED_MATCHED levels,
                                       gaps with bootstrap 95% CIs, Wilcoxon p, and the
                                       gap in pooled-SD units (comparable across
                                       embedding spaces with different cosine spread)
         results_mosaic400_paired.csv  paired gap differences between models
         results_mosaic_centered.csv   gaps after centring each model's embeddings
                                       (cosine of mean-subtracted vectors)

Usage: ../python_wrapper.sh mosaic_stats400.py [--csv results_mosaic_paired.csv] [--emb mosaic_emb.npz]
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RNG = np.random.default_rng(42)
CONDS = ('SAME', 'MIXED', 'MIXED_MATCHED')


def boot_ci(vals, n=2000):
    vals = np.asarray(vals, dtype=float)
    idx = RNG.integers(0, len(vals), size=(n, len(vals)))
    bs = vals[idx].mean(axis=1)
    return np.percentile(bs, [2.5, 97.5])


def wide(df, model):
    """anchor-indexed table of the three conditions (NaN where an embedding failed)."""
    return df[df.model == model].pivot_table(index='anchor', columns='condition', values='sim')


def paired_stats(w, a, b):
    d = (w[a] - w[b]).dropna().values
    if len(d) < 5:
        return dict(gap=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=len(d), d_std=np.nan)
    lo, hi = boot_ci(d)
    sd = float(np.sqrt((w[a].dropna().var() + w[b].dropna().var()) / 2))
    return dict(gap=d.mean(), lo=lo, hi=hi, p=wilcoxon(d).pvalue if np.any(d != 0) else 1.0,
                n=len(d), d_std=d.mean() / sd if sd > 0 else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='results_mosaic_paired.csv')
    ap.add_argument('--emb', default=None)
    ap.add_argument('--out_prefix', default='results_mosaic400')
    ap.add_argument('--refs', default='CPSformer_enh,CPSformer',
                    help='reference models; every other model is compared with each by paired gaps')
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    models = list(dict.fromkeys(df.model))

    rows = []
    for m in models:
        w = wide(df, m)
        g = paired_stats(w, 'SAME', 'MIXED')
        gm = paired_stats(w, 'SAME', 'MIXED_MATCHED')
        rows.append(dict(model=m, same=w['SAME'].mean(), same_sd=w['SAME'].std(),
                         mixed=w['MIXED'].mean(), mixed_sd=w['MIXED'].std(),
                         mixed_matched=w['MIXED_MATCHED'].mean(),
                         gap=g['gap'], gap_lo=g['lo'], gap_hi=g['hi'], wilcoxon_p=g['p'],
                         gap_sd_units=g['d_std'],
                         gap_matched=gm['gap'], gap_matched_lo=gm['lo'], gap_matched_hi=gm['hi'],
                         wilcoxon_p_matched=gm['p'], gap_matched_sd_units=gm['d_std'], n=g['n']))
    res = pd.DataFrame(rows).sort_values('gap', ascending=False)
    res.to_csv(f'{args.out_prefix}_stats.csv', index=False)
    pd.set_option('display.width', 250)
    print(res.to_string(index=False, float_format=lambda v: f'{v:.4f}'), '\n', flush=True)

    # paired comparisons: every model against the reference(s) it is meant to explain
    pairs = []
    for ref in [r for r in args.refs.split(',') if r]:
        if ref not in models:
            continue
        for m in models:
            if m == ref or m.endswith('_mean'):
                continue
            if m.startswith('cellmean_') and ref != 'CPSformer_enh':
                continue
            pairs.append((ref, m))
    for base in ('UNI2', 'GIGAPATH', 'CONCH', 'ResNet50'):
        if base in models and f'{base}_mean' in models:
            pairs.append((f'{base}_mean', base))       # mean-of-regions vs tiled canvas
    rows = []
    for a, b in pairs:
        w = wide(df, a).join(wide(df, b), lsuffix='_a', rsuffix='_b', how='inner')
        d = ((w['SAME_a'] - w['MIXED_a']) - (w['SAME_b'] - w['MIXED_b'])).dropna().values
        dm = ((w['SAME_a'] - w['MIXED_MATCHED_a']) - (w['SAME_b'] - w['MIXED_MATCHED_b'])).dropna().values
        if len(d) < 5:
            continue
        lo, hi = boot_ci(d)
        lom, him = boot_ci(dm)
        rows.append(dict(compare=f'{a}_vs_{b}', delta_gap=d.mean(), delta_lo=lo, delta_hi=hi,
                         p=wilcoxon(d).pvalue, n=len(d),
                         delta_gap_matched=dm.mean(), delta_matched_lo=lom, delta_matched_hi=him,
                         p_matched=wilcoxon(dm).pvalue))
    pr = pd.DataFrame(rows)
    pr.to_csv(f'{args.out_prefix}_paired.csv', index=False)
    print(pr.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

    # centred-cosine robustness: subtract each model's mean embedding first
    if args.emb and os.path.exists(args.emb):
        z = np.load(args.emb)
        names = sorted({k.rsplit('__', 1)[0] for k in z.files})
        rows = []
        for m in names:
            if f'{m}__ANCHOR' not in z.files:
                continue
            E = {c: z[f'{m}__{c}'] for c in ('ANCHOR',) + CONDS}
            ok = np.isfinite(E['ANCHOR']).all(1)
            for c in E:
                ok &= np.isfinite(E[c]).all(1)
            mu = np.concatenate([E[c][ok] for c in E]).mean(0, keepdims=True)
            za = E['ANCHOR'][ok] - mu
            sims = {c: (za * (E[c][ok] - mu)).sum(1) for c in CONDS}
            g = sims['SAME'] - sims['MIXED']
            gm = sims['SAME'] - sims['MIXED_MATCHED']
            sd = np.sqrt((sims['SAME'].var() + sims['MIXED'].var()) / 2)
            rows.append(dict(model=m, n=int(ok.sum()), same=sims['SAME'].mean(), mixed=sims['MIXED'].mean(),
                             mixed_matched=sims['MIXED_MATCHED'].mean(), gap=g.mean(), gap_sd_units=g.mean() / sd,
                             gap_matched=gm.mean(),
                             wilcoxon_p=wilcoxon(g).pvalue if np.any(g != 0) else 1.0))
        ce = pd.DataFrame(rows).sort_values('gap', ascending=False)
        ce.to_csv('results_mosaic_centered.csv', index=False)
        print('\ncentred cosine\n', ce.to_string(index=False, float_format=lambda v: f'{v:.4f}'))


if __name__ == '__main__':
    main()

"""
mosaic_stats400.py — significance tests for the 400-anchor mosaic run.
Per model: paired Wilcoxon SAME vs MIXED + bootstrap 95% CI of the gap.
Between models: paired gap comparison (CPSformer_enh vs every other model;
row order encodes the anchor, identical across models).

Usage: ../python_wrapper.sh mosaic_stats400.py
"""
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon

RNG = np.random.default_rng(42)


def boot_ci(vals, n=2000):
    vals = np.asarray(vals)
    bs = [RNG.choice(vals, len(vals), replace=True).mean() for _ in range(n)]
    return np.percentile(bs, [2.5, 97.5])


df = pd.read_csv('results_mosaic_400.csv')
models = list(df.model.unique())
rows, gaps = [], {}
for mn in models:
    s = df[(df.model == mn) & (df.condition == 'SAME')].sim.values
    m = df[(df.model == mn) & (df.condition == 'MIXED')].sim.values
    k = min(len(s), len(m))
    s, m = s[:k], m[:k]
    d = s - m
    gaps[mn] = d
    lo, hi = boot_ci(d)
    rows.append(dict(model=mn, same=s.mean(), mixed=m.mean(), gap=d.mean(),
                     gap_lo=lo, gap_hi=hi,
                     wilcoxon_p=wilcoxon(s, m).pvalue, n=k))
res = pd.DataFrame(rows)
res.to_csv('results_mosaic400_stats.csv', index=False)
print(res.to_string(index=False), '\n', flush=True)

ref = gaps['CPSformer_enh']
rows = []
for mn in models:
    if mn == 'CPSformer_enh':
        continue
    d = ref - gaps[mn]
    lo, hi = boot_ci(d)
    rows.append(dict(compare=f'CPSformer_enh_vs_{mn}', delta_gap=d.mean(),
                     delta_lo=lo, delta_hi=hi,
                     p=wilcoxon(d).pvalue, n=len(d)))
pr = pd.DataFrame(rows)
pr.to_csv('results_mosaic400_paired.csv', index=False)
print(pr.to_string(index=False))

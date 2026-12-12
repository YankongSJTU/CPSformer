"""
profile_table.py — one row per encoder across every stress battery and the mosaic.

Reads the metric tables written by metrics_suite.py (task*_metrics.csv in --metrics)
and the paired-mosaic statistics written by mosaic_stats400.py (--mosaic, several
files allowed) and prints a Markdown table, so a retrained variant can be compared
with the rest of the field at a glance as soon as its batteries have run:

    python profile_table.py                        # every model found
    python profile_table.py CPSformer bne_full_v2 UNI2

Only the numbers of models whose training log ended with "done." belong here; the
mosaic file keeps whatever rows it was given, so pass --drop for stale names.
"""
import argparse
import glob
import os

import pandas as pd

STAIN, JITTER, SCALE = '2.0', '16.0', 300


def pick(df, **kw):
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= df[k].astype(str) == str(v)
    return df[m]


def one(df, col, **kw):
    r = pick(df, **kw)
    return float(r[col].iloc[0]) if len(r) else float('nan')


def mosaic_name(m):
    """metrics-table name -> name in the mosaic tables (bare variant names there)."""
    if m == 'CPSformer_full_v2':
        return 'CPSformer'
    if m.startswith('CPSformer_bne_'):
        return 'bne_' + m[len('CPSformer_bne_'):]
    if m in ('CPSformer_enh', 'CPSformer_enh_typed'):
        return m
    if m.startswith('CPSformer_enh_'):
        return 'enh_' + m[len('CPSformer_enh_'):]
    return m[len('CPSformer_'):] if m.startswith('CPSformer_') else m


def fmt(v, nd=3):
    return 'n/a' if pd.isna(v) else f'{v:.{nd}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*', help='restrict to these names (default: all)')
    ap.add_argument('--metrics', default='results_revision')
    ap.add_argument('--mosaic', nargs='*', default=['results_mosaic_paired_fm_stats.csv',
                                                    'results_mosaic_paired_graph_stats.csv'])
    ap.add_argument('--drop', nargs='*', default=[], help='mosaic rows to leave out (stale names)')
    a = ap.parse_args()

    t3 = pd.read_csv(os.path.join(a.metrics, 'task3_metrics.csv'))
    t3c = pd.read_csv(os.path.join(a.metrics, 'task3_cptac_metrics.csv'))
    t6 = pd.read_csv(os.path.join(a.metrics, 'task6_metrics.csv'))
    t5 = pd.read_csv(os.path.join(a.metrics, 'task5_metrics.csv'))
    tB = pd.read_csv(os.path.join(a.metrics, 'taskB_metrics.csv'))
    tC = pd.read_csv(os.path.join(a.metrics, 'taskC_metrics.csv'))
    tCc = pd.read_csv(os.path.join(a.metrics, 'taskC_cptac_metrics.csv'))
    tD = pd.read_csv(os.path.join(a.metrics, 'taskD_metrics.csv'))
    mo = pd.concat([pd.read_csv(f) for f in a.mosaic if os.path.exists(f)])
    mo = mo[~mo.model.isin(a.drop)].drop_duplicates('model', keep='last').set_index('model')

    names = a.models or list(dict.fromkeys(t3.model))
    hdr = ('| model | R@1 300 | margin | cos | R@1 300 CPTAC | R@1 300 x20 | stain@2 | TF | AF '
           '| HN Top-1 | HN FPR | SAR | Gap_Str | gap | 95% CI | p | gap matched | 95% CI | SD units |')
    print(hdr)
    print('|' + '---|' * (hdr.count('|') - 1))
    for m in names:
        k = mosaic_name(m)
        g = mo.loc[k] if k in mo.index else None
        ci = lambda lo, hi: 'n/a' if g is None else f'[{g[lo]:.3f}, {g[hi]:.3f}]'
        p = 'n/a' if g is None else ('<1e-300' if g.wilcoxon_p < 1e-300 else f'{g.wilcoxon_p:.1e}')
        print(f'| {m} | {fmt(one(t3, "r1", model=m, scale=SCALE))} | {fmt(one(t3, "margin", model=m, scale=SCALE))} '
              f'| {fmt(one(t3, "cos_pos", model=m, scale=SCALE))} | {fmt(one(t3c, "r1", model=m, scale=SCALE))} '
              f'| {fmt(one(t6, "r1", model=m, scale=SCALE))} '
              f'| {fmt(one(t5, "mean_sim", model=m, perturbation="stain", level=STAIN))} '
              f'| {fmt(one(tB, "mean", model=m, scope="overall", metric="tf"))} '
              f'| {fmt(one(tB, "mean", model=m, scope="overall", metric="af"))} '
              f'| {fmt(one(tC, "top1", model=m))} | {fmt(one(tC, "fpr", model=m))} '
              f'| {fmt(one(tD, "mean", model=m, metric="SAR"))} | {fmt(one(tD, "mean", model=m, metric="Gap_Str"))} '
              f'| {fmt(None if g is None else g.gap, 4)} | {ci("gap_lo", "gap_hi")} | {p} '
              f'| {fmt(None if g is None else g.gap_matched, 4)} | {ci("gap_matched_lo", "gap_matched_hi")} '
              f'| {fmt(None if g is None else g.gap_matched_sd_units, 2)} |')


if __name__ == '__main__':
    main()

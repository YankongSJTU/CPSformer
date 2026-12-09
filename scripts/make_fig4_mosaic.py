"""Figure 4 — the mosaic (population-motif) test: the paper's core new result.

Data: results_mosaic_400.csv (400-anchor run, 370 valid; CPSformer + CPSformer_enh
+ 3 FM baselines). Output overwrites results/fig4_mosaic_test.pdf.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

C = {'CPSformer': '#2a78d6', 'CPSformer_enh': '#b5179e', 'CPSformer_enh_typed': '#e08fc6',
     'UNI2': '#eb6834', 'ResNet50': '#6250d6', 'CONCH': '#c98500', 'GIGAPATH': '#1baf7a',
     'TITAN': '#e87ba4'}
plt.rcParams.update({'font.size': 8.5, 'axes.linewidth': 0.6, 'axes.grid': True,
                     'grid.alpha': 0.25, 'grid.linewidth': 0.4, 'legend.frameon': False,
                     'pdf.fonttype': 42})


def schematic(ax):
    """Panel a: protocol schematic — anchor, SAME mosaic, MIXED mosaic."""
    ax.set_xlim(0, 10.6); ax.set_ylim(0, 4.6); ax.axis('off'); ax.grid(False)

    def cell(ax, x, y, tone):
        ax.add_patch(Rectangle((x, y), 1, 1, facecolor=tone, edgecolor='white', lw=1.2))
        # little dots = motif instances
        for dx, dy in [(0.3, 0.3), (0.55, 0.55)]:
            ax.add_patch(plt.Circle((x + dx, y + dy), 0.09, color='white', alpha=0.85))

    # anchor
    cell(ax, 0.3, 2.2, '#2a78d6')
    ax.text(0.8, 1.85, 'anchor\n(1000²)', ha='center', fontsize=7)
    # SAME mosaic
    for i, (x, y) in enumerate([(3.2, 3.2), (4.2, 3.2), (3.2, 2.2), (4.2, 2.2)]):
        cell(ax, x, y, '#7aa9e0')
    ax.text(3.95, 1.85, 'SAME mosaic\n(2000², 4× same type)', ha='center', fontsize=7)
    # MIXED mosaic
    tones = ['#7aa9e0', '#f0a882', '#b3a5ec', '#e8cf8a']
    for (x, y), t in zip([(6.9, 3.2), (7.9, 3.2), (6.9, 2.2), (7.9, 2.2)], tones):
        cell(ax, x, y, t)
    ax.text(7.65, 1.85, 'MIXED mosaic\n(2000², 4 different types)', ha='center', fontsize=7)
    # arrows
    for tx in (3.95, 7.65):
        ax.add_patch(FancyArrowPatch((1.45, 2.7), (tx - 1.05, 2.7),
                                     arrowstyle='->', mutation_scale=9, color='#555555'))
    ax.text(5.0, 4.3, 'thesis:  sim(anchor, SAME) ≫ sim(anchor, MIXED)',
            ha='center', fontsize=8, style='italic')
    ax.text(5.0, 0.35, 'partners chosen by density signature (model-independent)',
            ha='center', fontsize=6.5, color='#666666')


def main():
    import sys, os
    src = sys.argv[1] if len(sys.argv) > 1 else 'results_mosaic_400.csv'
    outdir = sys.argv[2] if len(sys.argv) > 2 else '.'
    df = pd.read_csv(src)
    df['i'] = df.groupby(['model', 'condition']).cumcount()
    p = df.pivot_table(index=['model', 'i'], columns='condition', values='sim').dropna()
    p['d'] = p['SAME'] - p['MIXED']

    models = ['CPSformer', 'CPSformer_enh', 'CPSformer_enh_typed', 'UNI2', 'ResNet50', 'CONCH']
    labels = {'CPSformer': 'CPSformer', 'CPSformer_enh': 'CPSformer-E',
              'CPSformer_enh_typed': 'CPSformer-E-typed'}
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.7),
                             gridspec_kw={'width_ratios': [1.25, 1, 1]})
    schematic(axes[0])
    axes[0].set_title('(a) Mosaic protocol', fontsize=9)

    # (b) SAME / MIXED levels with per-anchor CI
    ax = axes[1]
    x = np.arange(len(models))
    rng = np.random.default_rng(3)
    for k, cond in enumerate(['SAME', 'MIXED']):
        for j, m in enumerate(models):
            v = p.loc[m][cond].values
            pos = j + (k - 0.5) * 0.36
            bp = ax.boxplot([v], positions=[pos], widths=0.3, showfliers=False,
                            patch_artist=True, medianprops=dict(lw=1.0, color='#222222'),
                            boxprops=dict(facecolor=C[m], alpha=0.45 if cond == 'MIXED' else 0.9,
                                          edgecolor=C[m], lw=0.8),
                            whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(m, m) for m in models], rotation=18, ha='right', fontsize=7.5)
    ax.set_ylabel('cos(anchor, mosaic)')
    ax.set_title('(b) Similarity levels', fontsize=9)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc='#999999', alpha=0.9, label='SAME'),
                       Patch(fc='#999999', alpha=0.45, label='MIXED')],
              fontsize=7, loc='lower left')

    # (c) per-anchor gap
    ax = axes[2]
    for j, m in enumerate(models):
        d = p.loc[m]['d'].values
        jitter = rng.uniform(-0.13, 0.13, len(d))
        ax.scatter(np.full(len(d), j) + jitter, d, s=4, color=C[m], alpha=0.35, lw=0)
        md = np.median(d)
        ax.plot([j - 0.22, j + 0.22], [md, md], color=C[m], lw=2.0)
    ax.axhline(0, color='#888888', lw=0.8, ls=':')
    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(m, m) for m in models], rotation=18, ha='right', fontsize=7.5)
    ax.set_ylabel('Δ = SAME − MIXED')
    ax.set_ylim(-0.5, 1.05)
    ax.set_title('(c) Composition-discrimination gap', fontsize=9)
    # annotate significance
    from scipy.stats import wilcoxon
    for j, m in enumerate(models):
        d = p.loc[m]['d'].values
        _, pv = wilcoxon(d)
        star = '***' if pv < 1e-4 else ('**' if pv < 1e-2 else ('n.s.' if pv > 0.05 else '*'))
        top = np.percentile(d, 99) + 0.05
        ax.text(j, top, star, ha='center', fontsize=7.5, color='#222222')

    fig.tight_layout()
    fig.savefig(os.path.join(outdir, 'fig4_mosaic_test.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(outdir, 'fig4_mosaic_test.png'), dpi=300, bbox_inches='tight')
    print('saved fig4_mosaic_test.pdf/png (400 anchors)')


if __name__ == '__main__':
    main()

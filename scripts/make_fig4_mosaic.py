"""Figure 4 — the mosaic (population-motif) test under the paired protocol.

Data: the statistics written by mosaic_stats400.py for the paired mosaic run
(results_mosaic_paired_{fm,graph}_stats.csv: per model the SAME / MIXED /
MIXED_MATCHED levels, the gaps with bootstrap 95% CIs, and the gaps in pooled-SD units).
Only the models listed in ROWS are drawn, so stale or partially trained rows can never
reach the figure by accident.  Output overwrites results/fig4_mosaic_test.pdf.

usage: python make_fig4_mosaic.py <dir with *_stats.csv> [output dir]
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle

# rows of panels (b, c), top to bottom; colour follows the encoder as in Figures 2, 3 and 5
ROWS = [
    ('enh_no_sac_final', 'UNI2-host: Type-only (no SAC)', '#8b1e6b'),
    ('CPSformer_enh', 'CPSformer-E (UNI2, full stack)', '#b5179e'),
    ('enh_no_gat_final', 'UNI2-host: Transformer only', '#c74eb3'),
    ('enh_app_only_final', 'UNI2-host: Mean+MLP (3.4M)', '#d978c8'),
    ('enh_app_only_no_cls_final', 'UNI2-host: Mean+MLP, pure SAC (δ=0)', '#2b8a89'),
    ('enh_no_cls_final', 'UNI2-host: Full stack, pure SAC (δ=0)', '#5aa8a7'),
    ('bne_full_v2_final', 'CPSformer (distilled, full stack)', '#2a78d6'),
    ('bne_app_only_final', 'Distilled: Mean+MLP', '#639ee3'),
    ('bne_no_cls_final', 'Distilled: Pure SAC (δ=0)', '#1d5da8'),
    ('UNI2_mean', 'UNI2 (seam-free mean)', '#eb6834'),
    ('UNI2', 'UNI2 (tiled)', '#eb6834'),
    ('GIGAPATH', 'GigaPATH', '#1baf7a'),
    ('CONCH', 'CONCH', '#c98500'),
    ('ResNet50', 'ResNet-50', '#6250d6'),
    ('cellmean_uni2', 'Cell-mean (UNI2, untrained)', '#898781'),
    ('cellmean_distilled', 'Cell-mean (distilled, untrained)', '#898781'),
]
INK, INK2, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
plt.rcParams.update({"font.size": 7.2, 'axes.linewidth': 0.6, 'axes.edgecolor': AXIS,
                     'xtick.color': INK2, 'ytick.color': INK, 'text.color': INK,
                     'axes.labelcolor': INK2, 'legend.frameon': False, 'pdf.fonttype': 42})


def schematic(ax):
    """Panel a: the three mosaics every anchor is compared with (tiles square on the page).
    The partner rules are spelled out in the caption; here only the names."""
    SX, SY = 1.0, 0.195                        # tile sides tuned for square tiles at figsize (8.8, 4.4)
    Y0 = 1.65                                  # bottom of the mosaics
    ax.set_xlim(-0.25, 10.45); ax.set_ylim(0.05, 3.45); ax.axis('off')

    def tile(x, y, tone):
        ax.add_patch(Rectangle((x, y), SX, SY, facecolor=tone, edgecolor='#fcfcfb', lw=1.2))

    def mosaic(x, anchor, tones, title):
        for i, (dx, dy) in enumerate([(0, SY), (SX, SY), (0, 0), (SX, 0)]):
            tile(x + dx, Y0 + dy, anchor if i == 0 else tones[i - 1])
        ax.text(x + SX, Y0 - 0.14, title, ha='center', va='top', fontsize=6.5, color=INK,
                linespacing=1.15)

    blue, light = '#2a78d6', '#7aa9e0'
    others = ['#f0a882', '#b3a5ec', '#e8cf8a']
    xs = (2.6, 5.4, 8.2)
    tile(0.0, Y0 + SY / 2, blue)
    ax.text(SX / 2, Y0 - 0.14, 'anchor', ha='center', va='top', fontsize=6.5, color=INK)
    mosaic(xs[0], blue, [light] * 3, 'SAME')
    mosaic(xs[1], blue, others, 'MIXED')
    mosaic(xs[2], blue, others, 'MIXED-\nMATCHED')
    for x in xs:                               # arcs above the tiles: the anchor against each mosaic
        ax.add_patch(FancyArrowPatch((SX / 2, Y0 + 2 * SY + 0.08), (x + SX, Y0 + 2 * SY + 0.08),
                                     arrowstyle='-|>', connectionstyle=f'arc3,rad={-0.65 / x:.3f}',
                                     mutation_scale=6, color=MUTED, lw=0.7, shrinkA=0, shrinkB=0))
    ax.text(5.1, 0.22, 'the same anchors, partners and cell subsamples for every model',
            ha='center', fontsize=5.6, color=MUTED)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else 'results'
    outdir = sys.argv[2] if len(sys.argv) > 2 else '.'
    st = pd.concat([pd.read_csv(os.path.join(src, f)) for f in os.listdir(src)
                    if f.endswith('_stats.csv')]).drop_duplicates('model', keep='last').set_index('model')
    rows = [(k, lab, c) for k, lab, c in ROWS if k in st.index]
    missing = [k for k, _, _ in ROWS if k not in st.index]
    if missing:
        print('not in the statistics (left out):', missing)

    fig, axes = plt.subplots(1, 3, figsize=(8.8, 4.4), gridspec_kw={'width_ratios': [1.9, 1.45, 0.85]})
    schematic(axes[0])
    axes[0].set_title('(a) Paired mosaic protocol', fontsize=9, loc='left')

    y = list(range(len(rows)))[::-1]
    for ax, col, lo, hi, mcol, mlo, mhi, xlabel, title in (
            (axes[1], 'gap', 'gap_lo', 'gap_hi', 'gap_matched', 'gap_matched_lo', 'gap_matched_hi',
             'Gap in cos(anchor, mosaic)', '(b) Composition-discrimination gap'),
            (axes[2], 'gap_sd_units', None, None, 'gap_matched_sd_units', None, None,
             'Gap / pooled SD', '(c) Standardised gap')):
        for yi, (k, lab, c) in zip(y, rows):
            r = st.loc[k]
            if lo:
                ax.plot([r[lo], r[hi]], [yi, yi], color=c, lw=1.2, solid_capstyle='round', zorder=2)
                ax.plot([r[mlo], r[mhi]], [yi, yi], color=c, lw=1.2, solid_capstyle='round', zorder=2)
            ax.plot(r[col], yi, 'o', ms=5.0, color=c, markeredgecolor='#fcfcfb', markeredgewidth=0.9, zorder=3)
            ax.plot(r[mcol], yi, 'o', ms=5.0, markerfacecolor='#fcfcfb', markeredgecolor=c,
                    markeredgewidth=1.3, zorder=3)
        # subtle horizontal separators between model groups
        for sep_after in (5, 8, 13):
            if sep_after < len(rows) - 1:
                y_sep = (y[sep_after] + y[sep_after + 1]) / 2.0
                ax.axhline(y_sep, color=GRID, lw=0.8, ls='--', zorder=1)
        ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels([lab for _, lab, _ in rows], fontsize=7.0)
        ax.set_ylim(-2.4, len(rows) - 0.1)           # the band below the rows holds the legend
        ax.set_xlabel(xlabel, fontsize=7.5)
        ax.set_title(title, fontsize=9, loc='left')
        ax.grid(axis='x', color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ('top', 'right', 'left'):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.tick_params(axis='x', labelsize=7)
    axes[2].tick_params(axis='y', labelleft=False)

    # annotate key comparison points cleanly on the right of each point
    for idx_ann in (0, 1, 4):
        if idx_ann < len(rows):
            rk = st.loc[rows[idx_ann][0]]
            axes[1].text(max(rk.gap, rk.gap_matched) + 0.032, y[idx_ann],
                         f'{rk.gap:+.2f} / {rk.gap_matched:+.2f}',
                         ha='left', va='center', fontsize=6.2, color=INK2)
    axes[1].set_xlim(-0.02, 0.62)
    h = [plt.Line2D([], [], marker='o', ls='', color=INK2, ms=5.5,
                    label='SAME − MIXED'),
         plt.Line2D([], [], marker='o', ls='', markerfacecolor='#fcfcfb', markeredgecolor=INK2,
                    markeredgewidth=1.4, ms=5.5, label='SAME − MIXED-MATCHED (density-matched)'),
         plt.Line2D([], [], color=INK2, lw=1.2, label='bootstrap 95% CI, 370 anchors')]
    axes[1].legend(handles=h, fontsize=6.8, loc='lower left', ncol=1, handletextpad=0.3,
                   borderaxespad=0.1, labelspacing=0.3)

    fig.tight_layout(w_pad=1.0)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(outdir, f'fig4_mosaic_test.{ext}'), dpi=300, bbox_inches='tight')
    print('saved fig4_mosaic_test.pdf/png;', len(rows), 'rows')


if __name__ == '__main__':
    main()

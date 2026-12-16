"""Figure 4 — paired mosaic protocol: panel (a) redrawn as a cell-level schematic, panels (b, c) widened.

Outputs (results/, vector PDF + 600-dpi PNG):
  fig4a_protocol.pdf/.png         panel (a) alone
  fig4b_gap.pdf/.png              panel (b) alone (with row labels)
  fig4c_standardised_gap.pdf/.png panel (c) alone (with row labels)
  fig4_mosaic_test.pdf/.png       the combined three-panel figure used in the manuscript

Panel (a) draws the anchor region and the three 2x2 mosaics as stylised nucleus populations: dot
colour = tumour type, dot density = the density signature (cell count, nearest-neighbour distance).
SAME: same type, nearest in density.  MIXED: other types, random partners.  MIXED-MATCHED: other
types, nearest in density — composition changes, density does not.  The anchor occupies the top-left
quadrant of every mosaic exactly as in mosaic_test.build_mosaic.

usage: python make_fig4_panels.py [stats csv] [output dir]
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

# rows of panels (b, c), top to bottom; colour follows the encoder as in Figures 2, 3 and 5
ROWS = [
    ('enh_no_sac_final', 'UNI2-hosted, type-loss only (no SAC)', '#8b1e6b'),
    ('CPSformer_enh', 'CPSformer-E (UNI2-hosted, full stack)', '#b5179e'),
    ('enh_no_gat_final', 'UNI2-hosted, Transformer only', '#c74eb3'),
    ('enh_app_only_final', 'UNI2-hosted, Mean+MLP (3.4M)', '#d978c8'),
    ('enh_app_only_no_cls_final', 'UNI2-hosted, Mean+MLP, pure SAC (δ = 0)', '#2b8a89'),
    ('enh_no_cls_final', 'UNI2-hosted, full stack, pure SAC (δ = 0)', '#5aa8a7'),
    ('bne_full_v2_final', 'CPSformer (distilled, full stack)', '#2a78d6'),
    ('bne_app_only_final', 'Distilled, Mean+MLP', '#639ee3'),
    ('bne_no_cls_final', 'Distilled, pure SAC (δ = 0)', '#1d5da8'),
    ('UNI2_mean', 'UNI2 (seam-free region mean)', '#eb6834'),
    ('UNI2', 'UNI2 (tiled 2000×2000)', '#eb6834'),
    ('GIGAPATH', 'GigaPATH (tiled)', '#1baf7a'),
    ('CONCH', 'CONCH (tiled)', '#c98500'),
    ('ResNet50', 'ResNet-50 (tiled)', '#6250d6'),
    ('cellmean_uni2', 'Cell-mean (UNI2 crops, untrained)', '#898781'),
    ('cellmean_distilled', 'Cell-mean (distilled crops, untrained)', '#898781'),
]
INK, INK2, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
TYPE_A, TYPE_O = '#2a78d6', ['#eb6834', '#1baf7a', '#c98500']      # anchor type / partner types
TILE_BG = '#f6f1ea'
plt.rcParams.update({"font.size": 8, 'axes.linewidth': 0.6, 'axes.edgecolor': AXIS,
                     'xtick.color': INK2, 'ytick.color': INK, 'text.color': INK,
                     'axes.labelcolor': INK2, 'legend.frameon': False, 'pdf.fonttype': 42})


# ----------------------------------------------------------------------------- panel (a)
def population(seed, n_clusters=3, n_cluster=40, n_bg=50, cluster_sd=0.11):
    """Nucleus positions in a unit square: a few clusters plus a uniform background."""
    rng = np.random.default_rng(seed)
    pts = [rng.uniform(0.03, 0.97, size=(n_bg, 2))]
    for c in range(n_clusters):
        ctr = rng.uniform(0.18, 0.82, size=2)
        pts.append(np.clip(ctr + rng.normal(0, cluster_sd, size=(n_cluster, 2)), 0.03, 0.97))
    return np.concatenate(pts, axis=0)


def draw_tile(ax, x, y, s, pts, colour, edge='#fcfcfb', lw=0.8, bg=TILE_BG):
    ax.add_patch(Rectangle((x, y), s, s, facecolor=bg, edgecolor=edge, lw=lw, zorder=1))
    ax.scatter(x + 0.04 * s + pts[:, 0] * 0.92 * s, y + 0.04 * s + pts[:, 1] * 0.92 * s, s=2.2, color=colour,
               lw=0, zorder=3)


def panel_a(ax, fs=7.5, gap=1.25):
    ax.set_ylim(0, 5.05)
    ax.axis('off')
    S = 1.9                                   # side of the anchor region / of one mosaic
    T = S / 2                                 # side of one quadrant tile
    Y = 1.75                                  # bottom of the tiles
    anchor = population(11)
    # partner populations: SAME = same density parameters; MIXED-MATCHED = same parameters, other
    # types; MIXED = other types with unrelated densities (sparse / dense / intermediate)
    same = [population(101), population(102), population(103)]
    matched = [population(201), population(202), population(203)]
    rng = np.random.default_rng(7)
    mixed = [rng.uniform(0.05, 0.95, size=(45, 2)), rng.uniform(0.03, 0.97, size=(330, 2)),
             np.concatenate([rng.uniform(0.05, 0.95, size=(110, 2)), rng.normal(0.5, 0.1, size=(70, 2))], 0)]

    # anchor region
    draw_tile(ax, 0.25, Y, S, anchor, TYPE_A)
    ax.add_patch(Rectangle((0.25, Y), S, S, facecolor='none', edgecolor=TYPE_A, lw=1.3, zorder=4))
    ax.text(0.25 + S / 2, Y - 0.14, 'anchor region', ha='center', va='top', fontsize=fs, color=INK)
    ax.text(0.25 + S / 2, Y - 0.46, f'{len(anchor)} nuclei, one tumour type\n(1000 × 1000 px, 40×)',
            ha='center', va='top', fontsize=fs - 1.2, color=INK2, linespacing=1.2)

    xs = [4.1, 4.1 + S + gap, 4.1 + 2 * (S + gap)]
    ax.set_xlim(0, xs[-1] + S + 0.45)
    titles = ['SAME', 'MIXED', 'MIXED-MATCHED']
    subs = ['same tumour type,\nnearest in density', 'other tumour types,\nrandom partners',
            'other tumour types,\nnearest in density']
    mosaics = [(same, [TYPE_A] * 3), (mixed, TYPE_O), (matched, TYPE_O)]
    for x, title, sub, (parts, cols) in zip(xs, titles, subs, mosaics):
        # anchor in the top-left quadrant, partners as in mosaic_test.build_mosaic offsets
        # (0,0), (1000,0), (0,1000), (1000,1000)
        draw_tile(ax, x, Y + T, T, anchor, TYPE_A)
        draw_tile(ax, x + T, Y + T, T, parts[0], cols[0])
        draw_tile(ax, x, Y, T, parts[1], cols[1])
        draw_tile(ax, x + T, Y, T, parts[2], cols[2])
        ax.add_patch(Rectangle((x, Y), S, S, facecolor='none', edgecolor=AXIS, lw=0.7, zorder=4))
        ax.add_patch(Rectangle((x, Y + T), T, T, facecolor='none', edgecolor=TYPE_A, lw=1.1, zorder=5))
        ax.text(x + S / 2, Y - 0.14, title, ha='center', va='top', fontsize=fs, color=INK)
        ax.text(x + S / 2, Y - 0.46, sub, ha='center', va='top', fontsize=fs - 1.2, color=INK2, linespacing=1.2)

    # the anchor embedding is compared with each mosaic embedding: a bus above the tiles
    yb = Y + S + 0.42
    ax.plot([0.25 + S / 2, 0.25 + S / 2], [Y + S + 0.04, yb], color=MUTED, lw=0.7, zorder=2)
    ax.plot([0.25 + S / 2, xs[-1] + S / 2], [yb, yb], color=MUTED, lw=0.7, zorder=2)
    for x in xs:
        ax.add_patch(FancyArrowPatch((x + S / 2, yb), (x + S / 2, Y + S + 0.05), arrowstyle='-|>',
                                     mutation_scale=7, color=MUTED, lw=0.7, shrinkA=0, shrinkB=0, zorder=2))
    ax.text(0.25, yb + 0.12, 'the region encoder z(·) is applied to the anchor and to each 2000 × 2000 px mosaic; '
            'the statistic is cos(z(anchor), z(mosaic))', ha='left', va='bottom', fontsize=fs - 1.1, color=MUTED)

    # the two statistics
    ax.text(xs[0], 0.62, 'gap = SAME − MIXED   (composition changes, density free to vary)',
            ha='left', va='center', fontsize=fs - 0.7, color=INK)
    ax.text(xs[0], 0.34, 'density-matched gap = SAME − MIXED-MATCHED   (composition changes, density held constant)',
            ha='left', va='center', fontsize=fs - 0.7, color=INK)
    # legend: dot colour = tumour type
    for i, c in enumerate([TYPE_A] + TYPE_O):
        ax.scatter(xs[0] + i * 0.30, 4.78, s=13, color=c, lw=0, zorder=5)
    ax.text(xs[0] + 1.2, 4.78, 'nucleus colour = tumour type; dot density = density signature', ha='left', va='center',
            fontsize=fs - 1.2, color=INK2)
    ax.text(0.25, 0.06, 'anchors, partners and cell subsamples shared by all 58 models (370 anchors); '
            'density signature = cell count + nearest-neighbour distance + median position',
            ha='left', va='center', fontsize=fs - 1.4, color=MUTED)


# ----------------------------------------------------------------------------- panels (b, c)
def load_stats(src):
    fp = src if src.endswith('.csv') else os.path.join(src, 'all_complete_stats.csv')
    st = pd.read_csv(fp).drop_duplicates('model', keep='last').set_index('model')
    rows = [(k, lab, c) for k, lab, c in ROWS if k in st.index]
    missing = [k for k, _, _ in ROWS if k not in st.index]
    if missing:
        print('not in the statistics (left out):', missing)
    return st, rows


def draw_gap(ax, st, rows, col, lo, hi, mcol, mlo, mhi, xlabel, title, labels=True, legend=True, fs=7.5):
    y = list(range(len(rows)))[::-1]
    for yi, (k, lab, c) in zip(y, rows):
        r = st.loc[k]
        if lo:
            ax.plot([r[lo], r[hi]], [yi, yi], color=c, lw=1.3, solid_capstyle='round', zorder=2)
            ax.plot([r[mlo], r[mhi]], [yi, yi], color=c, lw=1.3, solid_capstyle='round', zorder=2)
        ax.plot(r[col], yi, 'o', ms=5.2, color=c, markeredgecolor='#fcfcfb', markeredgewidth=0.9, zorder=3)
        ax.plot(r[mcol], yi, 'o', ms=5.2, markerfacecolor='#fcfcfb', markeredgecolor=c,
                markeredgewidth=1.4, zorder=3)
    for sep_after in (5, 8, 13):
        if sep_after < len(rows) - 1:
            ax.axhline((y[sep_after] + y[sep_after + 1]) / 2.0, color=GRID, lw=0.8, ls='--', zorder=1)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    ax.set_yticks(y)
    if labels:
        ax.set_yticklabels([lab for _, lab, _ in rows], fontsize=fs)
    else:
        ax.tick_params(axis='y', labelleft=False)
    ax.set_ylim(-2.4, len(rows) - 0.1)
    ax.set_xlabel(xlabel, fontsize=fs + 0.5)
    ax.set_title(title, fontsize=fs + 1.5, loc='left')
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', labelsize=fs)
    if legend:
        h = [Line2D([], [], marker='o', ls='', color=INK2, ms=5.5, label='SAME − MIXED'),
             Line2D([], [], marker='o', ls='', markerfacecolor='#fcfcfb', markeredgecolor=INK2,
                    markeredgewidth=1.4, ms=5.5, label='SAME − MIXED-MATCHED (density-matched)'),
             Line2D([], [], color=INK2, lw=1.2, label='bootstrap 95% CI, 370 anchors')]
        ax.legend(handles=h, fontsize=fs - 0.6, loc='lower left', ncol=1, handletextpad=0.3,
                  borderaxespad=0.1, labelspacing=0.3)


def annotate(ax, st, rows):
    y = list(range(len(rows)))[::-1]
    for idx in (0, 1, 4):
        if idx < len(rows):
            r = st.loc[rows[idx][0]]
            ax.text(max(r.gap, r.gap_matched) + 0.035, y[idx], f'{r.gap:+.2f} / {r.gap_matched:+.2f}',
                    ha='left', va='center', fontsize=6.6, color=INK2)
    ax.set_xlim(-0.02, 0.66)


def save(fig, outdir, name, dpi=600):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(outdir, f'{name}.{ext}'), dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print('saved', name)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else 'results/mosaic_paired'
    outdir = sys.argv[2] if len(sys.argv) > 2 else 'results'
    st, rows = load_stats(src)

    # separate panels
    fig, ax = plt.subplots(figsize=(7.4, 3.1))
    panel_a(ax, fs=7.6)
    save(fig, outdir, 'fig4a_protocol')

    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    draw_gap(ax, st, rows, 'gap', 'gap_lo', 'gap_hi', 'gap_matched', 'gap_matched_lo', 'gap_matched_hi',
             'Gap in cos(anchor, mosaic)', '(b) Composition-discrimination gap', fs=8)
    annotate(ax, st, rows)
    fig.tight_layout()
    save(fig, outdir, 'fig4b_gap')

    fig, ax = plt.subplots(figsize=(4.6, 4.8))
    draw_gap(ax, st, rows, 'gap_sd_units', None, None, 'gap_matched_sd_units', None, None,
             'Gap / pooled SD', '(c) Standardised gap', legend=False, fs=8)
    fig.tight_layout()
    save(fig, outdir, 'fig4c_standardised_gap')

    # combined figure for the manuscript
    fig = plt.figure(figsize=(10.4, 7.3))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.6], hspace=0.18)
    ax_a = fig.add_subplot(gs[0])
    panel_a(ax_a, fs=7.2, gap=4.2)
    ax_a.set_aspect('equal', adjustable='datalim', anchor='W')
    ax_a.set_title('(a) Paired mosaic protocol', fontsize=9, loc='left')
    gs_bc = gs[1].subgridspec(1, 2, width_ratios=[1.9, 1.0], wspace=0.08)
    ax_b, ax_c = fig.add_subplot(gs_bc[0]), fig.add_subplot(gs_bc[1])
    draw_gap(ax_b, st, rows, 'gap', 'gap_lo', 'gap_hi', 'gap_matched', 'gap_matched_lo', 'gap_matched_hi',
             'Gap in cos(anchor, mosaic)', '(b) Composition-discrimination gap', fs=7.5)
    annotate(ax_b, st, rows)
    draw_gap(ax_c, st, rows, 'gap_sd_units', None, None, 'gap_matched_sd_units', None, None,
             'Gap / pooled SD', '(c) Standardised gap', labels=False, legend=False, fs=7.5)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.96, bottom=0.07)
    save(fig, outdir, 'fig4_mosaic_test', dpi=300)
    print(len(rows), 'rows')


if __name__ == '__main__':
    main()

"""
make_figures.py — publication figures for the CPSformer Patterns submission.
Generates Figure 2 (cross-scale retrieval & margin), Figure 3 (arrangement sensitivity
& stain robustness), and Figure S1 (dual-host controlled dissection across architecture
and objective) directly from the canonical results CSVs in E:/cpsFormer/results/.

Design: colorblind-safe categorical palette (fixed entity -> color across all figures),
2px lines, CI bands at alpha 0.16, clean typography, print-safe PDF + 300-dpi PNG.
"""
import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Fixed entity -> color mapping (never re-ordered by ranking)
C = {
    'CPSformer_full_v2':                '#2a78d6',  # blue   — distilled CPSformer (BN-eval final)
    'CPSformer_enh':                    '#b5179e',  # fuchsia — CPSformer-E (UNI2-hosted, SAC+cls)
    'CPSformer_enh_app_only_no_cls_final': '#2b8a89',  # teal — 3.4M Mean+MLP, pure SAC (zero labels)
    'UNI2':                             '#eb6834',  # orange
    'GIGAPATH':                         '#1baf7a',  # green
    'ResNet50':                         '#6250d6',  # violet
    'CONCH':                            '#c98500',  # ochre
    'cellmean_uni2':                    '#52514e',  # dark gray
    'cellmean_distilled':               '#9a9891',  # light gray
}
LABEL = {
    'CPSformer_full_v2':                'CPSformer (distilled)',
    'CPSformer_enh':                    'CPSformer-E (UNI2, SAC+cls)',
    'CPSformer_enh_app_only_no_cls_final': 'Mean+MLP, pure SAC (δ=0)',
    'UNI2':                             'UNI2',
    'GIGAPATH':                         'GigaPATH',
    'ResNet50':                         'ResNet-50',
    'CONCH':                            'CONCH',
    'cellmean_uni2':                    'Cell-mean (UNI2)',
    'cellmean_distilled':               'Cell-mean (distilled)',
}
ORDER_FIG2 = [
    'CPSformer_enh_app_only_no_cls_final', 'CPSformer_enh',
    'UNI2', 'GIGAPATH', 'CPSformer_full_v2', 'CONCH', 'ResNet50', 'cellmean_uni2',
]
ORDER_FIG3_TF = ['GIGAPATH', 'UNI2', 'CONCH', 'ResNet50', 'CPSformer_full_v2', 'CPSformer_enh']
ORDER_FIG3_ST = [
    'cellmean_distilled', 'cellmean_uni2', 'ResNet50', 'UNI2',
    'CONCH', 'GIGAPATH', 'CPSformer_full_v2', 'CPSformer_enh',
    'CPSformer_enh_app_only_no_cls_final',
]

plt.rcParams.update({
    'font.size': 8.2, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'axes.grid': True, 'grid.alpha': 0.22,
    'grid.linewidth': 0.4, 'legend.frameon': False, 'pdf.fonttype': 42,
})


def fig2_retrieval(t3, out='fig2_cross_scale.pdf'):
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.85))
    panels = [('r1', 'Recall@1'), ('margin', 'Pos–neg margin'), ('cos_pos', 'AvgCos (matched pairs)')]
    MK = {
        'CPSformer_full_v2': 'o', 'CPSformer_enh': '*',
        'CPSformer_enh_app_only_no_cls_final': 'P',
        'UNI2': 's', 'GIGAPATH': '^', 'ResNet50': 'D', 'CONCH': 'v',
        'cellmean_uni2': 'x',
    }
    LS = {'cellmean_uni2': '--', 'CPSformer_enh_app_only_no_cls_final': '-.'}
    for ax, (m, title) in zip(axes, panels):
        for model in ORDER_FIG2:
            g = t3[t3.model == model].sort_values('scale')
            if not len(g):
                continue
            ax.plot(g.scale, g[m], color=C[model], lw=1.6, ls=LS.get(model, '-'),
                    marker=MK[model], ms=3.2, markeredgewidth=0.5,
                    label=LABEL[model], zorder=4 if 'enh' in model else 2)
            lo, hi = g.get(m + '_lo'), g.get(m + '_hi')
            if lo is not None and np.isfinite(lo).all():
                ax.fill_between(g.scale, lo, hi, color=C[model], alpha=0.14, lw=0)
        ax.set_xlabel('Sub-patch size (px)')
        ax.set_title(title, fontsize=9)
        ax.set_xticks([300, 500, 700, 900])
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel('Recall@1')
    axes[1].set_ylabel('Margin')
    axes[2].set_ylabel('Cosine similarity')
    axes[1].set_ylim(-0.02, 0.56)
    axes[2].set_ylim(0.76, 1.02)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
               ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(out, bbox_inches='tight')
    fig.savefig(out.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('saved', out)


def fig3_permutation_robustness(tb, t5, out='fig3_permutation_robustness.pdf'):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.95))
    # (a) topology fidelity spectrum (rendered TFAS) with CIs
    ax = axes[0]
    g = tb[(tb.scope == 'overall') & (tb.metric == 'tf')].set_index('model')
    g = g.loc[[m for m in ORDER_FIG3_TF if m in g.index]].sort_values('mean')
    ypos = np.arange(len(g))
    ax.barh(ypos, g['mean'], color=[C[m] for m in g.index], height=0.60)
    ax.errorbar(g['mean'], ypos,
                xerr=[np.maximum(0, g['mean'] - g['lo']), np.maximum(0, g['hi'] - g['mean'])],
                fmt='none', ecolor='#333333', lw=0.8, capsize=2)
    ax.set_yticks(ypos)
    ax.set_yticklabels([LABEL.get(m, m) for m in g.index], fontsize=7.6)
    ax.axvline(1.0, color='#888888', lw=0.8, ls=':')
    ax.set_xlabel('Topology Fidelity (rendered TFAS)')
    ax.set_title('(a) Arrangement-sensitivity spectrum', fontsize=9, loc='left')
    ax.set_xlim(0.40, 1.05)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)

    # (b) stain degradation curves
    ax = axes[1]
    st = t5[t5.perturbation == 'stain']
    for model in ORDER_FIG3_ST:
        g = st[st.model == model].sort_values('level')
        if not len(g):
            continue
        ls = '--' if model.startswith('cellmean') else ('-.' if 'no_cls' in model else '-')
        ax.plot(g.level, g.mean_sim, color=C[model], lw=1.55, ls=ls, label=LABEL[model])
        ax.fill_between(g.level, g.lo, g.hi, color=C[model], alpha=0.11, lw=0)
    ax.set_xlabel('Stain jitter level')
    ax.set_ylabel('Cosine to pristine')
    ax.set_title('(b) Stain robustness', fontsize=9, loc='left')
    ax.set_ylim(0.22, 1.03)
    ax.legend(fontsize=6.2, loc='lower left', ncol=1, handlelength=1.5, labelspacing=0.28)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)

    fig.tight_layout()
    fig.savefig(out, bbox_inches='tight')
    fig.savefig(out.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('saved', out)


def fig_ablation(t3, t3c, out='fig_ablation.pdf'):
    """Figure S1: Dual-host controlled dissection across architecture and objective
    (TCGA R@1@300, TCGA Pos-Neg Margin, and CPTAC External R@1@300)."""
    # (model_key, label, color)
    ROWS = [
        # UNI2-hosted controls
        ('CPSformer_enh_no_cls_final',          'UNI2: Full stack, pure SAC (δ=0)',     '#2b8a89'),
        ('CPSformer_enh_app_only_no_cls_final', 'UNI2: Mean+MLP, pure SAC (δ=0)',       '#46a8a6'),
        ('CPSformer_enh',                       'UNI2: CPSformer-E (full, SAC+cls)',    '#b5179e'),
        ('CPSformer_enh_no_gat_final',          'UNI2: Transformer only (no graph)',    '#c74eb3'),
        ('CPSformer_enh_app_only_final',        'UNI2: Mean+MLP (3.4M, SAC+cls)',       '#d978c8'),
        ('CPSformer_enh_no_sac_final',          'UNI2: Type-only (no SAC, w_con=0)',    '#8b1e6b'),
        ('cellmean_uni2',                       'UNI2: Untrained cell-mean',            '#6e6c67'),
        # Distilled ResNet-18 controls (corrected BN-eval final epoch)
        ('CPSformer_full_v2',                   'Distilled: Full stack (seed 42)',      '#2a78d6'),
        ('CPSformer_bne_no_gat_final',          'Distilled: Transformer only (no GAT)', '#4c8fe0'),
        ('CPSformer_bne_app_only_final',        'Distilled: Mean+MLP (no coords/graph)','#6fa7eb'),
        ('CPSformer_bne_no_cls_final',          'Distilled: Pure SAC (δ=0)',            '#1d5da8'),
        ('CPSformer_bne_full_v2_noew_final',    'Distilled: No edge weights',           '#588cc9'),
        ('CPSformer_bne_k1_only_final',         'Distilled: Local K1 only',             '#588cc9'),
        ('CPSformer_bne_k2_only_final',         'Distilled: Global K2 only',            '#588cc9'),
        ('CPSformer_bne_gcn_final',             'Distilled: GCN',                       '#588cc9'),
        ('CPSformer_bne_sage_final',            'Distilled: GraphSAGE',                 '#588cc9'),
        ('CPSformer_bne_no_sac_final',          'Distilled: Type-only (no SAC)',        '#9c59b6'),
        ('CPSformer_bne_random_init_final',     'Distilled: Random visual init',        '#a38970'),
        ('cellmean_distilled',                  'Distilled: Untrained cell-mean',       '#9a9891'),
        ('CPSformer_bne_coord_only_final',      'Distilled: Coordinates only',          '#bdbbb4'),
    ]
    g3 = t3[t3.scale == 300].set_index('model')
    gc = t3c[t3c.scale == 300].set_index('model')
    rows = [(k, lab, col) for k, lab, col in ROWS if k in g3.index]
    y = np.arange(len(rows))

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 5.4), sharey=True)
    specs = [
        (axes[0], g3, 'r1',     'r1_lo',     'r1_hi',     'TCGA R@1 @300 px',     '(a) Cross-scale retrieval', (0.0, 1.06), 0.995),
        (axes[1], g3, 'margin', 'margin_lo', 'margin_hi', 'TCGA Pos–neg margin',  '(b) Discriminative margin', (-0.04, 0.49), 0.244),
        (axes[2], gc, 'r1',     'r1_lo',     'r1_hi',     'CPTAC R@1 @300 px',    '(c) External CPTAC',        (0.0, 1.06), 0.960),
    ]
    for ax, df, col, lo_c, hi_c, xlabel, title, xlim, uni2_ref in specs:
        vals, err_lo, err_hi, cols = [], [], [], []
        for k, _, c in rows:
            if k in df.index:
                v = float(df.loc[k, col])
                lo = float(df.loc[k, lo_c]) if lo_c in df.columns else v
                hi = float(df.loc[k, hi_c]) if hi_c in df.columns else v
                vals.append(v); err_lo.append(max(0.0, v - lo)); err_hi.append(max(0.0, hi - v)); cols.append(c)
            else:
                vals.append(np.nan); err_lo.append(0.0); err_hi.append(0.0); cols.append(c)
        for yi, v, el, eh, c in zip(y, vals, err_lo, err_hi, cols):
            if np.isfinite(v):
                ax.barh(yi, v, color=c, height=0.66, alpha=0.92)
                ax.errorbar(v, yi, xerr=[[el], [eh]], fmt='none', ecolor='#222222', lw=0.75, capsize=1.8)
            else:
                ax.text(0.03, yi, 'n/a', va='center', fontsize=6.5, color='#888888')
        ax.axvline(uni2_ref, color='#eb6834', lw=1.0, ls='--', zorder=5)
        ax.text(uni2_ref, -0.75, 'UNI2', color='#eb6834', fontsize=6.5, ha='center', va='bottom')
        ax.axhline(6.5, color='#cccccc', lw=0.9, ls=':')
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel, fontsize=8.0)
        ax.set_title(title, fontsize=9, loc='left', pad=12)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab for _, lab, _ in rows], fontsize=7.2)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out, bbox_inches='tight')
    fig.savefig(out.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('saved', out)


PAPER_DISTILLED = 'CPSformer_bne_full_v2_final'


def load(dd, name):
    d = pd.read_csv(os.path.join(dd, name))
    if 'model' in d.columns:
        d = d[d.model != 'CPSformer_full_v2'].copy()
        d['model'] = d.model.replace({PAPER_DISTILLED: 'CPSformer_full_v2'})
    return d


if __name__ == '__main__':
    dd = sys.argv[1] if len(sys.argv) > 1 else 'E:/cpsFormer/results'
    out = sys.argv[2] if len(sys.argv) > 2 else 'E:/cpsFormer/results'
    t3 = load(dd, 'task3_metrics.csv')
    t3c = load(dd, 'task3_cptac_metrics.csv')
    t5 = load(dd, 'task5_metrics.csv')
    tb = load(dd, 'taskB_metrics.csv')
    fig2_retrieval(t3, os.path.join(out, 'fig2_cross_scale.pdf'))
    fig3_permutation_robustness(tb, t5, os.path.join(out, 'fig3_permutation_robustness.pdf'))
    fig_ablation(t3, t3c, os.path.join(out, 'fig_ablation.pdf'))
    print('done')

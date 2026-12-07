"""
make_figures.py — publication figures for the CPSformer revision.
Generates from the canonical results CSVs (results_revision/) with bootstrap CIs.

Design: colorblind-safe categorical palette (validated, dataviz reference),
fixed hue order by entity — CPSformer always slot 1 (blue), FMs fixed slots.
Line charts: 2px lines, CI bands at alpha .15, direct labels, no dual axes.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# fixed entity->color mapping (never re-ordered by ranking)
C = {
    'CPSformer_full_v2': '#2a78d6',   # blue   — the paper's model (distilled)
    'CPSformer_enh':     '#b5179e',   # fuchsia — Enhanced (UNI2-hosted) backbone
    'UNI2':              '#eb6834',   # orange
    'GIGAPATH':          '#1baf7a',   # aqua
    'ResNet50':          '#6250d6',   # violet
    'CONCH':             '#c98500',   # yellow (dark step, print-safe)
    'TITAN':             '#e87ba4',   # magenta
}
LABEL = {
    'CPSformer_full_v2': 'CPSformer', 'CPSformer_enh': 'CPSformer-E',
    'UNI2': 'UNI2', 'GIGAPATH': 'GigaPATH',
    'ResNet50': 'ResNet-50', 'CONCH': 'CONCH', 'TITAN': 'TITAN',
}
ORDER = ['CPSformer_full_v2', 'CPSformer_enh', 'UNI2', 'GIGAPATH',
         'ResNet50', 'CONCH', 'TITAN']

plt.rcParams.update({
    'font.size': 8.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'axes.grid': True, 'grid.alpha': 0.25,
    'grid.linewidth': 0.4, 'legend.frameon': False, 'pdf.fonttype': 42,
})


def fig2_retrieval(t3, out='fig2_cross_scale.pdf'):
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.6))
    panels = [('r1', 'Recall@1'), ('margin', 'Pos–neg margin'), ('cos_pos', 'AvgCos (matched pairs)')]
    MK = {'CPSformer_full_v2': 'o', 'CPSformer_enh': '*', 'UNI2': 's',
          'GIGAPATH': '^', 'ResNet50': 'D', 'CONCH': 'v', 'TITAN': 'P'}
    for ax, (m, title) in zip(axes, panels):
        for model in ORDER:
            g = t3[t3.model == model].sort_values('scale')
            if not len(g):
                continue
            ax.plot(g.scale, g[m], color=C[model], lw=1.6,
                    marker=MK[model], ms=2.8, markeredgewidth=0.4,
                    label=LABEL[model], zorder=3 if model.startswith('CPS') else 2)
            lo, hi = g.get(m + '_lo'), g.get(m + '_hi')
            if lo is not None and np.isfinite(lo).all():
                ax.fill_between(g.scale, lo, hi, color=C[model], alpha=0.18, lw=0)
        ax.set_xlabel('sub-patch size (px)')
        ax.set_title(title, fontsize=9)
        ax.set_xticks([300, 500, 700, 900])
    axes[0].set_ylabel('Recall@1')
    axes[1].set_ylabel('margin')
    axes[2].set_ylabel('cosine')
    axes[1].set_ylim(-0.05, 0.45)
    axes[2].set_ylim(0.7, 1.02)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
               ncol=7, fontsize=7.5, bbox_to_anchor=(0.5, 1.10))
    fig.suptitle(' ', y=1.0)
    fig.tight_layout()
    fig.savefig(out, bbox_inches='tight')
    fig.savefig(out.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print('saved', out)


def fig3_permutation_robustness(tb, t5, out='fig3_permutation_robustness.pdf'):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    # (a) topology fidelity spectrum (rendered TFAS) with CIs — bar, sorted
    ax = axes[0]
    g = tb[(tb.scope == 'overall') & (tb.metric == 'tf')].set_index('model')
    g = g.loc[[m for m in ORDER if m in g.index]].sort_values('mean')
    ypos = np.arange(len(g))
    ax.barh(ypos, g['mean'], color=[C[m] for m in g.index], height=0.62)
    ax.errorbar(g['mean'], ypos,
                xerr=[g['mean'] - g['lo'], g['hi'] - g['mean']],
                fmt='none', ecolor='#333333', lw=0.8, capsize=2)
    ax.set_yticks(ypos)
    ax.set_yticklabels([LABEL.get(m, m) for m in g.index])
    ax.axvline(1.0, color='#888888', lw=0.8, ls=':')
    ax.set_xlabel('Topology Fidelity (rendered TFAS)')
    ax.set_title('Arrangement sensitivity spectrum', fontsize=9)
    ax.set_xlim(0.4, 1.05)
    # (b) stain curves
    ax = axes[1]
    st = t5[t5.perturbation == 'stain']
    for model in ORDER:
        g = st[st.model == model].sort_values('level')
        if not len(g):
            continue
        ax.plot(g.level, g.mean_sim, color=C[model], lw=1.6, label=LABEL[model])
        ax.fill_between(g.level, g.lo, g.hi, color=C[model], alpha=0.13, lw=0)
    ax.set_xlabel('stain jitter level')
    ax.set_ylabel('similarity to pristine')
    ax.set_title('Stain robustness', fontsize=9)
    ax.legend(fontsize=6.8, loc='lower left', ncol=2, handlelength=1.4)
    fig.tight_layout()
    fig.savefig(out, bbox_inches='tight')
    fig.savefig(out.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print('saved', out)


def fig_ablation(t3, td, out='fig_ablation.pdf'):
    """Ablation panel: R@1@300 + SAR for all CPSformer variants."""
    variants = ['full_v2', 'enh', 'k1_only', 'k2_only', 'full_v2_noew', 'gcn',
                'sage', 'random_init', 'coord_only']
    names = {'full_v2': 'full', 'enh': 'UNI2-hosted', 'k1_only': 'K$_1$ only',
             'k2_only': 'K$_2$ only', 'full_v2_noew': 'no edge w.', 'gcn': 'GCN',
             'sage': 'GraphSAGE', 'random_init': 'random init',
             'coord_only': 'coord only'}
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.5))
    g3 = t3[(t3.model.str.startswith('CPSformer_')) & (t3.scale == 300)].set_index('model')
    rows = [(names[v.replace('CPSformer_', '')], g3.loc[f'CPSformer_{v}', 'r1'],
             g3.loc[f'CPSformer_{v}', 'r1_lo'], g3.loc[f'CPSformer_{v}', 'r1_hi'])
            for v in variants if f'CPSformer_{v}' in g3.index]
    ax = axes[0]
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color='#2a78d6', height=0.62)
    ax.errorbar([r[1] for r in rows], y,
                xerr=[[r[1] - r[2] for r in rows], [r[3] - r[1] for r in rows]],
                fmt='none', ecolor='#333333', lw=0.8, capsize=2)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel('Recall@1 @300 px')
    ax.set_title('Cross-scale retrieval by variant', fontsize=9)
    ax = axes[1]
    gd = td[td.model.str.startswith('CPSformer_')].set_index(['model', 'metric'])
    sar = [(names[v.replace('CPSformer_', '')],
            gd.loc[(f'CPSformer_{v}', 'SAR'), 'mean'],
            gd.loc[(f'CPSformer_{v}', 'SAR'), 'lo'],
            gd.loc[(f'CPSformer_{v}', 'SAR'), 'hi'])
           for v in variants if (f'CPSformer_{v}', 'SAR') in gd.index]
    y = np.arange(len(sar))
    ax.barh(y, [r[1] for r in sar], color='#1baf7a', height=0.62)
    ax.errorbar([r[1] for r in sar], y,
                xerr=[[r[1] - r[2] for r in sar], [r[3] - r[1] for r in sar]],
                fmt='none', ecolor='#333333', lw=0.8, capsize=2)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in sar])
    ax.invert_yaxis()
    ax.axvline(0.5425, color='#888888', lw=0.8, ls=':')  # GigaPATH SAR
    ax.text(0.543, len(sar) - 0.4, 'GigaPATH', fontsize=6.5, color='#666666')
    ax.set_xlabel('Stage Alignment Rate (TNM)')
    ax.set_title('Clinical stage alignment by variant', fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches='tight')
    fig.savefig(out.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print('saved', out)


if __name__ == '__main__':
    import sys, os
    dd = sys.argv[1] if len(sys.argv) > 1 else '.'
    out = sys.argv[2] if len(sys.argv) > 2 else '.'
    t3 = pd.read_csv(os.path.join(dd, 'task3_metrics.csv'))
    t5 = pd.read_csv(os.path.join(dd, 'task5_metrics.csv'))
    tb = pd.read_csv(os.path.join(dd, 'taskB_metrics.csv'))
    td = pd.read_csv(os.path.join(dd, 'taskD_metrics.csv'))
    fig2_retrieval(t3, os.path.join(out, 'fig2_cross_scale.pdf'))
    fig3_permutation_robustness(tb, t5, os.path.join(out, 'fig3_permutation_robustness.pdf'))
    fig_ablation(t3, td, os.path.join(out, 'fig_ablation.pdf'))
    print('done')

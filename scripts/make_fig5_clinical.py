"""Figure 5 + Table 2 - the clinical benchmark profile of every encoder.

Reads the canonical result CSVs, writes the summary used by the main text
(results/clinical_summary.csv, results/table2_clinical.md, results/clinical_facts.json)
and the figure (results/fig5_clinical.pdf / .png).

Panels (one metric each; encoders on shared rows):
  a  survival, DSS   mean C-index over 19 TCGA cohorts, image-only features
  b  survival, OS    same
  c  driver mutation mean AUROC over the driver-cohort pairs common to all encoders (SVM)
  d  tumour type     22-way balanced accuracy, RBF-SVM probe (mean +- SD over 5 folds)
  e  drug response   mean Spearman correlation over 427 compounds (patient-mean features +
                     per-compound SVR; results/drug_clean/ from drug_clean_benchmark.py)
  f  MSI-H (CRC)     pooled out-of-fold AUROC, RBF-SVM on patient-mean region features
                     (results/msi_clean/summary.csv from msi_clean_benchmark.py)

CIs are percentile bootstrap 95% (2,000 resamples) over the natural unit of each
benchmark (cohorts / driver-cohort pairs / compounds); the MSI CI is the patient
bootstrap written by msi_clean_benchmark.py.

Reported encoders: the paper's CPSformer is `CPSformer_v2` (revision checkpoint
full_v2, features from extract_cps_clinical.py).  The earlier model (v1) and TITAN
are not part of the comparison and are filtered out everywhere.

Usage: python make_fig5_clinical.py [results_dir] [out_dir]
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else RES
N_BOOT, SEED = 2000, 42
EXCLUDED = {'TITAN', 'CPSformer_v1'}

# row order top -> bottom; colour and marker follow the encoder everywhere
ROWS = [('Clinical', 'Clinical covariates only', '#555555', 'o'),
        ('CPSformer_E', 'CPSformer-E', '#b5179e', 'D'),
        ('CPSformer', 'CPSformer (distilled)', '#2a78d6', 'o'),
        ('UNI2', 'UNI2', '#eb6834', 's'),
        ('GigaPATH', 'GigaPATH', '#1baf7a', '^'),
        ('CONCH', 'CONCH', '#c98500', 'v'),
        ('CHIEF', 'CHIEF', '#008300', 'P'),
        ('ResNet50', 'ResNet-50', '#6250d6', 'X')]
# name of the encoder in the result files
SRC = {'CPSformer': 'CPSformer_v2'}
plt.rcParams.update({'font.size': 8.5, 'axes.linewidth': 0.6, 'axes.grid': True,
                     'grid.alpha': 0.25, 'grid.linewidth': 0.4, 'legend.frameon': False,
                     'pdf.fonttype': 42})


def boot_mean(v, rng):
    v = np.asarray(v, float)
    b = np.array([rng.choice(v, len(v), replace=True).mean() for _ in range(N_BOOT)])
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def survival_table(ep):
    """Cohort x model mean C-index (image-only features), reported encoders only."""
    d = pd.read_csv(os.path.join(RES, f'results_survival_threeway_{ep}.csv'))
    img = d[(d['mode'] == 'img') & ~d.model.isin(EXCLUDED)]
    piv = img.pivot_table(index='cohort', columns='model', values='mean_cindex')
    cl = d[d.model == 'clinical_only'].set_index('cohort')['mean_cindex'].reindex(piv.index)
    return piv, cl


def mutation_table():
    """Driver-cohort pair x model mean AUROC (SVM), pairs common to all reported encoders."""
    m = pd.read_csv(os.path.join(RES, 'results_mutation_merged.csv'))
    s = m[(m.classifier == 'SVM') & ~m.model.isin(EXCLUDED)]
    return s.pivot_table(index=['cohort', 'gene'], columns='model', values='mean_auc').dropna()


def drug_table():
    """Compound x model Spearman correlation (clean mean-pooling protocol)."""
    ddir = os.path.join(RES, 'drug_clean')
    files = sorted(x for x in os.listdir(ddir) if x.endswith('_drug_mean.csv'))
    if not files:
        return None
    parts = []
    for f in files:
        x = pd.read_csv(os.path.join(ddir, f))
        if x.Model.iloc[0] in EXCLUDED:
            continue
        parts.append(x.rename(columns={'mean_scc': x.Model.iloc[0]})[['drug', x.Model.iloc[0]]])
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on='drug', how='inner')
    return out.set_index('drug')


def summaries():
    rng = np.random.RandomState(SEED)
    rows = []

    def add(bench, model, value, lo, hi, unit, n, note=''):
        rows.append(dict(benchmark=bench, model=model, value=value, lo=lo, hi=hi,
                         ci_unit=unit, n_units=n, note=note))

    # ---- survival: mean over cohorts of the per-cohort 5x5-fold mean C-index ----
    for ep, bench in (('dss', 'survival_dss'), ('os', 'survival_os')):
        piv, cl = survival_table(ep)
        assert cl.notna().all()
        v, lo, hi = boot_mean(cl.values, rng)
        add(bench, 'Clinical', v, lo, hi, 'cohort', len(cl), 'clinical covariates only')
        for m in piv.columns:
            v, lo, hi = boot_mean(piv[m].values, rng)
            add(bench, m, v, lo, hi, 'cohort', len(piv), 'image-only features')

    # ---- driver mutation ----
    piv = mutation_table()
    for mod in piv.columns:
        v, lo, hi = boot_mean(piv[mod].values, rng)
        add('mutation', mod, v, lo, hi, 'driver-cohort pair', len(piv), 'region-mean features, RBF-SVM')

    # ---- 22-way classification: mean +- SD over 5 folds (no bootstrap) ----
    c = pd.read_csv(os.path.join(RES, 'results_classify_merged.csv'))
    for _, r in c[(c.metric == 'bal_acc') & ~c.model.isin(EXCLUDED)].iterrows():
        add('classification', r.model, r.value, r.value - r['std'], r.value + r['std'],
            'fold (SD, not a CI)', 5, 'patient-mean features, RBF-SVM probe')

    # ---- drug response ----
    drug = drug_table()
    if drug is not None:
        for mod in drug.columns:
            v, lo, hi = boot_mean(drug[mod].values, rng)
            add('drug', mod, v, lo, hi, 'compound', len(drug), 'patient-mean features + per-compound SVR')

    # ---- MSI-H: clean benchmark (primary head = SVM) ----
    msi_file = os.path.join(RES, 'msi_clean', 'summary.csv')
    if os.path.exists(msi_file):
        sm = pd.read_csv(msi_file).set_index('arm')
        for key in ('UNI2', 'GigaPATH', 'CONCH', 'CHIEF', 'ResNet50', 'CPSformer_v2'):
            r = sm.loc[f'{key}/svm']
            add('msi', key, r.auc_pooled, r.auc_lo, r.auc_hi, 'patient', int(r.n),
                'region-mean features (50 regions/patient), RBF-SVM')
        r = sm.loc['CPSformer_E_frozen/svm']
        add('msi_cell', 'CPSformer_E', r.auc_pooled, r.auc_lo, r.auc_hi, 'patient', int(r.n),
            'frozen CPSformer-E on the CRC cell-feature regions, RBF-SVM')
        r = sm.loc['UNI2_cellmean/svm']
        add('msi_cell', 'UNI2_cellmean', r.auc_pooled, r.auc_lo, r.auc_hi, 'patient', int(r.n),
            'UNI2 cell-mean on the same regions, RBF-SVM')
        for arm in sm.index:
            if arm.split('/')[0] in ('e3_skip', 'e1_noskip', 'nogat_skip'):
                r = sm.loc[arm]
                add('msi_supervised', arm.replace('/', ':'), r.auc_pooled, r.auc_lo, r.auc_hi,
                    'patient', int(r.n), 'supervised graph aggregation on UNI2 cell features, nested CV')
    return pd.DataFrame(rows)


def facts(S):
    """Numbers quoted in the running text of Section 5.6 (written to clinical_facts.json)."""
    f = {}
    cps = SRC['CPSformer']
    for ep in ('dss', 'os'):
        piv, cl = survival_table(ep)
        mean = piv.mean().sort_values(ascending=False)
        d = piv[cps] - piv['UNI2']
        f[f'survival_{ep}'] = dict(
            n_cohorts=int(len(piv)), ranking={k: round(float(v), 4) for k, v in mean.items()},
            clinical_only=round(float(cl.mean()), 4),
            cps_top_in=sorted(piv.idxmax(axis=1)[piv.idxmax(axis=1).str.startswith('CPSformer')].index),
            cps_bottom_in=sorted(piv.idxmin(axis=1)[piv.idxmin(axis=1).str.startswith('CPSformer')].index),
            per_cohort_cps={k: round(float(v), 3) for k, v in piv[cps].items()},
            per_cohort_top={c: (piv.loc[c].idxmax(), round(float(piv.loc[c].max()), 3)) for c in piv.index},
            cps_per_cohort_rank={c: int(piv.loc[c].rank(ascending=False)[cps]) for c in piv.index},
            cps_minus_uni2_mean=round(float(d.mean()), 4),
            cps_vs_uni2_wilcoxon_p=float(wilcoxon(d).pvalue),
            cps_minus_clinical_mean=round(float((piv[cps] - cl).mean()), 4))
        both = pd.read_csv(os.path.join(RES, f'results_survival_threeway_{ep}.csv'))
        both = both[(both['mode'] == 'both') & ~both.model.isin(EXCLUDED)]
        pb = both.pivot_table(index='cohort', columns='model', values='mean_cindex')
        inc = {}
        for mcol in pb.columns:
            dlt = (pb[mcol] - cl).dropna()
            inc[mcol] = dict(mean_delta=round(float(dlt.mean()), 4),
                             wilcoxon_p=float(wilcoxon(dlt).pvalue) if len(dlt) >= 5 else None)
        f[f'survival_{ep}']['fused_minus_clinical'] = inc
    piv = mutation_table()
    n_by_task = pd.read_csv(os.path.join(RES, 'results_mutation_merged.csv'))
    n_by_task = n_by_task[n_by_task.classifier == 'SVM'].groupby(['cohort', 'gene']).n.first()
    d = piv[cps] - piv['UNI2']
    top = piv['UNI2'].sort_values(ascending=False).head(4)
    f['mutation'] = dict(
        n_pairs=int(len(piv)), n_min=int(n_by_task.reindex(piv.index).min()),
        n_max=int(n_by_task.reindex(piv.index).max()),
        ranking={k: round(float(v), 4) for k, v in piv.mean().sort_values(ascending=False).items()},
        cps_minus_uni2_mean=round(float(d.mean()), 4), cps_vs_uni2_wilcoxon_p=float(wilcoxon(d).pvalue),
        uni2_top_tasks={f'{a}-{b}': round(float(v), 3) for (a, b), v in top.items()})
    drug = drug_table()
    if drug is not None and cps in drug.columns:
        d = drug[cps] - drug['UNI2']
        f['drug'] = dict(n_drugs=int(len(drug)),
                         ranking={k: round(float(v), 4) for k, v in drug.mean().sort_values(ascending=False).items()},
                         cps_below_uni2=int((d < 0).sum()), cps_minus_uni2_mean=round(float(d.mean()), 4),
                         cps_vs_uni2_wilcoxon_p=float(wilcoxon(d).pvalue))
    ff = os.path.join(RES, 'results_fusion_mutation.csv')
    if os.path.exists(ff):
        fu = pd.read_csv(ff)
        fp = fu.pivot_table(index=['cohort', 'gene'], columns='config', values='mean_auc').dropna()
        if {'UNI2', 'UNI2+CPS'} <= set(fp.columns):
            d = fp['UNI2+CPS'] - fp['UNI2']
            f['fusion'] = dict(n_pairs=int(len(fp)), uni2=round(float(fp['UNI2'].mean()), 4),
                               uni2_plus_cps=round(float(fp['UNI2+CPS'].mean()), 4),
                               delta=round(float(d.mean()), 4), wilcoxon_p=float(wilcoxon(d).pvalue),
                               wins=int((d > 0).sum()))
    msi_file = os.path.join(RES, 'msi_clean', 'summary.csv')
    if os.path.exists(msi_file):
        sm = pd.read_csv(msi_file).set_index('arm')
        f['msi'] = {arm: dict(auc=round(float(r.auc_pooled), 4), lo=round(float(r.auc_lo), 4),
                              hi=round(float(r.auc_hi), 4), n=int(r.n),
                              seed_mean=round(float(r.auc_seed_mean), 4),
                              seed_sd=round(float(r.auc_seed_sd), 4))
                    for arm, r in sm.iterrows()}
        mis = os.path.join(RES, 'msi_clean')
        rows = []
        for fn in sorted(os.listdir(mis)):
            if fn.endswith('_mismatch.csv'):
                rows.append(pd.read_csv(os.path.join(mis, fn)))
        if rows:
            mm = pd.concat(rows, ignore_index=True)
            f['msi_supervised_folds'] = {var: dict(
                n_folds=int(len(g)), test_direct_mean=round(float(g.auc_direct.mean()), 4),
                test_svm_mean=round(float(g.auc_svm.mean()), 4), test_lr_mean=round(float(g.auc_lr.mean()), 4),
                train_direct_mean=round(float(g.auc_train_direct.mean()), 4),
                mismatched_mean=round(float(g.auc_mismatched_fold_mean.mean()), 4),
                mismatched_min=round(float(g.auc_mismatched_fold_mean.min()), 4),
                mismatched_max=round(float(g.auc_mismatched_fold_mean.max()), 4),
                inner_val_mean=round(float(g.inner_val_auc.mean()), 4))
                for var, g in mm.groupby('variant')}
    return f


PANELS = [('survival_dss', '(a) Survival — DSS', 'C-index (19 cohorts)'),
          ('survival_os', '(b) Survival — OS', 'C-index (19 cohorts)'),
          ('mutation', '(c) Driver mutation', 'AUROC (driver–cohort pairs)'),
          ('classification', '(d) Tumour type (22-way)', 'Balanced accuracy'),
          ('drug', '(e) Drug response', 'Spearman ρ (427 compounds)'),
          ('msi', '(f) MSI-H (CRC)', 'AUROC')]
# where a row gets its value in a panel when it is not the panel's own table
FEED = {('CPSformer_E', 'msi'): 'msi_cell'}
XRANGE = {'survival_dss': (0.46, 0.78), 'survival_os': (0.46, 0.72), 'mutation': (0.48, 0.64),
          'classification': (0.20, 0.95), 'drug': (0.10, 0.44), 'msi': (0.40, 0.97)}
CHANCE = {'survival_dss': 0.5, 'survival_os': 0.5, 'mutation': 0.5, 'msi': 0.5}
TICK = {'survival_dss': 0.05, 'survival_os': 0.05, 'mutation': 0.05,
        'classification': 0.15, 'drug': 0.05, 'msi': 0.10}


def pick(S, key, bench):
    x = S[(S.model == SRC.get(key, key)) & (S.benchmark == FEED.get((key, bench), bench))]
    return x.iloc[0] if len(x) == 1 else None


def draw(S):
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 4.9), sharey=True)
    ypos = np.arange(len(ROWS))[::-1]
    for ax, (bench, title, xlabel) in zip(axes.ravel(), PANELS):
        for y, (key, label, col, mk) in zip(ypos, ROWS):
            r = pick(S, key, bench)
            if r is None:
                x0, x1 = XRANGE[bench]
                ax.text(x1 - 0.03 * (x1 - x0), y, 'n/a', fontsize=6.5, color='#aaaaaa',
                        va='center', ha='right')
                continue
            if bench == 'classification':          # SD over folds, drawn lighter than a CI
                ax.plot([r.lo, r.hi], [y, y], color=col, lw=1.0, alpha=0.55)
            else:
                ax.plot([r.lo, r.hi], [y, y], color=col, lw=1.0)
                for c in (r.lo, r.hi):
                    ax.plot([c, c], [y - 0.12, y + 0.12], color=col, lw=0.8)
            # a hollow marker flags a value measured under a different protocol
            # (CPSformer-E on the sparse cell-crop regions, panel f)
            hollow = FEED.get((key, bench)) is not None
            ax.plot(r.value, y, marker=mk, color=col, ms=5.5, ls='none', zorder=3,
                    mfc='white' if hollow else col, mec=col, mew=1.0 if hollow else 0.6)
        if bench in CHANCE:
            ax.axvline(CHANCE[bench], color='#888888', lw=0.7, ls=':')
        ax.set_xlim(*XRANGE[bench])
        ax.set_ylim(-0.7, len(ROWS) - 0.3)
        ax.grid(axis='y', visible=False)
        ax.set_title(title, fontsize=9, loc='left')
        ax.set_xlabel(xlabel, fontsize=8)
        ax.tick_params(axis='x', labelsize=7.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(TICK[bench]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.2f'))
    axes[0, 0].set_yticks(ypos)
    labs = axes[0, 0].set_yticklabels([lab for _, lab, _, _ in ROWS], fontsize=8)
    for i in (1, 2):                               # the two CPSformer rows
        labs[i].set_fontweight('bold')
    fig.text(0.5, -0.015, 'Dots: point estimate; whiskers: 95% CI over the unit of each benchmark '
             '(cohorts, driver–cohort pairs, compounds, patients); panel d: mean ± SD over 5 folds; '
             'dotted line: 0.5.\nCPSformer-E needs host cell features, which exist for the CRC regions only; '
             'its MSI-H value (hollow marker, panel f) comes from that sparser protocol.',
             ha='center', va='top', fontsize=6.8, color='#444444')
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(OUT, 'fig5_clinical.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig5_clinical.png'), dpi=300, bbox_inches='tight')
    print('saved fig5_clinical.pdf/png')


def f3(v):
    return f'{v:.3f}'


def table2(S):
    """Markdown for Table 2 (one row per encoder, one column per benchmark)."""
    order = ['CPSformer_E', 'CPSformer', 'UNI2', 'GigaPATH', 'CONCH', 'CHIEF', 'ResNet50']
    label = {'CPSformer_E': '**CPSformer-E (UNI2-hosted)**', 'CPSformer': '**CPSformer (distilled)**',
             'UNI2': 'UNI2', 'GigaPATH': 'GigaPATH', 'CONCH': 'CONCH', 'CHIEF': 'CHIEF', 'ResNet50': 'ResNet-50'}
    cols = [('survival_dss', 'DSS C-index'), ('survival_os', 'OS C-index'),
            ('mutation', 'Mutation AUROC'), ('classification', '22-way balanced accuracy'),
            ('drug', 'Drug SCC'), ('msi', 'MSI-H AUROC')]
    out = ['| Encoder | ' + ' | '.join(c[1] for c in cols) + ' |',
           '|---|' + '---|' * len(cols)]
    out.append('| *Clinical covariates only* | ' + ' | '.join(
        f3(pick(S, 'Clinical', b).value) if pick(S, 'Clinical', b) is not None else '—'
        for b, _ in cols) + ' |')
    for mkey in order:
        cells = []
        for bench, _ in cols:
            r = pick(S, mkey, bench)
            cells.append(f'{f3(r.value)} [{f3(r.lo)}, {f3(r.hi)}]' if r is not None else '—')
        out.append(f'| {label[mkey]} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


if __name__ == '__main__':
    S = summaries()
    S.to_csv(os.path.join(OUT, 'clinical_summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print(S.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    t2 = table2(S)
    with open(os.path.join(OUT, 'table2_clinical.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(t2 + '\n')
    print('\n' + t2)
    F = facts(S)
    with open(os.path.join(OUT, 'clinical_facts.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(F, f, indent=1)
    print('\n' + json.dumps(F, indent=1)[:6000])
    draw(S)

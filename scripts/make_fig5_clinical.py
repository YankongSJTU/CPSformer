"""Figure 5 + Table 2 + Figure S2 — the clinical benchmark profile of every encoder,
now including the UNI2 cell-crop host (five representations whose clinical libraries
come from extract_enh_clinical.py / run_enh_clinical_suite.py).

Reads the canonical result CSVs, writes the summary used by the main text
(results/clinical_summary.csv, results/table2_clinical.md, results/clinical_facts.json)
and the figures (results/fig5_clinical.pdf / .png, results/fig_s2_clinical_dissection.pdf / .png).

Panels (one metric each; encoders on shared rows):
  a  survival, DSS   mean C-index over 19 TCGA cohorts, image-only features
  b  survival, OS    same
  c  driver mutation mean AUROC over the driver-cohort pairs common to all encoders (SVM)
  d  tumour type     22-way balanced accuracy, RBF-SVM probe (mean +- SD over 5 folds)
  e  drug response   mean Spearman correlation over 427 compounds (patient-mean features +
                     per-compound SVR; results/drug_clean/ from drug_clean_benchmark.py)
  f  MSI-H (CRC)     pooled out-of-fold AUROC, RBF-SVM on patient-mean region features
                     (results/msi_clean/summary.csv from msi_clean_benchmark.py)

Encoders:
  distilled host   CPSformer_v2 (features_cpsformer_v2; extract_cps_clinical.py)
  UNI2 cell crops  CPSformer_E (full stack), CPSformer_E_app_only (3.4M mean+MLP), both trained
                   with SAC + 0.8 L_cls; CPSformer_E_pure_sac (mean+MLP) and CPSformer_E_no_cls
                   (full stack) trained with pure SAC (delta = 0, zero cancer-type labels);
                   cellmean_uni2 (untrained mean of the UNI2 cell-crop features) — Phase A
                   libraries use <= 100 cells per region (results/enh_clinical/); Phase B
                   (results/enh_clinical_fullcells/, COAD/READ/BRCA with all cells) is read as
                   a protocol check when present.

CIs are percentile bootstrap 95% (2,000 resamples) over the natural unit of each
benchmark (cohorts / driver-cohort pairs / compounds); the MSI CI is the patient
bootstrap written by msi_clean_benchmark.py.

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
from scipy.stats import rankdata, wilcoxon

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else RES
ENH = os.path.join(RES, 'enh_clinical')                     # Phase A: <= 100 cells / region
ENH_B = os.path.join(RES, 'enh_clinical_fullcells')         # Phase B: all cells (COAD/READ/BRCA)
N_BOOT, SEED = 2000, 42
EXCLUDED = {'TITAN', 'CPSformer_v1'}
SRC = {'CPSformer': 'CPSformer_v2'}                         # row key -> name in the result files
NEW = ['CPSformer_E', 'CPSformer_E_app_only', 'CPSformer_E_pure_sac', 'CPSformer_E_no_cls', 'cellmean_uni2']
FMS = ['UNI2', 'GigaPATH', 'CONCH', 'CHIEF', 'ResNet50']

plt.rcParams.update({'font.size': 8.5, 'axes.linewidth': 0.6, 'axes.grid': True,
                     'grid.alpha': 0.25, 'grid.linewidth': 0.4, 'legend.frameon': False,
                     'pdf.fonttype': 42})

# row order top -> bottom; colour and marker follow the encoder in every figure of the paper
# (magenta family: UNI2 host with the type loss; teal: pure SAC; grey: untrained control)
ROWS_MAIN = [
    ('CPSformer_E',          'CPSformer-E (full stack, SAC + L$_{cls}$)', '#b5179e', 'D'),
    ('CPSformer_E_app_only', 'Mean+MLP (SAC + L$_{cls}$)',                 '#d978c8', 'p'),
    ('CPSformer_E_pure_sac', 'Mean+MLP, pure SAC (δ=0)',                   '#2b8a89', '*'),
    ('cellmean_uni2',        'Cell-mean (UNI2 cell crops, untrained)',     '#52514e', 'x'),
    ('CPSformer',            'CPSformer (distilled)',                      '#2a78d6', 'o'),
    ('UNI2',                 'UNI2',                                      '#eb6834', 's'),
    ('GigaPATH',             'GigaPATH',                                  '#1baf7a', '^'),
    ('CONCH',                'CONCH',                                     '#c98500', 'v'),
    ('CHIEF',                'CHIEF',                                     '#008300', 'P'),
    ('ResNet50',             'ResNet-50',                                 '#6250d6', 'X'),
]
ROWS_SUPP = [
    ('CPSformer_E',          'UNI2 host: full stack, SAC + L$_{cls}$',    '#b5179e', 'D'),
    ('CPSformer_E_app_only', 'UNI2 host: Mean+MLP, SAC + L$_{cls}$',      '#d978c8', 'p'),
    ('CPSformer_E_no_cls',   'UNI2 host: full stack, pure SAC (δ=0)',     '#5aa8a7', 'D'),
    ('CPSformer_E_pure_sac', 'UNI2 host: Mean+MLP, pure SAC (δ=0)',       '#2b8a89', '*'),
    ('cellmean_uni2',        'UNI2 host: untrained cell-mean',            '#52514e', 'x'),
    ('CPSformer',            'Distilled host: CPSformer (distilled)',     '#2a78d6', 'o'),
    ('UNI2',                 'UNI2',                                      '#eb6834', 's'),
    ('GigaPATH',             'GigaPATH',                                  '#1baf7a', '^'),
    ('CONCH',                'CONCH',                                     '#c98500', 'v'),
    ('CHIEF',                'CHIEF',                                     '#008300', 'P'),
    ('ResNet50',             'ResNet-50',                                 '#6250d6', 'X'),
]
BOLD = {'CPSformer_E', 'CPSformer_E_pure_sac', 'CPSformer'}


def boot_mean(v, rng):
    v = np.asarray(v, float)
    b = np.array([rng.choice(v, len(v), replace=True).mean() for _ in range(N_BOOT)])
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def paired(a, b):
    """Paired difference a - b over common units: mean, wins, two-sided Wilcoxon p."""
    d = (np.asarray(a, float) - np.asarray(b, float))
    d = d[np.isfinite(d)]
    p = float(wilcoxon(d).pvalue) if len(d) >= 6 and np.any(d != 0) else None
    return dict(mean_delta=round(float(d.mean()), 4), wins=int((d > 0).sum()), n=int(len(d)), p=p)


# ───────────────────────────── tables ─────────────────────────────

def survival_table(ep, src=ENH):
    """Cohort x model mean C-index (image-only features), cohorts common to every encoder."""
    d = pd.read_csv(os.path.join(RES, f'results_survival_threeway_{ep}.csv'))
    img = d[(d['mode'] == 'img') & ~d.model.isin(EXCLUDED)]
    piv = img.pivot_table(index='cohort', columns='model', values='mean_cindex')
    fp = os.path.join(src, f'results_survival_threeway_{ep}_enh.csv')
    if os.path.exists(fp):
        e = pd.read_csv(fp)
        piv = piv.join(e[e['mode'] == 'img'].pivot_table(index='cohort', columns='model',
                                                         values='mean_cindex'), how='inner')
    cl = d[d.model == 'clinical_only'].set_index('cohort')['mean_cindex'].reindex(piv.index)
    return piv, cl


def survival_fused_table(ep, src=ENH):
    d = pd.read_csv(os.path.join(RES, f'results_survival_threeway_{ep}.csv'))
    both = d[(d['mode'] == 'both') & ~d.model.isin(EXCLUDED)]
    pb = both.pivot_table(index='cohort', columns='model', values='mean_cindex')
    fp = os.path.join(src, f'results_survival_threeway_{ep}_enh.csv')
    if os.path.exists(fp):
        e = pd.read_csv(fp)
        pb = pb.join(e[e['mode'] == 'both'].pivot_table(index='cohort', columns='model',
                                                        values='mean_cindex'), how='inner')
    return pb


def mutation_table(src=ENH):
    """Driver-cohort pair x model mean AUROC (SVM), pairs common to all reported encoders."""
    m = pd.read_csv(os.path.join(RES, 'results_mutation_merged.csv'))
    s = m[(m.classifier == 'SVM') & ~m.model.isin(EXCLUDED)]
    piv = s.pivot_table(index=['cohort', 'gene'], columns='model', values='mean_auc').dropna()
    fp = os.path.join(src, 'results_mutation_enh.csv')
    if os.path.exists(fp):
        e = pd.read_csv(fp)
        piv = piv.join(e[e.classifier == 'SVM'].pivot_table(index=['cohort', 'gene'], columns='model',
                                                            values='mean_auc'), how='inner').dropna()
    return piv


def drug_table(src=ENH):
    """Compound x model Spearman correlation (clean mean-pooling protocol)."""
    parts = {}
    ddir = os.path.join(RES, 'drug_clean')
    for f in sorted(x for x in os.listdir(ddir) if x.endswith('_drug_mean.csv')):
        x = pd.read_csv(os.path.join(ddir, f))
        if x.Model.iloc[0] not in EXCLUDED:
            parts[x.Model.iloc[0]] = x.set_index('drug')['mean_scc']
    edir = os.path.join(src, 'drug')
    if os.path.isdir(edir):
        for f in sorted(x for x in os.listdir(edir) if x.endswith('_drug_mean.csv')):
            parts[f.replace('_drug_mean.csv', '')] = pd.read_csv(os.path.join(edir, f)).set_index('drug')['mean_scc']
    return pd.DataFrame(parts).dropna() if parts else None


def classification_table(src=ENH):
    c = pd.read_csv(os.path.join(RES, 'results_classify_merged.csv'))
    c = c[(c.metric == 'bal_acc') & ~c.model.isin(EXCLUDED)]
    fp = os.path.join(src, 'results_classify_enh.csv')
    if os.path.exists(fp):
        e = pd.read_csv(fp)
        c = pd.concat([c, e[e.metric == 'bal_acc']], ignore_index=True)
    return c.drop_duplicates('model', keep='last').set_index('model')[['value', 'std']]


def msi_table(src=ENH):
    """Pooled OOF AUROC per arm (model/head): canonical encoders + the UNI2 cell-crop host."""
    sm = pd.read_csv(os.path.join(RES, 'msi_clean', 'summary.csv')).set_index('arm')
    fp = os.path.join(src, 'msi', 'summary.csv')
    if os.path.exists(fp):
        e = pd.read_csv(fp).set_index('arm')
        sm = pd.concat([sm[~sm.index.isin(e.index)], e])
    return sm


def summaries():
    rng = np.random.RandomState(SEED)
    rows = []

    def add(bench, model, value, lo, hi, unit, n, note=''):
        rows.append(dict(benchmark=bench, model=model, value=value, lo=lo, hi=hi,
                         ci_unit=unit, n_units=n, note=note))

    for ep, bench in (('dss', 'survival_dss'), ('os', 'survival_os')):
        piv, cl = survival_table(ep)
        assert cl.notna().all()
        v, lo, hi = boot_mean(cl.values, rng)
        add(bench, 'Clinical', v, lo, hi, 'cohort', len(cl), 'clinical covariates only')
        for m in piv.columns:
            v, lo, hi = boot_mean(piv[m].values, rng)
            add(bench, m, v, lo, hi, 'cohort', len(piv),
                'image-only features' + ('; <=100 cells/region' if m in NEW else ''))

    piv = mutation_table()
    for mod in piv.columns:
        v, lo, hi = boot_mean(piv[mod].values, rng)
        add('mutation', mod, v, lo, hi, 'driver-cohort pair', len(piv), 'patient-mean region features, RBF-SVM')

    c = classification_table()
    for mod, r in c.iterrows():
        add('classification', mod, r.value, r.value - r['std'], r.value + r['std'],
            'fold (SD, not a CI)', 5, 'patient-mean features, RBF-SVM probe')

    drug = drug_table()
    if drug is not None:
        for mod in drug.columns:
            v, lo, hi = boot_mean(drug[mod].values, rng)
            add('drug', mod, v, lo, hi, 'compound', len(drug), 'patient-mean features + per-compound SVR')

    sm = msi_table()
    for key in FMS + ['CPSformer_v2'] + NEW:
        arm = f'{key}/svm'
        if arm in sm.index:
            r = sm.loc[arm]
            add('msi', key, r.auc_pooled, r.auc_lo, r.auc_hi, 'patient', int(r.n),
                '50 regions/patient, RBF-SVM' + ('; <=100 cells/region' if key in NEW else ''))
    for arm in sm.index:                              # every head, for the text and the supplement
        r = sm.loc[arm]
        add('msi_head_' + arm.split('/')[1], arm.split('/')[0], r.auc_pooled, r.auc_lo, r.auc_hi,
            'patient', int(r.n), arm)
    return pd.DataFrame(rows)


# ───────────────────────────── numbers quoted in the text ─────────────────────────────

def auc_rank(y, s):
    """AUROC as a rank statistic (identical to sklearn's roc_auc_score; ties get average ranks)."""
    r = rankdata(s)
    n1 = int(y.sum())
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def msi_paired_bootstrap(pairs, src=ENH):
    """Paired patient bootstrap of pooled-OOF AUROC differences (scores averaged over seeds)."""
    oof = pd.read_csv(os.path.join(RES, 'msi_clean', 'A_oof.csv'))
    fp = os.path.join(src, 'msi', 'A_oof.csv')
    if os.path.exists(fp):
        oof = pd.concat([oof, pd.read_csv(fp)], ignore_index=True)
    g = oof.groupby(['arm', 'patient']).agg(y=('y', 'first'), s=('score', 'mean')).reset_index()
    piv = g.pivot(index='patient', columns='arm', values='s')
    y = g.groupby('patient')['y'].first().reindex(piv.index).values
    rng = np.random.default_rng(SEED)
    out = {}
    for a, b in pairs:
        if a not in piv.columns or b not in piv.columns:
            continue
        pa, pb = piv[a].values, piv[b].values
        d0 = auc_rank(y, pa) - auc_rank(y, pb)
        diffs = []
        for _ in range(N_BOOT):
            idx = rng.integers(0, len(y), len(y))
            if len(np.unique(y[idx])) < 2:
                continue
            diffs.append(auc_rank(y[idx], pa[idx]) - auc_rank(y[idx], pb[idx]))
        diffs = np.array(diffs)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        out[f'{a} - {b}'] = dict(delta=round(float(d0), 4), lo=round(float(lo), 4), hi=round(float(hi), 4),
                                 p=float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    return out


def facts(S):
    f = {}
    cps = SRC['CPSformer']
    bench_models = NEW + ['CPSformer']

    # ---- paired comparisons on the unit of each benchmark ----
    comp = {}
    for ep, bench in (('dss', 'survival_dss'), ('os', 'survival_os')):
        piv, cl = survival_table(ep)
        comp[bench] = {m: {'vs_distilled': paired(piv[m], piv[cps]), 'vs_UNI2': paired(piv[m], piv['UNI2']),
                           'vs_ResNet50': paired(piv[m], piv['ResNet50'])} for m in NEW}
        fused = survival_fused_table(ep)
        comp[bench]['fused_minus_clinical'] = {
            m: dict(mean_delta=round(float((fused[m] - cl.reindex(fused.index)).mean()), 4),
                    cohorts_improved=int(((fused[m] - cl.reindex(fused.index)) > 0).sum()),
                    wilcoxon_p=float(wilcoxon(fused[m] - cl.reindex(fused.index)).pvalue))
            for m in NEW}
    piv = mutation_table()
    comp['mutation'] = {m: {'vs_distilled': paired(piv[m], piv[cps]), 'vs_UNI2': paired(piv[m], piv['UNI2']),
                            'vs_ResNet50': paired(piv[m], piv['ResNet50'])} for m in NEW}
    drug = drug_table()
    if drug is not None:
        comp['drug'] = {m: {'vs_distilled': paired(drug[m], drug[cps]), 'vs_UNI2': paired(drug[m], drug['UNI2']),
                            'vs_ResNet50': paired(drug[m], drug['ResNet50'])} for m in NEW}
        comp['cellmean_uni2_vs_sac'] = {m: paired(drug['cellmean_uni2'], drug[m])
                                        for m in ('CPSformer_E', 'CPSformer_E_app_only', 'CPSformer_E_pure_sac')}
    f['enh_paired'] = comp

    # ---- architecture and objective contrasts on the UNI2 host ----
    contrasts = {}
    for bench, tab in (('survival_dss', survival_table('dss')[0]), ('survival_os', survival_table('os')[0]),
                       ('mutation', mutation_table()), ('drug', drug_table())):
        if tab is None:
            continue
        contrasts[bench] = {
            'full_vs_mean_sac_cls': paired(tab['CPSformer_E'], tab['CPSformer_E_app_only']),
            'full_vs_mean_pure_sac': paired(tab['CPSformer_E_no_cls'], tab['CPSformer_E_pure_sac']),
            'sac_cls_vs_pure_sac': paired(tab['CPSformer_E_app_only'], tab['CPSformer_E_pure_sac']),
            'cellmean_vs_pure_sac': paired(tab['cellmean_uni2'], tab['CPSformer_E_pure_sac']),
            'cellmean_vs_sac_cls': paired(tab['cellmean_uni2'], tab['CPSformer_E_app_only']),
        }
    f['enh_contrasts'] = contrasts

    # ---- values with CIs for the new rows ----
    f['enh_values'] = {f'{r.benchmark}:{r.model}': dict(value=round(float(r.value), 4), lo=round(float(r.lo), 4),
                                                        hi=round(float(r.hi), 4), n=int(r.n_units))
                       for r in S.itertuples() if r.model in NEW and not r.benchmark.startswith('msi_head')}

    # ---- MSI-H: every head + paired patient bootstrap ----
    sm = msi_table()
    f['msi'] = {arm: dict(auc=round(float(r.auc_pooled), 4), lo=round(float(r.auc_lo), 4),
                          hi=round(float(r.auc_hi), 4), n=int(r.n))
                for arm, r in sm.iterrows()}
    f['msi_paired'] = msi_paired_bootstrap([
        ('CPSformer_E/svm', 'CPSformer_v2/svm'), ('CPSformer_E/lr', 'CPSformer_v2/lr'),
        ('CPSformer_E_app_only/lr', 'CPSformer_v2/lr'), ('CPSformer_E_pure_sac/lr', 'CPSformer_v2/lr'),
        ('CPSformer_E_no_cls/lr', 'CPSformer_v2/lr'), ('CPSformer_E/lr', 'CPSformer_E_app_only/lr'),
        ('CPSformer_E_no_cls/lr', 'CPSformer_E_pure_sac/lr'),
        ('cellmean_uni2/lr', 'ResNet50/lr'), ('cellmean_uni2/svm', 'ResNet50/svm'),
        ('cellmean_uni2/mlp', 'CPSformer_v2/mlp'), ('cellmean_uni2/svm', 'CPSformer_v2/svm'),
        ('cellmean_uni2/lr', 'CPSformer_v2/lr'), ('cellmean_uni2/lr', 'CHIEF/lr'),
        ('cellmean_uni2/lr', 'UNI2/lr'), ('CPSformer_E/lr', 'UNI2/lr'),
        ('cellmean_uni2/lr', 'CPSformer_E_app_only/lr'), ('cellmean_uni2/lr', 'CPSformer_E/lr'),
        ('CPSformer_E_pure_sac/lr', 'cellmean_uni2/lr'), ('CPSformer_E_pure_sac/svm', 'cellmean_uni2/svm'),
        ('CPSformer_E/svm', 'cellmean_uni2/svm'), ('CPSformer_E_app_only/svm', 'cellmean_uni2/svm'),
        ('CPSformer_E_no_cls/svm', 'CPSformer_E_pure_sac/svm'), ('CPSformer_E/svm', 'CPSformer_E_app_only/svm'),
    ])

    # ---- naive fusion ----
    fo = pd.read_csv(os.path.join(RES, 'results_fusion_mutation.csv'))
    fp = fo.pivot_table(index=['cohort', 'gene'], columns='config', values='mean_auc').dropna()
    fus = {'distilled': dict(n_pairs=int(len(fp)), uni2=round(float(fp['UNI2'].mean()), 4),
                             uni2_plus=round(float(fp['UNI2+CPS'].mean()), 4),
                             **paired(fp['UNI2+CPS'], fp['UNI2']))}
    for k in ('CPSformer_E', 'CPSformer_E_pure_sac'):
        fpk = os.path.join(ENH, f'results_fusion_mutation_{k}.csv')
        if os.path.exists(fpk):
            p = pd.read_csv(fpk).pivot_table(index=['cohort', 'gene'], columns='model', values='mean_auc').dropna()
            fus[k] = dict(n_pairs=int(len(p)), uni2=round(float(p['UNI2'].mean()), 4),
                          alone=round(float(p[k].mean()), 4),
                          uni2_plus=round(float(p[f'UNI2+{k}'].mean()), 4),
                          **paired(p[f'UNI2+{k}'], p['UNI2']))
    f['fusion'] = fus

    # ---- pre-training corpus vs clinical cohorts ----
    ov = os.path.join(ENH, 'pretrain_clinical_overlap.csv')
    if os.path.exists(ov):
        o = pd.read_csv(ov)
        s = o[['patients', 'patients_in_pretrain', 'slides', 'slides_in_pretrain',
               'regions', 'identical_regions']].sum()
        f['pretrain_overlap'] = dict(
            patients=int(s.patients), patients_in_pretrain=int(s.patients_in_pretrain),
            slides=int(s.slides), slides_in_pretrain=int(s.slides_in_pretrain),
            regions=int(s.regions), identical_regions=int(s.identical_regions),
            pretrain_regions=21817, pretrain_patients=6534,
            top_identical_share={r.cohort: round(100 * r.identical_regions / r.regions, 1)
                                 for r in o.assign(share=100 * o.identical_regions / o.regions)
                                 .sort_values('share', ascending=False).head(5).itertuples()})

    # ---- Phase B protocol check (all cells vs <= 100 cells per region) ----
    if os.path.isdir(ENH_B):
        chk = {}
        smA, smB = msi_table(ENH), msi_table(ENH_B)
        for k in NEW:
            for head in ('svm', 'lr'):
                a, b = smA.loc[f'{k}/{head}'], smB.loc[f'{k}/{head}']
                chk[f'msi_{k}_{head}'] = dict(cap100=round(float(a.auc_pooled), 4), full=round(float(b.auc_pooled), 4),
                                              full_lo=round(float(b.auc_lo), 4), full_hi=round(float(b.auc_hi), 4))
        dA, dB = drug_table(ENH), drug_table(ENH_B)
        for k in NEW:
            chk[f'drug_{k}'] = dict(cap100=round(float(dA[k].mean()), 4), full=round(float(dB[k].mean()), 4),
                                    **paired(dB[k], dA[k]))
        f['phaseB_check'] = chk
    return f


# ───────────────────────────── figures ─────────────────────────────

PANELS = [('survival_dss', '(a) Survival — DSS', 'C-index (19 cohorts)'),
          ('survival_os', '(b) Survival — OS', 'C-index (19 cohorts)'),
          ('mutation', '(c) Driver mutation', 'AUROC (driver–cohort pairs)'),
          ('classification', '(d) Tumour type (22-way)', 'Balanced accuracy'),
          ('drug', '(e) Drug response', 'Spearman ρ (427 compounds)'),
          ('msi', '(f) MSI-H (CRC)', 'AUROC')]
XRANGE = {'survival_dss': (0.46, 0.78), 'survival_os': (0.46, 0.72), 'mutation': (0.48, 0.64),
          'classification': (0.20, 0.95), 'drug': (0.10, 0.44), 'msi': (0.40, 0.97)}
CHANCE = {'survival_dss': 0.5, 'survival_os': 0.5, 'mutation': 0.5, 'msi': 0.5}
TICK = {'survival_dss': 0.05, 'survival_os': 0.05, 'mutation': 0.05,
        'classification': 0.15, 'drug': 0.05, 'msi': 0.10}


def pick(S, key, bench):
    x = S[(S.model == SRC.get(key, key)) & (S.benchmark == bench)]
    return x.iloc[0] if len(x) == 1 else None


def draw(S, rows, fname, seps, footnote, height):
    fig, axes = plt.subplots(2, 3, figsize=(9.2, height), sharey=True)
    ypos = np.arange(len(rows))[::-1]
    clin = {b: pick(S, 'Clinical', b) for b in ('survival_dss', 'survival_os')}
    for ax, (bench, title, xlabel) in zip(axes.ravel(), PANELS):
        if bench in clin:                           # clinical covariates: reference, not an encoder row
            r = clin[bench]
            ax.axvline(r.value, color='#555555', lw=0.9, ls='--', zorder=2)
            ax.text(r.value + 0.004, len(rows) - 0.45, f'clinical covariates only ({r.value:.3f})',
                    rotation=90, fontsize=6.2, color='#444444', ha='left', va='top')
        for y, (key, label, col, mk) in zip(ypos, rows):
            r = pick(S, key, bench)
            if r is None:
                x0, x1 = XRANGE[bench]
                ax.text(x1 - 0.03 * (x1 - x0), y, 'n/a', fontsize=6.5, color='#aaaaaa', va='center', ha='right')
                continue
            ax.plot([r.lo, r.hi], [y, y], color=col, lw=1.0, alpha=0.55 if bench == 'classification' else 1.0)
            if bench != 'classification':          # classification: SD over folds, lighter than a CI
                for c in (r.lo, r.hi):
                    ax.plot([c, c], [y - 0.12, y + 0.12], color=col, lw=0.8)
            ax.plot(r.value, y, marker=mk, color=col, ls='none', zorder=3,
                    ms=4.6 if mk == '*' else 5.5, mew=1.1 if mk in 'x*' else 0.6)
        for s in seps:                              # group separators between encoder families
            ax.axhline(s, color='#cccccc', lw=0.7, ls=':')
        if bench in CHANCE:
            ax.axvline(CHANCE[bench], color='#888888', lw=0.7, ls=':')
        ax.set_xlim(*XRANGE[bench])
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.grid(axis='y', visible=False)
        ax.set_title(title, fontsize=9, loc='left')
        ax.set_xlabel(xlabel, fontsize=8)
        ax.tick_params(axis='x', labelsize=7.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(TICK[bench]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.2f'))
    axes[0, 0].set_yticks(ypos)
    labels = [lab for _, lab, _, _ in rows]
    for ax in axes[:, 0]:                          # both left-hand panels carry the row labels
        ax.set_yticks(ypos)
        labs = ax.set_yticklabels(labels, fontsize=8)
        for i, (key, *_rest) in enumerate(rows):
            if key in BOLD:
                labs[i].set_fontweight('bold')
    fig.text(0.5, -0.012, footnote, ha='center', va='top', fontsize=6.8, color='#444444')
    fig.tight_layout(w_pad=1.2)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'{fname}.{ext}'), dpi=300 if ext == 'png' else None,
                    bbox_inches='tight')
    print(f'saved {fname}.pdf/png')


FOOT_MAIN = ('Dots: point estimate; whiskers: 95% CI over the unit of each benchmark (cohorts, driver–cohort pairs, '
             'compounds, patients);\npanel d: mean ± SD over 5 folds; dotted vertical line: 0.5. All encoders use the same '
             'patients, folds and heads.\nThe four UNI2-cell-crop rows and the distilled row share the 21,817-region TCGA '
             'pre-training corpus, which overlaps 91.6% of the benchmark patients (Limitations).')

FOOT_SUPP = ('Dots: point estimate; whiskers: 95% CI (cohorts, driver–cohort pairs, compounds, patients); panel d: mean ± SD '
             'over 5 folds; dotted vertical line: 0.5.\nSame data as Figure 5 plus the zero-label full stack; the two '
             'architecture pairs (full stack vs Mean+MLP) under each objective test the graph layers on clinical endpoints.')


def f3(v):
    return f'{v:.3f}'


def table2(S):
    """Markdown for Table 2 (one row per encoder, one column per benchmark)."""
    order = ['CPSformer_E', 'CPSformer_E_app_only', 'CPSformer_E_pure_sac', 'cellmean_uni2',
             'CPSformer', 'UNI2', 'GigaPATH', 'CONCH', 'CHIEF', 'ResNet50']
    label = {'CPSformer_E': '**CPSformer-E (UNI2 cell crops, full stack)**',
             'CPSformer_E_app_only': 'UNI2 cell crops: Mean+MLP (SAC + L_cls)',
             'CPSformer_E_pure_sac': 'UNI2 cell crops: Mean+MLP, pure SAC (δ=0)',
             'cellmean_uni2': 'UNI2 cell crops: cell-mean (untrained)',
             'CPSformer': '**CPSformer (distilled ResNet-18)**',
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
            if r is None:
                cells.append('—')
            elif bench == 'classification':
                cells.append(f'{f3(r.value)} ± {r.hi - r.value:.3f}')
            else:
                cells.append(f'{f3(r.value)} [{f3(r.lo)}, {f3(r.hi)}]')
        out.append(f'| {label[mkey]} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


if __name__ == '__main__':
    S = summaries()
    S.to_csv(os.path.join(OUT, 'clinical_summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print(S[~S.benchmark.str.startswith('msi_head')].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    t2 = table2(S)
    with open(os.path.join(OUT, 'table2_clinical.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(t2 + '\n')
    print('\n' + t2)
    F = facts(S)
    with open(os.path.join(OUT, 'clinical_facts.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(F, f, indent=1)
    print('\n' + json.dumps(F, indent=1)[:9000])
    draw(S, ROWS_MAIN, 'fig5_clinical', seps=(4.5, 5.5), footnote=FOOT_MAIN, height=5.9)
    draw(S, ROWS_SUPP, 'fig_s2_clinical_dissection', seps=(5.5, 6.5), footnote=FOOT_SUPP, height=6.6)

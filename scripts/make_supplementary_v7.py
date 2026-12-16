"""make_supplementary_v7.py — build the v7 supplementary workbook for Patterns.

v7 (2026-12-15): supersedes v6 by adding the clinical dissection of the UNI2 host.
On top of the v6 sheets (58-model controlled dissection, paired mosaic, six clinical
benchmarks for the distilled model and the tile-level encoders):
  - S17/S17b/S17c        MSI-H folds, out-of-fold scores and pooled summary now also carry the
                        five UNI2 cell-crop arms (CPSformer_E, CPSformer_E_app_only,
                        CPSformer_E_pure_sac, CPSformer_E_no_cls, cellmean_uni2; svm/lr/mlp/abmil)
  - S19_enh_clinical     exact values and 95% CIs of the five UNI2 cell-crop representations
                        on every endpoint (incl. all four MSI-H heads)        <- clinical_summary.csv
  - S19b_enh_paired      every paired comparison quoted in Sections 5.5/5.6 (Wilcoxon over
                        cohorts / driver-cohort pairs / compounds; patient bootstrap for MSI-H)
                        <- clinical_facts.json
  - S19c_enh_survival_dss / S19c_enh_survival_os   three-way survival for the five arms
  - S19d_enh_mutation    driver-mutation AUROC per pair for the five arms
  - S19e_enh_classify    22-way classification for the five arms
  - S19f_enh_drug        drug-response SCC per compound for the five arms
  - S19g_enh_fusion      naive fusion (UNI2 + UNI2-cell-crop encoder) for driver mutation
  - S20_pretrain_overlap overlap between the pre-training corpus and the clinical cohorts
  - S21_phaseB_check     cap-100 vs all-nuclei protocol check (COAD/READ MSI-H, BRCA drug),
                        written when results/enh_clinical_fullcells/ is present

Usage: python make_supplementary_v7.py [results_dir] [out.xlsx]
"""
import glob
import json
import os
import sys
import pandas as pd
from openpyxl import Workbook

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_names as MN  # noqa: E402
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

CSV = sys.argv[1] if len(sys.argv) > 1 else 'E:/cpsFormer/results/'
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(CSV, 'CPSformer_revision_supplementary_v7.xlsx')
MOS = CSV + 'mosaic_paired/'
MSI = CSV + 'msi_clean/'
ENH = CSV + 'enh_clinical/'
ENH_B = CSV + 'enh_clinical_fullcells/'
INVALID = {'TITAN'}

FROM_CSV = [
    ('S2_task3', 'task3_metrics.csv'),
    ('S3_task5', 'task5_metrics.csv'),
    ('S4_taskB', 'taskB_metrics.csv'),
    ('S5_taskD', 'taskD_metrics.csv'),
    ('S6_paired', 'paired_tests.csv'),
    ('S7_surv_dss', 'results_survival_threeway_dss.csv'),
    ('S7b_surv_os', 'results_survival_threeway_os.csv'),
    ('S8_mutation', 'results_mutation_merged.csv'),
    ('S9_fusion', 'results_fusion_mutation.csv'),
    ('S11_cptac', 'task3_cptac_metrics.csv'),
    ('S12_task6', 'task6_metrics.csv'),
    ('S13_taskC', 'taskC_metrics.csv'),
    ('S13b_taskC_cptac', 'taskC_cptac_metrics.csv'),
    ('S14_classify', 'results_classify_merged.csv'),
    ('S15_stage_concordance', 'results_stage_concordance.csv'),
]

GUIDE = [
    ('Sheet', 'Content', 'Source / protocol'),
    ('S0_Guide', 'This index, provenance and audit notes.', '—'),
    ('S1_Model_key', 'Key to model names: the display name used in every sheet, the raw run/checkpoint identifiers it aggregates, visual host, architecture, objective, checkpoint, recipe and role (main / val-selected sensitivity / archive / audit). Run names in the sheets carry no version or suffix tags; S1 maps them back to the identifiers used by the code.', 'model_names.py.'),
    ('S2_task3', 'Dataset 1: nested cross-resolution retrieval on TCGA (300–900 px vs 1000-px parent). '
                 'Includes all corrected-recipe distilled variants (final epoch 30 and bestval sensitivity check, '
                 'plus 3 seeds), all Enhanced architecture/objective controls, untrained cell-means, and 4 FMs.',
     'eval_suite.py + metrics_suite.py (official CONCH loader; TITAN absent).'),
    ('S3_task5', 'Dataset 2: centroid-jitter (sigma 0–16 px) and stain-jitter (level 0–2) robustness.',
     'eval_suite.py + metrics_suite.py.'),
    ('S4_taskB', 'Dataset 5: permutation control (TFAS rendered/crop topology fidelity, TSAS appearance fidelity).',
     'eval_suite.py + metrics_suite.py.'),
    ('S5_taskD', 'Dataset 7: clinical TNM triplets (SAR and Gap_Str).',
     'eval_suite.py + metrics_suite.py.'),
    ('S6_paired', 'Paired per-query mAP differences (Wilcoxon signed-rank) for Dataset 1 across scales.',
     'metrics_suite.py.'),
    ('S7_surv_dss', 'Disease-specific survival (19 TCGA cohorts, 5x5-fold CV, RSF on PCA-10; clinical/image/fused).',
     'survival_threeway.py (corrected-recipe CPSformer features).'),
    ('S7b_surv_os', 'Overall survival (same protocol as S7).', 'survival_threeway.py.'),
    ('S8_mutation', 'Canonical driver-mutation AUROC (75 driver-cohort pairs, 5x5-fold CV, SVM/NN).',
     'mutation_canonical.py.'),
    ('S9_fusion', 'Naive feature concatenation (UNI2 + CPSformer) for driver-mutation inference (3x5-fold CV).',
     'fusion_test.py.'),
    ('S10_mosaic_paired', 'Paired, density-matched mosaic protocol: per-anchor cos(anchor, mosaic) across 58 models, '
                          '370 shared anchors, and 3 conditions (SAME, MIXED, MIXED_MATCHED).',
     'mosaic_test.py (shared design_cache; corrected FM anchors).'),
    ('S10b_mosaic_stats', 'Per-model mosaic summary (SAME, MIXED, MIXED_MATCHED, raw & density-matched gaps, '
                          'bootstrap 95% CIs, Wilcoxon p, and pooled-SD standardised gaps).',
     'mosaic_stats400.py.'),
    ('S10c_mosaic_paired', 'Paired anchor-by-anchor Wilcoxon gap comparisons against CPSformer_enh and enh_no_cls_final.',
     'mosaic_stats400.py.'),
    ('S11_cptac', 'CPTAC external set (626 regions, 350 slides, 7 cohorts): cross-resolution retrieval.',
     'eval_suite.py + metrics_suite.py.'),
    ('S12_task6', 'Dataset 8: cross-magnification 40x/20x twins retrieval.', 'eval_suite.py + metrics_suite.py.'),
    ('S13_taskC', 'Dataset 6: LUAD/LUSC hard-negative subtype retrieval (329 queries, 1,093 gallery).',
     'eval_suite.py + metrics_suite.py.'),
    ('S13b_taskC_cptac', 'CPTAC hard-negative retrieval (626 queries, 7 cohorts).', 'eval_suite.py + metrics_suite.py.'),
    ('S14_classify', '22-way pan-cancer tumour-type classification (patient-mean RBF-SVM, 5-fold CV).',
     'classify_crossmodel.py.'),
    ('S15_stage_concordance', 'Within-type pathological stage concordance across 2,285 pairs (250 TCGA regions).',
     'stage_concordance.py.'),
    ('S16_drug', 'Drug-sensitivity regression (TCGA-BRCA, 427 compounds, 490 patients; fold-wise standardised SVR).',
     'drug_clean_benchmark.py.'),
    ('S17_msi_folds', 'CRC MSI-H clean benchmark: per-fold AUROC (3 seeds x 5 patient-level folds) for every arm, '
                      'including the five UNI2 cell-crop arms under four heads.', 'msi_clean_benchmark.py.'),
    ('S17b_msi_oof', 'Out-of-fold MSI-H scores per patient, seed and arm.', 'msi_clean_benchmark.py.'),
    ('S17c_msi_summary', 'Pooled OOF MSI-H AUROC with patient bootstrap 95% CI.', 'msi_clean_benchmark.py --summary.'),
    ('S17d_msi_supervised', 'Supervised graph MSI-H arms with leakage quantification.', 'msi_clean_benchmark.py --part B2.'),
    ('S18_clinical_summary', 'Exact values and 95% CIs behind Table 2, Figure 5 and Figure S2 (every encoder).',
     'make_fig5_clinical.py.'),
    ('S19_enh_clinical', 'The five UNI2 cell-crop representations (CPSformer-E, Mean+MLP SAC+L_cls, Mean+MLP pure SAC, '
                         'full-stack pure SAC, untrained cell mean) on every endpoint, incl. all four MSI-H heads.',
     'make_fig5_clinical.py <- run_enh_clinical_suite.py.'),
    ('S19b_enh_paired', 'Every paired comparison quoted in Sections 5.5/5.6: versus distilled / UNI2 / ResNet-50, '
                        'architecture (full stack vs Mean+MLP) and objective (SAC+L_cls vs pure SAC) contrasts, '
                        'untrained mean vs trained, fusion minus clinical-only, and MSI-H patient bootstraps.',
     'make_fig5_clinical.py (clinical_facts.json).'),
    ('S19c_enh_survival_dss', 'Three-way survival (DSS) for the five UNI2 cell-crop arms, per cohort.',
     'survival_threeway.py via run_enh_clinical_suite.py.'),
    ('S19c_enh_survival_os', 'Three-way survival (OS) for the five UNI2 cell-crop arms, per cohort.',
     'survival_threeway.py via run_enh_clinical_suite.py.'),
    ('S19d_enh_mutation', 'Driver-mutation AUROC per driver–cohort pair (SVM/NN) for the five UNI2 cell-crop arms.',
     'mutation_canonical.py via run_enh_clinical_suite.py.'),
    ('S19e_enh_classify', '22-way tumour-type classification (balanced accuracy, top-5) for the five UNI2 cell-crop arms.',
     'classify_crossmodel.py via run_enh_clinical_suite.py.'),
    ('S19f_enh_drug', 'Drug-response SCC per compound for the five UNI2 cell-crop arms.',
     'drug_clean_benchmark.py via run_enh_clinical_suite.py.'),
    ('S19g_enh_fusion', 'Naive feature concatenation (UNI2 + CPSformer-E; UNI2 + pure-SAC Mean+MLP) for driver mutation.',
     'fusion_test.py via run_enh_clinical_suite.py.'),
    ('S20_pretrain_overlap', 'Per-cohort overlap between the 21,817-region pre-training corpus and the clinical '
                             'benchmark cohorts (patients, slides, identical regions).',
     'pretrain_clinical_overlap.py (reads the training pkl).'),
    ('S21_phaseB_check', 'Cap-100 vs all-nuclei protocol check: MSI-H (COAD/READ) and drug response (BRCA) for the '
                         'five UNI2 cell-crop arms when the libraries are re-extracted with all nuclei (cap 2,500).',
     'extract_enh_clinical.py --max_cells 2500 + run_enh_clinical_suite.py (phase B).'),
    ('', '', ''),
    ('Audit & methodological notes', '', ''),
    ('BatchNorm fix (--bn_eval)', 'Earlier distilled checkpoints switched the frozen ResNet-18 student to train mode, '
                                  'causing BatchNorm running statistics to drift by ~60% over zero-padded chunks. '
                                  'All main-text distilled models (*_bne_*_final) were re-trained for 30 epochs with '
                                  'the frozen encoder in eval mode; legacy rows are retained only for reference.', ''),
    ('Checkpoint rule (final vs bestval)', 'Under the corrected distilled recipe, auxiliary val_cls overfits from epoch 1 '
                                           '(2.87 -> ~4.0) while val_con halves (0.83 -> 0.42), so minimum total val loss '
                                           'selects epoch 0. Main-text tables report the fixed epoch-30 final checkpoint '
                                           '(*_final); epoch-0 *_bestval checkpoints are included here as a sensitivity check.', ''),
    ('Paired mosaic & anchor fix', 'Earlier mosaic runs used a 2000x2000 black-padded canvas for FM anchors (hiding '
                                   'their composition signal) and unmatched MIXED partners. S10–S10c use native single-region '
                                   'anchors, shared density-matched MIXED_MATCHED partners, and untrained cell-mean controls.', ''),
    ('Architecture & objective dissection', 'Both hosts show zero gain from graph layers over a 3.4M mean+MLP control. '
                                            'Removing L_cls (delta=0) removes 76% of CPSformer-E density-matched mosaic '
                                            'and all LUAD/LUSC hard-negative gains, while expanding cross-scale margin '
                                            'to +0.420/+0.440 and external CPTAC R@1 to 0.975.', ''),
    ('Clinical dissection of the UNI2 host (S19–S21)', 'The earlier version profiled CPSformer-E on MSI-H only, on the '
                                                       'sparser regions of an internal protocol. UNI2 cell-crop clinical '
                                                       'feature libraries were then extracted for all 22 cohorts (≤100 nuclei '
                                                       'per region, 34.7M crops, same regions / nuclear pipeline / UNI2 '
                                                       'pre-processing; one pass -> five libraries). Findings: graph layers '
                                                       'never beat the Mean+MLP on any endpoint (small significant losses on '
                                                       'DSS, mutation, drug); host swap leaves all endpoints within noise of '
                                                       'the distilled model; L_cls lifts only the label-mirroring 22-way '
                                                       'classification; the untrained cell mean is the strongest cell-crop '
                                                       'row on drug response and MSI-H; fusion with clinical covariates adds '
                                                       'nothing for any arm. The cap-100 protocol is checked against all '
                                                       'nuclei in S21. The clinical cohorts overlap the pre-training corpus '
                                                       '(91.6% of patients; S20), which makes the 22-way classification '
                                                       'in-distribution.', ''),
    ('CONCH / TITAN / Clinical audit', 'CONCH uses the official vision-tower loader; TITAN is excluded at tile level; '
                                       'MSI-H and drug-response benchmarks use strict patient-level nested CV with '
                                       'fold-wise standardisation and features from the evaluated checkpoint.', ''),
]


def style_sheet(ws):
    for c in ws[1]:
        c.font = Font(bold=True)
        ws.column_dimensions[get_column_letter(c.column)].width = 14
    ws.freeze_panes = 'A2'


NAME_COLS = {'model': 'Model', 'model_a': 'Model A', 'model_b': 'Model B', 'arm': 'Model · head', 'variant': 'Model',
             'config': 'Model', 'compare': 'Comparison', 'comparison': 'Comparison'}
UNMAPPED = set()


def rename_models(df):
    """Replace raw run names by the display names of model_names.py in every name-bearing column."""
    df = df.copy()
    for col in [c for c in df.columns if c in NAME_COLS]:
        def conv(v):
            try:
                return MN.display(v)
            except KeyError:
                UNMAPPED.add(f'{col}={v}')
                return v
        df[col] = df[col].map(conv)
        df = df.rename(columns={col: NAME_COLS[col]})
    return df


def df_to_sheet(wb, name, df):
    df = rename_models(df)
    ws = wb.create_sheet(title=name)
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append(list(row))
    style_sheet(ws)


def paired_long(F):
    """Flatten clinical_facts.json into one long table: benchmark, comparison, delta, wins, n, p."""
    rows = []
    for bench in ('survival_dss', 'survival_os', 'mutation', 'drug'):
        for m, comps in F['enh_paired'].get(bench, {}).items():
            if m == 'fused_minus_clinical':          # {arm: fused minus clinical-only}
                for arm, v in comps.items():
                    rows.append(dict(benchmark=bench, arm=arm, comparison='fused_minus_clinical',
                                     delta=v['mean_delta'], wins=v['cohorts_improved'], n=19,
                                     p=v['wilcoxon_p'], test='Wilcoxon over cohorts'))
                continue
            for ref, v in comps.items():
                rows.append(dict(benchmark=bench, arm=m, comparison=ref, delta=v['mean_delta'],
                                 wins=v['wins'], n=v['n'], p=v['p'], test='Wilcoxon (paired)'))
    for bench, comps in F['enh_contrasts'].items():
        for c, v in comps.items():
            rows.append(dict(benchmark=bench, arm='UNI2 cell-crop family', comparison=c, delta=v['mean_delta'],
                             wins=v['wins'], n=v['n'], p=v['p'], test='Wilcoxon (paired)'))
    for m, v in F['enh_paired'].get('cellmean_uni2_vs_sac', {}).items():
        rows.append(dict(benchmark='drug', arm='cellmean_uni2', comparison=f'vs {m}', delta=v['mean_delta'],
                         wins=v['wins'], n=v['n'], p=v['p'], test='Wilcoxon (paired)'))
    for k, v in F['msi_paired'].items():
        a, b = k.split(' - ')
        rows.append(dict(benchmark='msi', arm=a.strip(), comparison=f'vs {b.strip()}', delta=v['delta'],
                         wins=None, n=481, p=v['p'], test=f'patient bootstrap [{v["lo"]}, {v["hi"]}]'))
    for m, v in F['fusion'].items():
        rows.append(dict(benchmark='mutation_fusion', arm=m, comparison='UNI2+CPS minus UNI2', delta=v['mean_delta'],
                         wins=v['wins'], n=v['n'], p=v['p'], test='Wilcoxon over driver–cohort pairs'))
    return pd.DataFrame(rows)


def main():
    wb = Workbook()
    ws = wb.active
    ws.title = 'S0_Guide'
    for row in GUIDE:
        ws.append(list(row))
    style_sheet(ws)
    for col, w in zip('ABC', (28, 96, 52)):
        ws.column_dimensions[col].width = w

    for name, csv in FROM_CSV:
        fp = os.path.join(CSV, csv)
        if not os.path.exists(fp):
            print(f'[skip] {name}: missing {fp}')
            continue
        df = pd.read_csv(fp)
        df = df[~df.apply(lambda r: any(isinstance(v, str) and v in INVALID for v in r.values), axis=1)]
        df_to_sheet(wb, name, df)
        print(f'{name:22s} <- {csv} ({len(df)} rows)')

    # S10–S10c: complete 58-model paired mosaic tables
    for sname, fname in [
        ('S10_mosaic_paired', 'results_mosaic_paired_all_complete.csv'),
        ('S10b_mosaic_stats', 'all_complete_stats.csv'),
        ('S10c_mosaic_paired', 'all_complete_paired.csv'),
    ]:
        fp = os.path.join(MOS, fname)
        df = pd.read_csv(fp)
        df_to_sheet(wb, sname, df)
        print(f'{sname:22s} <- mosaic_paired/{fname} ({len(df)} rows)')

    # S16: clean drug-response benchmark
    ddir = os.path.join(CSV, 'drug_clean')
    files = sorted(x for x in os.listdir(ddir) if x.endswith('_drug_mean.csv'))
    drug = pd.concat([pd.read_csv(os.path.join(ddir, f)) for f in files], ignore_index=True)
    drug = drug[drug.Model.isin(['UNI2', 'GigaPATH', 'CONCH', 'CHIEF', 'ResNet50', 'CPSformer_v2'])]
    drug = drug.rename(columns={'Model': 'model', 'aggregation': 'pooling'})[
        ['model', 'drug', 'mean_scc', 'std_scc', 'n_samples', 'n_folds', 'pooling']]
    df_to_sheet(wb, 'S16_drug', drug)
    print(f'{"S16_drug":22s} <- drug_clean/*_drug_mean ({len(drug)} rows)')

    # S17–S17d: clean MSI-H benchmark (reference encoders + the five UNI2 cell-crop arms)
    if os.path.exists(os.path.join(MSI, 'A_folds.csv')):
        folds = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(MSI + '*_folds.csv'))], ignore_index=True)
        oof = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(MSI + '*_oof.csv'))], ignore_index=True)
        summ = pd.read_csv(os.path.join(MSI, 'summary.csv'))
        if os.path.exists(os.path.join(ENH, 'msi', 'A_folds.csv')):
            folds = pd.concat([folds, pd.read_csv(os.path.join(ENH, 'msi', 'A_folds.csv'))], ignore_index=True)
            oof = pd.concat([oof, pd.read_csv(os.path.join(ENH, 'msi', 'A_oof.csv'))], ignore_index=True)
            summ = pd.concat([summ, pd.read_csv(os.path.join(ENH, 'msi', 'summary.csv'))], ignore_index=True)
        superseded = lambda d: d[~d['arm'].str.startswith(('CPSformer_E_frozen/', 'UNI2_cellmean/'))]   # sparse-protocol runs replaced in 12-2026
        folds, oof, summ = superseded(folds), superseded(oof), superseded(summ)
        df_to_sheet(wb, 'S17_msi_folds', folds)
        df_to_sheet(wb, 'S17b_msi_oof', oof)
        df_to_sheet(wb, 'S17c_msi_summary', summ)
        sup = [pd.read_csv(f) for f in sorted(glob.glob(MSI + 'B2_*_mismatch.csv'))]
        if sup:
            df_to_sheet(wb, 'S17d_msi_supervised', pd.concat(sup, ignore_index=True))
        print(f'{"S17–S17d":22s} <- msi_clean/* + enh_clinical/msi/*')

    if os.path.exists(os.path.join(CSV, 'clinical_summary.csv')):
        cs = pd.read_csv(os.path.join(CSV, 'clinical_summary.csv'))
        cs = cs[~cs['model'].isin(['CPSformer_E_frozen', 'UNI2_cellmean'])]      # superseded sparse-protocol MSI rows
        df_to_sheet(wb, 'S18_clinical_summary', cs)
        print(f'{"S18_clinical_summary":22s} <- clinical_summary.csv')

    # ---- S19–S21: clinical dissection of the UNI2 host ----
    F = json.load(open(os.path.join(CSV, 'clinical_facts.json'), encoding='utf-8'))
    S = pd.read_csv(os.path.join(CSV, 'clinical_summary.csv'))
    NEW = ['CPSformer_E', 'CPSformer_E_app_only', 'CPSformer_E_pure_sac', 'CPSformer_E_no_cls', 'cellmean_uni2']
    df_to_sheet(wb, 'S19_enh_clinical', S[S.model.isin(NEW)].reset_index(drop=True))
    df_to_sheet(wb, 'S19b_enh_paired', paired_long(F))
    for ep in ('dss', 'os'):
        fp = os.path.join(ENH, f'results_survival_threeway_{ep}_enh.csv')
        if os.path.exists(fp):
            df_to_sheet(wb, f'S19c_enh_survival_{ep}', pd.read_csv(fp))
    mut = [pd.read_csv(os.path.join(ENH, 'results_mutation_enh.csv'))]
    mut += [pd.read_csv(f) for f in sorted(glob.glob(ENH + 'results_mutation_*.csv'))
            if 'results_mutation_enh' not in f]
    df_to_sheet(wb, 'S19d_enh_mutation', pd.concat(mut, ignore_index=True).drop_duplicates())
    df_to_sheet(wb, 'S19e_enh_classify', pd.read_csv(os.path.join(ENH, 'results_classify_enh.csv')))
    dd = sorted(glob.glob(os.path.join(ENH, 'drug', '*_drug_mean.csv')))
    if dd:
        d = pd.concat([pd.read_csv(f) for f in dd], ignore_index=True)
        d = d.rename(columns={'Model': 'model', 'aggregation': 'pooling'})[
            ['model', 'drug', 'mean_scc', 'std_scc', 'n_samples', 'n_folds', 'pooling']]
        df_to_sheet(wb, 'S19f_enh_drug', d)
    fus = [pd.read_csv(f) for f in sorted(glob.glob(ENH + 'results_fusion_mutation_*.csv'))]
    if fus:
        df_to_sheet(wb, 'S19g_enh_fusion', pd.concat(fus, ignore_index=True))
    fp = os.path.join(ENH, 'pretrain_clinical_overlap.csv')
    if os.path.exists(fp):
        df_to_sheet(wb, 'S20_pretrain_overlap', pd.read_csv(fp))
    print('S19–S20 written')

    # ---- S21: cap-100 vs all-nuclei protocol check (written only when phase B results exist) ----
    if os.path.exists(os.path.join(ENH_B, 'msi', 'summary.csv')):
        rows = []
        a = pd.read_csv(os.path.join(ENH, 'msi', 'summary.csv'))
        b = pd.read_csv(os.path.join(ENH_B, 'msi', 'summary.csv'))
        for r in b.itertuples():
            ra = a[a.arm == r.arm]
            rows.append(dict(task='MSI-H (COAD/READ)', arm=r.arm, n=r.n, cap100=ra.auc_pooled.iloc[0] if len(ra) else None,
                             all_cells=r.auc_pooled, ci_lo=r.auc_lo, ci_hi=r.auc_hi,
                             change=r.auc_pooled - ra.auc_pooled.iloc[0] if len(ra) else None))
        fa = os.path.join(ENH, 'drug', 'summary.csv')
        fb = os.path.join(ENH_B, 'drug', 'summary.csv')
        if os.path.exists(fb):
            da = pd.read_csv(fa)
            db = pd.read_csv(fb)
            for r in db.itertuples():
                ra = da[da.model == r.model]
                rows.append(dict(task='Drug response (BRCA)', arm=r.model, n=r.n_drugs,
                                 cap100=ra.mean_scc.iloc[0] if len(ra) else None, all_cells=r.mean_scc,
                                 ci_lo=r.ci_lo, ci_hi=r.ci_hi,
                                 change=r.mean_scc - ra.mean_scc.iloc[0] if len(ra) else None))
        # paired per-unit differences (patients / compounds) when the per-unit files exist
        df_to_sheet(wb, 'S21_phaseB_check', pd.DataFrame(rows))
        if os.path.exists(os.path.join(ENH_B, 'phaseB_paired.csv')):
            df_to_sheet(wb, 'S21b_phaseB_paired', pd.read_csv(os.path.join(ENH_B, 'phaseB_paired.csv')))
        print('S21 written')
    else:
        print('[skip] S21_phaseB_check: no full-cell results yet')

    # ---- S1: model key (display name -> raw run names, host, architecture, objective, checkpoint, role) ----
    key = pd.DataFrame(MN.model_key_table())
    ws = wb.create_sheet(title='S1_Model_key', index=1)
    ws.append(list(key.columns))
    for row in key.itertuples(index=False):
        ws.append(list(row))
    style_sheet(ws)
    print(f'S1_Model_key           <- model_names.py ({len(key)} display names)')
    if UNMAPPED:
        print('WARNING unmapped names:', sorted(UNMAPPED))
    wb.save(OUT)
    print('saved', OUT, '| sheets:', len(wb.sheetnames))


if __name__ == '__main__':
    main()

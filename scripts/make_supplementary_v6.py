"""make_supplementary_v6.py — build the final v6 supplementary workbook for Patterns.

v6 (2026-12-13): supersedes v5 with the complete 58-model controlled dissection:
  - S0_Guide              sheet index, provenance, and full audit trail (BN-eval fix,
                          fixed epoch-30 final vs epoch-0 bestval checkpoint rule,
                          dual-host architecture controls, SAC vs L_cls controls,
                          paired density-matched mosaic protocol, and clinical audit)
  - S2–S6, S11–S13b       all 58 models (both final and bestval checkpoints for
                          corrected-recipe distilled variants + 3 seeds + all Enhanced
                          architecture and objective controls + untrained cell-means)
  - S10_mosaic_paired     64,380 per-anchor paired mosaic rows (58 models x 370 anchors
                          x 3 conditions: SAME, MIXED, MIXED_MATCHED)
  - S10b_mosaic_stats     58-model summary statistics with bootstrap 95% CIs and
                          pooled-SD standardised gaps
  - S10c_mosaic_paired    paired Wilcoxon gap comparisons vs CPSformer_enh and
                          enh_no_cls_final
  - S15_stage_concordance within-type pathological stage concordance across all
                          key baselines, architecture and objective controls
  - S7–S9, S14, S16–S18   all six leak-free clinical benchmarks using corrected-recipe
                          CPSformer features (patient-level nested CV)

Usage: python make_supplementary_v6.py
"""
import glob
import os
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

OUT = 'E:/cpsFormer/results/CPSformer_revision_supplementary_v6.xlsx'
CSV = 'E:/cpsFormer/results/'
MOS = CSV + 'mosaic_paired/'
MSI = CSV + 'msi_clean/'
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
    ('S17_msi_folds', 'CRC MSI-H clean benchmark: per-fold AUROC (3 seeds x 5 patient-level folds).',
     'msi_clean_benchmark.py.'),
    ('S17b_msi_oof', 'Out-of-fold MSI-H probabilities per patient, seed and arm.', 'msi_clean_benchmark.py.'),
    ('S17c_msi_summary', 'Pooled OOF MSI-H AUROC with patient bootstrap 95% CI.', 'msi_clean_benchmark.py --summary.'),
    ('S17d_msi_supervised', 'Supervised graph MSI-H arms with leakage quantification.', 'msi_clean_benchmark.py --part B2.'),
    ('S18_clinical_summary', 'Exact values and 95% CIs behind Table 2 and Figure 5.', 'make_fig5_clinical.py.'),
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
    ('CONCH / TITAN / Clinical audit', 'CONCH uses the official vision-tower loader; TITAN is excluded at tile level; '
                                       'MSI-H and drug-response benchmarks use strict patient-level nested CV with '
                                       'fold-wise standardisation and features from the evaluated checkpoint.', ''),
]


def style_sheet(ws):
    for c in ws[1]:
        c.font = Font(bold=True)
        ws.column_dimensions[get_column_letter(c.column)].width = 14
    ws.freeze_panes = 'A2'


def df_to_sheet(wb, name, df):
    ws = wb.create_sheet(title=name)
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append(list(row))
    style_sheet(ws)


def main():
    wb = Workbook()
    ws = wb.active
    ws.title = 'S0_Guide'
    for row in GUIDE:
        ws.append(list(row))
    style_sheet(ws)
    for col, w in zip('ABC', (24, 96, 52)):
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

    # S17–S17d: clean MSI-H benchmark
    if os.path.exists(os.path.join(MSI, 'A_folds.csv')):
        folds = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(MSI + '*_folds.csv'))], ignore_index=True)
        oof = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(MSI + '*_oof.csv'))], ignore_index=True)
        df_to_sheet(wb, 'S17_msi_folds', folds)
        df_to_sheet(wb, 'S17b_msi_oof', oof)
        if os.path.exists(os.path.join(MSI, 'summary.csv')):
            df_to_sheet(wb, 'S17c_msi_summary', pd.read_csv(os.path.join(MSI, 'summary.csv')))
        sup = [pd.read_csv(f) for f in sorted(glob.glob(MSI + 'B2_*_mismatch.csv'))]
        if sup:
            df_to_sheet(wb, 'S17d_msi_supervised', pd.concat(sup, ignore_index=True))
        print(f'{"S17–S17d":22s} <- msi_clean/*')

    if os.path.exists(os.path.join(CSV, 'clinical_summary.csv')):
        df_to_sheet(wb, 'S18_clinical_summary', pd.read_csv(os.path.join(CSV, 'clinical_summary.csv')))
        print(f'{"S18_clinical_summary":22s} <- clinical_summary.csv')

    wb.save(OUT)
    print('saved', OUT, '| sheets:', len(wb.sheetnames))


if __name__ == '__main__':
    main()

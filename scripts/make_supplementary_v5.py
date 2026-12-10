"""make_supplementary_v5.py — build the v5 supplementary workbook.

v5 (2026-12-10): all v4 sheets unchanged, plus
  S0_Guide              sheet index, provenance and audit notes
  S16_drug              mean-pooling protocol only. The attention-pooled MIL
                        rows of v4 were dropped: that pooled encoder was trained
                        on 80 % of the samples before the 5-fold CV scored all
                        samples (train/CV overlap), which inflated every encoder.
  S17_msi_folds         clean MSI-H benchmark (msi_clean_benchmark.py): per-fold
                        AUROC of every encoder x head
  S17b_msi_oof          out-of-fold scores (3 seeds x 5 patient-level folds)
  S17c_msi_summary      pooled OOF AUROC + patient bootstrap CI
  S17d_msi_supervised   supervised graph arms: inner early-stopping AUC, test
                        AUROC, training-set AUROC and the "mismatched-fold" AUROC
                        that reproduces the leakage of the earlier protocol
  S18_clinical_summary  the numbers behind Table 2 and Figure 5

The v4 MSI sheets (legacy protocol, hash-randomised folds + best-epoch-on-test)
are superseded and no longer written.

Usage: python make_supplementary_v5.py
"""
import os, glob
import pandas as pd
from openpyxl import load_workbook, Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

V4 = 'E:/cpsFormer/results/CPSformer_revision_supplementary_v4.xlsx'
OUT = 'E:/cpsFormer/results/CPSformer_revision_supplementary_v5.xlsx'
CSV = 'E:/cpsFormer/results/'
MSI = CSV + 'msi_clean/'
INVALID = {'TITAN'}

# sheet name -> csv file
FROM_CSV = [
    ('S2_task3', 'task3_metrics.csv'),
    ('S3_task5', 'task5_metrics.csv'),
    ('S4_taskB', 'taskB_metrics.csv'),
    ('S5_taskD', 'taskD_metrics.csv'),
    ('S6_paired', 'paired_tests.csv'),
    ('S7_surv_dss', 'results_survival_threeway_dss.csv'),
    ('S7b_surv_os', 'results_survival_threeway_os.csv'),
    ('S8_mutation', 'results_mutation_merged.csv'),
    ('S10_mosaic', 'results_mosaic_400.csv'),
    ('S10b_mosaic_stats', 'results_mosaic400_stats.csv'),
    ('S11_cptac', 'task3_cptac_metrics.csv'),
    ('S12_task6', 'task6_metrics.csv'),
    ('S13_taskC', 'taskC_metrics.csv'),
    ('S13b_taskC_cptac', 'taskC_cptac_metrics.csv'),
    ('S14_classify', 'results_classify_merged.csv'),
    ('S15_stage_concordance', 'results_stage_concordance.csv'),
]

GUIDE = [
    ('Sheet', 'Content', 'Source / protocol'),
    ('S0_Guide', 'This index.', '—'),
    ('S2_task3', 'Dataset 1: nested cross-resolution retrieval on TCGA (query side 300–900 px vs 1000-px parent). '
                 'R@1/5/10, mAP, matched-pair cosine (cos_pos), positive–negative margin; bootstrap 95% CIs.',
     'eval_suite.py after the CONCH loader fix; TITAN absent (slide-level model).'),
    ('S3_task5', 'Dataset 2: centroid-jitter (σ 0–16 px) and stain-jitter (level 0–2) robustness; mean cosine to the pristine embedding.',
     'eval_suite.py.'),
    ('S4_taskB', 'Dataset 5: permutation control. tf = topology fidelity under TFAS (coordinates permuted, image re-rendered); '
                 'af = appearance fidelity under TSAS (crops swapped, coordinates fixed); sens = tf − af (pairing sensitivity).',
     'eval_suite.py; "unk" = unknown-type scope.'),
    ('S5_taskD', 'Dataset 7: clinical TNM triplets. SAR = stage-aware retrieval accuracy; Gap_Str = stage concordance gap.',
     'eval_suite.py.'),
    ('S6_paired', 'Paired per-query mAP differences between encoders (Wilcoxon signed-rank) for Dataset 1, per query size.',
     'metrics_suite.py.'),
    ('S7_surv_dss', 'Survival, disease-specific survival: per-cohort mean ± SD C-index over 5×5-fold cross-validation (5 seeds × 5 folds); '
                    'mode = clinical covariates only (clinical_only), image only (img), fused (both).', 'survival_threeway.py.'),
    ('S7b_surv_os', 'Same for overall survival.', 'survival_threeway.py.'),
    ('S8_mutation', 'Driver-mutation inference: AUROC per cohort × gene × classifier (SVM on region-mean features; NN head), '
                    'mean ± SD over 5×5-fold CV with CIs.', 'mutation_canonical.py.'),
    ('S9_fusion', 'Naive feature fusion for driver-mutation inference: AUROC per cohort × gene for UNI2, CPSformer and the z-scored '
                 'concatenation of both (RBF-SVM, 3 seeds × 5-fold CV).', 'fusion_test.py (CPSformer = features of the evaluated checkpoint).'),
    ('S10_mosaic', 'Mosaic protocol: per-anchor cos(anchor, mosaic) under SAME and MIXED conditions (400 anchors, 370 valid).',
     'mosaic_test.py.'),
    ('S10b_mosaic_stats', 'Mosaic summary (SAME, MIXED, gap with CI, Wilcoxon p) and the paired gap comparisons of CPSformer-E.',
     'mosaic_stats400.py.'),
    ('S11_cptac', 'CPTAC external set (626 regions, 7 cohorts): cross-resolution retrieval, same metrics as S2.', 'eval_suite.py.'),
    ('S12_task6', 'Dataset 8: cross-magnification (40×/20× twins) retrieval, same metrics as S2.', 'eval_suite.py.'),
    ('S13_taskC', 'Dataset 6: LUAD/LUSC hard-negative subtype retrieval (329 queries, 1,093-region gallery): '
                  'Top-1, Top-5, mAP, hard-negative FPR with CIs.', 'eval_suite.py.'),
    ('S13b_taskC_cptac', 'CPTAC version of the hard-negative battery (626 queries).', 'eval_suite.py.'),
    ('S14_classify', '22-way tumour-type classification: balanced accuracy and Top-5, mean ± SD over 5-fold stratified CV '
                     '(RBF-SVM probe on patient-mean features).', 'classify_crossmodel.py.'),
    ('S15_stage_concordance', 'External anchor for motif similarity: embedding similarity of stage-concordant vs '
                              'stage-discordant within-type region pairs (2,285 pairs).', 'stage_concordance.py.'),
    ('S16_drug', 'Drug-sensitivity regression (TCGA-BRCA, 427 compounds, 490 patients): per-compound Spearman correlation of '
                 'patient-mean features + per-compound RBF-SVR, 5-fold CV with fold-wise standardisation. '
                 'The response table is a complete matrix of imputed sensitivities.', 'drug_clean_benchmark.py.'),
    ('S17_msi_folds', 'MSI-H (TCGA-COAD/READ) clean benchmark: AUROC of every outer fold (3 seeds × 5 patient-level folds). '
                      'Part A = frozen region-mean features (50 regions/patient, 481 patients, 81 MSI-H) with SVM / LR / '
                      'deep-MLP / ABMIL heads; Part B1 = cell-feature protocol (450 patients, 71 MSI-H): UNI2 cell-mean and '
                      'frozen CPSformer-E; Part B2 = supervised graph aggregation trained on the MSI labels (nested CV).',
     'msi_clean_benchmark.py.'),
    ('S17b_msi_oof', 'Out-of-fold scores per patient, seed and arm (the basis of S17c).', 'msi_clean_benchmark.py.'),
    ('S17c_msi_summary', 'Pooled out-of-fold AUROC per arm with patient bootstrap 95% CI (2,000 resamples), '
                         'and the mean ± SD of the per-seed AUROC.', 'msi_clean_benchmark.py --summary.'),
    ('S17d_msi_supervised', 'Supervised graph arms per fold: early-stopping epoch and inner-validation AUROC, test AUROC '
                            '(direct / SVM / LR on the embedding), training-set AUROC, and the "mismatched-fold" AUROC '
                            '(20 random 20 % draws scored on all patients — the leakage route of the earlier protocol).',
     'msi_clean_benchmark.py --part B2.'),
    ('S18_clinical_summary', 'The estimate and CI behind every cell of Table 2 / Figure 5.', 'make_fig5_clinical.py.'),
    ('', '', ''),
    ('Audit notes', '', ''),
    ('CONCH', 'Before 2026-12-09 the CONCH baseline was loaded through a bare timm architecture with strict=False, '
              'which matched 0 weights. Every CONCH number in this workbook comes from the official loader '
              '(unprojected 512-d vision-tower embeddings).', ''),
    ('TITAN', 'TITAN is a slide-level aggregation model whose tile features are CONCH\'s vision tower; it is not a '
              'tile-level baseline and is not reported.', ''),
    ('Drug', 'The attention-pooled MIL protocol of the v4 workbook trained its pooling network on 80 % of the patients '
             'and then cross-validated the per-compound SVR on embeddings of all patients; the resulting correlations '
             '(e.g. UNI2 0.52) are not out-of-sample and were withdrawn. The v4 mean-pooling rows standardised the '
             'features with the statistics of all patients before cross-validation; S16 re-runs every encoder with '
             'fold-wise standardisation (differences < 0.001).', ''),
    ('CPSformer clinical features', 'The CPSformer libraries used for the clinical tasks before v5 were extracted in May 2026 '
             'with the legacy MILCellModelmerge loader and a checkpoint that is not the model evaluated in the stress '
             'tests and the mosaic protocol (revision checkpoint full_v2, re-trained 2026-11-25). Every CPSformer '
             'clinical number in v5 is computed from features of the evaluated checkpoint (extract_cps_clinical.py).', ''),
    ('MSI-H', 'The MSI table of the v4 workbook used a legacy protocol with two defects: patient folds were built from '
              'unordered set iteration, so training and evaluation processes saw different partitions, and the reported '
              'epoch was selected on the test fold. Both inflate the supervised arms (checkpoint validation AUROC 0.62–0.70 '
              'vs "evaluation" 0.77–0.93 on the same fold). S17–S17d re-run every arm under deterministic patient-level '
              'nested CV; S17d quantifies the leakage directly.', ''),
]


def df_to_sheet(wb, name, df, first=False):
    ws = wb.active if first else wb.create_sheet()
    ws.title = name
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append(list(row))
    style_sheet(ws, len(df.columns))


def style_sheet(ws, ncol):
    for c in ws[1]:
        c.font = Font(bold=True)
        ws.column_dimensions[get_column_letter(c.column)].width = 13
    ws.freeze_panes = 'A2'


def main():
    v4 = load_workbook(V4)
    wb = Workbook()
    ws = wb.active
    ws.title = 'S0_Guide'
    for row in GUIDE:
        ws.append(list(row))
    style_sheet(ws, 3)
    for col, w in zip('ABC', (20, 95, 55)):
        ws.column_dimensions[col].width = w
    first = False
    for name, csv in FROM_CSV:
        df = pd.read_csv(CSV + csv)
        df = df[~df.apply(lambda r: any(isinstance(v, str) and v in INVALID for v in r.values), axis=1)]
        df_to_sheet(wb, name, df, first=first)
        first = False
        print(f'{name:22s} <- {csv} ({len(df)} rows)')
    paired = pd.read_csv(CSV + 'results_mosaic400_paired.csv')
    ws = wb['S10b_mosaic_stats']
    ws.append([])
    ws.append(['-- paired gap comparison (CPSformer_enh vs each) --'])
    ws.append(list(paired.columns))
    for row in paired.itertuples(index=False):
        ws.append(list(row))
    fusion_fp = CSV + 'results_fusion_mutation.csv'
    fusion = pd.read_csv(fusion_fp) if os.path.exists(fusion_fp) else None
    if fusion is not None and not fusion.config.str.startswith('CPSv1').any()             and not (fusion.config == 'UNI2+CPSv1').any():
        df_to_sheet(wb, 'S9_fusion', fusion)
        print(f'{"S9_fusion":22s} <- results_fusion_mutation.csv ({len(fusion)} rows)')
    else:                                              # not yet re-run with the evaluated checkpoint
        src = v4['S9_fusion']
        ws = wb.create_sheet()
        ws.title = 'S9_fusion'
        for row in src.iter_rows(values_only=True):
            ws.append(list(row))
        style_sheet(ws, src.max_column)
        print(f'{"S9_fusion":22s} <- v4 carried over ({src.max_row} rows) - STALE, re-run fusion_test.py')
    # S16 drug: clean protocol (drug_clean_benchmark.py)
    ddir = CSV + 'drug_clean'
    files = sorted(x for x in os.listdir(ddir) if x.endswith('_drug_mean.csv'))
    drug = pd.concat([pd.read_csv(os.path.join(ddir, f)) for f in files], ignore_index=True)
    drug = drug[drug.Model.isin(['UNI2', 'GigaPATH', 'CONCH', 'CHIEF', 'ResNet50', 'CPSformer_v2'])]
    drug = drug.rename(columns={'Model': 'model', 'aggregation': 'pooling'})[
        ['model', 'drug', 'mean_scc', 'std_scc', 'n_samples', 'n_folds', 'pooling']]
    df_to_sheet(wb, 'S16_drug', drug)
    print(f'{"S16_drug":22s} <- drug_clean/*_drug_mean ({len(drug)} rows; mean SCC '
          f'{drug.groupby("model").mean_scc.mean().round(3).to_dict()})')
    # S17–S17d: clean MSI benchmark
    if os.path.exists(MSI + 'A_folds.csv'):
        folds = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(MSI + '*_folds.csv'))], ignore_index=True)
        oof = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(MSI + '*_oof.csv'))], ignore_index=True)
        df_to_sheet(wb, 'S17_msi_folds', folds)
        print(f'{"S17_msi_folds":22s} <- msi_clean/*_folds ({len(folds)} rows)')
        df_to_sheet(wb, 'S17b_msi_oof', oof)
        print(f'{"S17b_msi_oof":22s} <- msi_clean/*_oof ({len(oof)} rows)')
        sup = [pd.read_csv(f) for f in sorted(glob.glob(MSI + 'B2_*_mismatch.csv'))]
        if os.path.exists(MSI + 'summary.csv'):
            df_to_sheet(wb, 'S17c_msi_summary', pd.read_csv(MSI + 'summary.csv'))
            print(f'{"S17c_msi_summary":22s} <- msi_clean/summary')
        if sup:
            sup = pd.concat(sup, ignore_index=True)
            df_to_sheet(wb, 'S17d_msi_supervised', sup)
            print(f'{"S17d_msi_supervised":22s} <- msi_clean/B2_*_mismatch ({len(sup)} rows)')
    if os.path.exists(CSV + 'clinical_summary.csv'):
        df_to_sheet(wb, 'S18_clinical_summary', pd.read_csv(CSV + 'clinical_summary.csv'))
        print(f'{"S18_clinical_summary":22s} <- clinical_summary.csv')
    wb.save(OUT)
    print('saved', OUT, '| sheets:', len(wb.sheetnames))


if __name__ == '__main__':
    main()

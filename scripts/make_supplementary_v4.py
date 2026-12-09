"""make_supplementary_v4.py — build the v4 supplementary workbook.

v4 (2026-12-09): every sheet rebuilt from CSVs regenerated after the CONCH
loader fix (real CONCH weights; TITAN absent everywhere — its caches were
random-init products and TITAN is a slide-level model, see eval_suite.load_fm).
Clinical sheets (survival / mutation / classification) are rebuilt from the
merged CSVs produced after the features_CONCH library was re-extracted with
the real weights. S13b (taskC-CPTAC) and S15 (stage concordance) are new.
Drug (S9b) is carried from the v3 workbook minus its CONCH/TITAN rows, with
the real-CONCH mean-pooling row appended.

Usage: python make_supplementary_v4.py
"""
import os, glob
import pandas as pd
from openpyxl import load_workbook, Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

V3 = 'E:/cpsFormer/results/CPSformer_revision_supplementary_v3.xlsx'
OUT = 'E:/cpsFormer/results/CPSformer_revision_supplementary_v4.xlsx'
CSV = 'E:/cpsFormer/results/'
INVALID = {'TITAN'}

# sheet name -> csv file (rebuilt)
FROM_CSV = [
    ('S2_task3', 'task3_metrics.csv'),
    ('S3_task5', 'task5_metrics.csv'),
    ('S4_taskB', 'taskB_metrics.csv'),
    ('S5_taskD', 'taskD_metrics.csv'),
    ('S6_paired', 'paired_tests.csv'),
    ('S10_mosaic', 'results_mosaic_400.csv'),
    ('S10b_mosaic_stats', 'results_mosaic400_stats.csv'),
    ('S11_cptac', 'task3_cptac_metrics.csv'),
    ('S12_task6', 'task6_metrics.csv'),
    ('S13_taskC', 'taskC_metrics.csv'),
    ('S13b_taskC_cptac', 'taskC_cptac_metrics.csv'),
    ('S15_stage_concordance', 'results_stage_concordance.csv'),
]
# clinical sheets rebuilt from the post-fix merged CSVs
CLINICAL = [
    ('S7_surv_dss', 'results_survival_threeway_dss.csv'),
    ('S7b_surv_os', 'results_survival_threeway_os.csv'),
    ('S8_mutation', 'results_mutation_merged.csv'),
    ('S14_classify', 'results_classify_merged.csv'),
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
    v3 = load_workbook(V3)
    wb = Workbook()
    first = True
    for name, csv in FROM_CSV + CLINICAL:
        df = pd.read_csv(CSV + csv)
        df = df[~df.apply(lambda r: any(isinstance(v, str) and v in INVALID
                                        for v in r.values), axis=1)]
        df_to_sheet(wb, name, df, first=first)
        first = False
        print(f'{name:22s} <- {csv} ({len(df)} rows)')
    # append the mosaic paired-comparison rows to S10b
    paired = pd.read_csv(CSV + 'results_mosaic400_paired.csv')
    ws = wb['S10b_mosaic_stats']
    ws.append([])
    ws.append(['-- paired gap comparison (CPSformer_enh vs each) --'])
    ws.append(list(paired.columns))
    for row in paired.itertuples(index=False):
        ws.append(list(row))
    # S9 fusion carried from v3 (UNI2 + CPSformer only — no CONCH involvement)
    src = v3['S9_fusion']
    ws = wb.create_sheet()
    ws.title = 'S9_fusion'
    for row in src.iter_rows(values_only=True):
        ws.append(list(row))
    style_sheet(ws, src.max_column)
    print(f'{"S9_fusion":22s} <- v3 carried over ({src.max_row} rows)')
    # S16 drug: per-drug SCC, both aggregations (attention-pooled MIL is the
    # headline protocol quoted in the text). One row per (model, agg, drug);
    # the TITAN files are random-init products and simply not read.
    drug = []
    for agg in ('abmil', 'mean'):
        for f in sorted(glob.glob(CSV + f'drug_msi/BRCA_drug_{agg}_*.csv')):
            x = pd.read_csv(f)
            x['model'] = (os.path.basename(f)
                          .replace('BRCA_drug_', '').replace('.csv', ''))
            x = x.drop(columns=[c for c in ('Model', 'aggregation', 'Aggregation')
                                if c in x.columns])
            drug.append(x[['model', 'drug', 'mean_scc', 'std_scc',
                           'n_samples', 'n_folds']])
    drug = pd.concat(drug, ignore_index=True)
    df_to_sheet(wb, 'S16_drug', drug)
    print(f'{"S16_drug":22s} <- drug_msi/BRCA_drug_* ({len(drug)} rows; '
          f'mean SCC {drug.groupby("model").mean_scc.mean().round(3).to_dict()})')
    # S17 MSI: per-method AUC. Other models from the 0716revise improved run,
    # CONCH from the post-fix rerun (its row replaced the old random-init one).
    msi = pd.read_csv(CSV + 'drug_msi/msi_improved_results.csv')
    msi = msi[~msi.model.isin(INVALID)]
    msi_new = pd.read_csv(CSV + 'drug_msi/msi_final_results.csv')
    msi_new = msi_new[~msi_new.model.isin(INVALID)].rename(
        columns={'method': 'setting', 'auc': 'auc_mean', 'f1': 'f1_mean',
                 'accuracy': 'acc_mean'})
    msi_new['acc_std'] = msi_new['f1_std'] = float('nan')
    msi_new['n_seeds'], msi_new['n_folds'] = 3, 5
    keep = ['model', 'setting', 'n_total', 'n_msih', 'auc_mean', 'auc_std',
            'acc_mean', 'acc_std', 'f1_mean', 'f1_std', 'n_seeds', 'n_folds']
    msi = pd.concat([msi[[c for c in keep if c in msi.columns]],
                     msi_new[[c for c in keep if c in msi_new.columns]]],
                    ignore_index=True)
    df_to_sheet(wb, 'S17_msi', msi)
    print(f'{"S17_msi":22s} <- drug_msi/msi_* ({len(msi)} rows; best AUC '
          f'{msi.groupby("model").auc_mean.max().round(3).to_dict()})')
    # S17b: the ranked summary quoted in the text. Rebuilt from S17 (best
    # method per model) plus the FM-CPSformer Enhanced run; the historical
    # msi_all_results_complete.csv is NOT used because its CONCH row (0.689)
    # came from the random-init checkpoint.
    best = (msi.groupby('model')
               .apply(lambda g: g.loc[g.auc_mean.idxmax()], include_groups=False)
               .reset_index())
    enh = pd.DataFrame([dict(model='CPSformer (Enhanced; UNI2 cell features)',
                             setting='deep_nn', n_total=450, n_msih=float('nan'),
                             auc_mean=0.8822327102456426, auc_std=0.0386258251788883,
                             acc_mean=float('nan'), acc_std=float('nan'),
                             f1_mean=float('nan'), f1_std=float('nan'),
                             n_seeds=float('nan'), n_folds=5)])
    rank = pd.concat([best, enh], ignore_index=True)
    rank = rank.sort_values('auc_mean', ascending=False).reset_index(drop=True)
    rank.insert(0, 'rank', rank.index + 1)
    rank = rank[['rank', 'model', 'setting', 'n_total', 'auc_mean', 'auc_std']]
    rank = rank.rename(columns={'setting': 'best_method', 'auc_mean': 'auc',
                                'auc_std': 'auc_std', 'n_total': 'n_patients'})
    df_to_sheet(wb, 'S17b_msi_ranked', rank)
    print(f'{"S17b_msi_ranked":22s} <- rebuilt ({len(rank)} rows)')
    wb.save(OUT)
    print('saved', OUT)


if __name__ == '__main__':
    main()

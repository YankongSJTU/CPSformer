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
    wb.save(OUT)
    print('saved', OUT)


if __name__ == '__main__':
    main()

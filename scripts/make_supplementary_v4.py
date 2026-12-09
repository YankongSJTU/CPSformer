"""make_supplementary_v4.py — build the v4 supplementary workbook.

v4 (2026-12-09): all metric sheets rebuilt from the CSVs regenerated after the
CONCH loader fix (real CONCH weights; TITAN absent — its caches were random-init
products and TITAN is a slide-level model, see eval_suite.load_fm). Clinical
sheets carried over from v3 with CONCH/TITAN rows removed (their features
library was extracted with the mis-loaded checkpoint; re-extraction pending).
Adds S13b (taskC-CPTAC) and S15 (stage concordance), previously missing.

Usage: python make_supplementary_v4.py
"""
import pandas as pd
from openpyxl import load_workbook, Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

V3 = 'E:/cpsFormer/results/CPSformer_revision_supplementary_v3.xlsx'
OUT = 'E:/cpsFormer/results/CPSformer_revision_supplementary_v4.xlsx'
CSV = 'E:/cpsFormer/results/'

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
# sheets carried over from v3, CONCH/TITAN rows removed
# (features library extracted with a mis-loaded checkpoint; pending re-extraction)
PRESERVE = ['S7_surv_dss', 'S7b_surv_os', 'S8_mutation', 'S9_fusion',
            'S14_classify']
DROP_MODELS = {'CONCH', 'TITAN'}
NOTE = ('NOTE: CONCH/TITAN rows removed 2026-12-09 — their feature library was '
        'extracted with a mis-loaded (random-weight) checkpoint; re-extraction pending.')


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


def copy_sheet_filtered(src_ws, wb, first=False):
    """Copy a sheet, dropping rows whose any cell is a dropped model name."""
    ws = wb.active if first else wb.create_sheet()
    ws.title = src_ws.title
    dropped = 0
    for row in src_ws.iter_rows():
        vals = [c.value for c in row]
        if any(isinstance(v, str) and v in DROP_MODELS for v in vals):
            dropped += 1
            continue
        ws.append(vals)
    ws.append([])
    ws.append([NOTE])
    style_sheet(ws, src_ws.max_column)
    return dropped


def main():
    v3 = load_workbook(V3)
    wb = Workbook()
    first = True
    for name, csv in FROM_CSV:
        df = pd.read_csv(CSV + csv)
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
    for name in PRESERVE:
        dropped = copy_sheet_filtered(v3[name], wb)
        print(f'{name:22s} <- v3 carried over ({v3[name].max_row} rows, '
              f'{dropped} CONCH/TITAN rows dropped)')
    wb.save(OUT)
    print('saved', OUT)


if __name__ == '__main__':
    main()

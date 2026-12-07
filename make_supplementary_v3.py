"""make_supplementary_v3.py — build the v3 supplementary workbook.

Metric sheets are rebuilt from the canonical CSVs (regenerated 12-05 with
CPSformer_enh included in every task); clinical sheets that the Enhanced
backbone did not participate in (S7 survival, S8 mutation, S9 fusion,
S14 classification) are carried over unchanged from the v2 workbook.
Mosaic S10 is replaced by the 400-anchor run (370 valid anchors), with the
new stats/paired summary as S10b.

Usage: python make_supplementary_v3.py
"""
import pandas as pd
from openpyxl import load_workbook, Workbook
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter

import sys
# usage: make_supplementary_v3.py [csv_dir] [v2_workbook] [out_workbook]
CSV = sys.argv[1] if len(sys.argv) > 1 else '.'
V2 = sys.argv[2] if len(sys.argv) > 2 else 'CPSformer_revision_supplementary_v2.xlsx'
OUT = sys.argv[3] if len(sys.argv) > 3 else 'CPSformer_revision_supplementary_v3.xlsx'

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
]
# sheets carried over from v2 (no Enhanced participation)
PRESERVE = ['S7_surv_dss', 'S7b_surv_os', 'S8_mutation', 'S9_fusion',
            'S14_classify']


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


def copy_sheet(src_ws, wb, first=False):
    ws = wb.active if first else wb.create_sheet()
    ws.title = src_ws.title
    for row in src_ws.iter_rows():
        ws.append([c.value for c in row])
    style_sheet(ws, src_ws.max_column)


def main():
    v2 = load_workbook(V2)
    wb = Workbook()
    first = True
    for name, csv in FROM_CSV:
        df = pd.read_csv(CSV + csv)
        df_to_sheet(wb, name, df, first=first)
        first = False
        print(f'{name:18s} <- {csv} ({len(df)} rows)')
    # append the mosaic paired-comparison rows to S10b
    paired = pd.read_csv(CSV + 'results_mosaic400_paired.csv')
    ws = wb['S10b_mosaic_stats']
    ws.append([])
    ws.append(['-- paired gap comparison (CPSformer_enh vs each) --'])
    ws.append(list(paired.columns))
    for row in paired.itertuples(index=False):
        ws.append(list(row))
    for name in PRESERVE:
        copy_sheet(v2[name], wb)
        print(f'{name:18s} <- v2 carried over ({v2[name].max_row} rows)')
    wb.save(OUT)
    print('saved', OUT)


if __name__ == '__main__':
    main()

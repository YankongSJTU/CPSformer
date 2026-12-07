#!/bin/bash
# 5_stress_tests.sh — stress metrics + the mosaic (population-motif) protocol
set -e
PY=${PY:-python}
CUDA_VISIBLE_DEVICES=${GPU:-0} $PY mosaic_test.py
$PY metrics_suite.py
$PY make_figures.py
$PY make_fig4_mosaic.py

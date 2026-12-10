#!/bin/bash
# 4_run_downstream.sh — clinical benchmarks (CPU unless noted)
set -e
PY=${PY:-python}
$PY survival_threeway.py --endpoint dss
$PY survival_threeway.py --endpoint os --surv_dir ../newcellformer/survival_dss
$PY mutation_canonical.py --cpu --shard 0/4
$PY mutation_canonical.py --cpu --shard 1/4
$PY mutation_canonical.py --cpu --shard 2/4
$PY mutation_canonical.py --cpu --shard 3/4
$PY fusion_test.py
$PY classify_crossmodel.py
# leak-free clinical benchmarks for the re-audited tasks (2026-12): drug response and MSI-H
$PY drug_clean_benchmark.py
CUDA_VISIBLE_DEVICES=${GPU:-0} $PY msi_clean_benchmark.py --part A
CUDA_VISIBLE_DEVICES=${GPU:-0} $PY msi_clean_benchmark.py --part B1
CUDA_VISIBLE_DEVICES=${GPU:-0} $PY msi_clean_benchmark.py --part B2 --variant e3_skip
$PY msi_clean_benchmark.py --part summary

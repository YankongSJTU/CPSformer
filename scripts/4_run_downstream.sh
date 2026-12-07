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
# MSI task: see experiments/downstream_msi_final.py (0716revise)

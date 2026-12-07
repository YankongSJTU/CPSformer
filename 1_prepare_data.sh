#!/bin/bash
# 1_prepare_data.sh — WSI -> regions -> nuclei -> training pkl
# Uses the ORIGINAL project's builders; see ../prepare_data.py and CreatDatasets.py
set -e
PY=${PY:-python}
$PY prepare_data.py --wsi_dir $WSI_DIR --out_dir ./data --patch_size 1000 --cell_crop 56
# positive control: verify the H&E segmenter (must reproduce ~0.14 mask coverage)
$PY - <<'PYEOF'
from nucseg_modules.nucseg_deeplabv3 import run_deeplabv3_seg
import cv2, tempfile, numpy as np
w = tempfile.mkdtemp(); cv2.imwrite(w+'/t.png', cv2.imread('tests/sample_tcga_patch.png'))
m = run_deeplabv3_seg([w+'/t.png'], w, 0)['t']
cov = (m > 1).mean()
assert cov < 0.30, f'segmentation checkpoint looks wrong (coverage {cov:.2f} ~ 1.0 means IHC weights); use HENUC1000'
print(f'segmentation OK (coverage {cov:.3f})')
PYEOF

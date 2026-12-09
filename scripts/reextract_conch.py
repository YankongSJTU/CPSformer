#!/usr/bin/env python3
"""reextract_conch.py — rebuild features_CONCH with the REAL CONCH weights.

The May-2026 library was extracted through base.py's broken loader (bare timm
ViT + strict=False matched 0 weights → random init). This script re-extracts
every image listed in the existing per-cohort CSVs, preserving the schema
(features 0..511, samplename, imgname) so all downstream joins keep working.

Protocol is base.py's, unchanged (comparability with the UNI2/ResNet50/CHIEF
libraries): BGR->RGB, /255, ImageNet 0.485/0.229 normalization, non-overlapping
224-px tiles, per-tile L2 -> mean -> L2. Only the model weights differ
(official conch package, vision tower, unprojected 512-d embeddings).

Usage: CUDA_VISIBLE_DEVICES=0 ../python_wrapper.sh reextract_conch.py \
           --cohorts BLCA,BRCA --out features_CONCH_real
"""
import argparse, os, sys, types

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import cv2

SRC_DIR = '/export/home/kongyan/project/newcellformer/features_CONCH'
IMG_ROOT = '/export/home/kongyan/project/cellformer/data'

# transformers is only needed by conch's text-tokenizer import chain; the
# vision tower never uses it — stub it so the pipeline env can import conch.
sys.modules.setdefault('transformers', types.SimpleNamespace(
    PreTrainedTokenizerFast=object))
sys.path.insert(0, '/export/home/kongyan/software/CONCH')


def load_real_conch(device):
    from conch.open_clip_custom import create_model_from_pretrained
    m, _ = create_model_from_pretrained(
        'conch_ViT-B-16',
        checkpoint_path='/export/home/kongyan/software/CONCH/checkpoints/pytorch_model.bin')
    return m.to(device).eval()


def extract_image(model, img_path, mean, std, device):
    """base.py protocol: 224 tiles, per-tile L2, mean, L2. Returns 512-d or None."""
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    ps = 224
    t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    crops = []
    for i in range(0, h - ps + 1, ps):
        for j in range(0, w - ps + 1, ps):
            crops.append((t[:, :, i:i + ps, j:j + ps] - mean) / std)
    x = torch.cat(crops, 0)                      # (n_tiles, 3, 224, 224)
    with torch.no_grad():
        f = model.encode_image(x, proj_contrast=False, normalize=False).float()
    f = F.normalize(f, p=2, dim=1)
    return F.normalize(f.mean(0), dim=0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohorts', required=True, help='comma list, e.g. BLCA,BRCA')
    ap.add_argument('--src', default=SRC_DIR)
    ap.add_argument('--out', default='/export/home/kongyan/project/newcellformer/features_CONCH_real')
    args = ap.parse_args()

    device = torch.device('cuda')
    model = load_real_conch(device)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
    os.makedirs(args.out, exist_ok=True)

    for c in args.cohorts.split(','):
        out_csv = os.path.join(args.out, f'{c}.fm_feature.csv')
        src_csv = os.path.join(args.src, f'{c}.fm_feature.csv')
        if os.path.exists(out_csv):
            print(f'{c}: already done, skip', flush=True)
            continue
        df = pd.read_csv(src_csv, usecols=['samplename', 'imgname'])
        img_dir = os.path.join(IMG_ROOT, f'data{c}', 'image')
        feats, names, samples, missing = [], [], [], 0
        for k, r in enumerate(df.itertuples(index=False)):
            p = os.path.join(img_dir, r.imgname)
            f = extract_image(model, p, mean, std, device) if os.path.exists(p) else None
            if f is None:
                missing += 1
                continue
            feats.append(f)
            names.append(r.imgname)
            samples.append(r.samplename)
            if (k + 1) % 2000 == 0:
                print(f'{c}: {k+1}/{len(df)} ({missing} missing)', flush=True)
        out = pd.DataFrame(np.stack(feats),
                           columns=[str(i) for i in range(len(feats[0]))])
        out['samplename'] = samples
        out['imgname'] = names
        out.to_csv(out_csv, index=False)
        print(f'{c}: saved {len(out)} rows ({missing} missing imgs) -> {out_csv}',
              flush=True)
    print('ALL_COHORTS_DONE', flush=True)


if __name__ == '__main__':
    main()

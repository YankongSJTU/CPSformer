#!/usr/bin/env python3
"""
extract_cps_clinical.py — region embeddings of the evaluated CPSformer checkpoint
for the clinical benchmark libraries.

Why this script exists
----------------------
The libraries ``features_cpsformer`` (v1, 2026-05-13) and ``features_cpsformer_v2``
(2026-05-22) were extracted with the legacy ``MILCellModelmerge`` loader.  They are
not the features of the re-trained ``full_v2`` model that every stress test and the
mosaic protocol of the paper evaluate, so the clinical rows labelled "CPSformer" did
not describe the paper's model.  This script rebuilds the library from the checkpoint
that is actually evaluated.

Protocol
--------
regions   — the region list (imgname) is taken from a reference library
            (default ``features_UNI2``: 50 regions per patient, 22 cohorts), so
            every encoder is compared on the same regions.
cells     — training-consistent nuclear pipeline (prepare_data.py): DeepLabv3 mask
            -> threshold -> Euclidean distance transform -> peak_local_max
            (min_distance=11) -> 56-px crops around the peaks; regions with fewer
            than --min_cells nuclei are skipped (as in training); more than
            --max_cells nuclei are subsampled deterministically (per-region seed).
features  — evaluation-consistent (eval_suite.cps_feat): /255 + ImageNet
            normalisation, raw pixel coordinates, L2-normalised 1024-d embedding.

Output: ``{out_dir}/{COHORT}.cps_feature.csv`` with the schema of the other
libraries (columns 0..1023, samplename, imgname) and a sidecar
``{COHORT}.cps_ncells.csv`` (imgname, n_cells, status).  The cell count is kept out
of the feature file because the downstream loaders treat every non-ID column as a
feature.  Progress is checkpointed every --save_every batches (``*.partial`` +
sidecar), so an interrupted cohort resumes where it stopped.

Usage (set the GPU in the shell — CUDA_VISIBLE_DEVICES must precede Python):
  CUDA_VISIBLE_DEVICES=1 ../python_wrapper.sh extract_cps_clinical.py --cohorts COAD,READ
  CUDA_VISIBLE_DEVICES=1 ../python_wrapper.sh extract_cps_clinical.py            # all cohorts
"""

import os
import sys
import time
import argparse
import multiprocessing as mp

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.feature import peak_local_max

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    from models import MILCellModelV2
except ImportError:                                   # server layout: revision/models_v2.py
    from models_v2 import MILCellModelV2

NEW = '/export/home/kongyan/project/newcellformer'
IMG_ROOT = '/export/home/kongyan/project/cellformer/data'
IMEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
ISTD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
ALL_COHORTS = ['BLCA', 'BRCA', 'CESC', 'COAD', 'DLBC', 'ESCA', 'GBM', 'HNSC', 'KIRC', 'KIRP',
               'LGG', 'LIHC', 'LUAD', 'LUSC', 'OV', 'PAAD', 'PRAD', 'READ', 'STAD', 'THCA',
               'THYM', 'UCEC']
# library file name -> image directory name (the UCEC regions live in dataUCEC1)
DATA_DIR = {'UCEC': 'dataUCEC1'}
# cohort -> file stem in the reference library (the UCEC regions are stored as UCEC1)
REF_NAME = {'UCEC': 'UCEC1'}

WORK = {}


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


# ───────────────────────────── CPU side: nuclei ─────────────────────────────

def _init_worker(patch_size, min_cells, max_cells):
    cv2.setNumThreads(1)
    WORK.update(patch_size=patch_size, min_cells=min_cells, max_cells=max_cells)


def extract_cells(task):
    """(row, imgname, image path, mask path) -> (row, patches CHW uint8, pos, n_cells, status)."""
    idx, _, img_path, seg_path = task
    ps, lo, hi = WORK['patch_size'], WORK['min_cells'], WORK['max_cells']
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    mask = cv2.imread(seg_path, cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        return idx, None, None, 0, 'missing_image_or_mask'
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    _, binary = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    distance = ndi.distance_transform_edt(binary)
    coords = peak_local_max(distance, min_distance=11, labels=binary)
    n = len(coords)
    if n < lo:
        return idx, None, None, n, 'few_cells'
    if n > hi:                                        # deterministic subsample
        coords = coords[np.random.RandomState(idx).permutation(n)[:hi]]
        n = hi
    h, w = img.shape[:2]
    r = ps // 2
    patches = np.zeros((n, 3, ps, ps), np.uint8)                 # CHW, as the model expects
    pos = np.zeros((n, 2), np.float32)
    pos[:, 0], pos[:, 1] = coords[:, 1], coords[:, 0]
    y0, x0 = np.maximum(coords[:, 0] - r, 0), np.maximum(coords[:, 1] - r, 0)
    y1, x1 = np.minimum(coords[:, 0] + r, h), np.minimum(coords[:, 1] + r, w)
    inside = (y1 - y0 == ps) & (x1 - x0 == ps)          # vectorised gather for the bulk
    if inside.any():
        yy = y0[inside, None, None] + np.arange(ps)[None, :, None]
        xx = x0[inside, None, None] + np.arange(ps)[None, None, :]
        patches[inside] = img[yy, xx].transpose(0, 3, 1, 2)
    for i in np.where(~inside)[0]:                      # border cells: reflect-pad (as in training)
        crop = img[y0[i]:y1[i], x0[i]:x1[i]]
        crop = cv2.copyMakeBorder(crop, 0, ps - crop.shape[0], 0, ps - crop.shape[1],
                                  cv2.BORDER_REFLECT)
        patches[i] = crop.transpose(2, 0, 1)
    return idx, patches, pos, n, 'ok'


# ───────────────────────────── GPU side: embedding ─────────────────────────────

def load_model(ckpt, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    m = MILCellModelV2(num_classes=ck.get('num_classes', 22), distilled_path=None,
                       **ck.get('config', {}).get('preset', {})).to(device)
    m.load_state_dict(ck['model_state_dict'], strict=True)
    m.eval()
    return m


class _FixedFeatures(torch.nn.Module):
    """Stand-in for the frozen cell encoder: returns precomputed features."""

    def __init__(self, feats):
        super().__init__()
        self.feats = feats

    def forward(self, x):
        return self.feats


def encode_cells(enc, crops, device, chunk=1024):
    """Valid cell crops (uint8, on the GPU) -> encoder features.  Every chunk has the
    same size (zero padded) so cuDNN does not re-tune for each new shape."""
    pad = (-len(crops)) % chunk
    if pad:
        crops = torch.cat([crops, crops.new_zeros((pad,) + tuple(crops.shape[1:]))])
    t = crops.float() / 255.0
    t = (t - IMEAN.to(device)) / ISTD.to(device)
    return torch.cat([enc(t[s:s + chunk]) for s in range(0, len(t), chunk)])[:len(crops) - pad]


def embed(model, items, device, max_nodes=16384, seed=0):
    """items: list of (patches uint8 [n,3,56,56], pos float32 [n,2]) -> [B, out_dim].

    The cell encoder runs once per valid cell, in fixed-size chunks; the rest of the
    model is its untouched forward.  The sparse-attention pooling mask is re-sampled
    at every forward, including at eval time, so the RNG is seeded per call."""
    torch.manual_seed(seed)
    enc, d_enc = model.cell_encoder, model.embedding.in_features
    out = np.zeros((len(items), model.mlp[-1].out_features), np.float32)
    order = np.argsort([len(p) for p, _ in items])
    i = 0
    while i < len(order):
        j, nmax = i, 0
        while j < len(order):                         # group regions by padded size
            n = len(items[order[j]][0])
            if j > i and (j - i + 1) * max(nmax, n) > max_nodes:
                break
            nmax = max(nmax, n)
            j += 1
        idxs = order[i:j]
        N = max(len(items[k][0]) for k in idxs)
        B = len(idxs)
        x = np.zeros((B, N, 3, 56, 56), np.uint8)
        p = np.zeros((B, N, 2), np.float32)
        m = np.zeros((B, N), bool)
        for b, k in enumerate(idxs):
            pat, pos = items[k]
            x[b, :len(pat)] = pat
            p[b, :len(pos)] = pos
            m[b, :len(pos)] = True
        xu = torch.from_numpy(x).to(device)
        mk = torch.from_numpy(m).to(device)
        valid = mk.reshape(-1)
        feats = torch.zeros((valid.numel(), d_enc), device=device)
        feats[valid] = encode_cells(enc, xu.reshape(-1, 3, 56, 56)[valid], device)
        model.cell_encoder = _FixedFeatures(feats)
        with torch.no_grad():
            f, _, _ = model(xu, torch.from_numpy(p).to(device), mk)
        f = F.normalize(f.float(), p=2, dim=1).cpu().numpy()
        for b, k in enumerate(idxs):
            out[k] = f[b]
        i = j
    model.cell_encoder = enc
    return out


def checkpoint(out_csv, side, ref, feats, done, final=False):
    names = [n for n in ref.imgname if n in feats]
    arr = np.stack([feats[n] for n in names]) if names else np.zeros((0, 1024), np.float32)
    df = pd.DataFrame(arr, columns=[str(i) for i in range(arr.shape[1])])
    df.insert(0, 'samplename', [n[:12] for n in names])
    df['imgname'] = names
    df.to_csv(out_csv if final else out_csv + '.partial', index=False, float_format='%.6g')
    pd.DataFrame([(n, int(done[n][0]), done[n][1]) for n in ref.imgname if n in done],
                 columns=['imgname', 'n_cells', 'status']).to_csv(side, index=False)


def run_cohort(opt, model, device, cohort, pool):
    ref = pd.read_csv(os.path.join(opt.ref_dir, f'{REF_NAME.get(cohort, cohort)}.fm_feature.csv'),
                      usecols=['samplename', 'imgname'])
    ddir = DATA_DIR.get(cohort, f'data{cohort}')
    img_dir, seg_dir = (os.path.join(IMG_ROOT, ddir, s) for s in ('image', 'segment'))
    out_csv = os.path.join(opt.out_dir, f'{cohort}.cps_feature.csv')
    side = os.path.join(opt.out_dir, f'{cohort}.cps_ncells.csv')
    if os.path.exists(out_csv) and not opt.overwrite:
        log(f'[{cohort}] {out_csv} exists, skipping')
        return
    masks = set(os.listdir(seg_dir))
    done, feats = {}, {}
    if os.path.exists(side) and os.path.exists(out_csv + '.partial') and not opt.overwrite:
        s = pd.read_csv(side)
        done = {n: (int(c), st) for n, c, st in zip(s.imgname, s.n_cells, s.status)}
        part = pd.read_csv(out_csv + '.partial')
        feats = dict(zip(part.imgname, part.drop(columns=['samplename', 'imgname']).values.astype(np.float32)))
        done = {n: v for n, v in done.items() if n in feats or v[1] != 'ok'}
    todo = [i for i, n in enumerate(ref.imgname) if n not in done]
    log(f'[{cohort}] {len(ref)} regions, {len(todo)} to do')

    def submit(s0):
        tasks = []
        for i in todo[s0:s0 + opt.batch]:
            name = ref.imgname.iat[i]
            base = os.path.splitext(name)[0]
            seg = base + '.png' if base + '.png' in masks else base + '.jpg'
            tasks.append((i, name, os.path.join(img_dir, name), os.path.join(seg_dir, seg)))
        return pool.map_async(extract_cells, tasks, chunksize=max(1, len(tasks) // (opt.workers * 2)))

    t0, ndone = time.time(), 0
    pending = submit(0) if todo else None                  # CPU side runs one batch ahead
    for s in range(0, len(todo), opt.batch):
        nxt = submit(s + opt.batch) if s + opt.batch < len(todo) else None
        res = pending.get()
        pending = nxt
        good = [(k, pat, pos) for k, pat, pos, n, st in res if st == 'ok']
        items_n = {ref.imgname.iat[k]: pat for k, pat, pos, n, st in res if st == 'ok'}
        if good:
            emb = embed(model, [(p, q) for _, p, q in good], device, seed=10_000 + s)
            for (k, _, _), v in zip(good, emb):
                if np.isfinite(v).all():
                    feats[ref.imgname.iat[k]] = v
                else:          # all keys of a pooling query dropped by the retention mask
                    done[ref.imgname.iat[k]] = (len(items_n[ref.imgname.iat[k]]), 'nan_embedding')
        for k, _, _, n, st in res:
            if ref.imgname.iat[k] not in done:
                done[ref.imgname.iat[k]] = (n, st)
        ndone += len(res)
        last = s + opt.batch >= len(todo)
        if ndone // opt.batch % opt.save_every == 0 or last:
            checkpoint(out_csv, side, ref, feats, done, final=last)
            log(f'[{cohort}] {ndone}/{len(todo)} in {time.time() - t0:,.0f}s '
                f'({ndone / max(time.time() - t0, 1e-6):.1f} regions/s); '
                f'embedded {len(feats)}/{len(ref)}')
    if os.path.exists(out_csv + '.partial'):
        os.remove(out_csv + '.partial')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohorts', default='all',
                    help="comma-separated list or 'all' (COAD, READ, BRCA first, then the rest)")
    ap.add_argument('--ckpt', default=os.path.join(HERE, 'checkpoints_revision', 'full_v2', 'best_model.pth'))
    ap.add_argument('--out_dir', default=f'{NEW}/features_cpsformer_v2')
    ap.add_argument('--ref_dir', default=f'{NEW}/features_UNI2')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--batch', type=int, default=128, help='regions per CPU/GPU hand-off')
    ap.add_argument('--save_every', type=int, default=32, help='checkpoint the CSV every N batches')
    ap.add_argument('--max_cells', type=int, default=2500)
    ap.add_argument('--min_cells', type=int, default=20)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--overwrite_partial', action='store_true')
    opt = ap.parse_args()
    if opt.cohorts == 'all':
        cohorts = ['COAD', 'READ', 'BRCA'] + [c for c in ALL_COHORTS if c not in ('COAD', 'READ', 'BRCA')]
    else:
        cohorts = [c.strip().upper() for c in opt.cohorts.split(',')]
    os.makedirs(opt.out_dir, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    # fork the CPU pool before CUDA is touched in the parent
    ctx = mp.get_context('fork')
    pool = ctx.Pool(opt.workers, initializer=_init_worker, initargs=(56, opt.min_cells, opt.max_cells))
    device = torch.device('cuda')
    model = load_model(opt.ckpt, device)
    log(f'checkpoint {opt.ckpt} loaded strictly; device={device}; workers={opt.workers}; cohorts={cohorts}')
    for c in cohorts:
        run_cohort(opt, model, device, c, pool)
    pool.close()
    pool.join()
    log('EXTRACT_DONE')


if __name__ == '__main__':
    main()

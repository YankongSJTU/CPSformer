#!/usr/bin/env python3
"""
extract_enh_clinical.py — single-pass UNI2-hosted clinical feature extraction
for all five UNI2 cell-crop representations simultaneously:

  1. CPSformer_E           : full 6.8M GAT-Transformer, joint SAC + 0.8 L_cls
  2. CPSformer_E_app_only  : 3.4M Mean+MLP (no coords/graph), joint SAC + 0.8 L_cls
  3. CPSformer_E_pure_sac  : 3.4M Mean+MLP, pure self-supervised SAC (delta=0, zero labels)
  4. CPSformer_E_no_cls    : full 6.8M GAT-Transformer, pure SAC (delta=0, zero labels)
  5. cellmean_uni2         : untrained L2-normalised mean of UNI2 cell-crop features (1536-d)

Why single-pass
---------------
Frozen UNI2-h (ViT-Giant/14) accounts for >98% of the compute; running all four
downstream cell-set encoders plus untrained cell-mean pooling on the same
[n_cells, 1536] UNI2 embeddings adds <2% overhead and avoids writing terabytes
of intermediate cell-feature caches to disk.

Preprocessing matches extract_uni2_cellfeats.py and eval_suite.py exactly:
  DeepLabv3 mask -> binary -> Euclidean distance transform -> peak_local_max
  (min_distance=11) -> 56x56 RGB crops -> /255 -> bilinear resize to 224x224
  -> ImageNet normalisation -> UNI2-h fp16 autocast -> L2-normalised embeddings.

Outputs: ``{out_root}_{model}/{COHORT}.cps_feature.csv`` with the canonical
downstream schema (samplename, 0..D-1, imgname), plus ``{COHORT}.ncells.csv``
in the primary directory.  Checkpointed every --save_every batches for safe
resume across restarts.

Usage:
  CUDA_VISIBLE_DEVICES=0 ../python_wrapper.sh extract_enh_clinical.py \
      --cohorts COAD,READ,BRCA --max_cells 100 --uni2_batch 128 --workers 8
"""
import argparse
import multiprocessing as mp
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.feature import peak_local_max

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
try:
    from models import MILCellModelV2
except ImportError:
    from models_v2 import MILCellModelV2

NEW = os.environ.get('CPS_FEATURE_ROOT', '/export/home/kongyan/project/newcellformer')
IMG_ROOT = os.environ.get('CPS_IMG_ROOT', '/export/home/kongyan/project/cellformer/data')
UNI2_CKPT = os.environ.get('CPS_UNI2_CKPT',
                           '/export/home/kongyan/software/UNI2/checkpoints/pytorch_model.bin')

IMEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
ISTD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

ALL_COHORTS = [
    'COAD', 'READ', 'BRCA',
    'BLCA', 'CESC', 'DLBC', 'ESCA', 'GBM', 'HNSC', 'KIRC', 'KIRP',
    'LGG', 'LIHC', 'LUAD', 'LUSC', 'OV', 'PAAD', 'PRAD', 'STAD',
    'THCA', 'THYM', 'UCEC',
]
DATA_DIR = {'UCEC': 'dataUCEC1'}
REF_NAME = {'UCEC': 'UCEC1'}

DEFAULT_MODELS = [
    ('cpsformer_enh',          'checkpoints_revision/full_v2_enh/best_model.pth'),
    ('cpsformer_enh_app_only', 'checkpoints_revision_bneval/enh_app_only/last_model.pth'),
    ('cpsformer_enh_pure_sac', 'checkpoints_revision_bneval/enh_app_only_no_cls/last_model.pth'),
    ('cpsformer_enh_no_cls',   'checkpoints_revision_bneval/enh_no_cls/last_model.pth'),
]

WORK = {}


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


# ───────────────────────────── CPU side: nuclei ─────────────────────────────

def _init_worker(patch_size, min_cells, max_cells):
    cv2.setNumThreads(1)
    WORK.update(patch_size=patch_size, min_cells=min_cells, max_cells=max_cells)


def extract_cells(task):
    """(row, imgname, image path, mask path) -> (row, patches CHW uint8, pos, n_raw, n_used, status)."""
    idx, _, img_path, seg_path = task
    ps, lo, hi = WORK['patch_size'], WORK['min_cells'], WORK['max_cells']
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    mask = cv2.imread(seg_path, cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        return idx, None, None, 0, 0, 'missing_image_or_mask'
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    _, binary = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    distance = ndi.distance_transform_edt(binary)
    coords = peak_local_max(distance, min_distance=11, labels=binary)
    n_raw = len(coords)
    if n_raw < lo:
        return idx, None, None, n_raw, 0, 'few_cells'
    n = n_raw
    if n > hi:
        coords = coords[np.random.RandomState(idx).permutation(n)[:hi]]
        n = hi
    h, w = img.shape[:2]
    r = ps // 2
    patches = np.zeros((n, 3, ps, ps), np.uint8)
    pos = np.zeros((n, 2), np.float32)
    pos[:, 0], pos[:, 1] = coords[:, 1], coords[:, 0]
    y0, x0 = np.maximum(coords[:, 0] - r, 0), np.maximum(coords[:, 1] - r, 0)
    y1, x1 = np.minimum(coords[:, 0] + r, h), np.minimum(coords[:, 1] + r, w)
    inside = (y1 - y0 == ps) & (x1 - x0 == ps)
    if inside.any():
        yy = y0[inside, None, None] + np.arange(ps)[None, :, None]
        xx = x0[inside, None, None] + np.arange(ps)[None, None, :]
        patches[inside] = img[yy, xx].transpose(0, 3, 1, 2)
    for i in np.where(~inside)[0]:
        crop = img[y0[i]:y1[i], x0[i]:x1[i]]
        crop = cv2.copyMakeBorder(crop, 0, ps - crop.shape[0], 0, ps - crop.shape[1],
                                  cv2.BORDER_REFLECT)
        patches[i] = crop.transpose(2, 0, 1)
    return idx, patches, pos, n_raw, n, 'ok'


# ───────────────────────────── GPU side: UNI2 + heads ─────────────────────────────

def load_uni2(device):
    kw = dict(model_name='vit_giant_patch14_224', img_size=224, patch_size=14,
              depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
              mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
              mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
              reg_tokens=8, dynamic_img_size=True)
    m = timm.create_model(**kw)
    m.load_state_dict(torch.load(UNI2_CKPT, map_location='cpu', weights_only=False), strict=True)
    return m.to(device).eval()


def load_enh_head(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ck['model_state_dict']
    preset = dict(ck.get('preset', {}))
    if not preset:
        if any(k.startswith('mlp_mean') for k in sd):
            preset = dict(graph_mode='none', set_encoder='mean', use_pos=False)
        elif not any(k.startswith('gat_layers') for k in sd):
            preset = dict(graph_mode='none', set_encoder='transformer', use_pos=True)
    m = MILCellModelV2(
        num_classes=ck.get('num_classes', 22),
        distilled_path=None,
        node_input='uni2_cached',
        **preset,
    ).to(device)
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


def encode_crops_uni2(uni2, crops_list, device, mean, std, batch_size=128):
    """Concatenate cell crops across a batch of regions, encode once with UNI2-h
    in fixed-size fp16 chunks (resizing per chunk to bound VRAM), and return a
    list of [n_i, 1536] fp32 GPU tensors."""
    counts = [len(c) for c in crops_list]
    total = sum(counts)
    if total == 0:
        return []
    all_crops = np.concatenate(crops_list, axis=0)            # [total, 3, 56, 56] uint8
    feats = torch.empty((total, 1536), dtype=torch.float32, device=device)
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
        for s in range(0, total, batch_size):
            e = min(s + batch_size, total)
            x = torch.from_numpy(all_crops[s:e]).to(device, non_blocking=True).float() / 255.0
            x = F.interpolate(x, (224, 224), mode='bilinear', align_corners=False)
            x = (x - mean) / std
            feats[s:e] = uni2(x).float()
    return list(torch.split(feats, counts, dim=0))


def embed_batch(uni2, heads, items, device, mean, std, uni2_batch=128,
                max_nodes=8192, seed=0):
    """items: list of (patches [n,3,56,56] uint8, pos [n,2] float32).
    Returns dict {model_key: np.ndarray [len(items), D]}."""
    B_all = len(items)
    cell_feats_list = encode_crops_uni2(
        uni2, [p for p, _ in items], device, mean, std, batch_size=uni2_batch)

    out = {k: np.zeros((B_all, 1024), np.float32) for k in heads}
    out['cellmean_uni2'] = np.zeros((B_all, 1536), np.float32)

    # Parameter-free untrained cell-mean baseline (1536-d)
    for k, cf in enumerate(cell_feats_list):
        out['cellmean_uni2'][k] = F.normalize(cf.mean(0), p=2, dim=0).cpu().numpy()

    # Group regions by cell count to minimise padding for graph/transformer heads
    order = np.argsort([len(cf) for cf in cell_feats_list])
    i = 0
    while i < len(order):
        j, nmax = i, 0
        while j < len(order):
            n = len(cell_feats_list[order[j]])
            if j > i and (j - i + 1) * max(nmax, n) > max_nodes:
                break
            nmax = max(nmax, n)
            j += 1
        idxs = order[i:j]
        N = max(len(cell_feats_list[k]) for k in idxs)
        B = len(idxs)
        x_pad = torch.zeros((B, N, 1536), dtype=torch.float32, device=device)
        p_pad = torch.zeros((B, N, 2), dtype=torch.float32, device=device)
        m_pad = torch.zeros((B, N), dtype=torch.bool, device=device)
        for b, k in enumerate(idxs):
            cf = cell_feats_list[k]
            n = len(cf)
            x_pad[b, :n] = cf
            p_pad[b, :n] = torch.from_numpy(items[k][1]).to(device)
            m_pad[b, :n] = True

        for h_idx, (mkey, model) in enumerate(heads.items()):
            # Retry up to 3 times if DropConnect masks every key in a sparse region
            for retry in range(3):
                torch.manual_seed(seed + h_idx * 997 + i + retry * 100003)
                with torch.no_grad():
                    f, _, _ = model(x_pad, p_pad, m_pad)
                f = F.normalize(f.float(), p=2, dim=1)
                if torch.isfinite(f).all():
                    break
            f_np = f.cpu().numpy()
            for b, k in enumerate(idxs):
                out[mkey][k] = f_np[b]
        i = j

    return out


# ───────────────────────────── checkpointing & cohort loop ─────────────────────────────

def save_checkpoint(out_dirs, side, ref, feats_by_model, done, cohort, tag='', final=False):
    # Write every model CSV first, and sidecar LAST so resume is atomic
    for mkey, odir in out_dirs.items():
        out_csv = os.path.join(odir, f'{cohort}.cps_feature.csv{tag}')
        fdict = feats_by_model[mkey]
        names = [n for n in ref.imgname if n in fdict]
        dim = 1536 if mkey == 'cellmean_uni2' else 1024
        arr = np.stack([fdict[n] for n in names]) if names else np.zeros((0, dim), np.float32)
        df = pd.DataFrame(arr, columns=[str(i) for i in range(arr.shape[1])])
        df.insert(0, 'samplename', [n[:12] for n in names])
        df['imgname'] = names
        dst = out_csv if final else out_csv + '.partial'
        tmp = dst + '.tmp'
        df.to_csv(tmp, index=False, float_format='%.6g')
        os.replace(tmp, dst)
        if final and os.path.exists(out_csv + '.partial'):
            os.remove(out_csv + '.partial')

    side_tmp = side + '.tmp'
    pd.DataFrame(
        [(n, int(done[n][0]), int(done[n][1]), done[n][2]) for n in ref.imgname if n in done],
        columns=['imgname', 'n_cells_raw', 'n_cells_used', 'status'],
    ).to_csv(side_tmp, index=False)
    os.replace(side_tmp, side)


def run_cohort(opt, uni2, heads, out_dirs, device, mean, std, cohort, pool):
    ref = pd.read_csv(os.path.join(opt.ref_dir, f'{REF_NAME.get(cohort, cohort)}.fm_feature.csv'),
                      usecols=['samplename', 'imgname'])
    n_ref = len(ref)
    if opt.limit > 0:
        ref = ref.iloc[:opt.limit].copy()
    elif opt.row_end > 0:                       # row-range shard (parallel extraction of one cohort)
        ref = ref.iloc[opt.row_start:opt.row_end].copy()
    tag = opt.range_tag(n_ref)                  # '' for a whole-cohort run

    ddir = DATA_DIR.get(cohort, f'data{cohort}')
    img_dir, seg_dir = (os.path.join(IMG_ROOT, ddir, s) for s in ('image', 'segment'))
    primary_dir = out_dirs['cpsformer_enh']
    side = os.path.join(primary_dir, f'{cohort}.ncells.csv{tag}')

    all_final_exist = all(
        os.path.exists(os.path.join(odir, f'{cohort}.cps_feature.csv{tag}'))
        for odir in out_dirs.values()
    )
    if all_final_exist and not opt.overwrite:
        log(f'[{cohort}] all {len(out_dirs)} outputs exist{tag}, skipping')
        return

    masks = set(os.listdir(seg_dir))
    done = {}
    feats_by_model = {mkey: {} for mkey in out_dirs}

    if (not opt.overwrite) and os.path.exists(side) and all(
        os.path.exists(os.path.join(odir, f'{cohort}.cps_feature.csv{tag}.partial'))
        for odir in out_dirs.values()
    ):
        s = pd.read_csv(side)
        done = {n: (int(r0), int(r1), st)
                for n, r0, r1, st in zip(s.imgname, s.n_cells_raw, s.n_cells_used, s.status)}
        common_ok = None
        for mkey, odir in out_dirs.items():
            part = pd.read_csv(os.path.join(odir, f'{cohort}.cps_feature.csv{tag}.partial'))
            vals = part.drop(columns=['samplename', 'imgname']).values.astype(np.float32)
            feats_by_model[mkey] = dict(zip(part.imgname, vals))
            kset = set(feats_by_model[mkey].keys())
            common_ok = kset if common_ok is None else (common_ok & kset)
        for mkey in out_dirs:
            feats_by_model[mkey] = {k: v for k, v in feats_by_model[mkey].items() if k in common_ok}
        done = {n: v for n, v in done.items() if (n in common_ok) or (v[2] != 'ok')}
        log(f'[{cohort}] resumed {len(done)} done ({len(common_ok)} embedded)')

    todo = [i for i, n in enumerate(ref.imgname) if n not in done]
    log(f'[{cohort}] {len(ref)} regions{tag}, {len(todo)} to do (max_cells={opt.max_cells})')
    if not todo:
        save_checkpoint(out_dirs, side, ref, feats_by_model, done, cohort, tag, final=True)
        return

    def submit(s0):
        tasks = []
        for i in todo[s0:s0 + opt.batch]:
            name = ref.imgname.iat[i]
            base = os.path.splitext(name)[0]
            seg = base + '.png' if base + '.png' in masks else base + '.jpg'
            tasks.append((i, name, os.path.join(img_dir, name), os.path.join(seg_dir, seg)))
        return pool.map_async(extract_cells, tasks,
                              chunksize=max(1, len(tasks) // max(opt.workers * 2, 1)))

    t0, ndone, ncells_done = time.time(), 0, 0
    pending = submit(0)
    for b_idx, s in enumerate(range(0, len(todo), opt.batch)):
        nxt = submit(s + opt.batch) if s + opt.batch < len(todo) else None
        res = pending.get()
        pending = nxt

        good = [(k, pat, pos, n_raw, n_used) for k, pat, pos, n_raw, n_used, st in res if st == 'ok']
        if good:
            embs = embed_batch(
                uni2, heads, [(p, q) for _, p, q, _, _ in good],
                device, mean, std, uni2_batch=opt.uni2_batch, seed=10_000 + s)
            for idx_g, (k, _, _, n_raw, n_used) in enumerate(good):
                imgname = ref.imgname.iat[k]
                all_fin = all(np.isfinite(embs[mkey][idx_g]).all() for mkey in out_dirs)
                if all_fin:
                    for mkey in out_dirs:
                        feats_by_model[mkey][imgname] = embs[mkey][idx_g]
                    done[imgname] = (n_raw, n_used, 'ok')
                else:
                    done[imgname] = (n_raw, n_used, 'nan_embedding')
                ncells_done += n_used

        for k, _, _, n_raw, n_used, st in res:
            imgname = ref.imgname.iat[k]
            if imgname not in done:
                done[imgname] = (n_raw, n_used, st)

        ndone += len(res)
        last = s + opt.batch >= len(todo)
        if (b_idx + 1) % opt.save_every == 0 or last:
            save_checkpoint(out_dirs, side, ref, feats_by_model, done, cohort, tag, final=last)
            dt = max(time.time() - t0, 1e-6)
            log(f'[{cohort}] {ndone}/{len(todo)} regions{tag} ({ncells_done:,} cells) in {dt:,.0f}s '
                f'| {ndone/dt:.1f} reg/s, {ncells_done/dt:.1f} crops/s '
                f'| embedded {len(feats_by_model["cpsformer_enh"])}/{len(ref)}')


def merge_ranges(opt, out_dirs, cohort):
    """Join the finished row-range shards (and any whole-cohort partial) of one cohort
    into the canonical files, in reference order, then archive the shard files."""
    from glob import glob
    ref = pd.read_csv(os.path.join(opt.ref_dir, f'{REF_NAME.get(cohort, cohort)}.fm_feature.csv'),
                      usecols=['samplename', 'imgname'])
    primary = out_dirs['cpsformer_enh']
    side_shards = sorted(glob(os.path.join(primary, f'{cohort}.ncells.csv.r*')))
    assert side_shards, f'[merge {cohort}] no shard sidecars found'
    for odir in out_dirs.values():
        left = glob(os.path.join(odir, f'{cohort}.cps_feature.csv.r*.partial'))
        assert not left, f'[merge {cohort}] a shard is still running: {left}'

    side = pd.concat([pd.read_csv(s) for s in side_shards], ignore_index=True)
    uns = os.path.join(primary, f'{cohort}.ncells.csv')
    if os.path.exists(uns):                    # whole-cohort run that was superseded by the shards
        side = pd.concat([side, pd.read_csv(uns)], ignore_index=True)
    side = side.drop_duplicates('imgname', keep='last').set_index('imgname').reindex(ref.imgname)
    side.reset_index().to_csv(uns, index=False)

    n_rows = None
    for mkey, odir in out_dirs.items():
        parts = [pd.read_csv(p)
                 for p in sorted(glob(os.path.join(odir, f'{cohort}.cps_feature.csv.r*')))]
        uns_part = os.path.join(odir, f'{cohort}.cps_feature.csv.partial')
        if os.path.exists(uns_part):
            parts.append(pd.read_csv(uns_part))
        df = (pd.concat(parts, ignore_index=True)
              .drop_duplicates('imgname', keep='last').set_index('imgname'))
        names = [n for n in ref.imgname if n in df.index]
        out = df.loc[names].reset_index()
        out.to_csv(os.path.join(odir, f'{cohort}.cps_feature.csv'), index=False, float_format='%.6g')
        n_rows = len(out)
        arch = os.path.join(odir, '_shards')
        os.makedirs(arch, exist_ok=True)
        for p in (sorted(glob(os.path.join(odir, f'{cohort}.cps_feature.csv.r*'))) + [uns_part]):
            if os.path.exists(p):
                os.replace(p, os.path.join(arch, os.path.basename(p)))
    for s in side_shards:
        os.replace(s, os.path.join(primary, '_shards', os.path.basename(s)))
    st = side['status'].value_counts().to_dict()
    log(f'[merge {cohort}] rows={n_rows}/{len(ref)} covered={int(side["status"].notna().sum())}/{len(ref)} '
        f'status={st}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohorts', default='all',
                    help="comma-separated list or 'all'")
    ap.add_argument('--suffix', default='',
                    help='optional directory suffix, e.g. _fullcells')
    ap.add_argument('--out_parent', default=NEW)
    ap.add_argument('--ref_dir', default=f'{NEW}/features_UNI2')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--batch', type=int, default=64, help='regions per CPU/GPU hand-off')
    ap.add_argument('--uni2_batch', type=int, default=128, help='cell crops per UNI2 forward chunk')
    ap.add_argument('--save_every', type=int, default=32, help='checkpoint every N batches')
    ap.add_argument('--max_cells', type=int, default=100)
    ap.add_argument('--min_cells', type=int, default=20)
    ap.add_argument('--limit', type=int, default=0, help='>0: smoke-test first N regions only')
    ap.add_argument('--row_start', type=int, default=0,
                    help='first reference row of this shard (Phase B parallel extraction of one cohort)')
    ap.add_argument('--row_end', type=int, default=0,
                    help='one past the last reference row of this shard (0 = through the end)')
    ap.add_argument('--merge_ranges', action='store_true',
                    help='join the finished row-range shards of --cohorts into the canonical files')
    ap.add_argument('--overwrite', action='store_true')
    opt = ap.parse_args()
    opt.range_tag = lambda n_ref: ('' if (opt.row_start <= 0 and (opt.row_end <= 0 or opt.row_end >= n_ref))
                                   else f'.r{opt.row_start}-{min(opt.row_end, n_ref)}')

    cohorts = ALL_COHORTS if opt.cohorts == 'all' else [c.strip().upper() for c in opt.cohorts.split(',')]

    out_dirs = {}
    for mkey, _ in DEFAULT_MODELS:
        d = os.path.join(opt.out_parent, f'features_{mkey}{opt.suffix}')
        os.makedirs(d, exist_ok=True)
        out_dirs[mkey] = d
    d_cm = os.path.join(opt.out_parent, f'features_cellmean_uni2{opt.suffix}')
    os.makedirs(d_cm, exist_ok=True)
    out_dirs['cellmean_uni2'] = d_cm

    if opt.merge_ranges:
        for c in cohorts:
            merge_ranges(opt, out_dirs, c)
        log('MERGE_DONE')
        return

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True

    # Fork CPU pool BEFORE touching CUDA in parent
    ctx = mp.get_context('fork')
    pool = ctx.Pool(opt.workers, initializer=_init_worker,
                    initargs=(56, opt.min_cells, opt.max_cells))

    device = torch.device('cuda')
    mean, std = IMEAN.to(device), ISTD.to(device)
    uni2 = load_uni2(device)
    heads = {}
    for mkey, rel in DEFAULT_MODELS:
        ckpt = rel if os.path.isabs(rel) else os.path.join(HERE, rel)
        heads[mkey] = load_enh_head(ckpt, device)
    log(f'loaded UNI2 + {len(heads)} Enhanced heads + cellmean_uni2 on {torch.cuda.get_device_name(0)} '
        f'| max_cells={opt.max_cells} uni2_batch={opt.uni2_batch} workers={opt.workers} '
        f'| suffix="{opt.suffix}" cohorts={cohorts}')

    for c in cohorts:
        run_cohort(opt, uni2, heads, out_dirs, device, mean, std, c, pool)

    pool.close()
    pool.join()
    log('EXTRACT_ENH_DONE')


if __name__ == '__main__':
    main()

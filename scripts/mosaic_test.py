#!/usr/bin/env python3
"""
mosaic_test.py — the mosaic (population-composition) protocol, paired across models.

Design (built once with a fixed seed, shared by every model, so all comparisons are
paired anchor by anchor):
  For each anchor region A (1000x1000, at least 150 nuclei):
    SAME           A + 3 same-tumour-type regions nearest in a model-independent
                   density signature (cell count, mean nearest-neighbour distance,
                   median x, median y)
    MIXED          A + 3 regions drawn at random from other tumour types
    MIXED_MATCHED  A + 3 regions from other tumour types nearest in the same
                   density signature (type changes, density does not)
  A mosaic is a 2x2 tiling; coordinates are offset then halved into the trained
  [0,1000) domain; mosaics with more than 2500 cells use a cell subsample fixed at
  design time (identical for every model).

Models:
  built-in        CPSformer (full_v2), CPSformer_enh, CPSformer_enh_typed, UNI2,
                  GIGAPATH, ResNet50, CONCH
  --ckpt          additional MILCellModelV2 checkpoints, NAME=PATH (comma-separated)
  --ckpt_enh      additional Enhanced-backbone checkpoints, NAME=PATH
  --cellmean      parameter-free controls: mean of the distilled ResNet-18 cell
                  features (distilled) or of UNI2's cell-crop features (uni2)

Image-level encoders receive the tiled 2000x2000 image (224-px windows averaged);
graph models receive the union of the cells.  Metric: cos(z(anchor), z(mosaic)).

Output: --out (default results_mosaic_paired.csv), one row per (model, condition,
anchor); --append merges into an existing file (replacing the rows of rerun
models).  --save_emb stores the embeddings for off-line similarity analyses.

Usage:
  CUDA_VISIBLE_DEVICES=0 ../python_wrapper.sh mosaic_test.py --models CPSformer,UNI2
  CUDA_VISIBLE_DEVICES=0 ../python_wrapper.sh mosaic_test.py --ckpt no_sac=./checkpoints_revision/no_sac/best_model.pth --append
  CUDA_VISIBLE_DEVICES=0 ../python_wrapper.sh mosaic_test.py --cellmean distilled,uni2 --append
"""
import argparse
import os
import pickle
import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA = (os.environ.get('CPS_DATA_ROOT', '/export/home/kongyan/project/newcellformer/data')
       + '/robustness_task3_v3.pkl')      # same root as eval_suite.py
N_ANCHORS = 400
SEED = 11
MAX_CELLS = 2500
CONDS = ('SAME', 'MIXED', 'MIXED_MATCHED')
HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = lambda v: os.path.join(HERE, 'checkpoints_revision', v, 'best_model.pth')
BUILTINS = {
    'CPSformer': ('v2', CKPT('full_v2')),
    'CPSformer_enh': ('enh', CKPT('full_v2_enh')),
    'CPSformer_enh_typed': ('enh', CKPT('full_v2_enh_typed')),
    'UNI2': ('fm', 'UNI2'), 'GIGAPATH': ('fm', 'GIGAPATH'),
    'ResNet50': ('fm', 'ResNet50'), 'CONCH': ('fm', 'CONCH'),
    # same encoders, mosaic embedding = mean of the four single-region embeddings
    # (the pure mean-pooling functional of composition; no tiling seams)
    'UNI2_mean': ('fm_mean', 'UNI2'), 'GIGAPATH_mean': ('fm_mean', 'GIGAPATH'),
    'ResNet50_mean': ('fm_mean', 'ResNet50'), 'CONCH_mean': ('fm_mean', 'CONCH'),
}
IMEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
ISTD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_entries(rnd):
    with open(DATA, 'rb') as f:
        d = pickle.load(f)
    out = [e for e in d if e.get('global') and len(e['global']['patches']) >= 150]
    rnd.shuffle(out)
    return out


def density_sig(entry, rnd):
    """Independent population proxy: cell count + mean nearest-neighbour distance."""
    pos = np.asarray(entry['global']['pos'], dtype=np.float32)
    n = len(pos)
    if n < 10:
        return None
    idx = rnd.sample(range(n), min(200, n))
    sub = pos[idx]
    d = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=-1)
    d = d + np.eye(len(idx)) * 1e6
    return np.array([n, d.min(axis=1).mean(), np.median(pos[:, 0]), np.median(pos[:, 1])],
                    dtype=np.float32)


def sig_dist(a, b):
    return float(np.linalg.norm((a - b) / (np.abs(b) + 1e-6)))


def build_design(entries, seed=SEED, n_anchors=N_ANCHORS):
    """Anchors, partners and cell subsamples — identical for every model."""
    rnd = random.Random(seed)
    sigs, types = {}, {}
    for i, e in enumerate(entries):
        s = density_sig(e, rnd)
        if s is not None:
            sigs[i] = s
            types[i] = e.get('tumor_type', '?')
    idxs = sorted(sigs)
    design = []
    for ai in idxs:
        if len(design) >= n_anchors:
            break
        same = sorted((j for j in idxs if types[j] == types[ai] and j != ai),
                      key=lambda j: sig_dist(sigs[j], sigs[ai]))[:3]
        others = [j for j in idxs if types[j] != types[ai]]
        if len(same) < 3 or len(others) < 3:
            continue
        d = {'anchor': ai, 'SAME': [ai] + same,
             'MIXED': [ai] + rnd.sample(others, 3),
             'MIXED_MATCHED': [ai] + sorted(others, key=lambda j: sig_dist(sigs[j], sigs[ai]))[:3]}
        d['sel'] = {}
        for cond in CONDS:
            n = sum(len(entries[k]['global']['patches']) for k in d[cond])
            d['sel'][cond] = rnd.sample(range(n), MAX_CELLS) if n > MAX_CELLS else None
        design.append(d)
    return design


def build_mosaic(entries, centers, sel=None):
    """2x2 mosaic of four entries (indices into `entries`); coords offset then halved
    into [0,1000)."""
    centers = [entries[k] if isinstance(k, (int, np.integer)) else k for k in centers]
    patches, pos = [], []
    offsets = [(0, 0), (1000, 0), (0, 1000), (1000, 1000)]
    for e, (ox, oy) in zip(centers, offsets):
        g = e['global']
        patches.append(g['patches'])
        p = np.asarray(g['pos'], dtype=np.float32) + np.array([ox, oy], dtype=np.float32)
        pos.append(p / 2.0)
    patches = np.concatenate(patches, axis=0)
    pos = np.concatenate(pos, axis=0)
    if sel is not None:
        patches, pos = patches[sel], pos[sel]
    return {'patches': patches, 'pos': pos}


# ───────────────────────────── embedders ─────────────────────────────

def cps_embed(model, view, device):
    t = torch.from_numpy(view['patches']).float().permute(0, 3, 1, 2).to(device) / 255.0
    t = (t - IMEAN.to(device)) / ISTD.to(device)
    p = torch.from_numpy(np.asarray(view['pos'], np.float32)).to(device)
    mask = torch.ones((1, t.size(0)), dtype=torch.bool, device=device)
    with torch.no_grad():
        z, _, _ = model(t.unsqueeze(0), p.unsqueeze(0), mask)
    z = F.normalize(z.float(), dim=1).cpu().numpy().flatten()
    return z if np.all(np.isfinite(z)) else None


def fm_embed(model, imgs, device):
    """Mosaic image = 2x2 grid of the four 1000px images; tile into 224 windows."""
    grid = np.zeros((2000, 2000, 3), dtype=np.uint8)
    for im, (ox, oy) in zip(imgs, [(0, 0), (1000, 0), (0, 1000), (1000, 1000)]):
        grid[oy:oy + 1000, ox:ox + 1000] = im
    feats = []
    t0 = torch.from_numpy(grid).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
    step = 224
    for i in range(0, 2000 - step + 1, step):
        for j in range(0, 2000 - step + 1, step):
            crop = (t0[:, :, i:i + step, j:j + step] - IMEAN.to(device)) / ISTD.to(device)
            with torch.no_grad():
                f = model(crop).float()
            feats.append(F.normalize(f, dim=1))
    out = F.normalize(torch.stack(feats, 1).mean(1), dim=1).cpu().numpy().flatten()
    return out if np.all(np.isfinite(out)) else None


def cellmean_embed(enc, view, device, host):
    t = torch.from_numpy(view['patches']).float().permute(0, 3, 1, 2).to(device) / 255.0
    if host == 'uni2':
        t = F.interpolate(t, (224, 224), mode='bilinear', align_corners=False)
    t = (t - IMEAN.to(device)) / ISTD.to(device)
    fs = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=(host == 'uni2')):
        for s in range(0, t.size(0), 256):
            fs.append(enc(t[s:s + 256]).float())
    out = F.normalize(torch.cat(fs).mean(0), p=2, dim=0).cpu().numpy().flatten()
    return out if np.all(np.isfinite(out)) else None


def make_embedder(kind, spec, name, device):
    """Returns (loader, anchor_embed(entry_global), mosaic_embed(entries, centers, sel)).

    fm      : anchor = eval_suite.fm_feat on the anchor image (16 tiles, the
              stress-test protocol); mosaic = 224-px tiling of the 2000x2000 canvas
    fm_mean : mosaic = normalised mean of the four single-region embeddings
    """
    from eval_suite import load_v2, load_fm, load_enh, enh_feat, fm_feat, load_cellmean
    if kind == 'v2':
        return (lambda: load_v2(spec, device),
                lambda model, a: cps_embed(model, a, device),
                lambda model, entries, centers, sel: cps_embed(model, build_mosaic(entries, centers, sel), device))
    if kind == 'enh':
        return (lambda: load_enh(spec, device),
                lambda model, a: enh_feat(model, a, device),
                lambda model, entries, centers, sel: enh_feat(model, build_mosaic(entries, centers, sel), device))
    if kind in ('fm', 'fm_mean'):
        cache = {}

        def region(model, k, entries):
            if k not in cache:
                cache[k] = fm_feat(model, entries[k]['global']['img'], device)
            return cache[k]

        def mosaic_mean(model, entries, centers, sel):
            fs = [region(model, k, entries) for k in centers]
            if any(f is None for f in fs):
                return None
            out = np.stack(fs).mean(0)
            out = out / (np.linalg.norm(out) + 1e-12)
            return out if np.all(np.isfinite(out)) else None

        # anchor: single-region protocol (set in run_model, shared by fm / fm_mean)
        return (lambda: load_fm(spec, device), None,
                (lambda model, entries, centers, sel:
                 fm_embed(model, [entries[k]['global']['img'] for k in centers], device))
                if kind == 'fm' else mosaic_mean)
    if kind.startswith('cellmean_'):
        host = kind.split('_', 1)[1]
        return (lambda: load_cellmean(host, device),
                lambda model, a: cellmean_embed(model, a, device, host),
                lambda model, entries, centers, sel: cellmean_embed(model, build_mosaic(entries, centers, sel), device, host))
    raise ValueError(kind)


def run_model(name, kind, spec, design, entries, device, want_emb):
    """One model on the whole design. Returns (rows, {cond: array | None})."""
    loader, embed_anchor, embed_mosaic = make_embedder(kind, spec, name, device)
    if embed_anchor is None:                      # fm / fm_mean: single-region protocol
        from eval_suite import fm_feat
        embed_anchor = lambda model, a: fm_feat(model, a['img'], device)
    model = loader()
    rows, emb = [], ({c: [] for c in ('ANCHOR',) + CONDS} if want_emb else None)
    for n_done, d in enumerate(design, 1):
        a = entries[d['anchor']]['global']
        za = embed_anchor(model, a)
        if want_emb:
            emb['ANCHOR'].append(za)
        for cond in CONDS:
            z = embed_mosaic(model, entries, d[cond], d['sel'][cond]) if za is not None else None
            rows.append(dict(model=name, condition=cond, anchor=d['anchor'],
                             sim=float(za @ z) if (za is not None and z is not None) else np.nan))
            if want_emb:
                emb[cond].append(z)
        if n_done % 100 == 0 or n_done == len(design):
            print(f'  [{name}] {n_done}/{len(design)} anchors', flush=True)
    del model
    torch.cuda.empty_cache()
    if want_emb:          # None -> NaN row of the model's embedding size
        dim = next(len(v) for vs in emb.values() for v in vs if v is not None)
        emb = {c: np.stack([v if v is not None else np.full(dim, np.nan, np.float32) for v in vs])
               for c, vs in emb.items()}
    return rows, emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='', help='comma-separated built-in names (see BUILTINS)')
    ap.add_argument('--ckpt', default='', help='additional v2 checkpoints: NAME=PATH[,NAME=PATH]')
    ap.add_argument('--ckpt_enh', default='', help='additional Enhanced checkpoints: NAME=PATH[,NAME=PATH]')
    ap.add_argument('--cellmean', default='', help='comma-separated: distilled,uni2')
    ap.add_argument('--out', default='results_mosaic_paired.csv')
    ap.add_argument('--append', action='store_true')
    ap.add_argument('--save_emb', default=None, help='npz path for the embeddings')
    ap.add_argument('--design_cache', default='./feat_cache/mosaic_design.pkl')
    ap.add_argument('--n_anchors', type=int, default=N_ANCHORS)
    ap.add_argument('--design_only', action='store_true',
                    help='build and save the shared design, then exit')
    args = ap.parse_args()
    device = torch.device('cuda')

    jobs = []
    for n in [x.strip() for x in args.models.split(',') if x.strip()]:
        jobs.append((n,) + BUILTINS[n])
    for item in [x.strip() for x in args.ckpt.split(',') if x.strip()]:
        n, path = item.split('=', 1)
        jobs.append((n, 'v2', path))
    for item in [x.strip() for x in args.ckpt_enh.split(',') if x.strip()]:
        n, path = item.split('=', 1)
        jobs.append((n, 'enh', path))
    for h in [x.strip() for x in args.cellmean.split(',') if x.strip()]:
        jobs.append((f'cellmean_{h}', f'cellmean_{h}', h))

    entries = load_entries(random.Random(SEED))
    if args.n_anchors != N_ANCHORS:                 # smoke runs: no persistent design
        design = build_design(entries, n_anchors=args.n_anchors)
    elif os.path.exists(args.design_cache):
        design = pickle.load(open(args.design_cache, 'rb'))
    else:
        design = build_design(entries)
        os.makedirs(os.path.dirname(args.design_cache), exist_ok=True)
        pickle.dump(design, open(args.design_cache, 'wb'))
    print(f'entries: {len(entries)}; anchors: {len(design)}', flush=True)
    if args.design_only:
        if args.n_anchors == N_ANCHORS and not os.path.exists(args.design_cache):
            os.makedirs(os.path.dirname(args.design_cache), exist_ok=True)
            pickle.dump(design, open(args.design_cache, 'wb'))
            print(f'design saved to {args.design_cache}', flush=True)
        return

    all_rows, all_emb = [], {}
    for name, kind, spec in jobs:
        print(f'== {name} ({kind})', flush=True)
        rows, emb = run_model(name, kind, spec, design, entries, device, args.save_emb is not None)
        all_rows += rows
        if emb is not None:
            for cond, v in emb.items():
                all_emb[f'{name}__{cond}'] = np.stack(v)
        s = pd.DataFrame(rows)
        g = {c: float(s[s.condition == c].sim.mean()) for c in CONDS}
        print(f'  {name:24s} SAME {g["SAME"]:.4f}  MIXED {g["MIXED"]:.4f}  MIXED_MATCHED {g["MIXED_MATCHED"]:.4f}  '
              f'gap {g["SAME"] - g["MIXED"]:+.4f}  gap_matched {g["SAME"] - g["MIXED_MATCHED"]:+.4f}', flush=True)
        df = pd.DataFrame(all_rows)
        if args.append and os.path.exists(args.out):
            old = pd.read_csv(args.out)
            old = old[~old.model.isin([j[0] for j in jobs])]
            df = pd.concat([old, df], ignore_index=True)
        df.to_csv(args.out, index=False)
        if args.save_emb:
            np.savez_compressed(args.save_emb, **all_emb)
    print(f'saved {args.out}' + (f' and {args.save_emb}' if args.save_emb else ''), flush=True)


if __name__ == '__main__':
    main()

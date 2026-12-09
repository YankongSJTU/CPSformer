#!/usr/bin/env python3
"""
mosaic_test.py — the cardinality-invariance test for the population-feature thesis.

Thesis (user's design vision): images whose cell-population organization is
similar should embed nearby, regardless of image size and of how many times
the motif repeats (one nest vs ten nests).

Operationalization (self-labeled, no manual annotation):
  For each anchor region A (1000x1000):
    - SAME mosaic: A + 3 same-tumour-type regions (independent selection by
      cell-density proximity, not by the model under test)
    - MIXED mosaic: A + 3 regions from different tumour types
  A mosaic is a 2x2 tiling; coordinates are offset then halved into the
  trained [0,1000) domain (the z-scored graph is scale-free by construction;
  positional buckets receive values in their trained range).
  Metric: cos(z(mosaic), z(A)).
  Thesis prediction: SAME >> MIXED, and SAME stays high (cardinality change
  1x -> 4x preserves similarity for population-similar content).

Also runs FM baselines on the same mosaics (image tiling) for comparison.

Usage: CUDA_VISIBLE_DEVICES=0 ../python_wrapper.sh mosaic_test.py
       CUDA_VISIBLE_DEVICES=1 ../python_wrapper.sh mosaic_test.py \
           --models CONCH --append   # rerun one model, merge into the csv
"""
import os, sys, pickle, random, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA = '/export/home/kongyan/project/newcellformer/data/robustness_task3_v3.pkl'
N_ANCHORS = 400          # expanded from 150 (12-04); rerun all models at 400
SEED = 11
rng = random.Random(SEED)


def load_entries():
    with open(DATA, 'rb') as f:
        d = pickle.load(f)
    # keep entries whose global view has a reasonable cell count
    out = []
    for e in d:
        g = e.get('global')
        if g and len(g['patches']) >= 150:
            out.append(e)
    rng.shuffle(out)
    return out


def density_sig(entry):
    """Independent population proxy: cell count + mean pairwise NN distance."""
    pos = np.asarray(entry['global']['pos'], dtype=np.float32)
    n = len(pos)
    if n < 10:
        return None
    # crude mean nearest-neighbour distance on a subsample
    idx = rng.sample(range(n), min(200, n))
    sub = pos[idx]
    d = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=-1)
    d = d + np.eye(len(idx)) * 1e6
    return np.array([n, d.min(axis=1).mean(), np.median(pos[:, 0]), np.median(pos[:, 1])],
                    dtype=np.float32)


def build_mosaic(entries, centers):
    """2x2 mosaic of four entries; coords offset then halved into [0,1000)."""
    patches, pos = [], []
    offsets = [(0, 0), (1000, 0), (0, 1000), (1000, 1000)]
    for e, (ox, oy) in zip(centers, offsets):
        g = e['global']
        patches.append(g['patches'])
        p = np.asarray(g['pos'], dtype=np.float32) + np.array([ox, oy], dtype=np.float32)
        pos.append(p / 2.0)  # back into [0, 1000)
    patches = np.concatenate(patches, axis=0)
    pos = np.concatenate(pos, axis=0)
    if len(patches) > 2500:  # keep within trained budget
        idx = rng.sample(range(len(patches)), 2500)
        patches, pos = patches[idx], pos[idx]
    return {'patches': patches, 'pos': pos}


def cps_embed(model, view, device):
    t = torch.from_numpy(view['patches']).float().permute(0, 3, 1, 2).to(device) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    t = (t - mean) / std
    p = torch.from_numpy(view['pos']).float().to(device)
    mask = torch.ones((1, t.size(0)), dtype=torch.bool, device=device)
    with torch.no_grad():
        z, _, _ = model(t.unsqueeze(0), p.unsqueeze(0), mask)
    return F.normalize(z.float(), dim=1).cpu().numpy().flatten()


IMEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
ISTD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def fm_embed(model, imgs, device):
    """Mosaic image = 2x2 grid of the four 1000px images; tile into 224 windows."""
    import cv2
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
    out = torch.stack(feats, 1).mean(1)
    return F.normalize(out, dim=1).cpu().numpy().flatten()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='all',
                    help='comma-separated subset of the model list, or "all"')
    ap.add_argument('--append', action='store_true',
                    help='merge into existing results_mosaic_400.csv, replacing '
                         'rows of the models being rerun (anchors are seeded, so '
                         'a subset rerun stays row-paired with the rest)')
    args = ap.parse_args()

    device = torch.device('cuda')
    entries = load_entries()
    print('entries:', len(entries))

    # independent density signatures for same-type partner selection
    sigs, types = {}, {}
    for i, e in enumerate(entries):
        s = density_sig(e)
        if s is not None:
            sigs[i] = s
            types[i] = e.get('tumor_type', '?')
    idxs = sorted(sigs)

    anchors = [i for i in idxs[:N_ANCHORS]]

    # models
    from models_v2 import MILCellModelV2
    sys.path.insert(0, '/export/home/kongyan/project/cellformer2/revision')
    from eval_suite import load_v2, load_fm, load_enh, enh_feat

    results = {}
    for model_name, loader in [
        ('CPSformer', lambda: load_v2('./checkpoints_revision/full_v2/best_model.pth', device)),
        ('CPSformer_enh', lambda: load_enh('./checkpoints_revision/full_v2_enh/best_model.pth', device)),
        ('UNI2', lambda: load_fm('UNI2', device)),
        ('ResNet50', lambda: load_fm('ResNet50', device)),
        ('CONCH', lambda: load_fm('CONCH', device)),
        ('CPSformer_enh_typed', lambda: load_enh('./checkpoints_revision/full_v2_enh_typed/best_model.pth', device)),
    ] if args.models == 'all' else [
        (n, l) for n, l in [
            ('CPSformer', lambda: load_v2('./checkpoints_revision/full_v2/best_model.pth', device)),
            ('CPSformer_enh', lambda: load_enh('./checkpoints_revision/full_v2_enh/best_model.pth', device)),
            ('UNI2', lambda: load_fm('UNI2', device)),
            ('ResNet50', lambda: load_fm('ResNet50', device)),
            ('CONCH', lambda: load_fm('CONCH', device)),
            ('CPSformer_enh_typed', lambda: load_enh('./checkpoints_revision/full_v2_enh_typed/best_model.pth', device)),
        ] if n in args.models.split(',')
    ]:
        model = loader()
        same_sims, mixed_sims = [], []
        for ai in anchors:
            a = entries[ai]
            # same-type partners nearest in density signature (independent of model)
            cands = [j for j in idxs if types[j] == types[ai] and j != ai]
            if len(cands) < 3:
                continue
            cands.sort(key=lambda j: np.linalg.norm(
                (sigs[j] - sigs[ai]) / (np.abs(sigs[ai]) + 1e-6)))
            same_partners = cands[:3]
            diff_cands = [j for j in idxs if types[j] != types[ai]]
            mixed_partners = rng.sample(diff_cands, 3)

            if model_name in ('CPSformer', 'CPSformer_enh', 'CPSformer_enh_typed'):
                if model_name == 'CPSformer':
                    embed = lambda mv, dv: cps_embed(model, mv, dv)
                else:
                    embed = lambda mv, dv: enh_feat(model, mv, dv)
                za = embed(a['global'], device)
                m_same = build_mosaic(entries, [entries[k] for k in [ai] + same_partners])
                m_mix = build_mosaic(entries, [entries[k] for k in [ai] + mixed_partners])
                same_sims.append(float(za @ embed(m_same, device)))
                mixed_sims.append(float(za @ embed(m_mix, device)))
            else:
                za = fm_embed(model, [a['global']['img']], device)
                ims_same = [entries[k]['global']['img'] for k in [ai] + same_partners]
                ims_mix = [entries[k]['global']['img'] for k in [ai] + mixed_partners]
                same_sims.append(float(za @ fm_embed(model, ims_same, device)))
                mixed_sims.append(float(za @ fm_embed(model, ims_mix, device)))
        results[model_name] = (np.array(same_sims), np.array(mixed_sims))
        s, m = results[model_name]
        print(f'{model_name:10s} SAME {s.mean():.4f}±{s.std():.3f}  '
              f'MIXED {m.mean():.4f}±{m.std():.3f}  gap {s.mean()-m.mean():+.4f}  n={len(s)}',
              flush=True)
        del model
        torch.cuda.empty_cache()

    import pandas as pd
    rows = []
    for mn, (s, m) in results.items():
        for v in s:
            rows.append(dict(model=mn, condition='SAME', sim=v))
        for v in m:
            rows.append(dict(model=mn, condition='MIXED', sim=v))
    out = 'results_mosaic_400.csv'
    if args.append and os.path.exists(out):
        old = pd.read_csv(out)
        old = old[~old.model.isin(results.keys())]
        df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    else:
        df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f'saved {out} ({len(df)} rows)')


if __name__ == '__main__':
    main()

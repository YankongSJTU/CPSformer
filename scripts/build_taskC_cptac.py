"""
build_taskC_cptac.py — build the hard-negative subtype retrieval battery on the
external CPTAC set, replicating the TCGA taskC protocol: every region is a
query; hard negatives are the top-K most pixel-similar regions of a DIFFERENT
tumour type (RGB histogram intersection, 32 bins/channel).

Input : data_cptac/robustness_task3_cptac.pkl  (entries with 'global' view
        carrying img/patches/pos and 'tumor_type')
Output: data_cptac/taskC_cptac_queries.pkl {'queries': [entries],
        'pixel_sim_topK': {qi: {gj: sim}}}
        data_cptac/taskC_cptac_gallery.pkl   [entries]
Usage : ../python_wrapper.sh build_taskC_cptac.py [--topk 5]
"""
import os
import argparse
import pickle

import numpy as np

SRC = 'data_cptac/robustness_task3_cptac.pkl'
OUT_Q = 'data_cptac/taskC_cptac_queries.pkl'
OUT_G = 'data_cptac/taskC_cptac_gallery.pkl'
BINS = 32


def hist(img):
    """RGB histogram intersection feature (joint 3D histogram, normalized)."""
    h = img.reshape(-1, 3)
    q = (h.astype(np.float32) / 256 * BINS).astype(np.int32).clip(0, BINS - 1)
    idx = q[:, 0] * BINS * BINS + q[:, 1] * BINS + q[:, 2]
    hh = np.bincount(idx, minlength=BINS ** 3).astype(np.float32)
    return hh / hh.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topk', type=int, default=5)
    a = ap.parse_args()

    with open(SRC, 'rb') as f:
        d = pickle.load(f)
    entries = []
    types = []
    feats = []
    for k, e in enumerate(d):
        g = e.get('global') or {}
        if g.get('img') is None or g.get('patches') is None or g.get('pos') is None:
            continue
        entries.append({'patches': g['patches'], 'pos': g['pos'], 'img': g['img'],
                        'tumor_type': e.get('tumor_type', '?')})
        types.append(entries[-1]['tumor_type'])
        feats.append(hist(entries[-1]['img']))
        if (k + 1) % 100 == 0:
            print(f'{k + 1}/{len(d)} histogrammed', flush=True)
    F = np.stack(feats)
    types = np.array(types)
    n = len(entries)
    print(f'{n} usable entries; types: {sorted(set(types))}', flush=True)

    # pairwise histogram intersection (n x n; 626^2 trivial)
    inter = F @ F.T
    topk = {}
    for qi in range(n):
        diff = np.where(types != types[qi])[0]
        order = diff[np.argsort(-inter[qi, diff])][:a.topk]
        topk[qi] = {int(gj): float(inter[qi, gj]) for gj in order}

    with open(OUT_Q, 'wb') as f:
        pickle.dump({'queries': entries, 'pixel_sim_topK': topk}, f)
    with open(OUT_G, 'wb') as f:
        pickle.dump(entries, f)
    ntypes = len(set(types))
    print(f'saved {OUT_Q} / {OUT_G}: {n} queries/gallery, {ntypes} types, '
          f'top-{a.topk} cross-type hard negatives each', flush=True)


if __name__ == '__main__':
    main()

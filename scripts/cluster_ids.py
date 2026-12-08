"""
cluster_ids.py — phenotype clusters over the UNI2 cell-feature cache
(k-Means, k=16) for the uni2_typed node-input experiment.

Pass 1: sample <=400k cells -> MiniBatchKMeans centroids (CPU, seed 42)
Pass 2: per patch, argmax cosine to centroids -> uni2_celltypes/{pi}.npy (uint8)

Usage: ../python_wrapper.sh cluster_ids.py [--k 16] [--sample 400000]
"""
import os
import glob
import argparse

import numpy as np
from sklearn.cluster import MiniBatchKMeans

FEATS = 'uni2_cellfeats'
OUT = 'uni2_celltypes'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--sample', type=int, default=400000)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()

    files = sorted(glob.glob(f'{FEATS}/*.npz'),
                   key=lambda p: int(os.path.basename(p)[:-4]))
    print(f'{len(files)} patch caches', flush=True)
    os.makedirs(OUT, exist_ok=True)

    # ---- pass 1: sample + fit
    total = 0
    sampled = []
    stride_guess = 9_000_000 // a.sample  # ~8.7M cells
    every = max(1, stride_guess)
    for i, f in enumerate(files):
        with np.load(f) as z:
            f16 = z['f']
            total += len(f16)
            take = f16[::every]
            if len(take):
                sampled.append(take.astype(np.float32))
        if (i + 1) % 2000 == 0:
            print(f'scan {i + 1}/{len(files)}, cells {total:,}', flush=True)
    X = np.concatenate(sampled)
    if len(X) > a.sample:
        rng = np.random.default_rng(a.seed)
        X = X[rng.choice(len(X), a.sample, replace=False)]
    print(f'total cells {total:,}; fitting on {len(X):,}', flush=True)
    km = MiniBatchKMeans(n_clusters=a.k, batch_size=8192, n_init=10,
                         random_state=a.seed).fit(X)
    C = km.cluster_centers_.astype(np.float32)
    Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-8)
    np.savez_compressed(f'{OUT}/centroids_k{a.k}.npz', c=Cn, counts=np.bincount(km.labels_, minlength=a.k))
    sizes = np.bincount(km.labels_, minlength=a.k)
    print('cluster sizes (fit sample):', sizes.tolist(), flush=True)

    # ---- pass 2: assign all cells by cosine argmax
    for i, f in enumerate(files):
        pi = os.path.basename(f)[:-4]
        outf = os.path.join(OUT, f'{pi}.npy')
        if os.path.exists(outf):
            continue
        with np.load(f) as z:
            f16 = z['f']
            if len(f16) == 0:
                np.save(outf, np.zeros(0, dtype=np.uint8))
                continue
            Fn = f16.astype(np.float32)
            Fn = Fn / (np.linalg.norm(Fn, axis=1, keepdims=True) + 1e-8)
            ids = np.argmax(Fn @ Cn.T, axis=1).astype(np.uint8)
        np.save(outf, ids)
        if (i + 1) % 2000 == 0:
            print(f'assign {i + 1}/{len(files)}', flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()

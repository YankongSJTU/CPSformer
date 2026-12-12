"""
stage_concordance.py — external clinical anchor for population-motif similarity.

Question: within the same tumour type, is embedding similarity higher between
regions from stage-concordant patients than stage-discordant ones?  If the
CPSformer (graph) embeddings separate the two while foundation models do not,
population-motif similarity tracks a clinically defined structural variable
(pathological stage) — an external anchor for the mosaic-level claim.

Data : robustness_task3_v3.pkl entries (img_name -> patient barcode -> stage
       via GDAC clinical tables, same parser as survival_threeway.py)
Feats: feat_cache/task3__{model}.npz 'global' embeddings (no new GPU work)
Output: results_stage_concordance.csv + console table
Usage: ../python_wrapper.sh stage_concordance.py
"""
import os
import re
import pickle
import itertools

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

from survival_threeway import parse_gdac_clinical, parse_stage

PKL = '/export/home/kongyan/project/newcellformer/data/robustness_task3_v3.pkl'
CACHE = 'feat_cache'
MODELS = ['CPSformer_enh', 'CPSformer_enh_app_only_final',
          'CPSformer_enh_no_gat_final', 'CPSformer_enh_no_sac_final',
          'CPSformer_enh_app_only_no_cls_final', 'CPSformer_enh_no_cls_final',
          'CPSformer_bne_full_v2_final', 'CPSformer_bne_full_v2_bestval',
          'CPSformer_bne_app_only_final', 'CPSformer_bne_no_gat_final',
          'CPSformer_bne_no_cls_final', 'CPSformer_bne_no_sac_final',
          'CPSformer_full_v2',
          'cellmean_uni2', 'cellmean_distilled',
          'UNI2', 'GIGAPATH', 'ResNet50', 'CONCH']
# TITAN removed 2026-12-09: its tile-level caches were random-init products
# (loader matched 0 weights) and TITAN is a slide-level aggregator, not a
# tile encoder — see eval_suite.load_fm.
RNG = np.random.default_rng(42)


def load_stage_map(types):
    """patient barcode -> stage_num, per cohort (cached)."""
    stage = {}
    for cohort in sorted(set(types)):
        clin = parse_gdac_clinical(cohort)
        if clin is None:
            print(f'[warn] no clinical for {cohort}')
            continue
        col = None
        for c in clin.columns:
            if 'pathologic_stage' in c or 'stage' == c:
                col = c
                break
        if col is None:
            continue
        for _, row in clin.iterrows():
            sn = parse_stage(str(row.get(col, '')), cohort)
            if sn == sn:  # not nan
                stage[str(row['samplename']).upper()] = sn
    return stage


def boot_ci(vals, n=2000):
    vals = np.asarray(vals)
    bs = [RNG.choice(vals, len(vals), replace=True).mean() for _ in range(n)]
    return np.percentile(bs, [2.5, 97.5])


def main():
    with open(PKL, 'rb') as f:
        d = pickle.load(f)
    types = [e['tumor_type'] for e in d]
    patients = [e['img_name'][:12].upper() for e in d]
    print(f'{len(d)} regions, {len(set(patients))} patients, '
          f'{len(set(types))} types', flush=True)

    stage = load_stage_map(types)
    print(f'stage available for {len(stage)} patients', flush=True)

    stage_of = [stage.get(p, np.nan) for p in patients]
    ok = [i for i in range(len(d)) if stage_of[i] == stage_of[i]]
    print(f'{len(ok)} regions with known stage', flush=True)

    # within-type pairs with both stages known
    by_type = {}
    for i in ok:
        by_type.setdefault(types[i], []).append(i)
    pairs = []
    for t, idxs in by_type.items():
        for a, b in itertools.combinations(idxs, 2):
            pairs.append((a, b, stage_of[a] == stage_of[b],
                          abs(stage_of[a] - stage_of[b])))
    print(f'{len(pairs)} within-type pairs '
          f'({sum(1 for p in pairs if p[2])} concordant, '
          f'{sum(1 for p in pairs if not p[2])} discordant)', flush=True)
    if sum(1 for p in pairs if p[2]) < 30 or sum(1 for p in pairs if not p[2]) < 30:
        print('[abort] too few pairs in one arm')
        return

    rows = []
    sims_by_model = {}
    for m in MODELS:
        path = f'{CACHE}/task3__{m}.npz'
        if not os.path.exists(path):
            print(f'[skip] {m}: no cache')
            continue
        z = np.load(path)
        emb = {int(k.split('__')[0]): z[k] for k in z.files if '__global' in k}
        valid = [(a, b, c) for a, b, c, _ in pairs if a in emb and b in emb]
        sims = np.array([float(emb[a] @ emb[b]) for a, b, _ in valid])
        conc = sims[[c for _, _, c in valid]]
        disc = sims[[not c for _, _, c in valid]]
        delta = conc.mean() - disc.mean()
        lo, hi = boot_ci(conc), boot_ci(disc)
        # bootstrap the delta directly
        bs = []
        for _ in range(2000):
            ci = RNG.choice(len(conc), len(conc), replace=True)
            di = RNG.choice(len(disc), len(disc), replace=True)
            bs.append(conc[ci].mean() - disc[di].mean())
        dlo, dhi = np.percentile(bs, [2.5, 97.5])
        u = mannwhitneyu(conc, disc, alternative='two-sided')
        rows.append(dict(model=m, n_pairs=len(sims),
                         n_conc=len(conc), n_disc=len(disc),
                         sim_conc=conc.mean(), conc_lo=lo[0], conc_hi=lo[1],
                         sim_disc=disc.mean(), disc_lo=hi[0], disc_hi=hi[1],
                         delta=delta, delta_lo=dlo, delta_hi=dhi,
                         p_mwu=u.pvalue))
        sims_by_model[m] = sims
        print(f'{m:18s} conc {conc.mean():.4f} disc {disc.mean():.4f} '
              f'Δ {delta:+.4f} [{dlo:+.4f},{dhi:+.4f}] p={u.pvalue:.2e}',
              flush=True)

    df = pd.DataFrame(rows)
    df.to_csv('results_stage_concordance.csv', index=False)

    # paired model comparison on the delta (same pairs): enh vs UNI2
    if 'CPSformer_enh' in sims_by_model and 'UNI2' in sims_by_model:
        se, su = sims_by_model['CPSformer_enh'], sims_by_model['UNI2']
        w = wilcoxon(se - su)
        print(f'\npaired per-pair sim (enh − UNI2): mean {(se - su).mean():+.4f}, '
              f'p={w.pvalue:.2e}')
    print('saved results_stage_concordance.csv')


if __name__ == '__main__':
    main()

"""How much do the pre-training corpus and the clinical benchmark cohorts share?
Per cohort: benchmark patients, patients with >=1 region in the pre-training corpus,
and exact region (imgname) overlap.  Run on a big-RAM node (the training pkl is 81 GB)."""
import os
import pickle
import time

import pandas as pd

NEW = os.environ.get('CPS_FEATURE_ROOT', '/export/home/kongyan/project/newcellformer')
PKL = os.environ.get('CPS_PRETRAIN_PKL', f'{NEW}/data/merged_train_1000_watershed.pkl')
COHORTS = ['BLCA', 'BRCA', 'CESC', 'COAD', 'DLBC', 'ESCA', 'GBM', 'HNSC', 'KIRC', 'KIRP',
           'LGG', 'LIHC', 'LUAD', 'LUSC', 'OV', 'PAAD', 'PRAD', 'READ', 'STAD', 'THCA',
           'THYM', 'UCEC']

t0 = time.time()
with open(PKL, 'rb') as f:
    d = pickle.load(f)
print(f'pkl loaded in {time.time() - t0:,.0f}s; keys={list(d.keys())}', flush=True)
slides = [str(s) for s in d['x_samplename']]
imgs = [str(s) for s in d['x_imgname']]
pre_pat = {s[:12] for s in slides}
pre_img = {i.rsplit('.', 1)[0] for i in imgs}            # 'TCGA-DK-A6B2-01Z-00-DX1_66'
pre_slide = {i.rsplit('_', 1)[0] for i in pre_img}       # 'TCGA-DK-A6B2-01Z-00-DX1'
print(f'pre-training: {len(imgs)} regions, {len(pre_slide)} slides, {len(pre_pat)} patients', flush=True)
print('sample names:', slides[:2], sorted(pre_img)[:2], flush=True)

tot = dict(pat=0, pat_ov=0, sl=0, sl_ov=0, reg=0, reg_ov=0)
for c in COHORTS:
    fn = 'UCEC1' if c == 'UCEC' else c
    ref = pd.read_csv(f'{NEW}/features_UNI2/{fn}.fm_feature.csv', usecols=['samplename', 'imgname'])
    pats = set(ref['samplename'].astype(str).str[:12])
    sls = {str(n).rsplit('.', 1)[0].rsplit('_', 1)[0] for n in ref['imgname']}
    pat_ov = pats & pre_pat
    sl_ov = sls & pre_slide
    reg_ov = sum(1 for n in ref['imgname'].astype(str) if n.rsplit('.', 1)[0] in pre_img)
    tot['pat'] += len(pats); tot['pat_ov'] += len(pat_ov)
    tot['sl'] += len(sls); tot['sl_ov'] += len(sl_ov)
    tot['reg'] += len(ref); tot['reg_ov'] += reg_ov
    print(f'{c:5s} patients={len(pats):5d} in_pretrain={len(pat_ov):5d} ({100 * len(pat_ov) / len(pats):5.1f}%)  '
          f'slides={len(sls):5d} in_pretrain={len(sl_ov):5d}  regions={len(ref):6d} identical={reg_ov}', flush=True)
print(f'TOTAL patients={tot["pat"]} overlap={tot["pat_ov"]} ({100 * tot["pat_ov"] / tot["pat"]:.1f}%)  '
      f'slides={tot["sl"]} overlap={tot["sl_ov"]} ({100 * tot["sl_ov"] / tot["sl"]:.1f}%)  '
      f'regions={tot["reg"]} identical={tot["reg_ov"]}', flush=True)
print('OVERLAP_DONE', flush=True)

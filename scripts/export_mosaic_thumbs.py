"""Export real region thumbnails for the Figure 4a protocol panel: for a few candidate anchors of the
shared mosaic design, write the anchor and its 9 partner regions (JPEG), their nucleus centroids and
metadata.  Same entry list / shuffle as mosaic_test.py (random.Random(11)), so indices line up."""
import json
import os
import pickle
import random
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mosaic_test as MT  # noqa: E402

OUT = 'mosaic_thumbs'
os.makedirs(OUT, exist_ok=True)
entries = MT.load_entries(random.Random(MT.SEED))
design = pickle.load(open('feat_cache/mosaic_design.pkl', 'rb'))
print('entries', len(entries), 'anchors', len(design), flush=True)
e0 = entries[design[0]['anchor']]
print('entry keys:', list(e0.keys()), '| global keys:', list(e0['global'].keys()), flush=True)
print('img shape/dtype:', np.asarray(e0['global']['img']).shape, np.asarray(e0['global']['img']).dtype, flush=True)


def meta(k, rnd):
    e = entries[k]
    g = e['global']
    pos = np.asarray(g['pos'], dtype=np.float32)
    return dict(index=int(k), tumor_type=str(e.get('tumor_type', '?')), n_cells=int(len(pos)),
                name=str(e.get('imgname', e.get('name', e.get('samplename', '')))),
                density_sig=[float(x) for x in MT.density_sig(e, rnd)] if MT.density_sig(e, rnd) is not None else None)


# candidates: anchors whose MIXED partners span three distinct other types; spread over the design
rnd = random.Random(0)
cands = []
for ai, d in enumerate(design):
    types = [entries[k].get('tumor_type') for k in d['MIXED'][1:]]
    if len(set(types)) == 3 and types[0] != entries[d['anchor']].get('tumor_type'):
        cands.append(ai)
picked = [cands[i] for i in np.linspace(0, len(cands) - 1, 6).astype(int)] if cands else []
print('candidates', len(cands), 'picked', picked, flush=True)
manifest = []
for ai in picked:
    d = design[ai]
    tag = f'a{ai:03d}'
    rec = dict(anchor=ai, conditions={})
    for cond in MT.CONDS:
        rec['conditions'][cond] = []
        for q, k in enumerate(d[cond]):
            e = entries[k]
            g = e['global']
            img = np.asarray(g['img'])
            fn = f'{tag}_{cond}_q{q}_e{k}.jpg'
            Image.fromarray(img).save(os.path.join(OUT, fn), quality=90)
            pos = np.asarray(g['pos'], dtype=np.float32)
            np.save(os.path.join(OUT, f'{tag}_{cond}_q{q}_e{k}.npy'), pos)
            m = meta(k, rnd)
            m.update(file=fn, quadrant=q)
            rec['conditions'][cond].append(m)
    manifest.append(rec)
json.dump(manifest, open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1)
print('EXPORT_DONE', flush=True)

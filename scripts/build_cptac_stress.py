"""
build_cptac_stress.py — external validation set for Reviewer 1.4.

Samples tissue regions from CPTAC diagnostic SVS slides (a consortium,
scanner and staining pipeline disjoint from TCGA), segments nuclei with the
same DeepLabv3+watershed stack used for pre-training, and builds a
cross-scale self-similarity dataset in exactly the format of
robustness_task3_v3.pkl (global view + nested 300..900 px views, coordinates
in the global frame).

Run (GPU6, from cellformer2/revision/):
    CUDA_VISIBLE_DEVICES=7 ../python_wrapper.sh build_cptac_stress.py --gpu 7

Output: ./data_cptac/robustness_task3_cptac.pkl
"""
import os, sys, argparse, pickle, random, tempfile
import numpy as np
import cv2
from tqdm import tqdm
from scipy import ndimage as ndi
from skimage.feature import peak_local_max

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nucseg_modules.nucseg_deeplabv3 import run_deeplabv3_seg

SLIDE_ROOT = '/data1/TumorGroup/DATA/public_database/slide/CPTAC'
COHORTS = ['BRCA', 'CCRCC', 'COAD', 'LUAD', 'OV', 'PDA', 'UCEC']
SCALES = [300, 400, 500, 600, 700, 800, 900]
GLOBAL_SIZE = 1000


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', default='0')
    p.add_argument('--slides_per_cohort', type=int, default=50)
    p.add_argument('--regions_per_slide', type=int, default=2)
    p.add_argument('--patch_size', type=int, default=56)
    p.add_argument('--min_cells', type=int, default=80)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--out', default='./data_cptac/robustness_task3_cptac.pkl')
    p.add_argument('--work', default=None,
                   help='reuse this work dir (resume after crash)')
    return p.parse_args()


def sample_regions(svs_path, k, rng):
    """Random 1000x1000 regions at level 0 with enough tissue."""
    import openslide
    try:
        slide = openslide.OpenSlide(svs_path)
    except Exception as e:
        print(f'  [skip] {svs_path}: {e}')
        return []
    w, h = slide.dimensions
    if w < GLOBAL_SIZE or h < GLOBAL_SIZE:
        slide.close(); return []
    regions = []
    tries = 0
    while len(regions) < k and tries < 12:
        tries += 1
        x = rng.randint(0, w - GLOBAL_SIZE)
        y = rng.randint(0, h - GLOBAL_SIZE)
        img = np.asarray(slide.read_region((x, y), 0,
                                           (GLOBAL_SIZE, GLOBAL_SIZE)).convert('RGB'))
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        tissue_frac = float((gray < 200).mean())
        if tissue_frac < 0.35 or tissue_frac > 0.995:
            continue
        regions.append(img)
    slide.close()
    return regions


def extract_cells(img_rgb, mask, patch_size=56):
    """Cell crops + (x, y) from a semantic mask (same recipe as task3 builder)."""
    _, binary = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    distance = ndi.distance_transform_edt(binary)
    coords = peak_local_max(distance, min_distance=11, labels=binary)
    if len(coords) == 0:
        return None, None
    patches, positions = [], []
    r = patch_size // 2
    h, w = img_rgb.shape[:2]
    for y, x in coords:
        y1, y2 = max(0, int(y - r)), min(h, int(y + r))
        x1, x2 = max(0, int(x - r)), min(w, int(x + r))
        crop = img_rgb[y1:y2, x1:x2]
        if crop.shape[0] != patch_size or crop.shape[1] != patch_size:
            crop = cv2.resize(crop, (patch_size, patch_size))
        patches.append(crop)
        positions.append([float(x), float(y)])
    return np.array(patches, dtype=np.uint8), np.array(positions, dtype=np.float32)


def main():
    opt = parse_args()
    rng = random.Random(opt.seed)
    os.makedirs(os.path.dirname(opt.out), exist_ok=True)
    if opt.work:
        work = opt.work
        os.makedirs(work, exist_ok=True)
    else:
        import glob as _g
        old = sorted(_g.glob('/tmp/cptac_stress_*'))
        work = old[-1] if old else tempfile.mkdtemp(prefix='cptac_stress_')
    print(f'work dir: {work}')

    # ── 1. sample slides ──
    slide_list = []
    for c in COHORTS:
        d = os.path.join(SLIDE_ROOT, c)
        svs = [os.path.join(d, f) for f in os.listdir(d) if f.endswith('.svs')]
        rng.shuffle(svs)
        for p in svs[:opt.slides_per_cohort]:
            slide_list.append((c, p))
    print(f'sampled {len(slide_list)} slides')

    # ── 2. extract regions (resume-aware: reuse cached PNGs) ──
    jobs = []   # (cohort, fname, img)
    cached = {f[:-4] for f in os.listdir(work) if f.endswith('.png')}
    for c, path in tqdm(slide_list, desc='sampling regions'):
        for j in range(opt.regions_per_slide):
            fname = f'{c}_{os.path.basename(path)[:24]}_{j}'
            if fname in cached:
                img = cv2.cvtColor(cv2.imread(os.path.join(work, fname + '.png')),
                                   cv2.COLOR_BGR2RGB)
                if img is not None and img.shape[:2] == (GLOBAL_SIZE, GLOBAL_SIZE):
                    jobs.append((c, fname, img))
                continue
            for img in sample_regions(path, 1, rng):
                p = os.path.join(work, fname + '.png')
                cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                jobs.append((c, fname, img))
    print(f'{len(jobs)} candidate regions')

    # ── 3. batch segmentation (skip if masks already saved) ──
    masks = {}
    to_seg = []
    for c, fname, img in jobs:
        mp = os.path.join(work, fname + '_mask.png')
        if os.path.exists(mp):
            masks[fname] = cv2.imread(mp, 0)
        else:
            to_seg.append(os.path.join(work, fname + '.png'))
    if to_seg:
        new_masks = run_deeplabv3_seg(to_seg, work, int(opt.gpu))
        for name, m in new_masks.items():
            cv2.imwrite(os.path.join(work, name + '_mask.png'), m)
            masks[name] = m
    print(f'segmented {len(masks)} regions')

    # ── 4. build task3-format entries (streaming, memory-light) ──
    entries = []
    for c, fname, img in tqdm(jobs, desc='building entries'):
        mask = masks.get(fname)
        if mask is None:
            continue
        masks[fname] = None  # free early
        gp, gpos = extract_cells(img, mask, opt.patch_size)
        if gp is None or len(gp) < opt.min_cells:
            continue
        entry = {
            'img_name': fname, 'tumor_type': c, 'coord_scale': float(GLOBAL_SIZE),
            'global': {'patches': gp, 'pos': gpos, 'img': img},
            'scales': {},
        }
        for s in SCALES:
            cx = rng.randint(s // 2, GLOBAL_SIZE - s // 2)
            cy = rng.randint(s // 2, GLOBAL_SIZE - s // 2)
            x1, y1 = cx - s // 2, cy - s // 2
            sub_img = img[y1:y1 + s, x1:x1 + s]
            sub_mask = mask[y1:y1 + s, x1:x1 + s]
            sp, spos = extract_cells(sub_img, sub_mask, opt.patch_size)
            if sp is None or len(sp) < 30:
                continue
            # coordinates in the GLOBAL frame (task3-fixed convention)
            spos_global = spos + np.array([x1, y1], dtype=np.float32)
            entry['scales'][s] = {'patches': sp, 'pos': spos_global, 'img': sub_img}
        if len(entry['scales']) >= 5:
            entries.append(entry)

    with open(opt.out, 'wb') as f:
        pickle.dump(entries, f)
    print(f'saved {len(entries)} entries -> {opt.out}')


if __name__ == '__main__':
    main()

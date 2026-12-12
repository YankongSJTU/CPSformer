"""
eval_suite.py — unified, training-consistent evaluation for the CPSformer revision.

Fixes vs. the legacy task scripts (these explain several number inconsistencies
flagged by Reviewer 1):
  1. legacy eval divided centroid coordinates by 1000 before feeding the model,
     squashing every positional-embedding index to 0 (training used raw pixels);
  2. legacy eval fed cell crops scaled to [0,1] without the ImageNet
     normalization used at training time;
  3. retrieval was reported as Top-1/Top-5/AvgCos only — this suite adds
     Recall@K (K=1,5,10), mAP, positive–negative similarity margins, bootstrap
     95% CIs, and paired tests between models.

Models:
  --kind legacy  : original MILCellModelmerge (checkpoints_zero, ablations)
  --kind v2      : MILCellModelV2 revision variants (models_v2.py)
  --kind enh     : Enhanced backbone (MILCellModelV2 node_input='uni2_cached',
                  node features computed live by UNI2 on cell crops — identical
                  preprocessing to extract_uni2_cellfeats.py: /255, 224 resize,
                  ImageNet norm, fp16 autocast)
  --kind fm      : foundation-model baselines (UNI2/GigaPATH/CONCH/TITAN/CHIEF/ResNet50)
  --kind cellmean_distilled : parameter-free control, mean of the frozen distilled
                  ResNet-18 cell features (the node input of the distilled model)
  --kind cellmean_uni2      : parameter-free control, mean of UNI2's cell-crop
                  features (the node input of the Enhanced backbone)

Tasks (features cached under ./feat_cache):
  task3 : cross-scale self-similarity retrieval   (robustness_task3_v3.pkl)
  task5 : stain / coordinate-jitter robustness    (task5_noise_1000_v1.pkl)
  taskB : topology/appearance permutation control (taskB_topology_control.pkl)
  taskD : clinical TNM stage triplets             (taskD_clinical_alignment_v2.pkl)

Usage:
  ../python_wrapper.sh eval_suite.py --kind v2 --ckpt ./checkpoints_revision/full_v2/best_model.pth --name CPSformer_v2_full --gpu 3
  ../python_wrapper.sh eval_suite.py --kind fm --name UNI2 --gpu 3
  ../python_wrapper.sh metrics_suite.py        # after extraction: metrics + CIs
"""
import os, sys, argparse, pickle, hashlib
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import MILCellModelmerge
try:
    from models import MILCellModelV2                # repository layout (scripts/models.py)
except ImportError:
    from models_v2 import MILCellModelV2            # cluster layout (revision/models_v2.py)

# the batteries were built under this root on the cluster that produced them; on another
# cluster set CPS_DATA_ROOT and CPS_CPTAC_ROOT instead of editing the paths
_ROOT = os.environ.get('CPS_DATA_ROOT', '/export/home/kongyan/project/newcellformer/data')
_CPTAC = os.environ.get('CPS_CPTAC_ROOT', './data_cptac')
DATA = {
    'task3': f'{_ROOT}/robustness_task3_v3.pkl',
    'task5': f'{_ROOT}/task5_noise_1000_v1.pkl',
    'taskB': f'{_ROOT}/taskB_topology_control.pkl',
    'taskD': f'{_ROOT}/taskD_clinical_alignment_v2.pkl',
    'task3_cptac': f'{_CPTAC}/robustness_task3_cptac.pkl',
    'task6': f'{_ROOT}/task6_multiscale_v2.pkl',
    'taskCq': f'{_ROOT}/taskC_queries.pkl',
    'taskCg': f'{_ROOT}/taskC_gallery.pkl',
    'taskC_cptac_q': f'{_CPTAC}/taskC_cptac_queries.pkl',
    'taskC_cptac_g': f'{_CPTAC}/taskC_cptac_gallery.pkl',
}

FM_PATHS = {
    'UNI2':     '/export/home/kongyan/software/UNI2/checkpoints/pytorch_model.bin',
    'GIGAPATH': '/export/home/kongyan/software/gigapath/pytorch_model.bin',
    'CONCH':    '/export/home/kongyan/software/CONCH/checkpoints/pytorch_model.bin',
    'TITAN':    '/export/home/kongyan/software/TITAN/checkpoints/model.safetensors',
    'CHIEF':    '/export/home/kongyan/software/CHIEF/model_weight/ctranspath.pth',
    'ResNet50': '/export/home/kongyan/software/model.safetensors',
}

IMEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
ISTD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ────────────────────────── model loading ──────────────────────────

def load_legacy(ckpt_path, device):
    m = MILCellModelmerge(num_classes=24).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt.get('model_state_dict', ckpt.get('model', ckpt))
    m.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()},
                      strict=False)
    m.eval()
    return m


def load_v2(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get('config', {}).get('preset', {})
    m = MILCellModelV2(
        num_classes=ckpt.get('num_classes', 22),
        distilled_path=None,          # encoder weights come from the checkpoint
        **cfg).to(device)
    sd = ckpt['model_state_dict']
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


def load_enh(ckpt_path, device):
    """Enhanced backbone: returns (uni2_encoder, cps_graph_model[, centroids]) —
    node features are produced by UNI2 at eval time exactly as during cache
    building.  Auto-detects the typed variant (type_embedding weights present)
    and architectural controls (app_only via mlp_mean, no_gat via absent
    gat_layers) from checkpoint metadata or state_dict keys."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt['model_state_dict']
    typed = any(k.startswith('type_embedding') for k in sd)
    preset = dict(ckpt.get('preset', {}))
    if not preset:
        if any(k.startswith('mlp_mean') for k in sd):
            preset = dict(graph_mode='none', set_encoder='mean', use_pos=False)
        elif not any(k.startswith('gat_layers') for k in sd):
            preset = dict(graph_mode='none', set_encoder='transformer', use_pos=True)
    m = MILCellModelV2(
        num_classes=ckpt.get('num_classes', 22),
        distilled_path=None,
        node_input='uni2_typed' if typed else 'uni2_cached',
        **preset).to(device)
    m.load_state_dict(sd, strict=True)
    m.eval()
    uni2 = load_fm('UNI2', device)
    if not typed:
        return (uni2, m)
    cz = np.load('uni2_celltypes/centroids_k16.npz')['c']
    return (uni2, m, torch.from_numpy(cz.astype(np.float32)).to(device))


def load_fm(name, device):
    import timm
    if name == 'ResNet50':
        from safetensors.torch import load_file
        model = timm.create_model('resnet50.a1_in1k', pretrained=False, num_classes=0)
        sd = load_file(FM_PATHS[name])
        model.load_state_dict(sd, strict=False)
    elif name == 'CONCH':
        # Official loader (2026-12-09 fix): the old bare-timm loader matched 0 of
        # the checkpoint's 175 visual.* keys under strict=False — a silent random
        # init, so every CONCH number produced before this fix is INVALID. Vision
        # tower only; transformers is stubbed because only the text tokenizer
        # (which we never use) imports it.
        import types as _types
        import sys as _sys
        _sys.modules.setdefault('transformers', _types.SimpleNamespace(
            PreTrainedTokenizerFast=object))
        _sys.path.insert(0, '/export/home/kongyan/software/CONCH')
        from conch.open_clip_custom import create_model_from_pretrained
        conch, _ = create_model_from_pretrained(
            'conch_ViT-B-16', checkpoint_path=FM_PATHS[name])

        class _ConchVision(torch.nn.Module):
            """Adapter: fm_feat calls model(x); 768-d unprojected tile features."""
            def __init__(self, m):
                super().__init__()
                self.conch = m
            def forward(self, x):
                return self.conch.encode_image(x, proj_contrast=False, normalize=False)
        model = _ConchVision(conch)
    elif name == 'GIGAPATH':
        kw = dict(model_name='vit_giant_patch14_224', img_size=224, patch_size=16,
                  depth=40, num_heads=24, init_values=1e-6, embed_dim=1536,
                  mlp_ratio=8192 / 1536, num_classes=0, no_embed_class=False,
                  mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
                  reg_tokens=0, dynamic_img_size=True)
        model = timm.create_model(**kw)
        ckpt = torch.load(FM_PATHS[name], map_location='cpu', weights_only=True)
        sd = ckpt.get('model', ckpt)
        model.load_state_dict({k.replace('tile_encoder.', '').replace('module.', ''): v
                               for k, v in sd.items()}, strict=True)
    elif name == 'CHIEF':
        # CTransPath (CHIEF tile encoder): use the official model definition
        # from models_ctran.ctranspath_v2 with key remapping — a plain timm
        # swin_tiny mismatches (the old strict=False loads silently mis-loaded).
        import sys
        sys.path.insert(0, '/export/home/kongyan/project/newcellformer')
        from models_ctran import ctranspath_v2
        from collections import OrderedDict
        model = ctranspath_v2()
        model.head = torch.nn.Identity()
        td = torch.load('/export/home/kongyan/software/CHIEF/model_weight/CHIEF_CTransPath.pth',
                        map_location='cpu')
        new_ckpt = OrderedDict()
        for k, v in td['model'].items():
            new_k = k
            if 'downsample' in k:
                parts = k.split('.')
                parts[1] = str(int(parts[1]) + 1)
                new_k = '.'.join(parts)
            if 'relative_position_index' in k or 'attn_mask' in k:
                continue
            new_ckpt[new_k] = v
        model.load_state_dict(new_ckpt, strict=True)
    elif name == 'TITAN':
        # 2026-12-09: this baseline was never valid. (a) The old bare-timm
        # loader matched 0 of the checkpoint's weights under strict=False
        # (silent random init) — all previous TITAN numbers are INVALID.
        # (b) TITAN is a slide-level aggregator: its checkpoint holds a
        # slide encoder + text tower, and its tile features ARE the CONCH
        # vision tower (see modeling_titan.return_conch). There is no
        # standalone TITAN tile encoder to benchmark at tile level.
        raise RuntimeError(
            "TITAN tile baseline invalid (random-init loader + not a tile "
            "model). Use the CONCH row (TITAN's tile encoder is CONCH's "
            "vision tower) or benchmark TITAN at slide level via "
            "software/TITAN/checkpoints/modeling_titan.py.")
    elif name == 'UNI2':
        kw = dict(model_name='vit_giant_patch14_224', img_size=224, patch_size=14,
                  depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
                  mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
                  mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
                  reg_tokens=8, dynamic_img_size=True)
        model = timm.create_model(**kw)
        model.load_state_dict(torch.load(FM_PATHS[name], map_location='cpu'), strict=True)
    model.to(device).eval()
    return model


# ────────────────────────── feature extraction ──────────────────────────

def cps_feat(model, view, device):
    """Training-consistent: /255 + ImageNet norm; RAW pixel coords (no /1000)."""
    if view is None:
        return None
    patches, pos = view.get('patches'), view.get('pos')
    if patches is None or len(patches) == 0 or pos is None or len(pos) == 0:
        return None
    try:
        t = torch.from_numpy(patches).float().permute(0, 3, 1, 2).to(device) / 255.0
        t = (t - IMEAN.to(device)) / ISTD.to(device)
        p = torch.from_numpy(np.asarray(pos, dtype=np.float32)).to(device)
        mask = torch.ones((1, t.size(0)), dtype=torch.bool, device=device)
        with torch.no_grad():
            feat, _, _ = model(t.unsqueeze(0), p.unsqueeze(0), mask)
        feat = F.normalize(feat.float(), p=2, dim=1).cpu().numpy().flatten()
        return feat if np.all(np.isfinite(feat)) else None
    except Exception as e:
        print(f'[WARN] cps_feat: {e}')
        return None


def fm_feat(model, img_np, device):
    """Image-level FM: tile into 224-windows (mean of normalized embeddings)."""
    if img_np is None:
        return None
    try:
        h, w = img_np.shape[:2]
        ps = 224
        t0 = torch.from_numpy(img_np).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
        if h <= ps and w <= ps:
            x = F.interpolate(t0, (ps, ps), mode='bilinear', align_corners=False)
            x = (x - IMEAN.to(device)) / ISTD.to(device)
            with torch.no_grad():
                f = model(x).float()
            f = F.normalize(f, p=2, dim=1)
            out = f.cpu().numpy().flatten()
            return out if np.all(np.isfinite(out)) else None
        feats = []
        step = ps if (h >= 2 * ps and w >= 2 * ps) else max(1, min(h, w) - ps + 1)
        for i in range(0, h - ps + 1, step):
            for j in range(0, w - ps + 1, step):
                crop = (t0[:, :, i:i + ps, j:j + ps] - IMEAN.to(device)) / ISTD.to(device)
                with torch.no_grad():
                    f = model(crop).float()
                feats.append(F.normalize(f, p=2, dim=1))
        out = torch.stack(feats, dim=1).mean(dim=1)
        out = F.normalize(out, p=2, dim=1).cpu().numpy().flatten()
        return out if np.all(np.isfinite(out)) else None
    except Exception as e:
        print(f'[WARN] fm_feat: {e}')
        return None


def enh_feat(models, view, device):
    """Enhanced backbone: UNI2 encodes cell crops (identical preprocessing to
    extract_uni2_cellfeats.py), graph stack consumes the 1536-d node features.
    For the typed variant a 3rd element (centroids) assigns cluster ids."""
    uni2, cps, *extra = models
    cents = extra[0] if extra else None
    if view is None:
        return None
    patches, pos = view.get('patches'), view.get('pos')
    if patches is None or len(patches) == 0 or pos is None or len(pos) == 0:
        return None
    try:
        t = torch.from_numpy(patches).float().permute(0, 3, 1, 2).to(device) / 255.0
        t = F.interpolate(t, (224, 224), mode='bilinear', align_corners=False)
        t = (t - IMEAN.to(device)) / ISTD.to(device)
        fs = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for s in range(0, t.size(0), 192):
                fs.append(uni2(t[s:s + 192]).float())
        f = torch.cat(fs)                                     # [n_cells, 1536]
        p = torch.from_numpy(np.asarray(pos, dtype=np.float32)).to(device)
        mask = torch.ones((1, f.size(0)), dtype=torch.bool, device=device)
        tids = None
        if cents is not None:                                 # typed variant
            fn = F.normalize(f, p=2, dim=1)
            tids = torch.argmax(fn @ cents.T, dim=1).unsqueeze(0)
        with torch.no_grad():
            feat, _, _ = cps(f.unsqueeze(0), p.unsqueeze(0), mask, tids)
        feat = F.normalize(feat.float(), p=2, dim=1).cpu().numpy().flatten()
        return feat if np.all(np.isfinite(feat)) else None
    except Exception as e:
        print(f'[WARN] enh_feat: {e}')
        return None


DISTILLED_CELL = '/export/home/kongyan/project/cellformer2/checkpoints_cell/model.pth'


def load_cellmean(host, device):
    """Frozen cell encoder of a cell-mean control: 'distilled' or 'uni2'."""
    if host == 'distilled':
        import torchvision
        enc = torchvision.models.resnet18(weights=None)
        enc.fc = torch.nn.Identity()
        enc.load_state_dict(torch.load(DISTILLED_CELL, map_location='cpu'))
        return enc.to(device).eval()
    return load_fm('UNI2', device)


def cellmean_feat(enc, view, device, host):
    """L2-normalised mean of the cell features; no coordinates, nothing trained."""
    if view is None:
        return None
    patches = view.get('patches')
    if patches is None or len(patches) == 0:
        return None
    try:
        t = torch.from_numpy(patches).float().permute(0, 3, 1, 2).to(device) / 255.0
        if host == 'uni2':                              # as extract_uni2_cellfeats.py
            t = F.interpolate(t, (224, 224), mode='bilinear', align_corners=False)
        t = (t - IMEAN.to(device)) / ISTD.to(device)
        fs = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=(host == 'uni2')):
            for s in range(0, t.size(0), 256):
                fs.append(enc(t[s:s + 256]).float())
        out = F.normalize(torch.cat(fs).mean(0), p=2, dim=0).cpu().numpy().flatten()
        return out if np.all(np.isfinite(out)) else None
    except Exception as e:
        print(f'[WARN] cellmean_feat: {e}')
        return None


def get_feat(model, kind, view, device):
    if kind.startswith('cellmean_'):
        return cellmean_feat(model, view, device, kind.split('_', 1)[1])
    if kind == 'fm':
        return fm_feat(model, view.get('img') if view else None, device)
    if kind == 'enh':
        return enh_feat(model, view, device)
    return cps_feat(model, view, device)


# ────────────────────────── task walkers ──────────────────────────
# Each returns {view_key: feature} entries + metadata; features cached to npz.

def walk_task3(dataset, model, kind, device):
    out = []
    for k, entry in enumerate(dataset):
        rec = {}
        g = get_feat(model, kind, entry['global'], device)
        if g is None:
            continue
        rec['global'] = g
        for s, view in entry['scales'].items():
            f = get_feat(model, kind, view, device)
            if f is not None:
                rec[f's{s}'] = f
        if len(rec) >= 3:
            out.append(rec)
    return out


def walk_task5(bundle, model, kind, device):
    out = []
    for entry in bundle['results']:
        rec = {}
        base = get_feat(model, kind, entry['clean'], device)
        if base is None:
            continue
        rec['clean'] = base
        for s, view in entry.get('stain_noise', {}).items():
            v = dict(view)
            v.setdefault('pos', entry['clean'].get('pos'))
            f = get_feat(model, kind, v, device)
            if f is not None:
                rec[f'stain{s}'] = f
        for sig, pos in entry.get('pos_noise', {}).items():
            v = {'patches': entry['clean'].get('patches'), 'pos': pos,
                 'img': entry['clean'].get('img')}
            f = get_feat(model, kind, v, device)
            if f is not None:
                rec[f'pos{sig}'] = f
        out.append(rec)
    return out


def walk_taskB(dataset, model, kind, device):
    out = []
    for entry in dataset:
        rec = {'tumor': entry.get('tumor_type', 'unk')}
        ok = True
        for key in ('original', 'tsas', 'tfas'):
            f = get_feat(model, kind, entry.get(key), device)
            if f is None:
                ok = False
                break
            rec[key] = f
        if ok:
            out.append(rec)
    return out


def walk_taskD(dataset, model, kind, device):
    out = []
    for entry in dataset:
        rec = {}
        ok = True
        for key in ('query', 'pos', 'neg'):
            f = get_feat(model, kind, entry.get(key), device)
            if f is None:
                ok = False
                break
            rec[key] = f
        if ok:
            out.append(rec)
    return out


def walk_task6(dataset, model, kind, device):
    """task6 entries store nested views under 'sub_views' instead of 'scales'."""
    out = []
    for entry in dataset:
        rec = {}
        g = get_feat(model, kind, entry['global'], device)
        if g is None:
            continue
        rec['global'] = g
        for s, view in entry['sub_views'].items():
            f = get_feat(model, kind, view, device)
            if f is not None:
                rec[f's{s}'] = f
        if len(rec) >= 3:
            out.append(rec)
    return out


def walk_taskC(queries, gallery, model, kind, device):
    """queries pkl = {'queries': [entries], 'pixel_sim_topK': {qname: {gname: sim}}};
    gallery pkl = [entries].  Entries carry top-level patches/pos/img."""
    q_list = queries.get('queries', queries) if isinstance(queries, dict) else queries
    pstk = queries.get('pixel_sim_topK', {}) if isinstance(queries, dict) else {}
    g_recs = []
    for j, entry in enumerate(gallery):
        f = get_feat(model, kind, entry, device)
        if f is None:
            continue
        g_recs.append((j, f, entry.get('tumor_type', '?')))
    gidx = {j: k for k, (j, _, _) in enumerate(g_recs)}

    flat_q = []
    for qi, entry in enumerate(q_list):
        f = get_feat(model, kind, entry, device)
        if f is None:
            continue
        qtype = entry.get('tumor_type', '?')
        hn = []
        for gj, sim in (pstk.get(qi) or {}).items():
            gj = int(gj)
            if gj >= len(gallery) or gallery[gj].get('tumor_type') == qtype:
                continue
            if gj in gidx:
                hn.append((gidx[gj], float(sim)))
        flat_q.append((f, qtype, hn))
    return {'g': g_recs, 'q': flat_q}


WALKERS = {'task3': walk_task3, 'task3_cptac': walk_task3, 'taskB': walk_taskB,
           'taskD': walk_taskD, 'task6': walk_task6}


def run_task(task, model, kind, name, device, cache_dir='./feat_cache'):
    if task == 'task5':
        with open(DATA[task], 'rb') as f:
            bundle = pickle.load(f)
        recs = walk_task5(bundle, model, kind, device)
        del bundle
    elif task in ('taskC', 'taskC_cptac'):
        qk, gk = (('taskC_cptac_q', 'taskC_cptac_g') if task == 'taskC_cptac'
                  else ('taskCq', 'taskCg'))
        with open(DATA[qk], 'rb') as f:
            queries = pickle.load(f)
        with open(DATA[gk], 'rb') as f:
            gallery = pickle.load(f)
        recs = walk_taskC(queries, gallery, model, kind, device)
        del queries, gallery
    else:
        with open(DATA[task], 'rb') as f:
            dataset = pickle.load(f)
        recs = WALKERS[task](dataset, model, kind, device)
        del dataset

    os.makedirs(cache_dir, exist_ok=True)
    out = os.path.join(cache_dir, f'{task}__{name}.npz')
    if task in ('taskC', 'taskC_cptac'):
        arrays = {}
        arrays['n_g'] = np.array(len(recs['g']))
        for k, (j, f, lab) in enumerate(recs['g']):
            arrays[f'g{k}'] = f.astype(np.float32)
            arrays[f'gl{k}'] = np.array(lab)
        arrays['n_q'] = np.array(len(recs['q']))
        hn_idx, hn_off = [], [0]
        for i, (f, lab, hn) in enumerate(recs['q']):
            arrays[f'q{i}'] = f.astype(np.float32)
            arrays[f'ql{i}'] = np.array(lab)
            hn_idx.extend(h for h, _ in hn)
            hn_off.append(len(hn_idx))
        arrays['hn_idx'] = np.array(hn_idx, dtype=np.int64)
        arrays['hn_off'] = np.array(hn_off, dtype=np.int64)
        np.savez_compressed(out, **arrays)
        print(f'  taskC [{name}]: {len(recs["q"])} queries, {len(recs["g"])} gallery -> {out}', flush=True)
        return out
    np.savez_compressed(out, **{f'{i}__{k}': v.astype(np.float32)
                                for i, r in enumerate(recs)
                                for k, v in r.items() if isinstance(v, np.ndarray)})
    print(f'  {task} [{name}]: {len(recs)} records -> {out}', flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', required=True,
                    choices=['legacy', 'v2', 'enh', 'fm', 'cellmean_distilled', 'cellmean_uni2'])
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--name', required=True)
    ap.add_argument('--gpu', default='3')
    ap.add_argument('--tasks', default='task3,task5,taskB,taskD')
    ap.add_argument('--cache_dir', default='./feat_cache')
    args = ap.parse_args()
    # GPU selection must come from the shell env (see train_variant.py note)
    print(f'CVD={os.environ.get("CUDA_VISIBLE_DEVICES", "unset(=gpu0)")}', flush=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.kind == 'legacy':
        model = load_legacy(args.ckpt, device)
    elif args.kind == 'v2':
        model = load_v2(args.ckpt, device)
    elif args.kind == 'enh':
        model = load_enh(args.ckpt, device)
    elif args.kind.startswith('cellmean_'):
        model = load_cellmean(args.kind.split('_', 1)[1], device)
    else:
        model = load_fm(args.name, device)

    for task in args.tasks.split(','):
        run_task(task, model, args.kind, args.name, device, args.cache_dir)

    del model
    torch.cuda.empty_cache()
    print('done.')


if __name__ == '__main__':
    main()

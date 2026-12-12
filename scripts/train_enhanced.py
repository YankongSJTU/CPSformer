"""
train_enhanced.py — pre-train the CPSformer graph stack directly on cached
UNI2 cell features (the "Enhanced-v2" backbone: the plug-and-play decoder
trained at pre-training level on its host's features).

Views are constructed in FEATURE space with the same geometry as the image
pipeline: rotated-rectangle retention (60-99%) and axis-aligned square crop
(0.3-0.9 side fraction), operating on centroids.

Usage:
  CUDA_VISIBLE_DEVICES=2 ../python_wrapper.sh train_enhanced.py --gpu 2
"""
import os, sys, argparse, json, random, pickle
import numpy as np
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models_v2 import MILCellModelV2
from utils.utils import NTXentLoss
import torch.nn.functional as F

PKL = '/export/home/kongyan/project/newcellformer/data/merged_train_1000_watershed.pkl'
# architecture presets of the controlled variants (the losses are set on the command line:
# --w_con 0 is the no-SAC control); 'full' is CPSformer-E itself
VARIANTS = {
    'full': dict(),
    'app_only': dict(graph_mode='none', set_encoder='mean', use_pos=False),   # mean pool, no coordinates
    'no_gat': dict(graph_mode='none', set_encoder='transformer', use_pos=True),
}
FEAT_DIR = './uni2_cellfeats'


def rotated_rect_view(pos, frac):
    """Boolean keep-mask: rotated rectangle with area fraction `frac`."""
    n = pos.shape[0]
    cx, cy = pos[:, 0].mean(), pos[:, 1].mean()
    rx = 1000 * np.sqrt(frac) / 2
    ry = 1000 * np.sqrt(frac) / 2
    theta = np.random.rand() * 2 * np.pi
    c, s = np.cos(theta), np.sin(theta)
    dx, dy = pos[:, 0] - cx, pos[:, 1] - cy
    u = dx * c + dy * s
    v = -dx * s + dy * c
    return (np.abs(u) <= rx) & (np.abs(v) <= ry)


def square_view(pos, frac):
    """Boolean keep-mask: axis-aligned square of side fraction `frac`."""
    side = 1000 * frac
    ox = np.random.rand() * (1000 - side)
    oy = np.random.rand() * (1000 - side)
    return (pos[:, 0] >= ox) & (pos[:, 0] < ox + side) & \
           (pos[:, 1] >= oy) & (pos[:, 1] < oy + side)


def make_view(feats, pos, tids=None):
    """Apply a random geometric view; return (feats, pos[, tids]) subsets."""
    if np.random.rand() < 0.5:
        keep = rotated_rect_view(pos, 0.6 + 0.4 * np.random.rand())
    else:
        keep = square_view(pos, 0.3 + 0.6 * np.random.rand())
    if keep.sum() < 8:
        keep = np.ones(len(pos), dtype=bool)
    if tids is None:
        return feats[keep], pos[keep]
    return feats[keep], pos[keep], tids[keep]


def cal_loss(f1, f2, ntxent):
    l_con = ntxent(f1, f2)
    f1n = F.normalize(f1, dim=1)
    sim = f1n @ f1n.T
    off = sim - torch.diag(torch.diag(sim))
    l_div = torch.clamp(torch.norm(off, p='fro') / max(len(f1), 1), max=1.0)
    l_ins = ((sim ** 2).sum() - len(f1)) / (len(f1) * (len(f1) - 1))
    return l_con, l_div, l_ins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=48)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--temp', type=float, default=0.1)
    ap.add_argument('--alpha', type=float, default=0.1)
    ap.add_argument('--gamma', type=float, default=0.1)
    ap.add_argument('--delta', type=float, default=0.8)
    ap.add_argument('--w_con', type=float, default=None,
                    help='weight of the contrastive term (default 1-alpha-gamma); 0 = no-SAC control')
    ap.add_argument('--variant', default='full', choices=list(VARIANTS))
    ap.add_argument('--max_cells', type=int, default=2500)
    ap.add_argument('--typed', action='store_true',
                    help='add phenotype-cluster type embeddings (uni2_typed mode; '
                         'requires uni2_celltypes/{pi}.npy from cluster_ids.py)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--resume', action='store_true', default=True)
    args = ap.parse_args()
    if args.out is None:
        if args.variant != 'full':                          # never overwrite CPSformer-E itself
            args.out = f'./checkpoints_revision_bneval/enh_{args.variant}'
        else:
            args.out = './checkpoints_revision/full_v2_enh_typed' if args.typed \
                else './checkpoints_revision/full_v2_enh'
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device('cuda')

    print('[enh] loading index pkl ...', flush=True)
    with open(PKL, 'rb') as f:
        d = pickle.load(f)
    N = len(d['x_imgname'])
    feats_cache = {}
    def load_feats(pi):
        if pi not in feats_cache:
            with np.load(os.path.join(FEAT_DIR, f'{pi}.npz')) as z:
                feats_cache[pi] = z['f']
        return feats_cache[pi]
    idx = np.arange(N)
    tr_idx, va_idx = train_test_split(idx, test_size=0.1,
                                      stratify=d['x_tumor'], random_state=42)
    labels = d['x_tumor']
    classes = sorted(set(labels))
    lmap = {c: i for i, c in enumerate(classes)}
    print(f'[enh] {N} patches, {len(classes)} classes', flush=True)
    positions = d['x_nucpatch_pos']

    tids_cache = {}
    def load_tids(pi):
        if pi not in tids_cache:
            tids_cache[pi] = np.load(os.path.join('uni2_celltypes', f'{pi}.npy'))
        return tids_cache[pi]

    model = MILCellModelV2(num_classes=len(classes), distilled_path=None,
                           node_input='uni2_typed' if args.typed else
                           'uni2_cached', **VARIANTS[args.variant]).to(device)
    tp = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[enh] trainable params {tp:,}', flush=True)

    start_ep = 0
    os.makedirs(args.out, exist_ok=True)
    last = os.path.join(args.out, 'last_model.pth')
    opt = optim.AdamW((p for p in model.parameters() if p.requires_grad),
                      lr=args.lr, weight_decay=1e-5)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = GradScaler()
    if args.resume and os.path.exists(last):
        ck = torch.load(last, map_location='cuda', weights_only=False)
        model.load_state_dict(ck['model_state_dict'])
        start_ep = ck['epoch'] + 1
        for _ in range(start_ep):
            sched.step()
        print(f'[enh] resumed at epoch {start_ep}', flush=True)

    log_path = os.path.join(args.out, 'epoch_log.csv')
    if not os.path.exists(log_path):
        with open(log_path, 'w') as f:
            f.write('epoch,lr,train_loss,val_loss,minutes\n')
    ntxent = NTXentLoss(batch_size=args.batch, temperature=args.temp, device='cuda')
    cls_crit = nn.CrossEntropyLoss()
    w_con = (1 - args.alpha - args.gamma) if args.w_con is None else args.w_con

    def run_epoch(idxs, train):
        model.train(train)
        torch.set_grad_enabled(train)
        losses = []
        random.shuffle(idxs)
        B = args.batch
        for s in range(0, len(idxs) - B, B):
            batch = idxs[s:s + B]
            z1, z2, lab = [], [], []
            ok = True
            for pi in batch:
                f = load_feats(pi)
                if len(f) < 8:
                    ok = False; break
                t = load_tids(pi) if args.typed else None
                if len(f) > args.max_cells:
                    sel = np.random.choice(len(f), args.max_cells, replace=False)
                    f = f[sel]
                    p = np.asarray(positions[pi])[sel]
                    if t is not None:
                        t = t[sel]
                else:
                    p = np.asarray(positions[pi])
                if args.typed:
                    f1, p1, t1 = make_view(f, p, t)
                    f2, p2, t2 = make_view(f, p, t)
                    z1.append((torch.from_numpy(f1.astype(np.float32)),
                               torch.from_numpy(p1.astype(np.float32)),
                               torch.from_numpy(t1.astype(np.int64))))
                    z2.append((torch.from_numpy(f2.astype(np.float32)),
                               torch.from_numpy(p2.astype(np.float32)),
                               torch.from_numpy(t2.astype(np.int64))))
                else:
                    f1, p1 = make_view(f, p)
                    f2, p2 = make_view(f, p)
                    z1.append((torch.from_numpy(f1.astype(np.float32)),
                               torch.from_numpy(p1.astype(np.float32))))
                    z2.append((torch.from_numpy(f2.astype(np.float32)),
                               torch.from_numpy(p2.astype(np.float32))))
                lab.append(lmap[labels[pi]])
            if not ok:
                continue

            def pad(views):
                Nm = max(vw[0].size(0) for vw in views)
                Bv = len(views)
                Fv = torch.zeros(Bv, Nm, views[0][0].size(1))
                Pv = torch.zeros(Bv, Nm, 2)
                Mv = torch.zeros(Bv, Nm, dtype=torch.bool)
                for i, vw in enumerate(views):
                    Fv[i, :vw[0].size(0)] = vw[0]
                    Pv[i, :vw[1].size(0)] = vw[1]
                    Mv[i, :vw[0].size(0)] = True
                if len(views[0]) == 3:
                    Tv = torch.zeros(Bv, Nm, dtype=torch.long)
                    for i, vw in enumerate(views):
                        Tv[i, :vw[2].size(0)] = vw[2]
                    return Fv.to(device), Pv.to(device), Mv.to(device), Tv.to(device)
                return Fv.to(device), Pv.to(device), Mv.to(device)

            with autocast():
                z1v, _, logits1 = model(*pad(z1))
                z2v, _, _ = model(*pad(z2))
                l_con, l_div, l_ins = cal_loss(z1v, z2v, ntxent)
                l_cls = cls_crit(logits1, torch.tensor(lab, device=device))
                loss = (w_con * l_con + args.gamma * l_div
                        + args.alpha * l_ins + args.delta * l_cls)
            if torch.isnan(loss):
                continue
            if train:
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 5.0)
                scaler.step(opt); scaler.update()
            losses.append(loss.item())
        return float(np.mean(losses)) if losses else float('nan')

    best = float('inf')
    for ep in range(start_ep, args.epochs):
        t0 = datetime.now()
        tr = run_epoch(list(tr_idx), True)
        va = run_epoch(list(va_idx), False)
        sched.step()
        mins = (datetime.now() - t0).total_seconds() / 60
        with open(log_path, 'a') as f:
            f.write(f'{ep},{opt.param_groups[0]["lr"]:.2e},{tr:.4f},{va:.4f},{mins:.1f}\n')
        print(f'[enh] ep{ep} tr={tr:.3f} va={va:.3f} ({mins:.0f} min)', flush=True)
        ck = {'epoch': ep, 'num_classes': len(classes), 'variant': args.variant,
              'preset': VARIANTS[args.variant], 'model_state_dict': model.state_dict()}
        if va < best:
            best = va
            torch.save(ck, os.path.join(args.out, 'best_model.pth'))
        torch.save(ck, last)
    print('[enh] DONE', flush=True)


if __name__ == '__main__':
    main()

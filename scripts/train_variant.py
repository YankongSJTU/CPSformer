"""
train_variant.py — single-GPU trainer for the CPSformer revision variants.

Run (on GPU6, from cellformer2/revision/):
    ../python_wrapper.sh train_variant.py --variant full_v2 --gpu 3
    ../python_wrapper.sh train_variant.py --variant k1_only --gpu 3

Variant presets (see models_v2.MILCellModelV2 for semantics):
    full_v2       : two-scale graph (local7 + global ranks 8..39), edge weights ON
    k1_only       : local-scale graph only
    k2_only       : global-scale graph only
    full_v2_noew  : two-scale graph, edge weights OFF (Eq. 1 ablation)
    coord_only    : shared learnable node embedding, no visual input (R1.2 control)
    random_init   : random-init ResNet-18 encoder instead of distilled (R1.5 control)
    gcn           : GCN graph-encoder baseline (R2.5)
    sage          : GraphSAGE graph-encoder baseline (R2.5)
    no_sac        : full_v2 architecture, scale-agnostic contrastive term removed
    no_cls        : full_v2 architecture, auxiliary tumour-type loss removed
    app_only      : appearance-only mean pool of the cell features (no coordinates,
                    no graph, no transformer), same objective
    no_gat        : transformer over the positioned cell set, no graph layers

--bn_eval keeps the frozen cell encoder in evaluation mode during training (its
BatchNorm then uses the stored running statistics instead of the statistics of
each padded chunk).  Default off = the recipe every checkpoint before 2026-12-10
was trained with.
"""

import os
import argparse
import json
import random
import pickle
import numpy as np
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # cellformer2/
try:
    from models import MILCellModelV2                # repository layout (scripts/models.py)
except ImportError:
    from models_v2 import MILCellModelV2            # cluster layout (revision/models_v2.py)
from models import random_subgraph_crop
from utils.DataSets import DatasetLoaderV2
from utils.utils import NTXentLoss, cal_loss5, custom_collate_fn, mask_cell_features

VARIANTS = {
    "full_v2":      dict(graph_mode="multi", use_edge_weights=True,  node_input="visual",    encoder_init="distilled"),
    "k1_only":      dict(graph_mode="k1",    use_edge_weights=True,  node_input="visual",    encoder_init="distilled"),
    "k2_only":      dict(graph_mode="k2",    use_edge_weights=True,  node_input="visual",    encoder_init="distilled"),
    "full_v2_noew": dict(graph_mode="multi", use_edge_weights=False, node_input="visual",    encoder_init="distilled"),
    "coord_only":   dict(graph_mode="multi", use_edge_weights=True,  node_input="coord_only", encoder_init="distilled"),
    "random_init":  dict(graph_mode="multi", use_edge_weights=True,  node_input="visual",    encoder_init="random"),
    "gcn":          dict(graph_mode="gcn",   use_edge_weights=True,  node_input="visual",    encoder_init="distilled"),
    "sage":         dict(graph_mode="sage",  use_edge_weights=True,  node_input="visual",    encoder_init="distilled"),
    # attribution controls added 2026-12-10
    "no_sac":       dict(graph_mode="multi", use_edge_weights=True,  node_input="visual",    encoder_init="distilled"),
    "no_cls":       dict(graph_mode="multi", use_edge_weights=True,  node_input="visual",    encoder_init="distilled"),
    "app_only":     dict(graph_mode="none",  set_encoder="mean", use_pos=False,
                         node_input="visual", encoder_init="distilled"),
    "no_gat":       dict(graph_mode="none",  set_encoder="transformer", use_pos=True,
                         node_input="visual", encoder_init="distilled"),
}
# loss-weight overrides of the variants (all other settings identical to full_v2)
LOSS_OVERRIDES = {
    "no_sac": {"w_con": 0.0},     # (1-alpha-gamma)*L_con dropped
    "no_cls": {"delta": 0.0},     # auxiliary tumour-type cross-entropy dropped
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--variant', type=str, required=True, choices=list(VARIANTS))
    p.add_argument('--gpu', type=str, default='3')
    p.add_argument('--merged_pkl', type=str,
                   default='/export/home/kongyan/project/newcellformer/data/merged_train_1000_watershed.pkl')
    p.add_argument('--distilled_cell_path', type=str,
                   default='/export/home/kongyan/project/cellformer2/checkpoints_cell/model.pth')
    p.add_argument('--out_root', type=str, default='./checkpoints_revision')
    p.add_argument('--epoch_count', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--alpha', type=float, default=0.1)   # instance loss weight
    p.add_argument('--gamma', type=float, default=0.1)   # diversity loss weight
    p.add_argument('--delta', type=float, default=0.8)   # auxiliary cls loss weight
    p.add_argument('--temp', type=float, default=0.1)
    p.add_argument('--val_split', type=float, default=0.1)
    p.add_argument('--num_workers', type=int, default=6)
    p.add_argument('--prefetch_factor', type=int, default=2,
                   help='batches prepared ahead per worker (about 2 GB of host memory each)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--encoder_chunk_size', type=int, default=1024)
    p.add_argument('--save_every', type=int, default=10)
    p.add_argument('--grad_ckpt', action='store_true',
                   help='enable transformer gradient checkpointing (low-VRAM GPUs)')
    p.add_argument('--resume', action='store_true', default=True)
    p.add_argument('--w_con', type=float, default=None,
                   help='weight of the scale-agnostic contrastive term (default 1-alpha-gamma)')
    p.add_argument('--bn_eval', action='store_true',
                   help='keep the frozen cell encoder in eval mode during training')
    return p.parse_args()


def build_loaders(opt):
    print(f"[{datetime.now():%H:%M:%S}] loading pkl (this takes a few minutes) ...", flush=True)
    with open(opt.merged_pkl, 'rb') as f:
        full_data = pickle.load(f)
    print(f"  {len(full_data['x_imgname'])} patches loaded", flush=True)

    idx = np.arange(len(full_data['x_imgname']))
    tr_idx, va_idx = train_test_split(
        idx, test_size=opt.val_split,
        stratify=full_data['x_tumor'], random_state=opt.seed)

    def slice_d(d, ids):
        return {k: [v[i] for i in ids] for k, v in d.items()}

    tr_ds = DatasetLoaderV2(slice_d(full_data, tr_idx), is_train=True)
    va_ds = DatasetLoaderV2(slice_d(full_data, va_idx), is_train=False)
    va_ds.label_map = tr_ds.label_map

    # release the big dict before training loop
    del full_data

    tr_loader = DataLoader(tr_ds, batch_size=opt.batch_size, shuffle=True,
                           num_workers=opt.num_workers,
                           prefetch_factor=opt.prefetch_factor if opt.num_workers > 0 else None,
                           collate_fn=custom_collate_fn,
                           drop_last=True, pin_memory=True, persistent_workers=True)
    va_loader = DataLoader(va_ds, batch_size=opt.batch_size, shuffle=False,
                           num_workers=2, collate_fn=custom_collate_fn, pin_memory=True)
    return tr_loader, va_loader, len(tr_ds.label_map)


def run_epoch(loader, model, optimizer, scaler, ntxent_loss, cls_criterion, opt,
              epoch, is_train=True):
    model.train(is_train)
    if opt.bn_eval and getattr(model, 'cell_encoder', None) is not None:
        model.cell_encoder.eval()          # frozen prior: fixed BatchNorm statistics
    torch.set_grad_enabled(is_train)
    tot_loss = tot_con = tot_cls = 0.0
    count = 0
    tag = 'tr' if is_train else 'va'
    desc = f"Ep{epoch} [{tag}]-{opt.variant}"
    for (x_patches, x_masks, _names, labels, pos) in tqdm(loader, desc=desc, mininterval=30):
        if x_patches.numel() == 0:
            continue
        x_patches = x_patches.cuda(); x_masks = x_masks.cuda()
        pos = pos.cuda(); labels = labels.cuda()

        v1_p, v1_pos, v1_m = mask_cell_features(x_patches, pos, x_masks)
        v2_p, v2_pos, v2_m = random_subgraph_crop(x_patches, pos, x_masks, 0.3, 0.9)

        if (torch.isnan(v1_p).any() or torch.isnan(v2_p).any()):
            continue

        with autocast():
            feat1, _, logits1 = model(v1_p, v1_pos, v1_m)
            feat2, _, _ = model(v2_p, v2_pos, v2_m)
            if torch.isnan(feat1).any() or torch.isnan(feat2).any():
                continue
            l_con, _, _, _, l_div, l_ins = cal_loss5(feat1, feat2, ntxent_loss)
            l_cls = cls_criterion(logits1, labels)
            w_con = (1 - opt.alpha - opt.gamma) if opt.w_con is None else opt.w_con
            loss = (w_con * l_con
                    + opt.gamma * l_div
                    + opt.alpha * l_ins
                    + opt.delta * l_cls)
            if torch.isnan(loss):
                continue

        if is_train:
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

        tot_loss += loss.item(); tot_con += l_con.item(); tot_cls += l_cls.item()
        count += 1
    n = max(count, 1)
    return tot_loss / n, tot_con / n, tot_cls / n


def main():
    opt = parse_args()
    for k, v in LOSS_OVERRIDES.get(opt.variant, {}).items():
        setattr(opt, k, v)
    # NOTE: GPU selection MUST come from the shell environment
    # (CUDA_VISIBLE_DEVICES=N set before python starts); setting it here is too
    # late because the import chain has already initialised CUDA.
    print(f'CVD={os.environ.get("CUDA_VISIBLE_DEVICES", "unset(=gpu0)")}', flush=True)
    random.seed(opt.seed); np.random.seed(opt.seed); torch.manual_seed(opt.seed)

    out_dir = os.path.join(opt.out_root, opt.variant)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump({**vars(opt), 'preset': VARIANTS[opt.variant]}, f, indent=2)

    tr_loader, va_loader, num_classes = build_loaders(opt)
    print(f"classes={num_classes}", flush=True)

    model = MILCellModelV2(
        num_classes=num_classes,
        distilled_path=opt.distilled_cell_path,
        encoder_chunk_size=opt.encoder_chunk_size,
        use_gradient_checkpointing=opt.grad_ckpt,
        **VARIANTS[opt.variant],
    ).cuda()

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"params total={total_p:,} trainable={train_p:,}", flush=True)

    optimizer = optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=opt.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.epoch_count)
    scaler = GradScaler()
    ntxent = NTXentLoss(batch_size=opt.batch_size, temperature=opt.temp, device='cuda')
    cls_crit = nn.CrossEntropyLoss()

    # resume (after the scheduler exists: the cosine schedule is advanced to the epoch reached)
    start_epoch = 0
    last_path = os.path.join(out_dir, 'last_model.pth')
    best_val = float('inf')
    if opt.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location='cuda', weights_only=False)
        model.load_state_dict(ck['model_state_dict'])
        start_epoch = ck['epoch'] + 1
        if 'optimizer' in ck:
            optimizer.load_state_dict(ck['optimizer'])
            scaler.load_state_dict(ck['scaler'])
            best_val = ck['best_val']
        print(f'resumed from {last_path} (epoch {ck["epoch"]}, best val {best_val:.4f})', flush=True)
        for _ in range(start_epoch):
            scheduler.step()

    log_path = os.path.join(out_dir, 'epoch_log.csv')
    if not os.path.exists(log_path):
        with open(log_path, 'w') as f:
            f.write('epoch,lr,train_loss,train_con,train_cls,val_loss,val_con,val_cls,minutes\n')

    for epoch in range(start_epoch, opt.epoch_count):
        t0 = datetime.now()
        tr = run_epoch(tr_loader, model, optimizer, scaler, ntxent, cls_crit, opt, epoch, True)
        va = run_epoch(va_loader, model, optimizer, scaler, ntxent, cls_crit, opt, epoch, False)
        scheduler.step()
        mins = (datetime.now() - t0).total_seconds() / 60

        with open(log_path, 'a') as f:
            f.write(f"{epoch},{optimizer.param_groups[0]['lr']:.2e},"
                    f"{tr[0]:.4f},{tr[1]:.4f},{tr[2]:.4f},"
                    f"{va[0]:.4f},{va[1]:.4f},{va[2]:.4f},{mins:.1f}\n")
        print(f"[{datetime.now():%H:%M:%S}] ep{epoch} tr={tr[0]:.3f} va={va[0]:.3f} "
              f"({mins:.0f} min)", flush=True)

        ckpt = {'epoch': epoch, 'num_classes': num_classes,
                'model_state_dict': model.state_dict(),
                'config': {**vars(opt), 'preset': VARIANTS[opt.variant]}}
        if va[0] < best_val:
            best_val = va[0]
            torch.save(ckpt, os.path.join(out_dir, 'best_model.pth'))
        if (epoch + 1) % opt.save_every == 0 or epoch == opt.epoch_count - 1:
            torch.save({**ckpt, 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                        'best_val': best_val}, os.path.join(out_dir, 'last_model.pth'))

    print("done.", flush=True)


if __name__ == '__main__':
    main()

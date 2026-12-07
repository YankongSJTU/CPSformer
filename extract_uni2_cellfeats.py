"""
extract_uni2_cellfeats.py — cache UNI2 features for every cell crop in the
training pkl (for the Enhanced-backbone experiment: pre-train the CPSformer
graph stack directly on UNI2 node features).

Sharded by GPU: run one process per CUDA device with --shard i/N.
Output: ./uni2_cellfeats/{img_idx}.npz  (feats fp16 [n_cells,1536])

Usage (GPU6, GPUs 1-6 in parallel):
  for i in 1 2 3 4 5 6; do
    CUDA_VISIBLE_DEVICES=$i nohup ../python_wrapper.sh extract_uni2_cellfeats.py --shard $i/7 --name w$i > logs_uni2cache_$i.out 2>&1 &
  done
"""
import os, sys, argparse, pickle
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PKL = '/export/home/kongyan/project/newcellformer/data/merged_train_1000_watershed.pkl'
OUT = './uni2_cellfeats'
UNI2_CKPT = '/export/home/kongyan/software/UNI2/checkpoints/pytorch_model.bin'
IMEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
ISTD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_uni2(device):
    import timm
    kw = dict(model_name='vit_giant_patch14_224', img_size=224, patch_size=14,
              depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
              mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
              mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
              reg_tokens=8, dynamic_img_size=True)
    m = timm.create_model(**kw)
    m.load_state_dict(torch.load(UNI2_CKPT, map_location='cpu'), strict=True)
    return m.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--name', default='w0')
    ap.add_argument('--batch', type=int, default=192)
    args = ap.parse_args()
    i, n = map(int, args.shard.split('/'))
    device = torch.device('cuda')

    print(f'[{args.name}] shard {i}/{n} loading pkl ...', flush=True)
    with open(PKL, 'rb') as f:
        d = pickle.load(f)
    N = len(d['x_imgname'])
    idxs = list(range(i, N, n))
    print(f'[{args.name}] total {N} patches, this shard {len(idxs)}', flush=True)

    os.makedirs(OUT, exist_ok=True)
    model = load_uni2(device)
    mean, std = IMEAN.to(device), ISTD.to(device)

    for k, pi in enumerate(idxs):
        outf = os.path.join(OUT, f'{pi}.npz')
        if os.path.exists(outf):
            continue
        crops = d['x_nucpatch'][pi]          # [n,56,56,3] uint8
        if crops is None or len(crops) == 0:
            np.savez_compressed(outf, f=np.zeros((0, 1536), dtype=np.float16))
            continue
        x = torch.from_numpy(crops).float().permute(0, 3, 1, 2).to(device) / 255.0
        x = F.interpolate(x, (224, 224), mode='bilinear', align_corners=False)
        x = (x - mean) / std
        feats = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for s in range(0, x.size(0), args.batch):
                f = model(x[s:s + args.batch]).float()
                feats.append(f.cpu())
        feats = torch.cat(feats).numpy().astype(np.float16)
        np.savez_compressed(outf, f=feats)
        if k % 50 == 0:
            print(f'[{args.name}] {k}/{len(idxs)} (patch {pi}, {len(crops)} cells)', flush=True)
    print(f'[{args.name}] SHARD DONE', flush=True)


if __name__ == '__main__':
    main()

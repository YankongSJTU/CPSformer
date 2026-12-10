"""
FM-CPSformer MSI Model
======================
Improved aggregation model for MSI prediction using pre-computed UNI2 features.

Key improvements over original FM-CPSformer:
  - Safe sparse attention (no NaN from all-inf rows)
  - Configurable projection dimension (d_model: 256/768)
  - Optional skip connection from input features to output
  - Optional GAT (can be disabled for simpler architecture)
  - Binary MSI classifier head
  - L2 normalize with zero-vector protection

Author: Yan Kong
Date: 2026-07-31
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.utils import coalesce


# ─────────────────────────────────────────────────────────────────────────────
# Position embedding (same as original)
# ─────────────────────────────────────────────────────────────────────────────

class PositionEmbedding2D_SingleSample(nn.Module):
    """Learnable 2D position embedding for nucleus centroids."""
    def __init__(self, max_x=1001, max_y=1001, d_model=256):
        super().__init__()
        assert d_model % 2 == 0
        self.max_x = max_x
        self.max_y = max_y
        self.d_model = d_model

        self.x_embedding = nn.Sequential(
            nn.Embedding(max_x, d_model // 2),
            nn.Linear(d_model // 2, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model // 2),
        )
        self.y_embedding = nn.Sequential(
            nn.Embedding(max_y, d_model // 2),
            nn.Linear(d_model // 2, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model // 2),
        )
        nn.init.xavier_uniform_(self.x_embedding[0].weight)
        nn.init.xavier_uniform_(self.y_embedding[0].weight)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """positions: [N, 2] raw pixel coords [0, max_x)"""
        x_idx = positions[:, 0].clamp(0, self.max_x - 1).long()
        y_idx = positions[:, 1].clamp(0, self.max_y - 1).long()
        return torch.cat([self.x_embedding(x_idx), self.y_embedding(y_idx)], dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# Safe sparse attention (fixes NaN from all-inf rows)
# ─────────────────────────────────────────────────────────────────────────────

class SafeSparseMultiheadAttention(nn.Module):
    """
    Sparse multi-head attention that guarantees at least one valid
    key per query row, preventing NaN from softmax over all-inf inputs.
    """
    def __init__(self, embed_dim, num_heads, sparsity_factor=0.3, **kwargs):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, **kwargs)
        self.sparsity_factor = sparsity_factor

    def forward(self, query, key, value, key_padding_mask=None):
        Q, K = query.size(1), key.size(1)
        device = query.device

        # Random sparse mask
        keep = torch.rand(Q, K, device=device) < self.sparsity_factor

        # Ensure each query row has at least one valid key (no all-inf row)
        for i in range(Q):
            if not keep[i].any():
                keep[i, torch.randint(0, K, (1,), device=device)] = True

        attn_mask = torch.zeros(Q, K, device=device)
        attn_mask[~keep] = float("-inf")

        return self.attn(query, key, value,
                         attn_mask=attn_mask,
                         key_padding_mask=key_padding_mask)


# ─────────────────────────────────────────────────────────────────────────────
# Graph construction (same as original)
# ─────────────────────────────────────────────────────────────────────────────

def generate_edge_index_with_position(
    pos: torch.Tensor,
    k: int = 8,
    max_distance: float = 2.0,
    global_k: int = 7,
    global_weight_factor: float = 0.3,
):
    """Build two-scale KNN graph from raw pixel coordinates."""
    if pos.dim() == 1:
        pos = pos.unsqueeze(0)
    n, device = pos.size(0), pos.device

    if n <= 1:
        return (torch.zeros((2, 0), dtype=torch.long, device=device),
                torch.zeros(0, device=device))

    actual_k = min(k, n)
    actual_global_k = min(global_k, n - 1)

    mu = pos.mean(dim=0, keepdim=True)
    sig = pos.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-8)
    pos_n = (pos - mu) / sig

    D = torch.cdist(pos_n, pos_n)

    _, col_l = D.topk(actual_k, dim=1, largest=False)
    row_l = torch.arange(n, device=device).view(-1, 1).expand(n, actual_k)
    ei_local = torch.stack([row_l.reshape(-1), col_l.reshape(-1)])
    ew_local = torch.exp(-D[ei_local[0], ei_local[1]] / max_distance)

    if actual_global_k > 0:
        _, col_g_full = D.topk(actual_global_k + 1, dim=1, largest=False)
        col_g = col_g_full[:, 1:]
        row_g = torch.arange(n, device=device).view(-1, 1).expand(n, actual_global_k)
        ei_global = torch.stack([row_g.reshape(-1), col_g.reshape(-1)])
        ew_global = global_weight_factor * torch.exp(
            -D[ei_global[0], ei_global[1]] / max_distance)
    else:
        ei_global = torch.zeros((2, 0), dtype=torch.long, device=device)
        ew_global = torch.zeros(0, device=device)

    ei = torch.cat([ei_local, ei_global], dim=1)
    ew = torch.cat([ew_local, ew_global])
    ei, ew = coalesce(ei, ew, n, 'max')
    return ei, ew


# ─────────────────────────────────────────────────────────────────────────────
# FM-CPSformer MSI Aggregation Model
# ─────────────────────────────────────────────────────────────────────────────

class FM_CPSformer_MSI_Agg(nn.Module):
    """
    Aggregation module for MSI prediction using pre-computed UNI2 features.

    Takes per-patch cell features [B, N, 1536] and positions [B, N, 2],
    outputs slide-level MSI features [B, output_dim] and logits [B, 2].

    Args:
        input_dim:       Dimension of input features (1536 for UNI2)
        d_model:         Internal model dimension (256 or 768)
        hidden_dim:      Transformer feedforward dimension
        num_heads:       Number of attention heads
        num_layers:      Number of Transformer layers
        output_dim:      Output feature dimension
        num_gat_layers:  Number of GAT layers (0 to disable GAT)
        use_gat:         Whether to use GAT layers
        use_skip:        Whether to add skip connection from input
        gat_k_local:     Local KNN neighbors
        gat_k_global:    Global KNN neighbors
        sparsity_factor: Sparse attention sparsity (fraction of entries kept)
    """

    def __init__(
        self,
        input_dim=1536,
        d_model=256,
        hidden_dim=1024,
        num_heads=2,
        num_layers=2,
        output_dim=1024,
        num_gat_layers=2,
        use_gat=True,
        use_skip=False,
        gat_k_local=8,
        gat_k_global=7,
        sparsity_factor=0.3,
    ):
        super().__init__()

        self.d_model = d_model
        self.output_dim = output_dim
        self.use_gat = use_gat
        self.use_skip = use_skip
        self.gat_k_local = gat_k_local
        self.gat_k_global = gat_k_global

        # 1. Feature projection
        self.embedding = nn.Linear(input_dim, d_model)

        # 2. Position embedding
        self.position_embedding = PositionEmbedding2D_SingleSample(
            max_x=1001, max_y=1001, d_model=d_model)

        # 3. GAT layers (optional)
        self.gat_layers = nn.ModuleList()
        if use_gat and num_gat_layers > 0:
            self.gat_layers = nn.ModuleList([
                GATConv(d_model, d_model // num_heads, heads=num_heads, concat=True)
                for _ in range(num_gat_layers)
            ])
        self.layer_norm = nn.LayerNorm(d_model)

        # 4. Transformer
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads,
            dim_feedforward=hidden_dim, batch_first=True)
        self.shared_transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # 5. Dual pooling
        self.num_queries = 4
        self.query_embed = nn.Embedding(self.num_queries, d_model)
        self.attention_pooling = SafeSparseMultiheadAttention(
            embed_dim=d_model, num_heads=num_heads,
            batch_first=True, sparsity_factor=sparsity_factor)

        # 6. MLP
        self.mlp = nn.Sequential(
            nn.Linear(d_model * (1 + self.num_queries), 1024),
            nn.ReLU(), nn.LayerNorm(1024), nn.Dropout(0.3),
            nn.Linear(1024, output_dim),
            nn.ReLU(), nn.LayerNorm(output_dim),
            nn.Linear(output_dim, output_dim),
        )

        # 7. Skip connection
        if use_skip:
            self.skip_proj = nn.Linear(input_dim, output_dim)

        # 8. MSI binary classifier
        self.classifier = nn.Sequential(
            nn.Linear(output_dim, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 2),
        )

    def forward(self, x, pos, mask):
        """
        Args:
            x:    [B, N_max, 1536]  pre-computed UNI2 cell features
            pos:  [B, N_max, 2]     raw pixel coords [0, 1000)
            mask: [B, N_max]        1=real cell, 0=padding
        Returns:
            final_feature: [B, output_dim]  L2-normalized slide feature
            logits:        [B, 2]           MSI classification logits
        """
        B, N_max, D = x.shape
        device = x.device

        # Step 1: Project to d_model
        embedded = self.embedding(x)  # [B, N_max, d_model]

        # Step 2: GAT (per-sample due to variable graphs)
        if self.use_gat and len(self.gat_layers) > 0:
            gat_out, pad_mask = [], []
            for i in range(B):
                vm = mask[i].bool()
                feat = embedded[i][vm]  # [N_v, d]
                ppos = pos[i][vm]      # [N_v, 2]

                if feat.size(0) == 0:
                    gat_out.append(torch.zeros(N_max, self.d_model, device=device))
                    pad_mask.append(torch.ones(N_max, dtype=torch.bool, device=device))
                    continue

                # Position embedding
                pos_emb = self.position_embedding(ppos)  # [N_v, d]
                x_graph = feat + pos_emb * 2.0

                # Build graph
                ei, ew = generate_edge_index_with_position(
                    ppos, k=self.gat_k_local, global_k=self.gat_k_global)

                # GAT layers with residual
                for gat in self.gat_layers:
                    res = x_graph
                    x_graph = gat(x_graph, ei, ew)
                    x_graph = self.layer_norm(x_graph + res)

                # Pad back to N_max
                full = torch.zeros(N_max, self.d_model, device=device)
                full[vm] = x_graph
                gat_out.append(full)
                pad_mask.append(~vm)

            gat_out = torch.stack(gat_out)    # [B, N_max, d]
            pad_mask = torch.stack(pad_mask)   # [B, N_max]
        else:
            # No GAT: add position embedding to projected features directly
            gat_out = []
            pad_mask = []
            for i in range(B):
                vm = mask[i].bool()
                feat = embedded[i][vm]  # [N_v, d]
                ppos = pos[i][vm]      # [N_v, 2]

                if feat.size(0) == 0:
                    gat_out.append(torch.zeros(N_max, self.d_model, device=device))
                    pad_mask.append(torch.ones(N_max, dtype=torch.bool, device=device))
                    continue

                pos_emb = self.position_embedding(ppos)
                x_feat = feat + pos_emb * 2.0

                full = torch.zeros(N_max, self.d_model, device=device)
                full[vm] = x_feat
                gat_out.append(full)
                pad_mask.append(~vm)

            gat_out = torch.stack(gat_out)
            pad_mask = torch.stack(pad_mask)

        # Step 3: Transformer
        tr_out = self.shared_transformer(gat_out, src_key_padding_mask=pad_mask)
        tr_out = self.layer_norm(tr_out)

        # Step 4: Dual pooling
        # 4a: mask-aware mean pooling
        mexp = mask.unsqueeze(-1).float()
        pooled_mean = (tr_out * mexp).sum(1) / (mexp.sum(1).clamp(min=1.0))  # [B, d]

        # 4b: sparse-attention query pooling
        Q = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1).float()
        pooled_q, _ = self.attention_pooling(Q, tr_out.float(), tr_out.float(),
                                              key_padding_mask=pad_mask)
        pooled_q = pooled_q.reshape(B, -1)  # [B, 4d]

        # Step 5: MLP -> safe L2-norm
        combined = torch.cat([pooled_mean, pooled_q], dim=-1)
        mlp_out = self.mlp(combined)

        # Skip connection
        if self.use_skip:
            input_mean = x.mean(dim=1)  # [B, 1536]
            skip_feat = self.skip_proj(input_mean)  # [B, output_dim]
            mlp_out = mlp_out + skip_feat

        # Safe L2 normalize (avoid NaN on zero vectors)
        final_feature = mlp_out
        norm = final_feature.norm(p=2, dim=1, keepdim=True).clamp(min=1e-6)
        final_feature = final_feature / norm

        # Step 6: MSI classifier
        logits = self.classifier(final_feature)

        return final_feature, logits


# ─────────────────────────────────────────────────────────────────────────────
# Inference-only version (no classifier)
# ─────────────────────────────────────────────────────────────────────────────

class FM_CPSformer_MSI_Inference(nn.Module):
    """Lightweight version for feature extraction only."""

    def __init__(
        self,
        input_dim=1536,
        d_model=256,
        hidden_dim=1024,
        num_heads=2,
        num_layers=2,
        output_dim=1024,
        num_gat_layers=2,
        use_gat=True,
        use_skip=False,
        gat_k_local=8,
        gat_k_global=7,
        sparsity_factor=0.3,
    ):
        super().__init__()

        self.d_model = d_model
        self.output_dim = output_dim
        self.use_gat = use_gat
        self.use_skip = use_skip
        self.gat_k_local = gat_k_local
        self.gat_k_global = gat_k_global

        # Projection
        self.embedding = nn.Linear(input_dim, d_model)

        # Position embedding
        self.position_embedding = PositionEmbedding2D_SingleSample(
            max_x=1001, max_y=1001, d_model=d_model)

        # GAT layers (optional)
        self.gat_layers = nn.ModuleList()
        if use_gat and num_gat_layers > 0:
            self.gat_layers = nn.ModuleList([
                GATConv(d_model, d_model // num_heads, heads=num_heads, concat=True)
                for _ in range(num_gat_layers)
            ])
        self.layer_norm = nn.LayerNorm(d_model)

        # Transformer
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads,
            dim_feedforward=hidden_dim, batch_first=True)
        self.shared_transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # Dual pooling
        self.num_queries = 4
        self.query_embed = nn.Embedding(self.num_queries, d_model)
        self.attention_pooling = SafeSparseMultiheadAttention(
            embed_dim=d_model, num_heads=num_heads,
            batch_first=True, sparsity_factor=sparsity_factor)

        # MLP
        self.mlp = nn.Sequential(
            nn.Linear(d_model * (1 + self.num_queries), 1024),
            nn.ReLU(), nn.LayerNorm(1024), nn.Dropout(0.3),
            nn.Linear(1024, output_dim),
            nn.ReLU(), nn.LayerNorm(output_dim),
            nn.Linear(output_dim, output_dim),
        )

        # Skip connection
        if use_skip:
            self.skip_proj = nn.Linear(input_dim, output_dim)

    def forward(self, x, pos, mask):
        """Returns only final_feature [B, output_dim]."""
        B, N_max, D = x.shape
        device = x.device

        embedded = self.embedding(x)

        if self.use_gat and len(self.gat_layers) > 0:
            gat_out, pad_mask = [], []
            for i in range(B):
                vm = mask[i].bool()
                feat = embedded[i][vm]
                ppos = pos[i][vm]

                if feat.size(0) == 0:
                    gat_out.append(torch.zeros(N_max, self.d_model, device=device))
                    pad_mask.append(torch.ones(N_max, dtype=torch.bool, device=device))
                    continue

                pos_emb = self.position_embedding(ppos)
                x_graph = feat + pos_emb * 2.0

                ei, ew = generate_edge_index_with_position(
                    ppos, k=self.gat_k_local, global_k=self.gat_k_global)

                for gat in self.gat_layers:
                    res = x_graph
                    x_graph = gat(x_graph, ei, ew)
                    x_graph = self.layer_norm(x_graph + res)

                full = torch.zeros(N_max, self.d_model, device=device)
                full[vm] = x_graph
                gat_out.append(full)
                pad_mask.append(~vm)

            gat_out = torch.stack(gat_out)
            pad_mask = torch.stack(pad_mask)
        else:
            gat_out = []
            pad_mask = []
            for i in range(B):
                vm = mask[i].bool()
                feat = embedded[i][vm]
                ppos = pos[i][vm]

                if feat.size(0) == 0:
                    gat_out.append(torch.zeros(N_max, self.d_model, device=device))
                    pad_mask.append(torch.ones(N_max, dtype=torch.bool, device=device))
                    continue

                pos_emb = self.position_embedding(ppos)
                x_feat = feat + pos_emb * 2.0

                full = torch.zeros(N_max, self.d_model, device=device)
                full[vm] = x_feat
                gat_out.append(full)
                pad_mask.append(~vm)

            gat_out = torch.stack(gat_out)
            pad_mask = torch.stack(pad_mask)

        tr_out = self.shared_transformer(gat_out, src_key_padding_mask=pad_mask)
        tr_out = self.layer_norm(tr_out)

        mexp = mask.unsqueeze(-1).float()
        pooled_mean = (tr_out * mexp).sum(1) / (mexp.sum(1).clamp(min=1.0))

        Q = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1).float()
        pooled_q, _ = self.attention_pooling(Q, tr_out.float(), tr_out.float(),
                                              key_padding_mask=pad_mask)
        pooled_q = pooled_q.reshape(B, -1)

        combined = torch.cat([pooled_mean, pooled_q], dim=-1)
        mlp_out = self.mlp(combined)

        if self.use_skip:
            input_mean = x.mean(dim=1)
            skip_feat = self.skip_proj(input_mean)
            mlp_out = mlp_out + skip_feat

        norm = mlp_out.norm(p=2, dim=1, keepdim=True).clamp(min=1e-6)
        final_feature = mlp_out / norm

        return final_feature

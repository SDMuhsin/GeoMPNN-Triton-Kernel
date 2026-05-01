"""PERCEIVER-PNN — Partitioned-latent-set cross-attention for AirfRANS.

Novel mechanism (Phase 4):
  A fixed-size latent set Z is partitioned into a boundary half Z_b and a
  volume half Z_v. The per-field cross-attention decoder's *scope* is
  conditional on the output region — surface-pressure queries cross-attend
  ONLY to Z_b, decoupling surface gradient flow from volume statistics.

Engineering scaffolding (inherited from baseline + ARC):
  * Per-node feature vector with sine positional encoding (≈ baseline's
    ``canonical_coords`` + ``coord_basis``).
  * Per-field decoder (one cross-attn + small MLP head per output field).
  * No atomic-add; no zero-init on multi-layer heads (HARM lesson #1).
  * BF16 autocast inside the model; FP32 on aggregations / outputs.

Design dims (default, ≈ 3.5 M params):
  H = 256 latent / hidden dim
  M_b = 128 boundary latents
  M_v = 128 volume latents
  L_self = 4 self-attention layers (first 2 within-partition, last 2 full)
  4 fields × 1 cross-attention decoder layer + small head
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------- node features

def _sine_encoding(x: torch.Tensor, n_freq: int = 4, base: float = 1.0) -> torch.Tensor:
    """Per-component sin/cos positional encoding.

    x: (..., D). Output: (..., D * 2 * n_freq).
    Frequencies: base, 2 base, 4 base, ... 2^(n_freq-1) base.
    """
    freqs = (base * (2.0 ** torch.arange(n_freq, device=x.device, dtype=x.dtype)))
    # x: (..., D) -> (..., D, n_freq)
    xf = x.unsqueeze(-1) * freqs                                # (..., D, F)
    return torch.cat([xf.sin(), xf.cos()], dim=-1).flatten(-2)  # (..., D*2F)


def _node_features(
    x_pos: torch.Tensor,            # (N, 2)
    n_surf: torch.Tensor,           # (N, 2)
    is_surf: torch.Tensor,          # (N,) bool
    sdf: torch.Tensor,              # (N,)
    u_inf: torch.Tensor,            # (2,)
    nu: torch.Tensor,               # ()
) -> torch.Tensor:
    """Per-node raw features. 9 base + 16 sin(x_pos) + 8 sin(sdf) = 33-dim."""
    N = x_pos.shape[0]
    log_sdf = torch.log1p(sdf.clamp(min=0.0)).view(N, 1)
    is_s = is_surf.float().view(N, 1)
    u_b = u_inf.view(1, 2).expand(N, 2)
    log_re = torch.log((u_inf.norm() + 1e-8) / (nu + 1e-8)).view(1, 1).expand(N, 1)

    base = torch.cat([
        x_pos,                        # 2
        log_sdf,                      # 1
        n_surf,                       # 2 (zero for volume)
        is_s,                         # 1
        u_b,                          # 2
        log_re,                       # 1
    ], dim=-1)                        # (N, 9)

    pe_pos = _sine_encoding(x_pos, n_freq=4, base=math.pi)         # 16
    pe_sdf = _sine_encoding(log_sdf, n_freq=4, base=math.pi * 0.5) # 8

    return torch.cat([base, pe_pos, pe_sdf], dim=-1)               # (N, 33)


_FEATURE_DIM = 33


# ------------------------------------------------------- attention modules

class CrossAttention(nn.Module):
    """Single-layer cross-attention with optional pre-LN + FFN."""

    def __init__(self, dim: int, n_heads: int = 4, ffn_ratio: int = 0,
                 q_dim: int = None, kv_dim: int = None):
        super().__init__()
        q_dim = q_dim or dim
        kv_dim = kv_dim or dim
        self.q_norm = nn.LayerNorm(q_dim)
        self.kv_norm = nn.LayerNorm(kv_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=n_heads, batch_first=True,
            kdim=kv_dim, vdim=kv_dim,
        )
        self.q_proj = (nn.Linear(q_dim, dim, bias=False)
                       if q_dim != dim else nn.Identity())
        self.ffn = None
        if ffn_ratio > 0:
            self.ffn_norm = nn.LayerNorm(dim)
            self.ffn = nn.Sequential(
                nn.Linear(dim, dim * ffn_ratio),
                nn.GELU(),
                nn.Linear(dim * ffn_ratio, dim),
            )

    def forward(self, q, kv, attn_mask=None):
        # q: (B, M, D_q); kv: (B, N, D_kv); attn_mask: (B*H, M, N) bool, True=mask out.
        # Returns (B, M, D)
        qn = self.q_norm(q)
        kn = self.kv_norm(kv)
        qp = self.q_proj(qn)
        out, _ = self.attn(qp, kn, kn, attn_mask=attn_mask, need_weights=False)
        x = qp + out
        if self.ffn is not None:
            x = x + self.ffn(self.ffn_norm(x))
        return x


class SelfAttention(nn.Module):
    """Pre-norm transformer block (self-attn + FFN)."""

    def __init__(self, dim: int, n_heads: int = 4, ffn_ratio: int = 2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_ratio),
            nn.GELU(),
            nn.Linear(dim * ffn_ratio, dim),
        )

    def forward(self, x):
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        x = x + self.ffn(self.norm2(x))
        return x


# ---------------------------------------------------------------- model

class PerceiverPnnModel(nn.Module):
    def __init__(
        self,
        hidden: int = 256,
        n_heads: int = 4,
        ffn_ratio: int = 2,
        m_b: int = 128,
        m_v: int = 128,
        n_self_partitioned: int = 2,
        n_self_full: int = 2,
        n_decoder_heads: int = 4,
        head_hidden: int = 128,
        num_fields: int = 4,
        pressure_field_idx: int = 2,
        encode_subsample_v: int = 16384,
    ):
        super().__init__()
        self.H = hidden
        self.M_b = m_b
        self.M_v = m_v
        self.num_fields = num_fields
        self.pressure_field_idx = pressure_field_idx
        self.encode_subsample_v = encode_subsample_v

        # Per-node feature MLP: F_in -> H/2 -> H
        self.node_mlp = nn.Sequential(
            nn.Linear(_FEATURE_DIM, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, hidden),
        )

        # Learnable latent queries
        self.q_b = nn.Parameter(torch.randn(m_b, hidden) * (hidden ** -0.5))
        self.q_v = nn.Parameter(torch.randn(m_v, hidden) * (hidden ** -0.5))

        # Init cross-attentions (no FFN, just attention)
        self.init_attn_b = CrossAttention(hidden, n_heads, ffn_ratio=0)
        self.init_attn_v = CrossAttention(hidden, n_heads, ffn_ratio=0)

        # Latent self-attention stack
        self.self_partitioned = nn.ModuleList(
            [SelfAttention(hidden, n_heads, ffn_ratio)
             for _ in range(n_self_partitioned)])
        self.self_full = nn.ModuleList(
            [SelfAttention(hidden, n_heads, ffn_ratio)
             for _ in range(n_self_full)])

        # Per-field decoders: cross-attn + small head MLP
        self.field_attns = nn.ModuleList(
            [CrossAttention(hidden, n_decoder_heads, ffn_ratio=0)
             for _ in range(num_fields)])
        self.field_heads = nn.ModuleList(
            [nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, head_hidden),
                nn.GELU(),
                nn.Linear(head_hidden, 1),
             ) for _ in range(num_fields)])
        # HARM lesson #1: do NOT zero-init the last linear of multi-layer heads.
        # Use small random init (default torch init); zero only the bias.
        for h in self.field_heads:
            last = h[-1]
            nn.init.normal_(last.weight, std=0.02)
            nn.init.zeros_(last.bias)

    # ------------------------------------------------------------- encode

    def encode_latents(
        self,
        x_pos, n_surf, is_surf, sdf, u_inf, nu,
    ):
        """Compute Z_b, Z_v (and per-node features for re-use in decoding)."""
        feats = _node_features(x_pos, n_surf, is_surf, sdf, u_inf, nu)  # (N, F)
        h = self.node_mlp(feats)                                         # (N, H)

        s_idx = is_surf.nonzero(as_tuple=True)[0]
        v_idx = (~is_surf).nonzero(as_tuple=True)[0]

        # Encode boundary latents from all surface nodes (small set, ~1k).
        h_b = h[s_idx].unsqueeze(0)                                      # (1, Ns, H)
        z_b = self.init_attn_b(self.q_b.unsqueeze(0), h_b)               # (1, M_b, H)

        # Encode volume latents from a random subset of volume nodes (cap memory).
        if self.training and self.encode_subsample_v > 0 and v_idx.numel() > self.encode_subsample_v:
            sub = torch.randperm(v_idx.numel(), device=v_idx.device)[:self.encode_subsample_v]
            v_sub = v_idx[sub]
        else:
            cap = self.encode_subsample_v if self.encode_subsample_v > 0 else v_idx.numel()
            v_sub = v_idx[:cap] if v_idx.numel() > cap else v_idx
        h_v = h[v_sub].unsqueeze(0)                                      # (1, Nv', H)
        z_v = self.init_attn_v(self.q_v.unsqueeze(0), h_v)               # (1, M_v, H)

        # Within-partition self-attention (preserve boundary identity).
        for blk in self.self_partitioned:
            z_b = blk(z_b)
            z_v = blk(z_v)

        # Full self-attention over the concatenated set (allow b<->v mixing).
        z = torch.cat([z_b, z_v], dim=1)                                 # (1, M, H)
        for blk in self.self_full:
            z = blk(z)
        z_b = z[:, :self.M_b]
        z_v = z[:, self.M_b:]
        return z_b, z_v, h

    # ------------------------------------------------------------- decode

    def decode_at_queries(self, z_b, z_v, h_q, q_is_surf):
        """Per-field cross-attention. Pressure on surface queries is masked
        to attend only to Z_b.

        z_b: (1, M_b, H), z_v: (1, M_v, H), h_q: (Nq, H), q_is_surf: (Nq,) bool.
        Returns (Nq, F_out).
        """
        Nq = h_q.shape[0]
        z_full = torch.cat([z_b, z_v], dim=1)                            # (1, M, H)
        # We'll process all queries in one batch element.
        h_q_b = h_q.unsqueeze(0)                                          # (1, Nq, H)

        outs = []
        for f in range(self.num_fields):
            if f == self.pressure_field_idx:
                # Surface-pressure queries: attend ONLY to Z_b. Volume: full.
                # Build per-query attn mask: (Nq, M) bool, True = blocked.
                M_total = z_full.shape[1]
                # mask[q, m] = True iff q is surface AND m is a volume index.
                vol_mask = torch.zeros(M_total, device=h_q.device, dtype=torch.bool)
                vol_mask[self.M_b:] = True                                # (M,)
                qmask = q_is_surf.view(Nq, 1) & vol_mask.view(1, M_total) # (Nq, M)
                # MultiheadAttention accepts a (Nq, M) bool mask broadcast to heads when
                # batch_first=True and we pass attn_mask without batch dim: float -inf
                # at masked positions is the safe form.
                attn_mask = torch.zeros(Nq, M_total, device=h_q.device,
                                        dtype=h_q.dtype)
                attn_mask = attn_mask.masked_fill(qmask, float("-inf"))
                pred_f = self.field_attns[f](h_q_b, z_full, attn_mask=attn_mask)
            else:
                pred_f = self.field_attns[f](h_q_b, z_full)
            pred_f = pred_f.squeeze(0)                                    # (Nq, H)
            outs.append(self.field_heads[f](pred_f))                      # (Nq, 1)

        return torch.cat(outs, dim=-1)                                    # (Nq, F)

    # ---------------------------------------------------- training-time forward

    def forward(self, x_pos, n_surf, is_surf, sdf, u_inf, nu, query_idx):
        z_b, z_v, h_all = self.encode_latents(x_pos, n_surf, is_surf, sdf, u_inf, nu)
        h_q = h_all[query_idx]
        q_is_surf = is_surf[query_idx]
        return self.decode_at_queries(z_b, z_v, h_q, q_is_surf)

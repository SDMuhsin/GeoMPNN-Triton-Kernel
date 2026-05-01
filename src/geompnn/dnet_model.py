"""DNET — Dual-Network with auxiliary drag/lift heads.

Run-2 candidate 2 (after PERCEIVER-PNN blacklisted; see blacklist.md #6).

Novel mechanism (Phase 4 paradigm hybrid 5+6, with explicit rank fix):
  Two structurally separate compute paths, plus auxiliary integral heads:
    (i) Volume network: per-node MLP with attention-pooled sample latent.
        Outputs (u_x, u_y, p_vol, ν_t) at every node (volume + surface).
   (ii) Surface 1-D transformer: surface nodes ordered by arc-length, with
        relative positional encoding. Outputs surface pressure refinement.
  (iii) Aux heads: predict (drag_coef, lift_coef) directly from a small
        boundary-summary encoder. Rank loss term explicitly preserves
        drag-Spearman at convergence (PERCEIVER's blacklist 6 lesson 1).

Engineering scaffolding inherited (visible from baseline artifacts):
  * Sign-symmetric log on pressure ONLY (lesson 3 from blacklist 6:
    velocity should NOT use symlog — exp-amplification at high values).
  * Per-field decoder structure (4 separate per-field heads).
  * Best-ckpt save policy + grad-clip + BF16-inside-FP32-outside.

Default dims (estimated 3.6 M params at H=256):
  H = 256 hidden
  M_summary = 64 sample-summary latents
  L_volume_self = 2 self-attn layers on summary
  L_surface_seq = 4 1-D transformer layers (d=192)
  4 per-field heads + 1 aux drag/lift head
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sine_encoding(x: torch.Tensor, n_freq: int = 4, base: float = 1.0) -> torch.Tensor:
    freqs = (base * (2.0 ** torch.arange(n_freq, device=x.device, dtype=x.dtype)))
    xf = x.unsqueeze(-1) * freqs
    return torch.cat([xf.sin(), xf.cos()], dim=-1).flatten(-2)


def _node_features(
    x_pos, n_surf, is_surf, sdf, u_inf, nu,
):
    N = x_pos.shape[0]
    log_sdf = torch.log1p(sdf.clamp(min=0.0)).view(N, 1)
    is_s = is_surf.float().view(N, 1)
    u_b = u_inf.view(1, 2).expand(N, 2)
    log_re = torch.log((u_inf.norm() + 1e-8) / (nu + 1e-8)).view(1, 1).expand(N, 1)
    base = torch.cat([x_pos, log_sdf, n_surf, is_s, u_b, log_re], dim=-1)
    pe_pos = _sine_encoding(x_pos, n_freq=4, base=math.pi)
    pe_sdf = _sine_encoding(log_sdf, n_freq=4, base=math.pi * 0.5)
    return torch.cat([base, pe_pos, pe_sdf], dim=-1)


_FEATURE_DIM = 33


class CrossAttention(nn.Module):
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
        qn = self.q_norm(q)
        kn = self.kv_norm(kv)
        qp = self.q_proj(qn)
        out, _ = self.attn(qp, kn, kn, attn_mask=attn_mask, need_weights=False)
        x = qp + out
        if self.ffn is not None:
            x = x + self.ffn(self.ffn_norm(x))
        return x


class SelfAttention(nn.Module):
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


class DnetModel(nn.Module):
    def __init__(
        self,
        hidden: int = 256,
        n_heads: int = 4,
        ffn_ratio: int = 2,
        m_summary: int = 64,
        n_self_summary: int = 2,
        head_hidden: int = 192,
        n_decoder_layers: int = 1,
        surface_dim: int = 192,
        n_surface_layers: int = 3,
        num_fields: int = 4,
        pressure_field_idx: int = 2,
        encode_subsample_v: int = 16384,
        aux_hidden: int = 128,
    ):
        super().__init__()
        self.H = hidden
        self.M = m_summary
        self.num_fields = num_fields
        self.pressure_field_idx = pressure_field_idx
        self.encode_subsample_v = encode_subsample_v
        self.surface_dim = surface_dim

        # Shared per-node feature MLP.
        self.node_mlp = nn.Sequential(
            nn.Linear(_FEATURE_DIM, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, hidden),
        )

        # Sample-summary latent (init from cross-attn over per-node features).
        self.q_summary = nn.Parameter(torch.randn(m_summary, hidden) * (hidden ** -0.5))
        self.init_summary = CrossAttention(hidden, n_heads, ffn_ratio=0)

        # Self-attn refines the summary.
        self.summary_self = nn.ModuleList(
            [SelfAttention(hidden, n_heads, ffn_ratio)
             for _ in range(n_self_summary)])

        # Per-field decoder: cross-attn from per-node features to summary, then head.
        self.field_decoders = nn.ModuleList(
            [CrossAttention(hidden, n_heads, ffn_ratio=0)
             for _ in range(num_fields)])
        self.field_heads = nn.ModuleList(
            [nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, head_hidden),
                nn.GELU(),
                nn.Linear(head_hidden, 1),
             ) for _ in range(num_fields)])
        for h in self.field_heads:
            last = h[-1]
            nn.init.normal_(last.weight, std=0.02)
            nn.init.zeros_(last.bias)

        # Surface 1-D transformer for surface-pressure REFINEMENT.
        # Operates on surface nodes ordered by arc-length (provided externally).
        self.surface_proj_in = nn.Linear(hidden, surface_dim)
        self.surface_layers = nn.ModuleList(
            [SelfAttention(surface_dim, n_heads=4, ffn_ratio=2)
             for _ in range(n_surface_layers)])
        self.surface_head = nn.Sequential(
            nn.LayerNorm(surface_dim),
            nn.Linear(surface_dim, surface_dim // 2),
            nn.GELU(),
            nn.Linear(surface_dim // 2, 1),
        )
        # The surface head outputs a delta added to the per-field (pressure) head.
        nn.init.normal_(self.surface_head[-1].weight, std=0.01)
        nn.init.zeros_(self.surface_head[-1].bias)

        # Auxiliary drag / lift head.
        self.aux_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, aux_hidden),
            nn.GELU(),
            nn.Linear(aux_hidden, 2),
        )
        nn.init.normal_(self.aux_head[-1].weight, std=0.02)
        nn.init.zeros_(self.aux_head[-1].bias)

    # --------------------------------------------- summary encoder

    def encode_summary(self, x_pos, n_surf, is_surf, sdf, u_inf, nu):
        feats = _node_features(x_pos, n_surf, is_surf, sdf, u_inf, nu)
        h = self.node_mlp(feats)

        # Init summary from a sub-sampled set of all nodes (cap memory).
        N = h.shape[0]
        cap = self.encode_subsample_v
        if cap > 0 and N > cap:
            idx = torch.randperm(N, device=h.device)[:cap]
            h_in = h[idx]
        else:
            h_in = h
        z = self.init_summary(self.q_summary.unsqueeze(0), h_in.unsqueeze(0))
        for blk in self.summary_self:
            z = blk(z)
        return z, h        # z: (1, M, H); h: (N, H)

    # --------------------------------------------- per-field decode

    def decode_fields_at(self, z, h_query):
        """Returns (Nq, num_fields)."""
        Nq = h_query.shape[0]
        h_q = h_query.unsqueeze(0)
        outs = []
        for f in range(self.num_fields):
            v = self.field_decoders[f](h_q, z)        # (1, Nq, H)
            outs.append(self.field_heads[f](v.squeeze(0)))  # (Nq, 1)
        return torch.cat(outs, dim=-1)                     # (Nq, F)

    # --------------------------------------------- surface refinement

    def surface_refine(self, h_surf_ordered):
        """Run 1-D transformer along arc-length and produce a per-surface-node
        delta to add to the pressure prediction.

        h_surf_ordered: (Ns, H) — surface node features ordered by arc-length.
        Returns (Ns, 1) delta in standardised symlog-pressure space.
        """
        x = self.surface_proj_in(h_surf_ordered).unsqueeze(0)   # (1, Ns, surf_dim)
        for blk in self.surface_layers:
            x = blk(x)
        return self.surface_head(x.squeeze(0))                  # (Ns, 1)

    # --------------------------------------------- aux drag / lift

    def predict_drag_lift(self, z):
        """Predict (drag, lift) coefficients from sample summary z (1, M, H)."""
        # Mean-pool summary latents.
        s = z.mean(dim=1)                       # (1, H)
        return self.aux_head(s).squeeze(0)      # (2,)

    # --------------------------------------------- training-time forward

    def forward(self, x_pos, n_surf, is_surf, sdf, u_inf, nu,
                query_idx, surf_arc_order=None):
        """Returns (pred_fields, drag_lift) where:
           pred_fields: (Nq, num_fields) = volume+surface predictions for query_idx
           drag_lift:   (2,)              = sample-level (drag, lift) prediction
        """
        z, h_all = self.encode_summary(x_pos, n_surf, is_surf, sdf, u_inf, nu)
        h_q = h_all[query_idx]
        pred = self.decode_fields_at(z, h_q)

        # Surface refinement: only for surface queries' pressure.
        if surf_arc_order is not None and surf_arc_order.numel() > 0:
            # surf_arc_order: indices into the FULL node array (x_pos rows)
            # ordered by arc-length, surface nodes only.
            h_surf = h_all[surf_arc_order]
            delta = self.surface_refine(h_surf)         # (Ns_total, 1)
            # Map delta from arc-length-ordered surf back to query positions.
            # Build position map: full_idx -> position_in_surf_arc_order.
            arc_pos = torch.empty(x_pos.shape[0], device=x_pos.device, dtype=torch.long)
            arc_pos.fill_(-1)
            arc_pos[surf_arc_order] = torch.arange(surf_arc_order.numel(),
                                                    device=x_pos.device)
            q_arc_pos = arc_pos[query_idx]              # (Nq,) -1 for non-surf
            mask = (q_arc_pos >= 0)
            if mask.any():
                add = torch.zeros(query_idx.shape[0], device=pred.device, dtype=pred.dtype)
                add[mask] = delta[q_arc_pos[mask]].squeeze(-1)
                pred[..., self.pressure_field_idx] = pred[..., self.pressure_field_idx] + add

        drag_lift = self.predict_drag_lift(z)
        return pred, drag_lift

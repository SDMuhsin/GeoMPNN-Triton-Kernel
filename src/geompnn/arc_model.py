"""
ARC — Anchored-Radial Coordinate decoder.

A SURFACE-FIRST architecture. The defining design constraint (motivated by
`failure_report_1.md` lesson 1):

  Surface state is computed in a SEPARATE, surface-only pathway, and
  surface pressure for surface nodes is predicted DIRECTLY from the
  surface state via a per-surface-node MLP — completely independent of any
  volume computation. Only volume fields query the surface state via
  cross-attention.

Pipeline:

  1. Surface-only encoder: 4-layer k-NN message passing on surface nodes,
     followed by a 1-layer transformer over surface nodes for global
     surface coherence. Produces `ψ(s) ∈ R^d` per surface node.

  2. Surface-pathway pressure head: per-surface-node MLP `Y_{p,s}(s) =
     MLP_p_s(ψ(s))`. Used as the model's *pressure* output at surface
     nodes (LIPS extracts `pressure_surfacic` from this).

  3. Volume-pathway: for each volume query `x`, cross-attention to K=16
     nearest surface points. The keys/values come from `ψ(s_k)`, queries
     from `MLP_q(x_features)`. The cross-attention output `h_x` plus
     `x_features` and a small global summary `z` go through 4 per-field
     MLPs to produce `(u_x, u_y, p_volume, ν_t)`.

  4. The final `pressure` field array is assembled as:
       pressure[surface_nodes] = surface-pathway prediction
       pressure[volume_nodes]  = volume-pathway prediction

The surface-pathway `Y_{p,s}(s)` makes `pressure_surfacic` a first-class
output, addressing the cross-cutting failure mode of the prior 3 candidates
(BIRD/HARM/SCAN) all collapsing on surface pressure.
"""

from __future__ import annotations

from typing import List, Optional

import torch
from torch import nn
from torch_cluster import knn, knn_graph


# ---------------------------------------------------------------- features

def _surface_input_features(x_s: torch.Tensor, n_s: torch.Tensor,
                            u_inf: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
    """Per-surface-node input features for the surface encoder: (Ns, 8).

    Channels: x, y, n_x, n_y, u_inf_x, u_inf_y, log|u_inf|, log Re."""
    Ns = x_s.shape[0]
    u_norm = u_inf.norm() + 1e-6
    log_u = torch.log(u_norm).expand(Ns, 1)
    log_re = torch.log(u_norm / (nu + 1e-8)).expand(Ns, 1)
    u_inf_b = u_inf.view(1, 2).expand(Ns, -1)
    return torch.cat([x_s, n_s, u_inf_b, log_u, log_re], dim=-1)


def _query_features(x_q: torch.Tensor, sdf_q: torch.Tensor,
                    n_at_nearest: torch.Tensor, log_d_to_nearest: torch.Tensor,
                    is_surf_q: torch.Tensor,
                    u_inf: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
    """Per-query input features for the volume pathway: (Nq, 11).

    Channels: x, y, log(1+sdf), n_at_nearest_x, n_at_nearest_y,
    log_d_to_nearest, is_surf, u_inf_x, u_inf_y, log|u_inf|, log Re."""
    Nq = x_q.shape[0]
    log_sdf = torch.log1p(sdf_q.clamp(min=0.0)).view(Nq, 1)
    is_surf_f = is_surf_q.float().view(Nq, 1)
    u_norm = u_inf.norm() + 1e-6
    log_u = torch.log(u_norm).expand(Nq, 1)
    log_re = torch.log(u_norm / (nu + 1e-8)).expand(Nq, 1)
    u_inf_b = u_inf.view(1, 2).expand(Nq, -1)
    return torch.cat(
        [x_q, log_sdf, n_at_nearest, log_d_to_nearest.view(Nq, 1),
         is_surf_f, u_inf_b, log_u, log_re],
        dim=-1,
    )


# ---------------------------------------------------------------- modules

class SurfaceGNN(nn.Module):
    """k-NN message passing on the airfoil boundary only (~10² nodes)."""

    def __init__(self, in_dim: int, hidden: int, num_layers: int, k: int = 8):
        super().__init__()
        self.k = k
        self.in_norm = nn.LayerNorm(in_dim)
        self.embed = nn.Linear(in_dim, hidden)
        self.edge_mlps = nn.ModuleList()
        self.node_mlps = nn.ModuleList()
        for _ in range(num_layers):
            self.edge_mlps.append(nn.Sequential(
                nn.Linear(2 * hidden + 5, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
            ))
            self.node_mlps.append(nn.Sequential(
                nn.Linear(2 * hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
            ))

    def forward(self, x_s: torch.Tensor, n_s: torch.Tensor,
                feat: torch.Tensor) -> torch.Tensor:
        Ns = x_s.shape[0]
        h = self.embed(self.in_norm(feat))
        if Ns < 2:
            return h
        batch = torch.zeros(Ns, dtype=torch.long, device=x_s.device)
        edge_index = knn_graph(x_s, k=min(self.k, Ns - 1), batch=batch, loop=False)
        if edge_index.numel() == 0:
            return h
        i, j = edge_index[0], edge_index[1]
        for em, nm in zip(self.edge_mlps, self.node_mlps):
            x_diff = x_s[j] - x_s[i]
            r = torch.sqrt((x_diff * x_diff).sum(-1, keepdim=True) + 1e-12)
            log_r = torch.log(r)
            edge_attr = torch.cat([x_diff, log_r, n_s[j] - n_s[i]], dim=-1)
            msg = em(torch.cat([h[i], h[j], edge_attr], dim=-1))
            # Gather/sum along i (per-node aggregation). Since i is sorted
            # and groups by target node, scatter_add is okay here, but to
            # follow the SCAN/HARM lesson we do it in FP32.
            agg = torch.zeros(Ns, h.shape[-1], device=h.device, dtype=torch.float32)
            agg = agg.index_add_(0, i, msg.float())
            cnt = torch.zeros(Ns, 1, device=h.device, dtype=torch.float32).index_add_(
                0, i, torch.ones(i.shape[0], 1, device=h.device, dtype=torch.float32))
            agg = (agg / cnt.clamp(min=1.0)).to(h.dtype)
            h = h + nm(torch.cat([h, agg], dim=-1))
        return h


class SurfaceTransformer(nn.Module):
    """One transformer encoder layer over all surface nodes (≤ ~250)."""

    def __init__(self, hidden: int, n_heads: int, n_layers: int = 1,
                 ffn_ratio: int = 2, dropout: float = 0.0):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads,
            dim_feedforward=hidden * ffn_ratio,
            dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.encoder(h.unsqueeze(0)).squeeze(0)


class CrossAttentionLayer(nn.Module):
    """Cross-attention from each volume query to its K nearest surface anchors.

    For each query x with K nearest surface neighbours `s_1,...,s_K` and
    their psi `ψ(s_k)`:
      q = MLP_q(x_features)   — (Nq, H)
      k_ks = MLP_k(ψ(s_k) + pos_enc(rel_k))   — (Nq, K, H)
      v_ks = MLP_v(ψ(s_k))                     — (Nq, K, H)
      h_x  = softmax(q · k_ks^T / sqrt(H/n_heads))(v_ks)
    Followed by FFN."""

    def __init__(self, hidden: int, n_heads: int, ffn_ratio: int = 2,
                 query_dim: int = 11, pos_dim: int = 5):
        super().__init__()
        assert hidden % n_heads == 0
        self.hidden = hidden
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.q_norm = nn.LayerNorm(query_dim)
        self.q_proj = nn.Linear(query_dim, hidden)
        self.kv_pos_norm = nn.LayerNorm(hidden + pos_dim)
        self.k_proj = nn.Linear(hidden + pos_dim, hidden)
        self.v_proj = nn.Linear(hidden, hidden)
        self.out_proj = nn.Linear(hidden, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * ffn_ratio),
            nn.GELU(),
            nn.Linear(hidden * ffn_ratio, hidden),
        )
        self.norm2 = nn.LayerNorm(hidden)

    def forward(self, q_in: torch.Tensor, psi_k: torch.Tensor,
                pos_k: torch.Tensor) -> torch.Tensor:
        """
        q_in:   (Nq, query_dim)
        psi_k:  (Nq, K, hidden)  — surface features at K nearest surface nodes
        pos_k:  (Nq, K, pos_dim) — relative positional encoding per pair
        """
        Nq, K, _ = psi_k.shape
        H, h = self.hidden, self.head_dim
        q = self.q_proj(self.q_norm(q_in))                      # (Nq, H)
        kv_in = torch.cat([psi_k, pos_k], dim=-1)               # (Nq, K, H+pos)
        kv_in = self.kv_pos_norm(kv_in)
        k = self.k_proj(kv_in)                                  # (Nq, K, H)
        v = self.v_proj(psi_k)                                  # (Nq, K, H)
        # Reshape into heads
        q = q.view(Nq, self.n_heads, h)                         # (Nq, nh, h)
        k = k.view(Nq, K, self.n_heads, h).transpose(1, 2)      # (Nq, nh, K, h)
        v = v.view(Nq, K, self.n_heads, h).transpose(1, 2)      # (Nq, nh, K, h)
        # Attention
        scale = h ** -0.5
        attn = (q.unsqueeze(2) * k).sum(-1) * scale             # (Nq, nh, K)
        attn = torch.softmax(attn, dim=-1)
        out = (attn.unsqueeze(-1) * v).sum(dim=2)               # (Nq, nh, h)
        out = out.reshape(Nq, H)
        out = self.out_proj(out)
        # No residual from low-dim q_in into the H-dim space: ARC treats
        # the cross-attention output as the "first" volume-pathway feature.
        # Residual is applied only around the FFN.
        x = self.norm1(out)
        x = x + self.ffn(self.norm2(x))
        return x


class FieldHead(nn.Module):
    """Per-field 2-layer MLP readout. Sane init (no zero-init bug)."""

    def __init__(self, in_dim: int, hidden_readout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_readout),
            nn.GELU(),
            nn.Linear(hidden_readout, 1),
        )
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).squeeze(-1)


# ---------------------------------------------------------------- model

class ArcModel(nn.Module):
    """Anchored-Radial Coordinate decoder."""

    def __init__(self,
                 hidden: int = 256,
                 hidden_readout: int = 128,
                 n_surf_layers: int = 4,
                 n_surf_tf_layers: int = 1,
                 n_heads: int = 4,
                 n_cross_layers: int = 1,
                 ffn_ratio: int = 2,
                 num_fields: int = 4,
                 k_surf: int = 8,
                 K_query: int = 16,
                 surf_in_dim: int = 8,
                 query_in_dim: int = 11,
                 pos_dim: int = 5):
        super().__init__()
        self.hidden = hidden
        self.num_fields = num_fields
        self.k_surf = k_surf
        self.K_query = K_query
        self.pos_dim = pos_dim

        self.surface_gnn = SurfaceGNN(
            in_dim=surf_in_dim, hidden=hidden,
            num_layers=n_surf_layers, k=k_surf,
        )
        self.surface_tf = SurfaceTransformer(
            hidden=hidden, n_heads=n_heads,
            n_layers=n_surf_tf_layers, ffn_ratio=ffn_ratio,
        )

        # Surface-pathway pressure head (per-surface-node MLP)
        self.surface_pressure_head = FieldHead(
            in_dim=hidden, hidden_readout=hidden_readout)

        # Volume-pathway cross-attention
        self.cross_layers = nn.ModuleList([
            CrossAttentionLayer(
                hidden=hidden, n_heads=n_heads, ffn_ratio=ffn_ratio,
                query_dim=query_in_dim if i == 0 else hidden,
                pos_dim=pos_dim,
            )
            for i in range(n_cross_layers)
        ])
        self.n_cross_layers = n_cross_layers

        # Per-field volume readouts (4 fields). Includes pressure for volume
        # nodes — surface nodes get their pressure from the surface-pathway
        # prediction.
        self.volume_heads = nn.ModuleList([
            FieldHead(in_dim=hidden + query_in_dim,
                      hidden_readout=hidden_readout)
            for _ in range(num_fields)
        ])

    # -------------------------------------------------- per-sample geom

    @staticmethod
    def nearest_surface(query_pos: torch.Tensor, surf_pos: torch.Tensor,
                        K: int) -> tuple:
        """K nearest surface points per query. Returns
            (nn_idx (Nq, K), rel (Nq, K, 2), d (Nq, K), log_d (Nq, K))
        and (nn_idx_1 (Nq,), n_at_nearest (Nq, 2), log_d_to_nearest (Nq,))."""
        Nq = query_pos.shape[0]
        Ns = surf_pos.shape[0]
        K = min(K, Ns)
        bq = torch.zeros(Nq, dtype=torch.long, device=query_pos.device)
        bs = torch.zeros(Ns, dtype=torch.long, device=surf_pos.device)
        edge = knn(surf_pos, query_pos, k=K, batch_x=bs, batch_y=bq)
        nn_idx = edge[1].view(Nq, K)
        rel = query_pos.unsqueeze(1) - surf_pos[nn_idx]            # (Nq, K, 2)
        d2 = (rel * rel).sum(-1) + 1e-12                           # (Nq, K)
        d = torch.sqrt(d2)
        log_d = torch.log1p(d)
        return nn_idx, rel, d, log_d

    def _pos_enc(self, rel: torch.Tensor, d: torch.Tensor,
                 log_d: torch.Tensor) -> torch.Tensor:
        """Positional encoding for cross-attention edge: (Nq, K, 5)."""
        rel_dir = rel / d.unsqueeze(-1).clamp(min=1e-6)
        log_d_e = log_d.unsqueeze(-1)
        return torch.cat([rel, log_d_e, rel_dir], dim=-1)

    # -------------------------------------------------- forward

    def forward(self, x_pos: torch.Tensor, n_surf: torch.Tensor,
                is_surf: torch.Tensor, sdf: torch.Tensor,
                u_inf: torch.Tensor, nu: torch.Tensor,
                query_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Predict 4 fields per query node.

        Surface pressure (pressure at is_surf=True nodes) is read via the
        surface-pathway head; volume pressure (and other fields) via the
        cross-attention pathway. All other fields at surface nodes also use
        the cross-attention pathway (they are velocity / turb-viscosity at
        surface points, not the surface-pressure scalar).

        query_idx (optional): subset of nodes to evaluate.
        """
        # Split into surface and (queried) all nodes
        surf_idx_global = is_surf.nonzero(as_tuple=True)[0]
        x_s = x_pos[surf_idx_global]
        n_s = n_surf[surf_idx_global]
        Ns = x_s.shape[0]

        # 1. Surface-only encoder
        surf_feat = _surface_input_features(x_s, n_s, u_inf, nu)
        psi = self.surface_gnn(x_s, n_s, surf_feat)               # (Ns, H)
        psi = self.surface_tf(psi)                                # (Ns, H)

        # 2. Surface pressure (per-surface-node)
        Y_p_s = self.surface_pressure_head(psi)                   # (Ns,)

        # 3. Volume-pathway: build query features, find K nearest surface
        if query_idx is not None:
            qp = x_pos[query_idx]
            qsdf = sdf[query_idx]
            qis = is_surf[query_idx]
            qn_global = n_surf[query_idx]
        else:
            qp = x_pos
            qsdf = sdf
            qis = is_surf
            qn_global = n_surf
        Nq = qp.shape[0]

        nn_idx, rel, d, log_d = self.nearest_surface(qp, x_s, self.K_query)
        # n_at_nearest = surface normal at the SINGLE nearest surface point.
        # This is a per-query scalar input (not per-K).
        n_at_nearest = n_s[nn_idx[:, 0]]
        log_d_to_nearest = log_d[:, 0]

        q_feat = _query_features(qp, qsdf, n_at_nearest, log_d_to_nearest,
                                 qis, u_inf, nu)                  # (Nq, 11)

        psi_k = psi[nn_idx]                                       # (Nq, K, H)
        pos_k = self._pos_enc(rel, d, log_d)                       # (Nq, K, 5)

        h = q_feat                                                 # initial query rep
        for layer in self.cross_layers:
            h = layer(h, psi_k, pos_k)                            # (Nq, H)

        # Per-field volume readouts (concat with raw query features)
        vol_in = torch.cat([h, q_feat], dim=-1)                    # (Nq, H + 11)
        outs = [head(vol_in) for head in self.volume_heads]        # list of (Nq,)
        Y_vol = torch.stack(outs, dim=-1)                          # (Nq, 4)

        # 4. Override pressure at surface-queried nodes with surface-pathway
        # prediction. Build a mapping query_idx -> surface index in `psi`.
        # qis is True for queries that lie on the surface.
        # We need to find which surface index each surface-query corresponds
        # to. Trick: among the K nearest surface points for a surface query,
        # the nearest one with distance ≈ 0 IS the query itself. We use
        # nn_idx[:, 0] but we must verify the query is actually a surface
        # node before substituting.
        if qis.any():
            surf_q_mask = qis
            # nn_idx[surf_q_mask, 0] gives surface index in `psi`/`Y_p_s`
            Y_p_s_for_surf_queries = Y_p_s[nn_idx[surf_q_mask, 0]]
            # pressure is column index 2 in (u_x, u_y, p, ν_t)
            Y_vol[surf_q_mask, 2] = Y_p_s_for_surf_queries
        return Y_vol

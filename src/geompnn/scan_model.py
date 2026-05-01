"""
SCAN — Streamline-Convective Anisotropic Network.

Predicts per-node steady RANS fields (u_x, u_y, p, nu_t) on an unstructured
2D mesh by:

  1. Predicting a per-node convective propagation direction d_v ∈ S^1 from
     each node's local features and the freestream:
        d_v_i = normalize( u_inf + Δ_dir(local_features_i) )
     Far from the airfoil this defaults to u_inf; near the boundary it can
     deflect (stagnation, separation).
  2. Building a fixed k-NN graph (k=8) once per sample. Edges are not
     hard-pruned into a DAG; instead each edge (j -> i) has a *soft*
     directional gate
        w_{j→i} = sigmoid( α · (x_i − x_j) · d_v_i / |x_i − x_j| ),
     so "upstream" neighbours (in the direction d_v_i flows IN to node i)
     contribute strongly and "downstream" neighbours decay.
  3. Stacking L=4 layers of directional message passing
        m_{j→i} = MLP_msg([h_j, h_i, edge_features_{j→i}])
        h_agg_i = Σ_j w_{j→i} · m_{j→i} / Σ_j w_{j→i}
        h_i ← h_i + MLP_upd([h_i, h_agg_i, local_geom_i])
     using FP32 accumulation in the aggregation step. With k=8 and L=4 the
     receptive field is up to 8^4 ≈ 4k nodes, enough to span most chord-
     length regions of an AirfRANS sample.
  4. Per-field 2-layer MLP readout `H -> H_R -> 1`. *No zero-init* on the
     last `Linear` (the HARM lesson: zero-init on the last layer of a
     multi-layer head freezes upstream gradient flow). Default Kaiming
     init keeps gradient flowing on step 1.

The gated-directional aggregation is mathematically equivalent to the
"upstream-biased" parallel-prefix-scan in the limit α → ∞ and L → ∞,
but stays cheap (k-NN is built once, then gather-and-sum each layer) and
implementationally simple. No atomic_add; aggregation is gather-only,
safe under BF16 inside the MLPs.
"""

from __future__ import annotations

from typing import List, Optional

import torch
from torch import nn
from torch_cluster import knn_graph


# ---------------------------------------------------------------- features

def _input_features(x_pos: torch.Tensor, n_surf: torch.Tensor,
                    is_surf: torch.Tensor, sdf: torch.Tensor,
                    u_inf: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
    """Per-node input features: (N, 10).

    Channels: x, y, n_x, n_y, is_surf, log(1+sdf), u_inf_x, u_inf_y,
    log|u_inf|, log Re."""
    N = x_pos.shape[0]
    log_sdf = torch.log1p(sdf.clamp(min=0.0))
    u_norm = u_inf.norm() + 1e-6
    log_u = torch.log(u_norm).expand(N, 1)
    log_re = torch.log(u_norm / (nu + 1e-8)).expand(N, 1)
    u_inf_b = u_inf.view(1, 2).expand(N, -1)
    is_surf_f = is_surf.float().view(N, 1)
    return torch.cat(
        [x_pos, n_surf, is_surf_f, log_sdf.view(N, 1), u_inf_b, log_u, log_re],
        dim=-1,
    )


def _local_geom(x_i, n_i, is_surf_i, sdf_i, d_v_i) -> torch.Tensor:
    """Per-node local geometry for the update MLP: (N, 8).

    Channels: n_x, n_y, is_surf, log(1+sdf), d_v_x, d_v_y, |d_v|=1 const,
    cos(d_v, n)."""
    log_sdf = torch.log1p(sdf_i.clamp(min=0.0)).view(-1, 1)
    is_surf_f = is_surf_i.float().view(-1, 1)
    cos_dn = (d_v_i * n_i).sum(-1, keepdim=True)
    one = torch.ones_like(cos_dn)
    return torch.cat(
        [n_i, is_surf_f, log_sdf, d_v_i, one, cos_dn], dim=-1,
    )


# ---------------------------------------------------------------- modules

class DirectionMLP(nn.Module):
    """Predict a small offset to the freestream direction per node.
    d_v = normalize(u_inf + offset_θ(local_features))."""

    def __init__(self, in_dim: int, hidden: int, n_layers: int = 2):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        layers = [nn.Linear(in_dim, hidden), nn.GELU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers.append(nn.Linear(hidden, 2))
        # Small-init the last linear's weight so initial d_v ≈ u_inf with a
        # tiny perturbation; this preserves gradient flow back through the
        # direction-MLP's in_norm + earlier layers (zero-init weight on the
        # last layer would freeze upstream gradient — see HARM lesson).
        nn.init.normal_(layers[-1].weight, std=0.01)
        nn.init.zeros_(layers[-1].bias)
        self.net = nn.Sequential(*layers)

    def forward(self, feat: torch.Tensor, u_inf: torch.Tensor) -> torch.Tensor:
        N = feat.shape[0]
        offset = self.net(self.in_norm(feat))                  # (N, 2)
        d = u_inf.view(1, 2).expand(N, -1) + offset
        d = d / (d.norm(dim=-1, keepdim=True) + 1e-6)
        return d


class DirectionalLayer(nn.Module):
    """One layer of gated-directional message passing.

    For each node i with k upstream-biased neighbours j_1,...,j_k:
      m_{j -> i} = MLP_msg([h_j, h_i, edge_feats])
      w_{j -> i} = sigmoid( α · cos(rel_dir, d_v_i) )
      h_agg_i = Σ_j w · m / Σ_j w
      h_i <- h_i + MLP_upd([h_i, h_agg_i, local_geom_i])
    """

    def __init__(self, hidden: int, edge_dim: int, geom_dim: int,
                 alpha: float = 4.0, n_msg_layers: int = 2,
                 n_upd_layers: int = 2):
        super().__init__()
        self.alpha = alpha
        msg_in = 2 * hidden + edge_dim
        upd_in = 2 * hidden + geom_dim

        msg_layers: List[nn.Module] = []
        prev = msg_in
        for _ in range(n_msg_layers - 1):
            msg_layers += [nn.Linear(prev, hidden), nn.GELU()]
            prev = hidden
        msg_layers.append(nn.Linear(prev, hidden))
        self.msg_mlp = nn.Sequential(*msg_layers)

        upd_layers: List[nn.Module] = []
        prev = upd_in
        for _ in range(n_upd_layers - 1):
            upd_layers += [nn.Linear(prev, hidden), nn.GELU()]
            prev = hidden
        upd_layers.append(nn.Linear(prev, hidden))
        # Init last layer of update MLP small (not zero) so layers progress
        # but the residual update is gentle in early epochs.
        nn.init.normal_(upd_layers[-1].weight, std=0.01)
        nn.init.zeros_(upd_layers[-1].bias)
        self.upd_mlp = nn.Sequential(*upd_layers)

    def forward(self, h: torch.Tensor, knn_idx: torch.Tensor,
                edge_feats: torch.Tensor, geom_i: torch.Tensor,
                gate: torch.Tensor) -> torch.Tensor:
        """
        h:          (N, H)
        knn_idx:    (N, K)  long, indices of k-NN per node
        edge_feats: (N, K, edge_dim)
        geom_i:     (N, geom_dim)  per-node local geometry
        gate:       (N, K)  unnormalised soft directional weights (post-sigmoid)
        """
        N, K = knn_idx.shape
        H = h.shape[-1]
        h_j = h[knn_idx]                                         # (N, K, H)
        h_i = h.unsqueeze(1).expand(-1, K, -1)                   # (N, K, H)
        msg_in = torch.cat([h_j, h_i, edge_feats], dim=-1)       # (N, K, 2H+E)
        m = self.msg_mlp(msg_in)                                 # (N, K, H)
        # Aggregation in FP32: weighted average over K
        m_f32 = m.float()
        gate_f32 = gate.float().unsqueeze(-1)                    # (N, K, 1)
        weighted = (gate_f32 * m_f32).sum(dim=1)                 # (N, H)
        denom = gate_f32.sum(dim=1).clamp(min=1e-6)              # (N, 1)
        h_agg = (weighted / denom).to(h.dtype)
        upd_in = torch.cat([h, h_agg, geom_i], dim=-1)
        return h + self.upd_mlp(upd_in)


class FieldHead(nn.Module):
    """Per-field 2-layer readout. Default Kaiming init (NO zero-init on the
    final layer — that breaks gradient flow back through the hidden layer,
    as documented in `blacklist.md` entry 2)."""

    def __init__(self, hidden: int, hidden_readout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden_readout),
            nn.GELU(),
            nn.Linear(hidden_readout, 1),
        )
        # Use small-stddev init on the final layer's weight so initial output
        # is small (initial loss ≈ var(target)), without zeroing gradient
        # flow upstream (HARM lesson). Bias starts at 0.
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).squeeze(-1)


# ---------------------------------------------------------------- model

class ScanModel(nn.Module):
    """Streamline-Convective Anisotropic Network."""

    def __init__(self,
                 hidden: int = 192,
                 hidden_readout: int = 128,
                 hidden_dir: int = 64,
                 n_layers: int = 4,
                 n_msg_layers: int = 2,
                 n_upd_layers: int = 2,
                 num_fields: int = 4,
                 in_dim: int = 10,
                 edge_dim: int = 5,
                 geom_dim: int = 8,
                 alpha: float = 4.0,
                 k: int = 8):
        super().__init__()
        self.hidden = hidden
        self.num_fields = num_fields
        self.k = k
        self.in_norm = nn.LayerNorm(in_dim)
        self.embed = nn.Linear(in_dim, hidden)
        self.direction = DirectionMLP(in_dim=in_dim, hidden=hidden_dir, n_layers=2)
        self.layers = nn.ModuleList([
            DirectionalLayer(hidden=hidden, edge_dim=edge_dim, geom_dim=geom_dim,
                             alpha=alpha, n_msg_layers=n_msg_layers,
                             n_upd_layers=n_upd_layers)
            for _ in range(n_layers)
        ])
        self.heads = nn.ModuleList([
            FieldHead(hidden=hidden, hidden_readout=hidden_readout)
            for _ in range(num_fields)
        ])
        self.alpha = alpha

    # ------------------------------------------------- per-sample geom

    @staticmethod
    def build_knn(x_pos: torch.Tensor, k: int) -> torch.Tensor:
        """k-NN neighbour indices per node (with loop=False), shape (N, k).
        Falls back to k = N-1 if the mesh is tiny."""
        N = x_pos.shape[0]
        k_eff = min(k, max(1, N - 1))
        batch = torch.zeros(N, dtype=torch.long, device=x_pos.device)
        # knn_graph returns (2, N*k) with row 0 = source j, row 1 = target i.
        edge = knn_graph(x_pos, k=k_eff, batch=batch, loop=False)
        i = edge[1]
        j = edge[0]
        # Re-pack into (N, k) per-target ordering.
        order = torch.argsort(i, stable=True)
        i_sorted = i[order]
        j_sorted = j[order]
        # i_sorted is just [0, 0, ..., 1, 1, ..., N-1, N-1, ...] sorted, k each.
        return j_sorted.view(N, k_eff)

    def _edge_features(self, x_pos: torch.Tensor, knn_idx: torch.Tensor,
                       d_v: torch.Tensor) -> tuple:
        """Compute per-edge features and the directional soft gate.

        Returns:
          edge_feats: (N, K, 5) — (rel_x, rel_y, log|rel|, cos_d, |rel_proj_d|)
          gate:        (N, K)    — sigmoid(α · cos_d)
        """
        x_j = x_pos[knn_idx]                                     # (N, K, 2)
        x_i = x_pos.unsqueeze(1).expand(-1, knn_idx.shape[1], -1)
        rel = x_i - x_j                                           # (N, K, 2)
        r2 = (rel * rel).sum(-1, keepdim=True) + 1e-12
        r = torch.sqrt(r2)
        log_r = torch.log1p(r)
        rel_dir = rel / r                                         # (N, K, 2)
        d_v_i = d_v.unsqueeze(1)                                  # (N, 1, 2)
        cos_d = (rel_dir * d_v_i).sum(-1, keepdim=True)           # (N, K, 1)
        proj_d = (rel * d_v_i).sum(-1, keepdim=True)              # (N, K, 1)
        edge_feats = torch.cat([rel, log_r, cos_d, proj_d], dim=-1)  # (N, K, 5)
        gate = torch.sigmoid(self.alpha * cos_d.squeeze(-1))      # (N, K)
        return edge_feats, gate

    def forward(self, x_pos: torch.Tensor, n_surf: torch.Tensor,
                is_surf: torch.Tensor, sdf: torch.Tensor,
                u_inf: torch.Tensor, nu: torch.Tensor,
                knn_idx: Optional[torch.Tensor] = None,
                query_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute per-node predictions for all queried nodes.

        knn_idx (optional): pre-computed (N, k) k-NN; if None, computed here.
        query_idx (optional): index subset to read off (default: all nodes).
        """
        N = x_pos.shape[0]
        feat = _input_features(x_pos, n_surf, is_surf, sdf, u_inf, nu)
        d_v = self.direction(feat, u_inf)
        if knn_idx is None:
            knn_idx = self.build_knn(x_pos, self.k)
        edge_feats, gate = self._edge_features(x_pos, knn_idx, d_v)
        geom = _local_geom(x_pos, n_surf, is_surf, sdf, d_v)

        h = self.embed(self.in_norm(feat))                       # (N, H)
        for layer in self.layers:
            h = layer(h, knn_idx, edge_feats, geom, gate)
        if query_idx is not None:
            h = h[query_idx]
        outs = [head(h) for head in self.heads]
        return torch.stack(outs, dim=-1)

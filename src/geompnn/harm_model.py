"""
HARM — Hierarchical Anchor-Refined Multiresolution.

Predicts per-node steady RANS fields (u_x, u_y, p, nu_t) on an unstructured
2D mesh by:

  1. Building a 4-level anchor hierarchy A_0 ⊂ A_1 ⊂ A_2 ⊂ A_3 = queried_nodes
     by farthest-point sampling, with A_0 (≤ 32 anchors) seeded exclusively
     from surface nodes so that the coarsest summary is anchored on the
     boundary geometry.
  2. Running a small dense self-attention over the ≤ 32 anchors at the
     coarsest level (one global pass, parameter cost independent of mesh
     size).
  3. At each finer level ℓ + 1, computing
        h_a^{ℓ+1} = h_{p(a)}^{ℓ} + Δ_θ(h_{p(a)}, RBF_aggr(siblings), local_geom)
     via a small MLP, where the RBF-weighted sibling sum is over the K
     nearest parents to a at level ℓ.
  4. At the finest level (= queried node positions), reading off the four
     RANS fields with per-field MLPs (per-field architecture for the four
     physically distinct outputs).

The mechanism is gather-only refinement (no scatter / no atomic_add), so
BF16 autocast inside the transformer is safe; aggregations remain FP32.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
from torch import nn
from torch_cluster import fps, knn


# ---------------------------------------------------------------- features

def _input_features(x_pos: torch.Tensor, n_surf: torch.Tensor,
                    is_surf: torch.Tensor, sdf: torch.Tensor,
                    u_inf: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
    """Per-anchor input features: (N, 10).

    Channels: x, y, n_x, n_y, is_surf, log(1+sdf), u_inf_x, u_inf_y,
    log|u_inf|, log Re. Volume nodes have n=(0,0); surface nodes have
    sdf≈0. log_Re uses the per-sample freestream + viscosity (broadcast)."""
    N = x_pos.shape[0]
    log_sdf = torch.log1p(sdf.clamp(min=0.0))
    u_norm = u_inf.norm() + 1e-6
    log_u = torch.log(u_norm).expand(N, 1)
    log_re = torch.log(u_norm / (nu + 1e-8)).expand(N, 1)
    u_inf_b = u_inf.view(1, 2).expand(N, -1)
    is_surf_f = is_surf.float().view(N, 1)
    return torch.cat(
        [
            x_pos,
            n_surf,
            is_surf_f,
            log_sdf.view(N, 1),
            u_inf_b,
            log_u,
            log_re,
        ],
        dim=-1,
    )


def _local_geom(rel_pos: torch.Tensor, n_a: torch.Tensor,
                is_surf_a: torch.Tensor, sdf_a: torch.Tensor) -> torch.Tensor:
    """Per-child local geometry features for refinement: (N, 8).

    Channels: rel_x, rel_y, log(1+|rel|), n_x, n_y, is_surf, log(1+sdf),
    cos(rel_dir, n)."""
    r2 = (rel_pos * rel_pos).sum(-1, keepdim=True) + 1e-12
    r = torch.sqrt(r2)
    log_r = torch.log1p(r)
    rel_dir = rel_pos / r
    cos_n = (rel_dir * n_a).sum(-1, keepdim=True)
    log_sdf = torch.log1p(sdf_a.clamp(min=0.0)).view(-1, 1)
    is_surf_f = is_surf_a.float().view(-1, 1)
    return torch.cat(
        [rel_pos, log_r, n_a, is_surf_f, log_sdf, cos_n],
        dim=-1,
    )


# ---------------------------------------------------------------- modules

class CoarseTransformer(nn.Module):
    """Standard transformer encoder over <=32 tokens, no positional encoding
    (positions already enter via input features). FFN ratio kept small (2x)
    to fit the parameter budget."""

    def __init__(self, hidden: int, n_heads: int, n_layers: int,
                 ffn_ratio: int = 2, dropout: float = 0.0):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=n_heads,
            dim_feedforward=hidden * ffn_ratio,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # (N, H) -> (1, N, H) -> (N, H)
        return self.encoder(h.unsqueeze(0)).squeeze(0)


class RefineDelta(nn.Module):
    """Δ_θ(h_parent, RBF_sibling_agg, local_geom) -> H residual.

    Input dim: 2H + 8 (parent + sibling + local geom)."""

    def __init__(self, hidden: int, geom_dim: int = 8, n_layers: int = 2):
        super().__init__()
        in_dim = 2 * hidden + geom_dim
        layers: List[nn.Module] = []
        prev = in_dim
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(prev, hidden))
            layers.append(nn.GELU())
            prev = hidden
        layers.append(nn.Linear(prev, hidden))
        self.net = nn.Sequential(*layers)

    def forward(self, h_parent: torch.Tensor, h_sibling_agg: torch.Tensor,
                geom: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h_parent, h_sibling_agg, geom], dim=-1))


class FieldHead(nn.Module):
    """Per-field readout MLP: H -> H_R -> 1."""

    def __init__(self, hidden: int, hidden_readout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden_readout),
            nn.GELU(),
            nn.Linear(hidden_readout, 1),
        )
        # Zero-init the final layer so the model starts at 0 in normalised
        # target space (initial MSE = var(target_norm) ≈ 1 per field).
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).squeeze(-1)


# ---------------------------------------------------------------- hierarchy

@dataclass
class Hierarchy:
    """Per-sample anchor hierarchy. Stored on GPU."""

    anchor_idx: List[torch.Tensor]        # [L0_idx, L1_idx, L2_idx]
    parent_idx: List[Optional[torch.Tensor]]  # [None, L1->L0_parent, L2->L1_parent]
    sibling_idx: List[Optional[torch.Tensor]]  # [None, (N1,K), (N2,K)]
    sibling_w: List[Optional[torch.Tensor]]    # [None, (N1,K), (N2,K)]


def _fps_indices(x: torch.Tensor, ratio: float | None = None,
                 n_target: int | None = None) -> torch.Tensor:
    """Farthest-point sampling indices into x: returns LongTensor of indices
    selected. Either ratio (fraction) or n_target (absolute count) must be
    given. Builds a single batch internally for torch_cluster.fps."""
    N = x.shape[0]
    if n_target is not None:
        ratio = max(min(n_target / N, 1.0), 1e-9)
    assert ratio is not None
    batch = torch.zeros(N, dtype=torch.long, device=x.device)
    idx = fps(x, batch=batch, ratio=ratio, random_start=False)
    if n_target is not None and idx.shape[0] > n_target:
        idx = idx[:n_target]
    return idx


def _knn_parents(child_pos: torch.Tensor, parent_pos: torch.Tensor,
                 k: int) -> torch.Tensor:
    """K nearest parents per child. Returns (N_child, k) LongTensor."""
    Nc = child_pos.shape[0]
    Np = parent_pos.shape[0]
    k = min(k, Np)
    bc = torch.zeros(Nc, dtype=torch.long, device=child_pos.device)
    bp = torch.zeros(Np, dtype=torch.long, device=parent_pos.device)
    edge_index = knn(parent_pos, child_pos, k=k, batch_x=bp, batch_y=bc)
    # edge_index is (2, Nc*k) with row 0 = child idx, row 1 = parent idx
    pi = edge_index[1].view(Nc, k)
    return pi


def build_hierarchy(x_pos: torch.Tensor, is_surf: torch.Tensor,
                    n0: int = 32, n1: int = 128, n2: int = 512,
                    k_sib: int = 8, rbf_sigma_factor: float = 1.0) -> Hierarchy:
    """Build (L0, L1, L2) anchor hierarchy with L0 surface-anchored.

    L0: <= n0 surface nodes (FPS over surface) plus 1 far-field token if
        we need geometric coverage (here approximated by including the
        surface node farthest from the centroid as the anchor — but FPS
        already maximises spread, so n0 surface anchors are enough).
    L1: n1 anchors via FPS over union of (volume + surface).
    L2: n2 anchors via FPS over union of (volume + surface).
    Parent at level ℓ+1 -> ℓ: the single nearest L_ℓ anchor.
    Siblings at level ℓ+1 from L_ℓ: K nearest L_ℓ anchors with RBF weights.
    """
    surf_pos = x_pos[is_surf]
    Ns = surf_pos.shape[0]
    n0 = min(n0, Ns)
    if Ns == 0:
        # Degenerate; fall back to FPS over all positions
        l0_local = _fps_indices(x_pos, n_target=n0)
        L0_idx = l0_local
    else:
        l0_in_surf = _fps_indices(surf_pos, n_target=n0)
        # Map back to global indices
        surf_global = is_surf.nonzero(as_tuple=True)[0]
        L0_idx = surf_global[l0_in_surf]

    L1_idx = _fps_indices(x_pos, n_target=n1)
    L2_idx = _fps_indices(x_pos, n_target=n2)

    # Parents: nearest in coarser anchor set. Sibling: K nearest in coarser.
    L0_pos = x_pos[L0_idx]
    L1_pos = x_pos[L1_idx]
    L2_pos = x_pos[L2_idx]

    sib_L1 = _knn_parents(L1_pos, L0_pos, k=k_sib)        # (N1, K)
    sib_L2 = _knn_parents(L2_pos, L1_pos, k=k_sib)        # (N2, K)
    par_L1 = sib_L1[:, 0:1].squeeze(-1)                    # (N1,)
    par_L2 = sib_L2[:, 0:1].squeeze(-1)                    # (N2,)

    # RBF weights using sigma = factor * mean nearest-neighbour distance
    def _rbf(child_pos, parent_pos, sib_idx):
        gather = parent_pos[sib_idx]                       # (Nc, K, 2)
        diff = gather - child_pos.unsqueeze(1)             # (Nc, K, 2)
        d2 = (diff * diff).sum(-1)                         # (Nc, K)
        nearest_d = torch.sqrt(d2[:, 0].clamp(min=1e-12))
        sigma = rbf_sigma_factor * nearest_d.mean().clamp(min=1e-6)
        w = torch.exp(-d2 / (2.0 * sigma ** 2 + 1e-12))
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return w

    w_L1 = _rbf(L1_pos, L0_pos, sib_L1)
    w_L2 = _rbf(L2_pos, L1_pos, sib_L2)

    return Hierarchy(
        anchor_idx=[L0_idx, L1_idx, L2_idx],
        parent_idx=[None, par_L1, par_L2],
        sibling_idx=[None, sib_L1, sib_L2],
        sibling_w=[None, w_L1, w_L2],
    )


def query_to_l2_links(query_pos: torch.Tensor, L2_pos: torch.Tensor,
                      k_sib: int = 8, rbf_sigma_factor: float = 1.0):
    """For a (variable) query set at the finest level (= L=3), compute
    parent at L=2 and K nearest siblings at L=2. Returns
    (parent_idx (Nq,), sibling_idx (Nq, K), sibling_w (Nq, K))."""
    sib = _knn_parents(query_pos, L2_pos, k=k_sib)
    par = sib[:, 0]
    gather = L2_pos[sib]
    diff = gather - query_pos.unsqueeze(1)
    d2 = (diff * diff).sum(-1)
    nearest_d = torch.sqrt(d2[:, 0].clamp(min=1e-12))
    sigma = rbf_sigma_factor * nearest_d.mean().clamp(min=1e-6)
    w = torch.exp(-d2 / (2.0 * sigma ** 2 + 1e-12))
    w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return par, sib, w


# ---------------------------------------------------------------- model

class HarmModel(nn.Module):
    """Hierarchical Anchor-Refined Multiresolution.

    Two-step interface used by the simulator:

        H = model.build_states(x_pos, n_surf, is_surf, sdf, u_inf, nu, hierarchy)
            # H: (h0, h1, h2) per-anchor hidden tensors at the three coarse levels

        y = model.refine_to_query(query_pos, query_n, query_is_surf, query_sdf,
                                   h2, L2_pos, par, sib, w)

    The simulator computes the L2 anchor positions once per sample (cached
    via Hierarchy), and per training-step the query subset's links to L2.
    """

    def __init__(self,
                 hidden: int = 192,
                 hidden_readout: int = 128,
                 n_heads: int = 4,
                 n_self_layers: int = 3,
                 ffn_ratio: int = 2,
                 n_refine_layers: int = 2,
                 num_fields: int = 4,
                 in_dim: int = 10,
                 geom_dim: int = 8):
        super().__init__()
        self.hidden = hidden
        self.num_fields = num_fields
        self.in_norm = nn.LayerNorm(in_dim)
        self.embed = nn.Linear(in_dim, hidden)
        self.coarse_tf = CoarseTransformer(
            hidden=hidden, n_heads=n_heads, n_layers=n_self_layers,
            ffn_ratio=ffn_ratio,
        )
        # 3 refinement steps: 0->1, 1->2, 2->3 (the last applied per-query)
        self.refine = nn.ModuleList([
            RefineDelta(hidden=hidden, geom_dim=geom_dim, n_layers=n_refine_layers)
            for _ in range(3)
        ])
        self.heads = nn.ModuleList([
            FieldHead(hidden=hidden, hidden_readout=hidden_readout)
            for _ in range(num_fields)
        ])

    # -------------------------------------------------- per-anchor states

    def _embed_anchors(self, anchor_pos, anchor_n, anchor_is_surf,
                       anchor_sdf, u_inf, nu) -> torch.Tensor:
        feats = _input_features(anchor_pos, anchor_n, anchor_is_surf,
                                anchor_sdf, u_inf, nu)
        return self.embed(self.in_norm(feats))

    def build_states(self,
                     x_pos: torch.Tensor, n_surf: torch.Tensor,
                     is_surf: torch.Tensor, sdf: torch.Tensor,
                     u_inf: torch.Tensor, nu: torch.Tensor,
                     hierarchy: Hierarchy) -> tuple:
        """Compute h_0, h_1, h_2 at L=0, L=1, L=2 anchors.

        Returns (h0, h1, h2, L2_pos) — the last is needed for the per-query
        refinement step at L=3."""
        L0_idx, L1_idx, L2_idx = hierarchy.anchor_idx
        # L0 features and TF
        h0_in = self._embed_anchors(
            x_pos[L0_idx], n_surf[L0_idx], is_surf[L0_idx], sdf[L0_idx], u_inf, nu)
        h0 = self.coarse_tf(h0_in)                                 # (N0, H)

        # L1: refine from L0 parents
        par1 = hierarchy.parent_idx[1]                             # (N1,)
        sib1 = hierarchy.sibling_idx[1]                            # (N1, K)
        w1 = hierarchy.sibling_w[1]                                # (N1, K)
        h0_par_for_L1 = h0[par1]                                   # (N1, H)
        h0_sib_for_L1 = h0[sib1]                                   # (N1, K, H)
        rbf1 = (w1.unsqueeze(-1) * h0_sib_for_L1).sum(dim=1)       # (N1, H)
        L0_pos = x_pos[L0_idx]
        L1_pos = x_pos[L1_idx]
        rel1 = L1_pos - L0_pos[par1]
        geom1 = _local_geom(rel1, n_surf[L1_idx], is_surf[L1_idx], sdf[L1_idx])
        h1 = h0_par_for_L1 + self.refine[0](h0_par_for_L1, rbf1, geom1)

        # L2: refine from L1 parents
        par2 = hierarchy.parent_idx[2]
        sib2 = hierarchy.sibling_idx[2]
        w2 = hierarchy.sibling_w[2]
        h1_par_for_L2 = h1[par2]
        h1_sib_for_L2 = h1[sib2]
        rbf2 = (w2.unsqueeze(-1) * h1_sib_for_L2).sum(dim=1)
        L2_pos = x_pos[L2_idx]
        rel2 = L2_pos - L1_pos[par2]
        geom2 = _local_geom(rel2, n_surf[L2_idx], is_surf[L2_idx], sdf[L2_idx])
        h2 = h1_par_for_L2 + self.refine[1](h1_par_for_L2, rbf2, geom2)
        return h0, h1, h2, L2_pos

    def refine_to_query(self,
                        query_pos: torch.Tensor, query_n: torch.Tensor,
                        query_is_surf: torch.Tensor, query_sdf: torch.Tensor,
                        h2: torch.Tensor, L2_pos: torch.Tensor,
                        par: torch.Tensor, sib: torch.Tensor,
                        w: torch.Tensor) -> torch.Tensor:
        """Refine from L2 to query nodes (the L=3, finest level).

        par: (Nq,) parent at L2 for each query.
        sib: (Nq, K) sibling indices at L2.
        w:   (Nq, K) RBF weights summing to 1 along last axis.
        Returns (Nq, num_fields)."""
        h2_par = h2[par]                                           # (Nq, H)
        h2_sib = h2[sib]                                           # (Nq, K, H)
        rbf = (w.unsqueeze(-1) * h2_sib).sum(dim=1)                # (Nq, H)
        rel = query_pos - L2_pos[par]
        geom = _local_geom(rel, query_n, query_is_surf, query_sdf)
        h3 = h2_par + self.refine[2](h2_par, rbf, geom)            # (Nq, H)
        # Per-field readout
        outs = [head(h3) for head in self.heads]
        return torch.stack(outs, dim=-1)                           # (Nq, F)

    # -------------------------------------------------- conv. forward

    def forward(self, x_pos: torch.Tensor, n_surf: torch.Tensor,
                is_surf: torch.Tensor, sdf: torch.Tensor,
                u_inf: torch.Tensor, nu: torch.Tensor,
                hierarchy: Optional[Hierarchy] = None,
                query_idx: Optional[torch.Tensor] = None,
                k_sib_query: int = 8) -> torch.Tensor:
        """Convenience forward: builds hierarchy if not given, queries at all
        nodes (or the subset given by query_idx)."""
        if hierarchy is None:
            hierarchy = build_hierarchy(x_pos, is_surf)
        h0, h1, h2, L2_pos = self.build_states(
            x_pos, n_surf, is_surf, sdf, u_inf, nu, hierarchy)
        if query_idx is None:
            qp = x_pos
            qn = n_surf
            qs = is_surf
            qd = sdf
        else:
            qp = x_pos[query_idx]
            qn = n_surf[query_idx]
            qs = is_surf[query_idx]
            qd = sdf[query_idx]
        par, sib, w = query_to_l2_links(qp, L2_pos, k_sib=k_sib_query)
        return self.refine_to_query(qp, qn, qs, qd, h2, L2_pos, par, sib, w)

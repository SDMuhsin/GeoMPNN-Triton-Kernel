"""PyTorch reference implementation of the Surface-State Low-Rank S2V EdgeModel.

Acts as the *oracle* for the Triton kernel: at M = N_surface (no
compression) it matches eager-mode output to FP32 round-off; at M <
N_surface it implements the prototype-quantisation approximation
described in `llmdocs/kernel_design/spec.md`.

Public API::

    plan = SurfacePrototypePlan.from_surface_state(x_surface, M)
    edge_msg = s2v_edge_model_lr(plan, edge_model, x_target, edge_attr, edge_index)

`s2v_edge_model_lr` returns the per-edge message contribution that the
GeoMPNN Processor would add to `edge_attr` (residual) before scatter-
aggregation. The caller is responsible for the residual update,
scatter-mean, and the NodeModel — see `lr_processor_forward`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class SurfacePrototypePlan:
    """Per-sample, per-sub-model rank-M reconstruction of x[SURFACE].

    The compression is at the *feature* dimension via truncated SVD, not
    at the source-count dimension via k-means. This is what enables the
    fast Triton kernel: at M < H the per-edge source contribution reduces
    from H × H to H × M FLOPs, and the (M, H) basis fits in shared memory.

    Members
    -------
    coords : (N_s, M) FP32 — projection of each surface point onto the
        first M left singular vectors, scaled by Σ_M. So
        `centroids @ basis = reconstructed_source`.
    basis : (M, h) FP32 — truncated right singular vectors V_M.T.
        At M = h, this is unitary and the reconstruction is exact;
        at M < h, this is the rank-M projection.
    M : retained rank.
    n_surface : original number of surface points.
    h : feature dim (== 64 in the shipped GeoMPNN).

    The (legacy kmeans-compatible) `centroids` and `assignment` tensors
    are retained for backwards-compat with the existing eager-mode
    PyTorch reference path.
    """

    centroids: torch.Tensor          # (N_s, h) reconstructed source — used by eager-mode ref
    assignment: torch.Tensor         # (N_s,) identity — (each surface its own row in centroids)
    coords: torch.Tensor             # (N_s, M)
    basis: torch.Tensor              # (M, h)
    M: int
    n_surface: int
    use_compression: bool = True

    @classmethod
    def from_surface_state(
        cls,
        x_surface: torch.Tensor,
        M: int,
        seed: int = 0,
    ) -> "SurfacePrototypePlan":
        """Build a rank-M reconstruction of x_surface via truncated SVD.

        Args
        ----
        x_surface : (N_s, h) FP32 — post-surface-processor state.
        M : retained rank. Must be 1 ≤ M ≤ h. M = h → exact (no
            approximation). M < h → rank-M approximation.
        """
        N_s, h = x_surface.shape
        device = x_surface.device
        M = int(min(max(M, 1), h))

        # SVD of (N_s, h) — fast (≤ 1 ms for 1165 × 64).
        # full_matrices=False returns U: (N_s, k), S: (k,), Vh: (k, h)
        # where k = min(N_s, h) = h.
        U, S, Vh = torch.linalg.svd(x_surface.float(), full_matrices=False)

        # Truncate
        U_M = U[:, :M]
        S_M = S[:M]
        Vh_M = Vh[:M]

        coords = U_M * S_M.unsqueeze(0)              # (N_s, M)
        basis = Vh_M.contiguous()                     # (M, h)
        centroids = coords @ basis                    # (N_s, h) reconstructed
        # Identity assignment so that `centroids[assignment]` returns
        # the right row for each source index in the eager-mode path.
        assignment = torch.arange(N_s, device=device, dtype=torch.long)

        return cls(
            centroids=centroids.contiguous(),
            assignment=assignment,
            coords=coords.contiguous(),
            basis=basis,
            M=M,
            n_surface=N_s,
            use_compression=True,
        )

    def reconstructed_source(self) -> torch.Tensor:
        """The (N_s, h) reconstruction used as x_source in eager-mode ref."""
        return self.centroids

    def reconstruction_error(self, x_surface: torch.Tensor) -> dict:
        """How well does the rank-M reconstruction approximate x_surface?"""
        S = x_surface.detach().to(self.centroids.device).float()
        S_hat = self.centroids
        diff = S - S_hat
        rel_err = (diff.norm() / (S.norm() + 1e-12)).item()
        max_err = diff.abs().max().item()
        return {
            "rel_frobenius_error": rel_err,
            "max_abs_error": max_err,
            "M": int(self.M),
            "n_surface": int(self.n_surface),
        }


def s2v_edge_model_lr(
    plan: SurfacePrototypePlan,
    edge_model: torch.nn.Module,
    x_target: torch.Tensor,
    edge_attr: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """PyTorch reference for the prototype-substituted s2v EdgeModel.

    Equivalent to `edge_model(x_source=plan.reconstructed_source(),
    x_target=..., edge_attr=..., edge_index=..., batch=None)`, but
    avoids materialising the (N_s, h) reconstruction tensor (the
    centroid for each edge is gathered directly).

    At plan.use_compression == True and plan.M == plan.n_surface (one
    centroid per surface), the result equals eager-mode up to FP32
    round-off (no reconstruction error).

    Args
    ----
    plan : prototype plan.
    edge_model : the s2v EdgeModel (provides edge_mlp.lin1, lin2, etc.)
    x_target : (N_v, h) volume state.
    edge_attr : (E, edge_in_dim) edge state. In GeoMPNN, edge_in_dim = h.
    edge_index : (2, E) — [source_ind (into surface), target_ind (into volume)]
    """
    source_ind, target_ind = edge_index
    centroid_for_edge = plan.centroids[plan.assignment[source_ind]]  # (E, h)
    # Reproduce the eager EdgeModel.forward + edge_mlp.forward
    # (no batch / no norm in this configuration — see GeoMPNN config)
    out = torch.cat([centroid_for_edge, x_target[target_ind], edge_attr], dim=1)
    # edge_mlp is an MLP with lin1, activation, lin2 (no norm by default)
    h = edge_model.edge_mlp.lin1(out)
    h = F.relu(h)
    h = edge_model.edge_mlp.lin2(h)
    return h


def lr_processor_forward(
    processor: torch.nn.Module,
    plan: SurfacePrototypePlan,
    x_target: torch.Tensor,
    edge_attr: torch.Tensor,
    edge_index: torch.Tensor,
    batch_idx: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in replacement for `Processor.forward(x_source=..., ...)` in s2v.

    Mirrors `Processor.forward` lines 461-471 in `simulator.py` for the
    s2v case (independent=False, with InstanceNorm postnorm on
    NodeModel via mlp_norm='post' in geompnn.json).

    Returns (x_target_new, edge_attr_new).
    """
    from torch_geometric.utils import scatter

    # 1. EdgeModel with prototype substitution
    edge_msg = s2v_edge_model_lr(plan, processor.edge_model, x_target, edge_attr, edge_index)
    edge_attr_new = edge_attr + edge_msg

    # 2. NodeModel (unchanged: scatter-mean of edge_attr_new + cat with x_target -> MLP)
    _src, target_ind = edge_index
    aggregated = scatter(src=edge_attr_new, index=target_ind, dim=0,
                         dim_size=x_target.shape[0], reduce="mean")
    node_in = torch.cat([x_target, aggregated], dim=1)
    # node_mlp has postnorm InstanceNorm (mlp_norm='post' in geompnn.json)
    h = processor.node_model.node_mlp.lin1(node_in)
    h = F.relu(h)
    h = processor.node_model.node_mlp.lin2(h)
    if processor.node_model.node_mlp.postnorm is not None:
        # batch is None -> InstanceNorm assumes a single batch
        if batch_idx is None:
            batch_idx_n = torch.zeros(node_in.shape[0], device=node_in.device, dtype=torch.long)
        else:
            batch_idx_n = batch_idx
        h = processor.node_model.node_mlp.postnorm(h, batch=batch_idx_n)
    x_out = h
    x_target_new = x_target + x_out

    # 3. Optional outer Processor.norm (only if `proc_norm=True`; not the case
    #    in the shipped config — Processor.norm is None). We honour it for
    #    correctness anyway.
    if processor.norm is not None:
        if batch_idx is None:
            batch_idx_t = torch.zeros(x_target_new.shape[0], device=x_target_new.device, dtype=torch.long)
        else:
            batch_idx_t = batch_idx
        x_target_new = processor.norm(x_target_new, batch=batch_idx_t)

    return x_target_new, edge_attr_new


def make_lr_gnn_forward(model: torch.nn.Module, M: int):
    """Return a callable that runs `model.forward` with prototype-quantised
    surface state in the s2v layers.

    Used by the eval pipeline: `pred = make_lr_gnn_forward(gnn, M=64)(inputs)`.

    The returned callable runs the standard surface processor chain to
    obtain x[SURFACE], builds a SurfacePrototypePlan once, and then
    invokes the four s2v layers with `lr_processor_forward`.
    """
    from geompnn.simulator import VOLUME, SURFACE, SURFACE2VOLUME

    def _fwd(batch_):
        batch = {graph_name: graph.clone() for graph_name, graph in batch_.items()}
        x = dict()
        edge_index = dict()
        edge_attr = dict()
        batch_idx = dict()
        for graph_name in (VOLUME, SURFACE, SURFACE2VOLUME):
            surf2vol = graph_name == SURFACE2VOLUME
            surf = graph_name == SURFACE
            independent = model.independence_map[graph_name]
            if not surf2vol and not (surf and model.independence_map[SURFACE2VOLUME]):
                node_embedding = model.node_embedding[graph_name]
                x[graph_name] = node_embedding(batch[graph_name].x)
            else:
                x[graph_name] = None
            if not independent:
                edge_attr[graph_name] = model.edge_embedding[graph_name](batch[graph_name].edge_attr)
                edge_index[graph_name] = batch[graph_name].edge_index
            else:
                edge_attr[graph_name] = edge_index[graph_name] = None
            batch_idx[graph_name] = batch[graph_name].batch

        # Surface processor chain (unchanged)
        if not model.independence_map[SURFACE2VOLUME]:
            for processor in model.processor[SURFACE]:
                x[SURFACE], edge_attr[SURFACE] = processor(x_source=x[SURFACE],
                                                            x_target=x[SURFACE],
                                                            edge_index=edge_index[SURFACE],
                                                            edge_attr=edge_attr[SURFACE],
                                                            batch=batch_idx[SURFACE])

        # Build prototype plan once from the post-surface-processor state
        plan = SurfacePrototypePlan.from_surface_state(x[SURFACE], M=M)

        # Volume + S2V interleaved (vol is independent → unchanged;
        # s2v uses the LR processor)
        for i in range(len(model.processor[VOLUME])):
            x[VOLUME], edge_attr[VOLUME] = model.processor[VOLUME][i](
                x_source=x[VOLUME], x_target=x[VOLUME],
                edge_index=edge_index[VOLUME], edge_attr=edge_attr[VOLUME],
                batch=batch_idx[VOLUME])
            x[VOLUME], edge_attr[SURFACE2VOLUME] = lr_processor_forward(
                processor=model.processor[SURFACE2VOLUME][i],
                plan=plan,
                x_target=x[VOLUME],
                edge_attr=edge_attr[SURFACE2VOLUME],
                edge_index=edge_index[SURFACE2VOLUME],
                batch_idx=batch_idx[VOLUME],
            )

        return model.mlp_out(torch.cat([x[VOLUME], batch[VOLUME].x], dim=-1))

    return _fwd

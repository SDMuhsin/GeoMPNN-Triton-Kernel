"""
BIRD — Boundary-Integral Radial Decoder.

Predicts per-node steady RANS fields (u_x, u_y, p, nu_t) on an unstructured 2D
mesh by:
  1. SurfaceEncoder: produces a per-surface-node density vector psi(s) in R^d
     via a k-NN message-passing pass on the SURFACE NODES ONLY.
  2. Per-field kernel K_f : R^k -> R^d evaluated on a PDE-inspired positional
     encoding g(x_q, x_s, n_s, u_inf, nu).
  3. Output Y_f(x_q) = w_f^T sum_{s in boundary} K_f(g(x_q, x_s, ...)) (.) psi(s)
     where w_f is a per-field linear readout. No per-volume-node parametric
     layer; volume nodes are evaluation points of the integral. Surface
     pressure is read from the SAME pressure kernel evaluated at surface
     coordinates (not a separate head).

The driver (training loop / predict()) is responsible for chunking the query
set across calls to integrate_chunk(), so memory does not grow with mesh size.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import knn_graph


def kernel_features(x_q: torch.Tensor, x_s: torch.Tensor, n_s: torch.Tensor,
                    u_inf: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
    """
    PDE-inspired pairwise positional encoding g(x_q, x_s, n_s, u_inf, nu).
    Returns (Nq, Ns, 9):
        [Δx, Δy, log|Δ|, Δ̂x, Δ̂y, ⟨Δ̂, n_s⟩, ⟨Δ̂, û_inf⟩, log|u_inf|, log Re]
    """
    diff = x_q.unsqueeze(1) - x_s.unsqueeze(0)
    r2 = (diff * diff).sum(-1, keepdim=True) + 1e-12
    r = torch.sqrt(r2)
    log_r = torch.log(r)
    dir_ = diff / r
    n_b = n_s.unsqueeze(0).expand(x_q.shape[0], -1, -1)
    cos_n = (dir_ * n_b).sum(-1, keepdim=True)
    u_norm = u_inf.norm() + 1e-6
    u_hat = u_inf / u_norm
    cos_u = (dir_ * u_hat.view(1, 1, 2)).sum(-1, keepdim=True)
    log_u = torch.log(u_norm).expand_as(cos_u)
    log_Re = torch.log(u_norm / (nu + 1e-8)).expand_as(cos_u)
    return torch.cat([diff, log_r, dir_, cos_n, cos_u, log_u, log_Re], dim=-1)


class SurfaceEncoder(nn.Module):
    """K-NN message passing on the airfoil boundary only (~10² nodes)."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int,
                 num_layers: int, k: int = 8):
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
        self.out_proj = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor, n: torch.Tensor,
                u_inf: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
        Ns = x.shape[0]
        u_inf_b = u_inf.view(1, 2).expand(Ns, -1)
        log_nu = torch.log(nu + 1e-8).view(1, 1).expand(Ns, 1)
        log_u = torch.log(u_inf.norm() + 1e-6).view(1, 1).expand(Ns, 1)
        feat = torch.cat([x, n, u_inf_b, log_nu, log_u], dim=-1)
        h = self.embed(self.in_norm(feat))
        if Ns < 2:
            return self.out_proj(h)
        batch = torch.zeros(Ns, dtype=torch.long, device=x.device)
        edge_index = knn_graph(x, k=min(self.k, Ns - 1), batch=batch, loop=False)
        if edge_index.numel() == 0:
            return self.out_proj(h)
        i, j = edge_index[0], edge_index[1]
        for em, nm in zip(self.edge_mlps, self.node_mlps):
            x_diff = x[j] - x[i]
            r = torch.sqrt((x_diff * x_diff).sum(-1, keepdim=True) + 1e-12)
            log_r = torch.log(r)
            edge_attr = torch.cat([x_diff, log_r, n[j] - n[i]], dim=-1)
            msg = em(torch.cat([h[i], h[j], edge_attr], dim=-1))
            agg = torch.zeros(Ns, h.shape[-1], device=h.device, dtype=msg.dtype).index_add_(0, i, msg)
            cnt = torch.zeros(Ns, 1, device=h.device, dtype=msg.dtype).index_add_(
                0, i, torch.ones(i.shape[0], 1, device=h.device, dtype=msg.dtype))
            agg = agg / cnt.clamp(min=1.0)
            h = h + nm(torch.cat([h, agg], dim=-1))
        return self.out_proj(h)


class FieldKernel(nn.Module):
    """Per-field non-linear kernel K_f : R^k -> R^d (an MLP).
    Input is LayerNorm'd to stabilise heterogeneous-scale features
    (raw Δ in metres alongside log|Δ| and log Re)."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, num_layers: int):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        layers = []
        prev = in_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(prev, hidden))
            layers.append(nn.GELU())
            prev = hidden
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        return self.net(self.in_norm(g))


class BirdModel(nn.Module):
    """
    Boundary-Integral Radial Decoder.

    Two-step interface:
      1. psi, x_s, n_s = encode_boundary(x_pos, n_surf, u_inf, nu, is_surf)
      2. y_chunk = integrate_chunk(x_q_chunk, x_s, n_s, psi, u_inf, nu)
    The driver (training loop / predict) chunks queries to bound memory.

    Convenience forward(...) is provided for tiny inputs / tests.
    """

    def __init__(self,
                 hidden_enc: int = 256,
                 hidden_kernel: int = 128,
                 d: int = 96,
                 num_enc_layers: int = 3,
                 num_kernel_layers: int = 3,
                 k_neighbors: int = 8,
                 num_fields: int = 4):
        super().__init__()
        self.encoder = SurfaceEncoder(
            in_dim=8, hidden=hidden_enc, out_dim=d,
            num_layers=num_enc_layers, k=k_neighbors,
        )
        self.kernels = nn.ModuleList([
            FieldKernel(in_dim=9, hidden=hidden_kernel, out_dim=d,
                        num_layers=num_kernel_layers)
            for _ in range(num_fields)
        ])
        self.readouts = nn.ModuleList([nn.Linear(d, 1) for _ in range(num_fields)])
        # Zero-init readout so initial predictions start at 0 (= bias).
        # In normalized target space the initial MSE is then var(target) ≈ 1
        # per field, instead of being dominated by random kernel magnitudes.
        for r in self.readouts:
            nn.init.zeros_(r.weight)
            nn.init.zeros_(r.bias)
        self.num_fields = num_fields
        self.d = d

    def encode_boundary(self, x_pos: torch.Tensor, n_surf: torch.Tensor,
                        u_inf: torch.Tensor, nu: torch.Tensor,
                        is_surf: torch.Tensor):
        x_s = x_pos[is_surf]
        n_s = n_surf[is_surf]
        psi = self.encoder(x_s, n_s, u_inf, nu)
        return x_s, n_s, psi

    def integrate_chunk(self, x_q: torch.Tensor, x_s: torch.Tensor,
                        n_s: torch.Tensor, psi: torch.Tensor,
                        u_inf: torch.Tensor, nu: torch.Tensor,
                        topk: int | None = None) -> torch.Tensor:
        """
        If `topk` is set, restrict the integral to the topk nearest boundary
        nodes per query. The integration domain is then a *boundary-only*
        k-nearest neighbourhood, distinct from a fixed-radius volume ball:
        the source distribution still lives entirely on ∂Ω.
        """
        if topk is None or topk >= x_s.shape[0]:
            g = kernel_features(x_q, x_s, n_s, u_inf, nu)
            outs = []
            for kernel, readout in zip(self.kernels, self.readouts):
                K = kernel(g)
                Y = torch.einsum("qsd,sd->qd", K, psi)
                outs.append(readout(Y).squeeze(-1))
            return torch.stack(outs, dim=-1)
        # Top-k nearest surface per query
        diff = x_q.unsqueeze(1) - x_s.unsqueeze(0)              # (Nq, Ns, 2)
        d2 = (diff * diff).sum(-1)                              # (Nq, Ns)
        _, idx = torch.topk(d2, k=topk, largest=False, dim=-1)  # (Nq, k)
        # Gather per-query top-k surface tensors
        x_s_k = x_s[idx]                                        # (Nq, k, 2)
        n_s_k = n_s[idx]                                        # (Nq, k, 2)
        psi_k = psi[idx]                                        # (Nq, k, d)
        # Compute g on the (Nq, k) pairs
        g = self._kernel_features_pq(x_q, x_s_k, n_s_k, u_inf, nu)  # (Nq, k, 9)
        outs = []
        for kernel, readout in zip(self.kernels, self.readouts):
            K = kernel(g)                                       # (Nq, k, d)
            Y = (K * psi_k).sum(dim=1)                          # (Nq, d)
            outs.append(readout(Y).squeeze(-1))
        return torch.stack(outs, dim=-1)

    @staticmethod
    def _kernel_features_pq(x_q, x_s_k, n_s_k, u_inf, nu):
        """Per-query top-k version of kernel_features.
        x_q: (Nq, 2); x_s_k, n_s_k: (Nq, k, 2)."""
        diff = x_s_k - x_q.unsqueeze(1)                          # (Nq, k, 2) but with sign convention x_q - x_s; keep consistent below
        diff = -diff                                              # x_q - x_s
        r2 = (diff * diff).sum(-1, keepdim=True) + 1e-12
        r = torch.sqrt(r2)
        log_r = torch.log(r)
        dir_ = diff / r
        cos_n = (dir_ * n_s_k).sum(-1, keepdim=True)
        u_norm = u_inf.norm() + 1e-6
        u_hat = u_inf / u_norm
        cos_u = (dir_ * u_hat.view(1, 1, 2)).sum(-1, keepdim=True)
        log_u = torch.log(u_norm).expand_as(cos_u)
        log_Re = torch.log(u_norm / (nu + 1e-8)).expand_as(cos_u)
        return torch.cat([diff, log_r, dir_, cos_n, cos_u, log_u, log_Re], dim=-1)

    @torch.no_grad()
    def forward(self, x_pos, n_surf, u_inf, nu, is_surf,
                query_idx=None, chunk_size: int = 2048,
                topk: int | None = None) -> torch.Tensor:
        x_s, n_s, psi = self.encode_boundary(x_pos, n_surf, u_inf, nu, is_surf)
        x_q = x_pos if query_idx is None else x_pos[query_idx]
        Nq = x_q.shape[0]
        out = x_q.new_zeros(Nq, self.num_fields)
        for s in range(0, Nq, chunk_size):
            e = min(s + chunk_size, Nq)
            out[s:e] = self.integrate_chunk(
                x_q[s:e], x_s, n_s, psi, u_inf, nu, topk=topk)
        return out

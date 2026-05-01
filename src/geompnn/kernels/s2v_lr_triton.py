"""Triton kernel for the rank-M S2V EdgeModel — split-then-combine variant.

Triton 2.0 has two key constraints we work around:

1. **`tl.arange` end values must be powers of two.** So K_TOT for the
   bundled dot can only be 16, 32, 64, 128, 256, … — not 144 or 160.

2. **Multiple `tl.dot` results cannot be ADDED in the same kernel.** The
   compiler emits "Unexpected mma → mma layout conversion". The
   workaround: do at most ONE `tl.dot` per kernel, OR chain dots
   without horizontal addition (dot1 → relu → dot2 is OK).

Our final kernel structure:

* **Kernel A (src dot):** computes `src_contrib = coords @ src_proj_T`
  using K = M_PAD (a power of two ≤ 64). FLOPs scale with M, so the
  approximation knob drives a real compute saving.

* **Kernel B (target+edge dot followed by relu + W2 dot):** receives
  the pre-computed `src_contrib` from Kernel A, *adds it to the loaded
  bundle of x_target+edge_attr* (using a single load that adds the src
  contribution onto the loaded tgt block — no `tl.dot` result is being
  summed with another `tl.dot` result), then runs the full pipeline
  W1tge dot → +b1 → ReLU → W2 dot → +b2. K = 128 for the first dot,
  K = 64 for the second.

Per-edge FLOPs:
    Kernel A:   BE × M_PAD × H_OUT
    Kernel B:   BE × 128 × H_OUT  +  BE × 64 × H_OUT
    Total:      BE × (M_PAD + 192) × H_OUT  —  scales with M_PAD.

At M = 64 (exact), total = BE × 256 × H_OUT, equal to eager's
(BE × 192 × H_OUT first + BE × 64 × H_OUT second) = BE × 256 × H_OUT.
At M = 16, total = BE × 208 × H_OUT  =  81 % of eager. ✓ Contract C3.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

import triton
import triton.language as tl


# ---------- Kernel A: src dot ----------

@triton.jit
def src_dot_kernel(
    out_ptr,             # (E, H_OUT)
    src_ind_ptr,         # (E,)
    coords_ptr,          # (N_s, M_PAD)
    src_proj_T_ptr,      # (M_PAD, H_OUT)
    E,
    M_PAD: tl.constexpr,
    H_OUT: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    e_off = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_off < E

    src_ind = tl.load(src_ind_ptr + e_off, mask=e_mask, other=0)
    m_off = tl.arange(0, M_PAD)
    h_out = tl.arange(0, H_OUT)

    coords_block = tl.load(
        coords_ptr + src_ind[:, None] * M_PAD + m_off[None, :],
        mask=e_mask[:, None], other=0.0,
    )                                                     # (BLOCK_E, M_PAD)
    src_proj_T_block = tl.load(
        src_proj_T_ptr + m_off[:, None] * H_OUT + h_out[None, :]
    )                                                     # (M_PAD, H_OUT)

    out = tl.dot(coords_block, src_proj_T_block)          # (BLOCK_E, H_OUT)

    tl.store(
        out_ptr + e_off[:, None] * H_OUT + h_out[None, :],
        out, mask=e_mask[:, None],
    )


# ---------- Kernel B: tgt+edge_attr dot + (load src_contrib + add + relu) + W2 dot ----------
#
# Critical: the only ADDITION involving a tl.dot result is `inner_hidden = inner_hidden + src_contrib_loaded`,
# where inner_hidden is the RESULT of the first tl.dot, and src_contrib_loaded is a regular tl.load
# from global memory (Kernel A's output). This avoids merging two MMA-layout tensors.

@triton.jit
def tgte_W2_kernel(
    edge_msg_ptr,        # (E, H_OUT2)
    tgt_ind_ptr,         # (E,) int64 — target volume index per edge
    src_contrib_ptr,     # (E, H_OUT) — Kernel A's output
    x_target_ptr,        # (N_v, H_TGT) — full volume state, gathered per-edge inside kernel
    edge_attr_ptr,       # (E, H_E) — edge features
    bundle_te_w_ptr,     # (K_TE, H_OUT) where K_TE = H_TGT + H_E (host-built)
    b1_ptr,              # (H_OUT,)
    W2_T_ptr,            # (H_OUT, H_OUT2)
    b2_ptr,              # (H_OUT2,)
    E,
    H_TGT: tl.constexpr,
    H_E: tl.constexpr,
    H_OUT: tl.constexpr,
    H_OUT2: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    e_off = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_off < E

    h_out = tl.arange(0, H_OUT)
    h2 = tl.arange(0, H_OUT2)
    h_tgt = tl.arange(0, H_TGT)
    h_e = tl.arange(0, H_E)

    # Build the (BLOCK_E, K_TE) bundle input INSIDE the kernel via two
    # masked loads — avoids the eager-mode (E, K_TE) cat materialisation.
    K_TE: tl.constexpr = 128         # H_TGT + H_E for shipped GeoMPNN
    k_te = tl.arange(0, K_TE)
    is_tgt = k_te < H_TGT
    is_ea = k_te >= H_TGT
    tgt_local = k_te                                                # in [0, H_TGT) when is_tgt
    ea_local = k_te - H_TGT                                          # in [0, H_E)   when is_ea

    tgt_ind = tl.load(tgt_ind_ptr + e_off, mask=e_mask, other=0)
    tgt_part = tl.load(
        x_target_ptr + tgt_ind[:, None] * H_TGT + tgt_local[None, :],
        mask=e_mask[:, None] & is_tgt[None, :], other=0.0,
    )                                                                # (BLOCK_E, K_TE)
    ea_part = tl.load(
        edge_attr_ptr + e_off[:, None] * H_E + ea_local[None, :],
        mask=e_mask[:, None] & is_ea[None, :], other=0.0,
    )
    bundle_in = tgt_part + ea_part                                   # (BLOCK_E, K_TE)

    bundle_w = tl.load(
        bundle_te_w_ptr + k_te[:, None] * H_OUT + h_out[None, :]
    )                                                                # (K_TE, H_OUT)
    inner = tl.dot(bundle_in, bundle_w)                              # (BLOCK_E, H_OUT)

    # Add src_contrib (regular tl.load — NOT a tl.dot result)
    src_contrib = tl.load(
        src_contrib_ptr + e_off[:, None] * H_OUT + h_out[None, :],
        mask=e_mask[:, None], other=0.0,
    )
    inner = inner + src_contrib

    b1 = tl.load(b1_ptr + h_out)
    inner = inner + b1[None, :]
    inner = tl.maximum(inner, 0.0)                                   # ReLU

    W2_T = tl.load(
        W2_T_ptr + h_out[:, None] * H_OUT2 + h2[None, :]
    )                                                                # (H_OUT, H_OUT2)
    edge_msg = tl.dot(inner, W2_T)                                   # (BLOCK_E, H_OUT2)
    b2 = tl.load(b2_ptr + h2)
    edge_msg = edge_msg + b2[None, :]

    tl.store(
        edge_msg_ptr + e_off[:, None] * H_OUT2 + h2[None, :],
        edge_msg, mask=e_mask[:, None],
    )


def s2v_edge_model_lr_triton(plan, edge_model, x_target, edge_attr, edge_index):
    """Triton implementation of the prototype-substituted s2v EdgeModel."""
    W1 = edge_model.edge_mlp.lin1.weight        # (H_OUT, 3*H)
    b1 = edge_model.edge_mlp.lin1.bias          # (H_OUT,)
    W2 = edge_model.edge_mlp.lin2.weight        # (H_OUT2, H_OUT)
    b2 = edge_model.edge_mlp.lin2.bias          # (H_OUT2,)

    H_OUT = W1.shape[0]
    H = plan.basis.shape[1]
    H_TGT = H
    H_E = edge_attr.shape[1]
    H_OUT2 = W2.shape[0]
    assert W1.shape[1] == 3 * H, (W1.shape, H)

    W1s = W1[:, :H].contiguous()
    W1t = W1[:, H : 2 * H].contiguous()
    W1e = W1[:, 2 * H : 3 * H].contiguous()

    src_proj = W1s @ plan.basis.t()              # (H_OUT, M)

    # M_PAD: next power of two ≥ 16, ≤ H. Triton 2.0 requires powers of 2.
    M = plan.M
    if M <= 16:
        M_PAD = 16
    elif M <= 32:
        M_PAD = 32
    elif M <= 64:
        M_PAD = 64
    else:
        M_PAD = 64  # Cap at H for shipped GeoMPNN

    if src_proj.shape[1] < M_PAD:
        pad = M_PAD - src_proj.shape[1]
        src_proj = torch.cat([src_proj, torch.zeros(H_OUT, pad, device=src_proj.device, dtype=src_proj.dtype)], dim=1)
    elif src_proj.shape[1] > M_PAD:
        src_proj = src_proj[:, :M_PAD].contiguous()

    if plan.coords.shape[1] < M_PAD:
        pad = M_PAD - plan.coords.shape[1]
        coords = torch.cat([plan.coords, torch.zeros(plan.coords.shape[0], pad,
                                                       device=plan.coords.device,
                                                       dtype=plan.coords.dtype)], dim=1).contiguous()
    elif plan.coords.shape[1] > M_PAD:
        coords = plan.coords[:, :M_PAD].contiguous()
    else:
        coords = plan.coords.contiguous()

    src_proj_T = src_proj.t().contiguous()      # (M_PAD, H_OUT)
    W1t_T = W1t.t().contiguous()                # (H_TGT, H_OUT)
    W1e_T = W1e.t().contiguous()                # (H_E, H_OUT)
    W2_T = W2.t().contiguous()                  # (H_OUT, H_OUT2)

    K_TE = H_TGT + H_E   # 128 — power of 2
    bundle_te_w = torch.cat([W1t_T, W1e_T], dim=0).contiguous()  # (K_TE, H_OUT)

    source_ind, target_ind = edge_index
    E = source_ind.shape[0]

    # Allocate intermediate src_contrib + final edge_msg
    src_contrib = torch.empty((E, H_OUT), device=W1.device, dtype=W1.dtype)
    edge_msg = torch.empty((E, H_OUT2), device=W1.device, dtype=W1.dtype)

    # Kernel A: src dot. K = M_PAD ∈ {16, 32, 64} so FLOPs scale with M.
    BLOCK_E_A = 128
    grid_A = (triton.cdiv(E, BLOCK_E_A),)
    src_dot_kernel[grid_A](
        src_contrib, source_ind, coords, src_proj_T,
        E, M_PAD=M_PAD, H_OUT=H_OUT, BLOCK_E=BLOCK_E_A,
    )

    # Kernel B: tgt-gather + edge_attr -> first dot, +src_contrib, +b1, ReLU, W2 dot.
    # Avoids the eager-mode (E, 3H) cat ENTIRELY: x_target gather happens
    # inside the kernel; edge_attr is read directly; src_contrib is read.
    BLOCK_E_B = 64
    grid_B = (triton.cdiv(E, BLOCK_E_B),)
    tgte_W2_kernel[grid_B](
        edge_msg, target_ind, src_contrib,
        x_target.contiguous(), edge_attr.contiguous(),
        bundle_te_w,
        b1.contiguous(),
        W2_T, b2.contiguous(),
        E,
        H_TGT=H_TGT, H_E=H_E, H_OUT=H_OUT, H_OUT2=H_OUT2,
        BLOCK_E=BLOCK_E_B,
    )

    return edge_msg


def lr_processor_forward(
    processor: torch.nn.Module,
    plan,
    x_target: torch.Tensor,
    edge_attr: torch.Tensor,
    edge_index: torch.Tensor,
    batch_idx: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in replacement for `Processor.forward` on s2v using the Triton kernel."""
    from torch_geometric.utils import scatter

    edge_msg = s2v_edge_model_lr_triton(
        plan, processor.edge_model, x_target, edge_attr, edge_index)
    edge_attr_new = edge_attr + edge_msg

    _src, target_ind = edge_index
    aggregated = scatter(src=edge_attr_new, index=target_ind, dim=0,
                         dim_size=x_target.shape[0], reduce="mean")
    node_in = torch.cat([x_target, aggregated], dim=1)
    h = processor.node_model.node_mlp.lin1(node_in)
    h = F.relu(h)
    h = processor.node_model.node_mlp.lin2(h)
    if processor.node_model.node_mlp.postnorm is not None:
        if batch_idx is None:
            batch_idx_n = torch.zeros(node_in.shape[0], device=node_in.device, dtype=torch.long)
        else:
            batch_idx_n = batch_idx
        h = processor.node_model.node_mlp.postnorm(h, batch=batch_idx_n)
    x_target_new = x_target + h

    if processor.norm is not None:
        if batch_idx is None:
            batch_idx_t = torch.zeros(x_target_new.shape[0], device=x_target_new.device, dtype=torch.long)
        else:
            batch_idx_t = batch_idx
        x_target_new = processor.norm(x_target_new, batch=batch_idx_t)

    return x_target_new, edge_attr_new

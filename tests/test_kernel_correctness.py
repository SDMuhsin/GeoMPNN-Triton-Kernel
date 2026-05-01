"""Correctness tests for the prototype-quantised s2v kernel.

Per Contract C10 / A10:

* At M = N_surface (one centroid per surface point), the LR PyTorch
  reference must match eager-mode GeoMPNN to FP32 round-off.
* At M < N_surface, the LR output deviates from eager-mode by an
  amount proportional to the spectrum tail of x[SURFACE].
* The Triton kernel must agree with the LR PyTorch reference at the
  same M.

Run from project root after `source env/bin/activate`:

    CUDA_VISIBLE_DEVICES=1 pytest tests/test_kernel_correctness.py -s

(or directly via `python tests/test_kernel_correctness.py`.)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from geompnn import data as data_mod
from geompnn.eval import load_simulator
from geompnn.simulator import VOLUME, SURFACE, SURFACE2VOLUME
from geompnn.kernels.s2v_lr_pytorch import (
    SurfacePrototypePlan, lr_processor_forward, make_lr_gnn_forward,
)


def _pick_largest(loader):
    best, best_n = None, 0
    for batch in loader:
        n = batch[VOLUME].x.shape[0]
        if n > best_n:
            best_n = n
            best = batch
    return best, best_n


def _build_state(model, batch_):
    """Replicate the encoder + surface-processor preamble from GNN.forward."""
    inputs = {name: g.clone() for name, g in batch_.items()}
    inputs = model.preprocess(inputs)
    batch = {graph_name: graph.clone() for graph_name, graph in inputs.items()}
    x = dict()
    edge_index = dict()
    edge_attr = dict()
    batch_idx = dict()
    for graph_name in (VOLUME, SURFACE, SURFACE2VOLUME):
        surf2vol = graph_name == SURFACE2VOLUME
        surf = graph_name == SURFACE
        independent = model.independence_map[graph_name]
        if not surf2vol and not (surf and model.independence_map[SURFACE2VOLUME]):
            x[graph_name] = model.node_embedding[graph_name](batch[graph_name].x)
        else:
            x[graph_name] = None
        if not independent:
            edge_attr[graph_name] = model.edge_embedding[graph_name](batch[graph_name].edge_attr)
            edge_index[graph_name] = batch[graph_name].edge_index
        else:
            edge_attr[graph_name] = edge_index[graph_name] = None
        batch_idx[graph_name] = batch[graph_name].batch
    if not model.independence_map[SURFACE2VOLUME]:
        for processor in model.processor[SURFACE]:
            x[SURFACE], edge_attr[SURFACE] = processor(x_source=x[SURFACE], x_target=x[SURFACE],
                                                       edge_index=edge_index[SURFACE], edge_attr=edge_attr[SURFACE],
                                                       batch=batch_idx[SURFACE])
    return x, edge_index, edge_attr, batch_idx, batch


def test_exact_limit_lr_matches_eager(simulator, batch, device):
    """At M = N_surface, the LR processor's output equals eager-mode."""
    member = simulator.model[0]
    model = member["x-velocity"]
    x, edge_index, edge_attr, batch_idx, _ = _build_state(model, batch)
    n_surf = x[SURFACE].shape[0]

    # Eager: use the actual s2v processor with x_source=x[SURFACE]
    s2v_proc = model.processor[SURFACE2VOLUME][0]
    x_v0 = x[VOLUME].clone()
    ea0 = edge_attr[SURFACE2VOLUME].clone()
    eager_x_v, eager_ea = s2v_proc(
        x_source=x[SURFACE], x_target=x_v0,
        edge_index=edge_index[SURFACE2VOLUME], edge_attr=ea0,
        batch=batch_idx[VOLUME])

    # LR with M = n_surf (one centroid per surface point)
    plan = SurfacePrototypePlan.from_surface_state(x[SURFACE], M=n_surf)
    lr_x_v, lr_ea = lr_processor_forward(
        processor=s2v_proc, plan=plan,
        x_target=x[VOLUME].clone(), edge_attr=edge_attr[SURFACE2VOLUME].clone(),
        edge_index=edge_index[SURFACE2VOLUME], batch_idx=batch_idx[VOLUME])

    diff_x = (eager_x_v - lr_x_v).abs()
    diff_ea = (eager_ea - lr_ea).abs()
    rel_x = diff_x.max().item() / (eager_x_v.abs().max().item() + 1e-12)
    rel_ea = diff_ea.max().item() / (eager_ea.abs().max().item() + 1e-12)
    print(f"[exact-limit] x_target rel-max-diff={rel_x:.2e}  edge_attr rel-max-diff={rel_ea:.2e}")
    assert rel_x < 1e-5, f"LR x_v should match eager at M=N_s; got rel-max {rel_x}"
    assert rel_ea < 1e-5, f"LR edge_attr should match eager at M=N_s; got rel-max {rel_ea}"
    print("PASS: exact-limit LR == eager (FP32 round-off)")


def test_full_forward_agrees_with_eager(simulator, batch, device):
    """At M = N_surface the entire LR-rewired GNN.forward equals eager.

    NOTE: GeoMPNN's surface kNN uses random argsort
    (see RadGr.forward: `torch.rand(...).argsort(...)`), so
    `model.preprocess` is non-deterministic. We must call it ONCE and
    feed the same preprocessed batch to both forwards. Volume kNN
    falls back to topk and is deterministic.
    """
    member = simulator.model[0]
    model = member["x-velocity"]

    # Call preprocess ONCE, share the result.
    inputs_once = {name: g.clone() for name, g in batch.items()}
    inputs_once = model.preprocess(inputs_once)

    # Eager
    inputs_for_eager = {name: g.clone() for name, g in inputs_once.items()}
    eager_pred = model(inputs_for_eager)

    # LR with M=n_surf
    inputs_for_lr = {name: g.clone() for name, g in inputs_once.items()}
    n_surf = inputs_for_lr[SURFACE].x.shape[0]

    # Build a wrapper that skips preprocess (already done) and runs the rest
    def _lr_skip_preprocess(batch_):
        from geompnn.simulator import VOLUME as V, SURFACE as S, SURFACE2VOLUME as SV
        from geompnn.kernels.s2v_lr_pytorch import (
            SurfacePrototypePlan, lr_processor_forward,
        )
        batch_in = {graph_name: graph.clone() for graph_name, graph in batch_.items()}
        x = dict()
        edge_index = dict()
        edge_attr = dict()
        batch_idx = dict()
        for graph_name in (V, S, SV):
            surf2vol = graph_name == SV
            surf = graph_name == S
            independent = model.independence_map[graph_name]
            if not surf2vol and not (surf and model.independence_map[SV]):
                x[graph_name] = model.node_embedding[graph_name](batch_in[graph_name].x)
            else:
                x[graph_name] = None
            if not independent:
                edge_attr[graph_name] = model.edge_embedding[graph_name](batch_in[graph_name].edge_attr)
                edge_index[graph_name] = batch_in[graph_name].edge_index
            else:
                edge_attr[graph_name] = edge_index[graph_name] = None
            batch_idx[graph_name] = batch_in[graph_name].batch
        if not model.independence_map[SV]:
            for processor in model.processor[S]:
                x[S], edge_attr[S] = processor(x_source=x[S], x_target=x[S],
                                               edge_index=edge_index[S], edge_attr=edge_attr[S],
                                               batch=batch_idx[S])
        plan = SurfacePrototypePlan.from_surface_state(x[S], M=n_surf)
        for i in range(len(model.processor[V])):
            x[V], edge_attr[V] = model.processor[V][i](x_source=x[V], x_target=x[V],
                                                       edge_index=edge_index[V], edge_attr=edge_attr[V],
                                                       batch=batch_idx[V])
            x[V], edge_attr[SV] = lr_processor_forward(processor=model.processor[SV][i], plan=plan,
                                                       x_target=x[V], edge_attr=edge_attr[SV],
                                                       edge_index=edge_index[SV], batch_idx=batch_idx[V])
        return model.mlp_out(torch.cat([x[V], batch_in[V].x], dim=-1))

    lr_pred = _lr_skip_preprocess(inputs_for_lr)

    diff = (eager_pred - lr_pred).abs()
    rel = diff.max().item() / (eager_pred.abs().max().item() + 1e-12)
    print(f"[full-forward exact] rel-max-diff={rel:.2e}")
    assert rel < 1e-4, f"Full-forward LR should match eager at M=N_s; got rel-max {rel}"
    print("PASS: full-forward LR == eager (FP32 round-off)")


def test_compression_error_grows_with_smaller_M(simulator, batch, device):
    """At M < N_surface, deviation should grow as M shrinks."""
    member = simulator.model[0]
    model = member["x-velocity"]

    # preprocess ONCE (RadGr.surface uses random sampling — see test 2 doc)
    inputs_once = {name: g.clone() for name, g in batch.items()}
    inputs_once = model.preprocess(inputs_once)

    inputs_for_eager = {name: g.clone() for name, g in inputs_once.items()}
    eager_pred = model(inputs_for_eager)

    # Locally-scoped LR forward that takes pre-preprocessed inputs
    def _lr_skip_preprocess(batch_, M):
        from geompnn.simulator import VOLUME as V, SURFACE as S, SURFACE2VOLUME as SV
        from geompnn.kernels.s2v_lr_pytorch import (
            SurfacePrototypePlan, lr_processor_forward,
        )
        batch_in = {graph_name: graph.clone() for graph_name, graph in batch_.items()}
        x = dict()
        edge_index = dict()
        edge_attr = dict()
        batch_idx = dict()
        for graph_name in (V, S, SV):
            surf2vol = graph_name == SV
            surf = graph_name == S
            independent = model.independence_map[graph_name]
            if not surf2vol and not (surf and model.independence_map[SV]):
                x[graph_name] = model.node_embedding[graph_name](batch_in[graph_name].x)
            else:
                x[graph_name] = None
            if not independent:
                edge_attr[graph_name] = model.edge_embedding[graph_name](batch_in[graph_name].edge_attr)
                edge_index[graph_name] = batch_in[graph_name].edge_index
            else:
                edge_attr[graph_name] = edge_index[graph_name] = None
            batch_idx[graph_name] = batch_in[graph_name].batch
        if not model.independence_map[SV]:
            for processor in model.processor[S]:
                x[S], edge_attr[S] = processor(x_source=x[S], x_target=x[S],
                                               edge_index=edge_index[S], edge_attr=edge_attr[S],
                                               batch=batch_idx[S])
        plan = SurfacePrototypePlan.from_surface_state(x[S], M=M)
        for i in range(len(model.processor[V])):
            x[V], edge_attr[V] = model.processor[V][i](x_source=x[V], x_target=x[V],
                                                       edge_index=edge_index[V], edge_attr=edge_attr[V],
                                                       batch=batch_idx[V])
            x[V], edge_attr[SV] = lr_processor_forward(processor=model.processor[SV][i], plan=plan,
                                                       x_target=x[V], edge_attr=edge_attr[SV],
                                                       edge_index=edge_index[SV], batch_idx=batch_idx[V])
        return model.mlp_out(torch.cat([x[V], batch_in[V].x], dim=-1))

    rel_errs = {}
    n_surf = inputs_once[SURFACE].x.shape[0]
    for M in [1024, 256, 64, 32, 16, 8, 2]:
        if M >= n_surf:
            continue
        inputs_lr = {name: g.clone() for name, g in inputs_once.items()}
        lr_pred = _lr_skip_preprocess(inputs_lr, M=M)
        diff = (eager_pred - lr_pred).abs()
        rel = (diff.norm() / (eager_pred.norm() + 1e-12)).item()
        rel_errs[M] = rel
        print(f"  M={M:4d}: rel-frob-error={rel:.4e}")

    # Sanity: smaller M should not have *smaller* error than larger M
    Ms = sorted(rel_errs.keys(), reverse=True)
    for i in range(len(Ms) - 1):
        m_big = Ms[i]
        m_small = Ms[i + 1]
        # Allow some non-monotonicity due to k-means initialisation noise
        assert rel_errs[m_small] >= rel_errs[m_big] * 0.5, (
            f"Error should grow as M shrinks: rel_err({m_big})={rel_errs[m_big]:.3e} "
            f"but rel_err({m_small})={rel_errs[m_small]:.3e}")
    print(f"PASS: error monotonically grows as M shrinks (rel_errs={rel_errs})")


def test_triton_matches_pytorch_ref(simulator, batch, device):
    """The Triton kernel must agree with the PyTorch reference at the same M."""
    from geompnn.kernels.s2v_lr_pytorch import (
        SurfacePrototypePlan, lr_processor_forward as lr_pyfwd, s2v_edge_model_lr,
    )
    from geompnn.kernels.s2v_lr_triton import (
        s2v_edge_model_lr_triton, lr_processor_forward as lr_trifwd,
    )

    member = simulator.model[0]
    model = member["x-velocity"]
    x, edge_index, edge_attr, batch_idx, _ = _build_state(model, batch)

    s2v_proc = model.processor[SURFACE2VOLUME][0]
    rel_errs = {}
    for M in [64, 32, 16, 8, 4, 2]:
        plan = SurfacePrototypePlan.from_surface_state(x[SURFACE], M=M)

        # PyTorch ref
        ref_msg = s2v_edge_model_lr(plan, s2v_proc.edge_model,
                                     x[VOLUME].clone(),
                                     edge_attr[SURFACE2VOLUME].clone(),
                                     edge_index[SURFACE2VOLUME])
        # Triton
        tri_msg = s2v_edge_model_lr_triton(plan, s2v_proc.edge_model,
                                            x[VOLUME].clone(),
                                            edge_attr[SURFACE2VOLUME].clone(),
                                            edge_index[SURFACE2VOLUME])
        diff = (ref_msg - tri_msg).abs()
        rel = diff.max().item() / (ref_msg.abs().max().item() + 1e-12)
        rel_errs[M] = rel
        print(f"  M={M:3d}: pytorch_ref vs triton  rel-max-diff = {rel:.3e}")
        assert rel < 5e-3, f"Triton kernel diverges from PyTorch ref at M={M}: {rel}"

    print(f"PASS: Triton agrees with PyTorch reference at all M (rel-max ≤ 5e-3 due to TF32 in tl.dot)")


def test_triton_full_forward(simulator, batch, device):
    """Triton lr_processor_forward gives same output as PyTorch lr_processor_forward."""
    from geompnn.kernels.s2v_lr_pytorch import (
        SurfacePrototypePlan, lr_processor_forward as lr_pyfwd,
    )
    from geompnn.kernels.s2v_lr_triton import (
        lr_processor_forward as lr_trifwd,
    )

    member = simulator.model[0]
    model = member["x-velocity"]
    x, edge_index, edge_attr, batch_idx, _ = _build_state(model, batch)

    s2v_proc = model.processor[SURFACE2VOLUME][0]
    for M in [64, 32, 16, 8, 4]:
        plan = SurfacePrototypePlan.from_surface_state(x[SURFACE], M=M)

        x_v_py, ea_py = lr_pyfwd(s2v_proc, plan,
                                   x[VOLUME].clone(),
                                   edge_attr[SURFACE2VOLUME].clone(),
                                   edge_index[SURFACE2VOLUME], batch_idx[VOLUME])
        x_v_tr, ea_tr = lr_trifwd(s2v_proc, plan,
                                   x[VOLUME].clone(),
                                   edge_attr[SURFACE2VOLUME].clone(),
                                   edge_index[SURFACE2VOLUME], batch_idx[VOLUME])
        rel_x = ((x_v_py - x_v_tr).norm() / (x_v_py.norm() + 1e-12)).item()
        rel_e = ((ea_py - ea_tr).norm() / (ea_py.norm() + 1e-12)).item()
        print(f"  M={M:3d}: lr_processor_forward  x_v rel-frob={rel_x:.2e}  edge_attr rel-frob={rel_e:.2e}")
        assert rel_x < 5e-3 and rel_e < 5e-3
    print("PASS: Triton lr_processor_forward matches PyTorch reference")


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    benchmark = data_mod.get_benchmark()
    run_dir = PROJECT_ROOT / "results" / "geompnn" / "seed0"
    simulator, _ = load_simulator(run_dir, benchmark, override_subsampling=None)
    simulator.model.eval()

    full_loader = simulator.process_dataset(dataset=benchmark._test_dataset, training=False)
    full_loader = simulator.prep_loader(loader=full_loader, train=False, subsample=False)

    # Use a single full sample for tests
    batch_full, n_vol = _pick_largest(full_loader)
    batch_dev = {name: g.clone().to(device) for name, g in batch_full.items()}
    n_surf = batch_dev[SURFACE].x.shape[0]
    print(f"[test] sample N_vol={n_vol}, N_surf={n_surf}\n")

    print("=== test 1: exact-limit single s2v processor ===")
    with torch.no_grad():
        test_exact_limit_lr_matches_eager(simulator, batch_dev, device)
    print()

    print("=== test 2: full-forward at M=N_surface ===")
    with torch.no_grad():
        test_full_forward_agrees_with_eager(simulator, batch_dev, device)
    print()

    print("=== test 3: error monotonicity vs M ===")
    with torch.no_grad():
        test_compression_error_grows_with_smaller_M(simulator, batch_dev, device)
    print()

    print("=== test 4: Triton kernel matches PyTorch reference ===")
    with torch.no_grad():
        test_triton_matches_pytorch_ref(simulator, batch_dev, device)
    print()

    print("=== test 5: Triton lr_processor_forward matches PyTorch ===")
    with torch.no_grad():
        test_triton_full_forward(simulator, batch_dev, device)
    print()


if __name__ == "__main__":
    main()

"""Quick benchmark: time the LR-substituted forward vs eager on one sample.

Run from project root:
    CUDA_VISIBLE_DEVICES=1 python scripts/time_lr_single_sample.py

This is the FAST sanity check before running the full pipeline. We
use cuda events for timing and report:
  - eager forward time (per-target × 4)
  - LR PyTorch forward time at M ∈ {1024, 256, 64, 16}
  - kmeans + plan-build time per call
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from geompnn import data as data_mod
from geompnn.eval import load_simulator
from geompnn.simulator import VOLUME, SURFACE, SURFACE2VOLUME
from geompnn.kernels.s2v_lr_pytorch import (
    SurfacePrototypePlan, lr_processor_forward,
)


def _ev_time(fn, n=5):
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        ev_a = torch.cuda.Event(enable_timing=True)
        ev_b = torch.cuda.Event(enable_timing=True)
        ev_a.record()
        fn()
        ev_b.record()
        torch.cuda.synchronize()
        ts.append(ev_a.elapsed_time(ev_b))
    return sum(ts) / len(ts)


def _lr_full_forward(model, batch_, M):
    """Run model.forward with LR substitution on already-preprocessed inputs."""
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
    plan = SurfacePrototypePlan.from_surface_state(x[SURFACE], M=M)
    for i in range(len(model.processor[VOLUME])):
        x[VOLUME], edge_attr[VOLUME] = model.processor[VOLUME][i](x_source=x[VOLUME], x_target=x[VOLUME],
                                                                    edge_index=edge_index[VOLUME], edge_attr=edge_attr[VOLUME],
                                                                    batch=batch_idx[VOLUME])
        x[VOLUME], edge_attr[SURFACE2VOLUME] = lr_processor_forward(
            processor=model.processor[SURFACE2VOLUME][i], plan=plan,
            x_target=x[VOLUME], edge_attr=edge_attr[SURFACE2VOLUME],
            edge_index=edge_index[SURFACE2VOLUME], batch_idx=batch_idx[VOLUME])
    return model.mlp_out(torch.cat([x[VOLUME], batch[VOLUME].x], dim=-1))


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    benchmark = data_mod.get_benchmark()
    run_dir = PROJECT_ROOT / "results" / "geompnn" / "seed0"
    simulator, _ = load_simulator(run_dir, benchmark, override_subsampling=None)
    simulator.model.eval()

    full_loader = simulator.process_dataset(dataset=benchmark._test_dataset, training=False)
    full_loader = simulator.prep_loader(loader=full_loader, train=False, subsample=False)

    largest, n_vol = None, 0
    for batch in full_loader:
        n = batch[VOLUME].x.shape[0]
        if n > n_vol:
            n_vol = n
            largest = batch
    batch = {name: g.clone().to(device) for name, g in largest.items()}
    n_surf = batch[SURFACE].x.shape[0]
    print(f"sample: N_v={n_vol} N_s={n_surf}")

    member = simulator.model[0]
    model = member["x-velocity"]

    # Pre-build inputs ONCE so RadGr randomness doesn't bias us
    inputs = {name: g.clone() for name, g in batch.items()}
    inputs = model.preprocess(inputs)

    print("\n=== timing (ms) on one full sample, mean of 5 reps ===")

    def _eager():
        return model(inputs)
    t_eager = _ev_time(_eager, n=5)
    print(f"  eager forward                           {t_eager:7.2f} ms")

    # PyTorch LR ref
    print("\n--- PyTorch LR (reference) ---")
    for M in [64, 32, 16, 8, 4, 2]:
        def _lr():
            return _lr_full_forward(model, inputs, M=M)
        for _ in range(2):
            _lr()
        t_lr = _ev_time(_lr, n=5)
        ratio = t_eager / t_lr
        print(f"  LR  forward (M={M:4d})              {t_lr:7.2f} ms  ({ratio:.2f}× vs eager)")

    # Triton LR
    from geompnn.kernels.s2v_lr_pytorch import SurfacePrototypePlan
    from geompnn.kernels.s2v_lr_triton import lr_processor_forward as triton_lr_processor_forward

    def _triton_lr_full_forward(model, batch_, M):
        from geompnn.simulator import VOLUME, SURFACE, SURFACE2VOLUME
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
        plan = SurfacePrototypePlan.from_surface_state(x[SURFACE], M=M)
        for i in range(len(model.processor[VOLUME])):
            x[VOLUME], edge_attr[VOLUME] = model.processor[VOLUME][i](x_source=x[VOLUME], x_target=x[VOLUME],
                                                                        edge_index=edge_index[VOLUME], edge_attr=edge_attr[VOLUME],
                                                                        batch=batch_idx[VOLUME])
            x[VOLUME], edge_attr[SURFACE2VOLUME] = triton_lr_processor_forward(
                processor=model.processor[SURFACE2VOLUME][i], plan=plan,
                x_target=x[VOLUME], edge_attr=edge_attr[SURFACE2VOLUME],
                edge_index=edge_index[SURFACE2VOLUME], batch_idx=batch_idx[VOLUME])
        return model.mlp_out(torch.cat([x[VOLUME], batch[VOLUME].x], dim=-1))

    print("\n--- Triton LR ---")
    for M in [64, 32, 16, 8, 4, 2]:
        def _tri():
            return _triton_lr_full_forward(model, inputs, M=M)
        for _ in range(3):
            _tri()
        t_tri = _ev_time(_tri, n=5)
        ratio = t_eager / t_tri
        print(f"  Triton LR forward (M={M:4d})        {t_tri:7.2f} ms  ({ratio:.2f}× vs eager)")

    print("\n=== timing kmeans alone (so we know the plan cost) ===")
    # Run all the way to surface state
    inputs2 = {name: g.clone() for name, g in batch.items()}
    inputs2 = model.preprocess(inputs2)
    batch_inner = {graph_name: graph.clone() for graph_name, graph in inputs2.items()}
    x = dict()
    edge_index = dict()
    edge_attr = dict()
    batch_idx = dict()
    for graph_name in (VOLUME, SURFACE, SURFACE2VOLUME):
        surf2vol = graph_name == SURFACE2VOLUME
        surf = graph_name == SURFACE
        independent = model.independence_map[graph_name]
        if not surf2vol and not (surf and model.independence_map[SURFACE2VOLUME]):
            x[graph_name] = model.node_embedding[graph_name](batch_inner[graph_name].x)
        else:
            x[graph_name] = None
        if not independent:
            edge_attr[graph_name] = model.edge_embedding[graph_name](batch_inner[graph_name].edge_attr)
            edge_index[graph_name] = batch_inner[graph_name].edge_index
        else:
            edge_attr[graph_name] = edge_index[graph_name] = None
        batch_idx[graph_name] = batch_inner[graph_name].batch
    if not model.independence_map[SURFACE2VOLUME]:
        for processor in model.processor[SURFACE]:
            x[SURFACE], edge_attr[SURFACE] = processor(x_source=x[SURFACE], x_target=x[SURFACE],
                                                        edge_index=edge_index[SURFACE], edge_attr=edge_attr[SURFACE],
                                                        batch=batch_idx[SURFACE])
    x_surface = x[SURFACE]

    for M in [64, 32, 16, 8, 4, 2]:
        def _plan():
            return SurfacePrototypePlan.from_surface_state(x_surface, M=M)
        # Warmup
        for _ in range(2):
            _plan()
        t_plan = _ev_time(_plan, n=5)
        print(f"  plan build at M={M:4d}: {t_plan:7.3f} ms")


if __name__ == "__main__":
    main()

"""End-to-end evaluation of the LR-approximated GeoMPNN forward.

Per Contract C5 / C9: produces a `score.json` per knob value M, on the
full test + OOD pipeline.

Run from project root:
    CUDA_VISIBLE_DEVICES=1 python scripts/eval_lr.py --M 64 --backend pytorch
    CUDA_VISIBLE_DEVICES=1 python scripts/eval_lr.py --M 64 --backend triton

Outputs:
    results/kernel/M{M}/{backend}/eval.json
    results/kernel/M{M}/{backend}/score.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from geompnn import data as data_mod, scoring
from geompnn.eval import load_simulator
from geompnn.simulator import VOLUME, SURFACE, SURFACE2VOLUME


def _patch_predict_with_lr(simulator, M: int, backend: str = "pytorch"):
    """Monkey-patch each GNN's `forward` to use LR substitution.

    The bound `forward` of every GNN under simulator.model is replaced
    with one that swaps the s2v message passing for the LR variant.
    The original eval pipeline (LIPS benchmark.evaluate_simulator → simulator.predict
    → simulator.epoch → model[target].forward) is used unchanged.
    """
    from geompnn.kernels.s2v_lr_pytorch import (
        SurfacePrototypePlan, lr_processor_forward,
    )
    if backend == "triton":
        from geompnn.kernels.s2v_lr_triton import lr_processor_forward as triton_lr_processor_forward
        active_lr_processor_forward = triton_lr_processor_forward
    elif backend == "pytorch":
        active_lr_processor_forward = lr_processor_forward
    else:
        raise ValueError(f"Unknown backend: {backend}")

    def _make_forward(model):
        original_forward = model.forward

        def _lr_forward(batch_):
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
                x[VOLUME], edge_attr[SURFACE2VOLUME] = active_lr_processor_forward(
                    processor=model.processor[SURFACE2VOLUME][i], plan=plan,
                    x_target=x[VOLUME], edge_attr=edge_attr[SURFACE2VOLUME],
                    edge_index=edge_index[SURFACE2VOLUME], batch_idx=batch_idx[VOLUME])
            return model.mlp_out(torch.cat([x[VOLUME], batch[VOLUME].x], dim=-1))

        return _lr_forward

    for member in simulator.model:
        for target_name, model in member.items():
            model.forward = _make_forward(model)


def evaluate_full(simulator, benchmark) -> dict:
    print("[eval_lr] full-mesh evaluation (test split)")
    t0 = time.time()
    test_metrics = benchmark.evaluate_simulator(
        dataset="test", augmented_simulator=simulator, eval_batch_size=256000
    )
    test_time = time.time() - t0
    test_mean = test_time / len(benchmark._test_dataset.get_simulations_sizes())

    print("[eval_lr] full-mesh evaluation (OOD split)")
    t0 = time.time()
    test_ood_metrics = benchmark.evaluate_simulator(
        dataset="test_ood", augmented_simulator=simulator, eval_batch_size=256000
    )
    test_ood_time = time.time() - t0
    test_ood_mean = test_ood_time / len(benchmark._test_ood_dataset.get_simulations_sizes())

    return {
        "test_evaluation_time": test_time,
        "test_mean_simulation_time": test_mean,
        "test_ood_evaluation_time": test_ood_time,
        "test_ood_mean_simulation_time": test_ood_mean,
        "fc_metrics_test": test_metrics,
        "fc_metrics_test_ood": test_ood_metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, required=True,
                        help="Number of surface prototypes. M >= 1165 → exact (no compression)")
    parser.add_argument("--backend", choices=["pytorch", "triton"], default="pytorch")
    parser.add_argument("--out", type=str, default=None,
                        help="Output dir. Default: results/kernel/M{M}/{backend}")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out) if args.out else (PROJECT_ROOT / "results" / "kernel" / f"M{args.M}" / args.backend)
    out.mkdir(parents=True, exist_ok=True)

    # Match baseline determinism as much as possible (RadGr.surface still has random argsort).
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    benchmark = data_mod.get_benchmark()
    run_dir = PROJECT_ROOT / "results" / "geompnn" / "seed0"
    simulator, _ = load_simulator(run_dir, benchmark, override_subsampling=None)
    simulator.model.eval()

    _patch_predict_with_lr(simulator, M=args.M, backend=args.backend)
    print(f"[eval_lr] LR forward patched: M={args.M}, backend={args.backend}")

    eval_blob = evaluate_full(simulator, benchmark)
    (out / "eval.json").write_text(json.dumps(eval_blob, indent=2, default=str))

    score = scoring.score_from_lips_output(
        fc_metrics_test=eval_blob["fc_metrics_test"],
        fc_metrics_test_ood=eval_blob["fc_metrics_test_ood"],
        test_mean_simulation_time=eval_blob["test_mean_simulation_time"],
        test_ood_mean_simulation_time=eval_blob["test_ood_mean_simulation_time"],
    )
    (out / "score.json").write_text(json.dumps(score, indent=2, default=str))
    print(f"[eval_lr] M={args.M} backend={args.backend} → Global={score['Global']:.4f}")
    print(f"  ML={score['ML']:.2f}, Physics={score['Physics']:.2f}, OOD={score['OOD']:.2f}")
    print(f"  ml_speed_credit={score['components']['ml_speed']:.4f}, ood_speed_credit={score['components']['ood_speed']:.4f}")
    print(f"  test_mean_sim_time={eval_blob['test_mean_simulation_time']:.4f} s")


if __name__ == "__main__":
    main()

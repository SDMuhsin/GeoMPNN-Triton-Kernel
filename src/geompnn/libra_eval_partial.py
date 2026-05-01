"""Partial eval for the SCAN sanity gate. Same gates as HARM:
  - test-only Global proxy >= 30
  - pressure_surfacic MSE_normalized <= 0.3
  - |spearman_correlation_drag| >= 0.5

Bug-fixed key remap inherited from harm_eval_partial.py.

Usage:
    python -m geompnn.libra_eval_partial \
        --config src/geompnn/configs/libra.json \
        --ckpt results/libra/sanity/ckpt_best.pt \
        --output results/libra/sanity/partial_eval.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from geompnn import data as data_mod
from geompnn import scoring


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    extra = cfg["simulator_extra_parameters"]

    benchmark = data_mod.get_benchmark()

    from geompnn.libra_simulator import LibraSimulator
    simulator = LibraSimulator(benchmark=benchmark, **extra)
    simulator.load(args.ckpt)
    print(f"[libra.partial_eval] loaded ckpt {args.ckpt}")

    print("[libra.partial_eval] evaluating on test (in-distribution only)")
    t0 = time.time()
    fc_metrics_test = benchmark.evaluate_simulator(
        dataset="test", augmented_simulator=simulator, eval_batch_size=256000
    )
    test_eval_time = time.time() - t0
    test_mean_sim_time = test_eval_time / len(
        benchmark._test_dataset.get_simulations_sizes())
    print(f"[libra.partial_eval] test eval done: {test_eval_time:.1f}s")

    # Reuse test metrics as a stub for OOD (we only consume ML+Physics here).
    # Scoring's extract_metrics expects fc_metrics_test_ood["test_ood"], so
    # remap the inner key (HARM lesson).
    fc_metrics_test_ood = {"test_ood": fc_metrics_test["test"]}
    test_ood_mean_sim_time = test_mean_sim_time

    score = scoring.score_from_lips_output(
        fc_metrics_test=fc_metrics_test,
        fc_metrics_test_ood=fc_metrics_test_ood,
        test_mean_simulation_time=test_mean_sim_time,
        test_ood_mean_simulation_time=test_ood_mean_sim_time,
    )

    test_block = fc_metrics_test["test"]
    p_surf_mse = float(
        test_block["ML"]["MSE_normalized_surfacic"].get("pressure", float("nan")))
    drag_spear = float(
        test_block["Physics"].get("spearman_correlation_drag", float("nan")))

    blob = {
        "test_eval_time": test_eval_time,
        "test_mean_sim_time": test_mean_sim_time,
        "ml_subscore": score["ML"],
        "physics_subscore": score["Physics"],
        "ood_PLACEHOLDER": score["OOD"],
        "global_PLACEHOLDER": score["Global"],
        "pressure_surfacic_mse_norm": p_surf_mse,
        "spearman_correlation_drag": drag_spear,
        "fc_metrics_test_ml": test_block["ML"],
        "fc_metrics_test_physics": test_block["Physics"],
    }

    gate_global = score["Global"] >= 30.0
    gate_psurf = (not np.isnan(p_surf_mse)) and p_surf_mse <= 0.3
    gate_drag = (not np.isnan(drag_spear)) and abs(drag_spear) >= 0.5
    verdict = "CONTINUE" if (gate_global and gate_psurf and gate_drag) else "ABORT"
    blob["gate_verdict"] = verdict
    blob["gate_breakdown"] = {
        "global_ge_30": gate_global,
        "p_surf_mse_le_0.3": gate_psurf,
        "abs_drag_spearman_ge_0.5": gate_drag,
    }

    Path(args.output).write_text(json.dumps(blob, indent=2, default=str))
    print(f"[libra.partial_eval] ML={score['ML']:.2f} Physics={score['Physics']:.2f} "
          f"GlobalProxy={score['Global']:.2f} pSurfMSE={p_surf_mse:.3f} "
          f"|drag_spearman|={abs(drag_spear):.3f}")
    print(f"[libra.partial_eval] verdict={verdict} -> {args.output}")


if __name__ == "__main__":
    main()

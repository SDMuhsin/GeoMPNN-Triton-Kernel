"""Partial eval for the HARM sanity gate: load a checkpoint, evaluate on
the IN-DISTRIBUTION test split only (skip OOD, ~25min total). Apply the
three sanity-gate criteria and print a CONTINUE/ABORT verdict.

Sanity gate criteria (loss is insufficient — BIRD's loss looked fine but
eval was disastrous):
  - test-only Global >= 30
  - pressure_surfacic MSE_normalized <= 0.3
  - |spearman_correlation_drag| >= 0.5

Usage:
    python -m geompnn.harm_eval_partial \
        --config src/geompnn/configs/harm.json \
        --ckpt results/harm/sanity/ckpt_best.pt \
        --output results/harm/sanity/partial_eval.json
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

    from geompnn.harm_simulator import HarmSimulator
    simulator = HarmSimulator(benchmark=benchmark, **extra)
    simulator.load(args.ckpt)
    print(f"[harm.partial_eval] loaded ckpt {args.ckpt}")

    print("[harm.partial_eval] evaluating on test (in-distribution only)")
    t0 = time.time()
    fc_metrics_test = benchmark.evaluate_simulator(
        dataset="test", augmented_simulator=simulator, eval_batch_size=256000
    )
    test_eval_time = time.time() - t0
    test_mean_sim_time = test_eval_time / len(
        benchmark._test_dataset.get_simulations_sizes())
    print(f"[harm.partial_eval] test eval done: {test_eval_time:.1f}s")

    # Reuse test metrics as a stub for OOD. We only interpret ML and Physics.
    # Scoring's extract_metrics expects fc_metrics_test_ood["test_ood"], so
    # remap the inner key.
    fc_metrics_test_ood = {"test_ood": fc_metrics_test["test"]}
    test_ood_mean_sim_time = test_mean_sim_time

    score = scoring.score_from_lips_output(
        fc_metrics_test=fc_metrics_test,
        fc_metrics_test_ood=fc_metrics_test_ood,
        test_mean_simulation_time=test_mean_sim_time,
        test_ood_mean_simulation_time=test_ood_mean_sim_time,
    )

    # Pull diagnostic metrics from the LIPS output. Field names match the
    # 2024 ML4CFD scoring keys.
    ml = fc_metrics_test["test"]["ML"]
    phy = fc_metrics_test["test"]["Physics"]

    p_surf_mse = float(ml.get("pressure_surfacic", float("nan")))
    drag_spear = float(phy.get("spearman_correlation_drag", float("nan")))

    test_global = score["Global"]   # placeholder global with stub OOD
    # The "test-only Global" criterion the user specified is the partial
    # global computed from ML + (Physics) + (OOD as stub). We use the
    # placeholder Global as a coarse proxy. Below we apply the three named
    # gates.
    blob = {
        "test_eval_time": test_eval_time,
        "test_mean_sim_time": test_mean_sim_time,
        "ml_subscore": score["ML"],
        "physics_subscore": score["Physics"],
        "ood_PLACEHOLDER": score["OOD"],
        "global_PLACEHOLDER": score["Global"],
        "pressure_surfacic_mse_norm": p_surf_mse,
        "spearman_correlation_drag": drag_spear,
        "fc_metrics_test_ml": ml,
        "fc_metrics_test_physics": phy,
    }

    # Gate evaluation
    gate_global = test_global >= 30.0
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
    print(f"[harm.partial_eval] ML={score['ML']:.2f} Physics={score['Physics']:.2f} "
          f"GlobalProxy={score['Global']:.2f} pSurfMSE={p_surf_mse:.3f} "
          f"|drag_spearman|={abs(drag_spear):.3f}")
    print(f"[harm.partial_eval] verdict={verdict} -> {args.output}")


if __name__ == "__main__":
    main()

"""Partial eval for the sanity check: load a BIRD checkpoint, evaluate on
the IN-DISTRIBUTION test split only (skip OOD), compute scoring fields.

Usage:
    python -m geompnn.bird_eval_partial \
        --config src/geompnn/configs/bird.json \
        --ckpt results/bird/sanity/ckpt.pt \
        --output results/bird/sanity/partial_eval.json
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

    from geompnn.bird_simulator import BirdSimulator
    simulator = BirdSimulator(benchmark=benchmark, **extra)
    simulator.load(args.ckpt)
    print(f"[bird.partial_eval] loaded ckpt {args.ckpt}")

    print("[bird.partial_eval] evaluating on test (in-distribution only)")
    t0 = time.time()
    fc_metrics_test = benchmark.evaluate_simulator(
        dataset="test", augmented_simulator=simulator, eval_batch_size=256000
    )
    test_eval_time = time.time() - t0
    test_mean_sim_time = test_eval_time / len(benchmark._test_dataset.get_simulations_sizes())
    print(f"[bird.partial_eval] test eval done: {test_eval_time:.1f}s")

    # Build a stub OOD blob with the test metrics so we can use the scoring
    # function. The OOD subscore from this stub is meaningless; we only
    # interpret ML and Physics from this run.
    fc_metrics_test_ood = fc_metrics_test  # placeholder
    test_ood_mean_sim_time = test_mean_sim_time

    score = scoring.score_from_lips_output(
        fc_metrics_test=fc_metrics_test,
        fc_metrics_test_ood=fc_metrics_test_ood,
        test_mean_simulation_time=test_mean_sim_time,
        test_ood_mean_simulation_time=test_ood_mean_sim_time,
    )

    blob = {
        "test_eval_time": test_eval_time,
        "test_mean_sim_time": test_mean_sim_time,
        "ml_subscore": score["ML"],
        "physics_subscore": score["Physics"],
        "ood_subscore_PLACEHOLDER_only": score["OOD"],  # not real OOD!
        "global_PLACEHOLDER_only": score["Global"],     # not real Global!
        "fc_metrics_test_ml": fc_metrics_test["test"]["ML"],
        "fc_metrics_test_physics": fc_metrics_test["test"]["Physics"],
    }
    Path(args.output).write_text(json.dumps(blob, indent=2, default=str))
    print(f"[bird.partial_eval] ML={score['ML']:.2f} Physics={score['Physics']:.2f} -> {args.output}")


if __name__ == "__main__":
    main()

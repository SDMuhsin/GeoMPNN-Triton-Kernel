"""Eval pipeline integration test: loads BIRD ckpt and evaluates on the
first N test simulations, then prints whether the LIPS pipeline returned
the expected metric structure.

Usage:
    python -m geompnn.bird_eval_smoke \
        --config src/geompnn/configs/bird.json \
        --ckpt results/bird/smoke/ckpt.pt \
        --limit 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from geompnn import data as data_mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--limit", type=int, default=5,
                    help="Number of test simulations to evaluate on.")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    extra = cfg["simulator_extra_parameters"]

    benchmark = data_mod.get_benchmark()

    from lips.dataset.airfransDataSet import extract_dataset_by_simulations
    benchmark._test_dataset = extract_dataset_by_simulations(
        newdataset_name=benchmark._test_dataset.name,
        dataset=benchmark._test_dataset,
        simulation_indices=list(range(args.limit)),
    )
    print(f"[smoke_eval] truncated test to first {args.limit} sims")

    from geompnn.bird_simulator import BirdSimulator
    simulator = BirdSimulator(benchmark=benchmark, **extra)
    simulator.load(args.ckpt)
    print(f"[smoke_eval] loaded ckpt")

    t0 = time.time()
    fc = benchmark.evaluate_simulator(
        dataset="test", augmented_simulator=simulator, eval_batch_size=256000
    )
    print(f"[smoke_eval] eval_time={time.time()-t0:.1f}s")
    print(f"[smoke_eval] keys at top: {list(fc.keys())}")
    print(f"[smoke_eval] keys under fc['test']: {list(fc['test'].keys())}")
    print(f"[smoke_eval] keys under fc['test']['ML']: {list(fc['test']['ML'].keys())}")
    print(f"[smoke_eval] keys under fc['test']['ML']['MSE_normalized']: {list(fc['test']['ML']['MSE_normalized'].keys())}")
    print(f"[smoke_eval] MSE_normalized values: {fc['test']['ML']['MSE_normalized']}")
    print(f"[smoke_eval] Physics keys: {list(fc['test']['Physics'].keys())}")
    print(f"[smoke_eval] FORMAT OK")


if __name__ == "__main__":
    main()

"""Train PERCEIVER-PNN on AirfRANS scarce task.

Mirrors arc_train.py but imports PerceiverPnnSimulator. Used for both the
10-epoch diagnostic, the 50-epoch sanity run (with --skip_eval), and the
full 600-epoch run (no --skip_eval).

Usage:
    # Diagnostic (10 epochs, no eval, fast)
    python -m geompnn.perceiver_pnn_train \
        --config src/geompnn/configs/perceiver_pnn.json \
        --seed 0 \
        --output_dir results/perceiver_pnn/diagnostic \
        --override nb_epochs=10 log_every=1 eval_every=10 \
        --skip_eval

    # Sanity (50 epochs, no eval)
    python -m geompnn.perceiver_pnn_train \
        --config src/geompnn/configs/perceiver_pnn.json \
        --seed 0 \
        --output_dir results/perceiver_pnn/sanity \
        --override nb_epochs=50 log_every=5 eval_every=10 \
        --skip_eval

    # Full (600 epochs, full eval)
    python -m geompnn.perceiver_pnn_train \
        --config src/geompnn/configs/perceiver_pnn.json \
        --seed 0 \
        --output_dir results/perceiver_pnn/seed0
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from geompnn import data as data_mod
from geompnn import scoring


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_overrides(items):
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--override entry needs key=value, got {item!r}")
        k, v = item.split("=", 1)
        low = v.lower()
        if low in {"true", "false"}:
            out[k] = low == "true"
            continue
        try:
            out[k] = int(v); continue
        except ValueError:
            pass
        try:
            out[k] = float(v); continue
        except ValueError:
            pass
        try:
            out[k] = json.loads(v); continue
        except (ValueError, json.JSONDecodeError):
            pass
        out[k] = v
    return out


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--override", nargs="+", default=None)
    ap.add_argument("--skip_eval", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(args.config).read_text())
    overrides = parse_overrides(args.override)
    cfg["simulator_extra_parameters"].update(overrides)
    cfg["_seed"] = args.seed
    cfg["_overrides"] = overrides
    write_json(out_dir / "parameters.json", cfg)

    log_path = out_dir / "train.log"
    log_file = open(log_path, "w")

    class Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, x):
            for s in self.streams:
                s.write(x); s.flush()

        def flush(self):
            for s in self.streams:
                s.flush()

    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    print(f"[ppnn.train] config={args.config} seed={args.seed} out={out_dir}")
    print(f"[ppnn.train] overrides={overrides}")
    set_seed(args.seed)

    benchmark = data_mod.get_benchmark()
    sizes = data_mod.benchmark_split_sizes(benchmark)
    print(f"[ppnn.train] split sizes: {sizes}")
    expected = {"train": 103, "test": 200, "test_ood": 496}
    if sizes != expected:
        print(f"[ppnn.train] WARNING: split sizes {sizes} != expected {expected}")

    from geompnn.perceiver_pnn_simulator import PerceiverPnnSimulator

    extra = cfg["simulator_extra_parameters"]
    extra["ckpt_path"] = str(out_dir)
    simulator = PerceiverPnnSimulator(benchmark=benchmark, **extra)

    n_params = sum(p.numel() for p in simulator.model.parameters())
    print(f"[ppnn.train] params={n_params:,}")
    train_start = time.time()
    simulator.train(benchmark.train_dataset)
    training_time = time.time() - train_start
    print(f"[ppnn.train] training_time={training_time:.1f}s")

    if args.skip_eval:
        print("[ppnn.train] --skip_eval set; exiting after training")
        return

    print("[ppnn.train] evaluating on test (in-distribution)")
    t0 = time.time()
    fc_metrics_test = benchmark.evaluate_simulator(
        dataset="test", augmented_simulator=simulator, eval_batch_size=256000
    )
    test_eval_time = time.time() - t0
    test_mean_sim_time = test_eval_time / len(
        benchmark._test_dataset.get_simulations_sizes())

    print("[ppnn.train] evaluating on test_ood")
    t0 = time.time()
    fc_metrics_test_ood = benchmark.evaluate_simulator(
        dataset="test_ood", augmented_simulator=simulator, eval_batch_size=256000
    )
    test_ood_eval_time = time.time() - t0
    test_ood_mean_sim_time = test_ood_eval_time / len(
        benchmark._test_ood_dataset.get_simulations_sizes())

    eval_blob = {
        "training_time": training_time,
        "test_evaluation_time": test_eval_time,
        "test_mean_simulation_time": test_mean_sim_time,
        "test_ood_evaluation_time": test_ood_eval_time,
        "test_ood_mean_simulation_time": test_ood_mean_sim_time,
        "fc_metrics_test": fc_metrics_test,
        "fc_metrics_test_ood": fc_metrics_test_ood,
        "params": n_params,
    }
    write_json(out_dir / "eval.json", eval_blob)

    score = scoring.score_from_lips_output(
        fc_metrics_test=fc_metrics_test,
        fc_metrics_test_ood=fc_metrics_test_ood,
        test_mean_simulation_time=test_mean_sim_time,
        test_ood_mean_simulation_time=test_ood_mean_sim_time,
    )
    write_json(out_dir / "score.json", score)
    print(f"[ppnn.train] score: ML={score['ML']:.2f} Physics={score['Physics']:.2f} "
          f"OOD={score['OOD']:.2f} Global={score['Global']:.2f}")


if __name__ == "__main__":
    main()

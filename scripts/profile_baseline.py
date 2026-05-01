"""Profile GeoMPNN forward pass on a full-mesh AirfRANS sample.

Per Contract C1: identify the dominant CUDA op + dominant Python time.

Run from project root after `source env/bin/activate`:
    CUDA_VISIBLE_DEVICES=1 python scripts/profile_baseline.py

Outputs:
    results/profile/baseline_inference.txt    -- human-readable summary
    results/profile/baseline_inference.json   -- chrome-trace
    results/profile/baseline_per_op.json      -- aggregated op-level breakdown
    results/profile/baseline_per_phase.json   -- coarse phase timing (vol/s2v/etc)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import torch
from torch.profiler import profile, ProfilerActivity, record_function

import os
import sys

# Ensure src/ is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from geompnn import data as data_mod
from geompnn.eval import load_simulator
from geompnn.simulator import VOLUME, SURFACE, SURFACE2VOLUME

OUT_DIR = PROJECT_ROOT / "results" / "profile"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def pick_full_sample(loader):
    """Return the loader entry whose VOLUME node count is largest (≥ 150 k)."""
    best_n = 0
    best = None
    for batch in loader:
        n = batch[VOLUME].x.shape[0]
        if n > best_n:
            best_n = n
            best = batch
    return best, best_n


def make_full_loader(simulator, dataset):
    """Build a full-mesh DataLoader (no subsampling) for *dataset*."""
    loader = simulator.process_dataset(dataset=dataset, training=False)
    loader = simulator.prep_loader(loader=loader, train=False, subsample=False)
    return loader


def run_forward(simulator, batch, device):
    """Run the same per-target forward as eval.epoch's predict mode."""
    with torch.no_grad():
        data_clone = {name: graph.clone().to(device) for name, graph in batch.items()}
        member = simulator.model[0]
        input_type = None
        inputs = None
        outs = []
        for target in simulator.target_names:
            preprocess = False
            if target in ("x-velocity", "y-velocity"):
                if input_type != "vel":
                    input_type = "vel"
                    preprocess = True
            elif target in ("turbulent_viscosity", "pressure"):
                if input_type != "presVisc":
                    input_type = "presVisc"
                    preprocess = True
            else:
                raise RuntimeError(target)
            if preprocess:
                with record_function(f"preprocess[{input_type}]"):
                    inputs = {name: g.clone() for name, g in data_clone.items()}
                    inputs = member[target].preprocess(inputs)
            with record_function(f"forward[{target}]"):
                pred = member[target](inputs)
            outs.append(pred.detach())
        return outs


def annotated_forward(simulator, batch, device):
    """Forward pass with NVTX-style ranges around individual phases."""
    with torch.no_grad():
        data_clone = {name: graph.clone().to(device) for name, graph in batch.items()}
        member = simulator.model[0]
        outs = []
        # We replicate AugmentedSimulator.epoch logic but inject record_function tags.
        for input_type, targets in [("vel", ["x-velocity", "y-velocity"]),
                                    ("presVisc", ["turbulent_viscosity", "pressure"])]:
            with record_function(f"preprocess[{input_type}]"):
                inputs = {name: g.clone() for name, g in data_clone.items()}
                inputs = member[targets[0]].preprocess(inputs)
            for target in targets:
                with record_function(f"forward[{target}]"):
                    out = _detailed_forward(member[target], inputs)
                outs.append(out.detach())
        return outs


def _detailed_forward(model, batch_):
    """Inlined version of GNN.forward with record_function around each phase."""
    from geompnn.simulator import VOLUME as V, SURFACE as S, SURFACE2VOLUME as SV
    with record_function("clone_inputs"):
        batch = {graph_name: graph.clone() for graph_name, graph in batch_.items()}
    x = dict()
    edge_index = dict()
    edge_attr = dict()
    batch_idx = dict()
    with record_function("encode_nodes_edges"):
        for graph_name in V, S, SV:
            surf2vol = graph_name == SV
            surf = graph_name == S
            independent = model.independence_map[graph_name]
            if not surf2vol and not (surf and model.independence_map[SV]):
                node_embedding = model.node_embedding[graph_name]
                with record_function(f"node_emb[{graph_name}]"):
                    x[graph_name] = node_embedding(batch[graph_name].x)
            else:
                x[graph_name] = None
            if not independent:
                with record_function(f"edge_emb[{graph_name}]"):
                    edge_attr[graph_name] = model.edge_embedding[graph_name](batch[graph_name].edge_attr)
                edge_index[graph_name] = batch[graph_name].edge_index
            else:
                edge_attr[graph_name] = edge_index[graph_name] = None
            batch_idx[graph_name] = batch[graph_name].batch
    with record_function("surface_processor_chain"):
        if not model.independence_map[SV]:
            for li, processor in enumerate(model.processor[S]):
                with record_function(f"surf_layer[{li}]"):
                    x[S], edge_attr[S] = processor(x_source=x[S], x_target=x[S],
                                                   edge_index=edge_index[S], edge_attr=edge_attr[S],
                                                   batch=batch_idx[S])
    with record_function("vol_s2v_interleaved"):
        for i in range(len(model.processor[V])):
            with record_function(f"vol_layer[{i}]"):
                x[V], edge_attr[V] = model.processor[V][i](x_source=x[V], x_target=x[V],
                                                            edge_index=edge_index[V], edge_attr=edge_attr[V],
                                                            batch=batch_idx[V])
            with record_function(f"s2v_layer[{i}]"):
                x[V], edge_attr[SV] = model.processor[SV][i](x_source=x[S], x_target=x[V],
                                                              edge_index=edge_index[SV], edge_attr=edge_attr[SV],
                                                              batch=batch_idx[V])
    with record_function("decoder"):
        out = model.mlp_out(torch.cat([x[V], batch[V].x], dim=-1))
    return out


def warmup(simulator, batch, device, n=2):
    for _ in range(n):
        run_forward(simulator, batch, device)
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def time_blocks(simulator, batch, device, repeats=5):
    """Cuda-event timing of preprocess vs forward, per-target."""
    member = simulator.model[0]

    def _preprocess(target):
        inputs = {name: g.clone() for name, g in batch.items()}
        inputs = member[target].preprocess(inputs)
        return inputs

    timings = {}

    # Preprocess
    for input_type, target in [("vel", "x-velocity"), ("presVisc", "pressure")]:
        torch.cuda.synchronize()
        ev_a = torch.cuda.Event(enable_timing=True)
        ev_b = torch.cuda.Event(enable_timing=True)
        elapsed = []
        for _ in range(repeats):
            data_clone = {name: g.clone().to(device) for name, g in batch.items()}
            ev_a.record()
            inputs = {name: g.clone() for name, g in data_clone.items()}
            inputs = member[target].preprocess(inputs)
            ev_b.record()
            torch.cuda.synchronize()
            elapsed.append(ev_a.elapsed_time(ev_b))
        timings[f"preprocess[{input_type}]"] = sum(elapsed) / len(elapsed)

    # Per-target forward (preprocess once, then forward)
    for input_type, targets in [("vel", ["x-velocity", "y-velocity"]),
                                ("presVisc", ["turbulent_viscosity", "pressure"])]:
        data_clone = {name: g.clone().to(device) for name, g in batch.items()}
        inputs = {name: g.clone() for name, g in data_clone.items()}
        inputs = member[targets[0]].preprocess(inputs)
        torch.cuda.synchronize()
        for target in targets:
            elapsed = []
            for _ in range(repeats):
                ev_a = torch.cuda.Event(enable_timing=True)
                ev_b = torch.cuda.Event(enable_timing=True)
                ev_a.record()
                pred = member[target](inputs)
                ev_b.record()
                torch.cuda.synchronize()
                elapsed.append(ev_a.elapsed_time(ev_b))
            timings[f"forward[{target}]"] = sum(elapsed) / len(elapsed)

    return timings


def _phase_time_inner(model, inputs, repeats=5):
    """Per-phase cuda-event timings of a single GNN.forward call."""
    from geompnn.simulator import VOLUME as V, SURFACE as S, SURFACE2VOLUME as SV

    def _build_state(batch_):
        batch = {graph_name: graph.clone() for graph_name, graph in batch_.items()}
        x = dict()
        edge_index = dict()
        edge_attr = dict()
        batch_idx = dict()
        for graph_name in V, S, SV:
            surf2vol = graph_name == SV
            surf = graph_name == S
            independent = model.independence_map[graph_name]
            if not surf2vol and not (surf and model.independence_map[SV]):
                x[graph_name] = model.node_embedding[graph_name](batch[graph_name].x)
            else:
                x[graph_name] = None
            if not independent:
                edge_attr[graph_name] = model.edge_embedding[graph_name](batch[graph_name].edge_attr)
                edge_index[graph_name] = batch[graph_name].edge_index
            else:
                edge_attr[graph_name] = edge_index[graph_name] = None
            batch_idx[graph_name] = batch[graph_name].batch
        return batch, x, edge_index, edge_attr, batch_idx

    timings = {}

    def _ev_time(fn, n=repeats):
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

    # node + edge encoding (cold state)
    def _encode():
        return _build_state(inputs)
    timings["encode_nodes_edges"] = _ev_time(_encode)

    batch, x, edge_index, edge_attr, batch_idx = _build_state(inputs)

    # surface processor chain (4 layers)
    if not model.independence_map[SV]:
        x_s_init = x[S].clone()
        ea_s_init = edge_attr[S].clone()

        def _surf_chain():
            xs = x_s_init.clone()
            es = ea_s_init.clone()
            for processor in model.processor[S]:
                xs, es = processor(x_source=xs, x_target=xs,
                                   edge_index=edge_index[S], edge_attr=es,
                                   batch=batch_idx[S])
            return xs, es
        timings["surface_chain"] = _ev_time(_surf_chain)
        x_s_final, _ = _surf_chain()
    else:
        x_s_final = None

    # vol layer (single) - may be "independent" (no edge_attr / edge_index)
    x_v_init = x[V].clone()
    ea_v_init = edge_attr[V].clone() if edge_attr[V] is not None else None
    ei_v = edge_index[V]
    def _vol_layer():
        return model.processor[V][0](x_source=x_v_init, x_target=x_v_init.clone(),
                                     edge_index=ei_v,
                                     edge_attr=ea_v_init.clone() if ea_v_init is not None else None,
                                     batch=batch_idx[V])
    timings["vol_layer_single"] = _ev_time(_vol_layer)

    # s2v layer (single)
    ea_sv_init = edge_attr[SURFACE2VOLUME].clone()
    def _s2v_layer():
        return model.processor[SV][0](x_source=x_s_final, x_target=x_v_init.clone(),
                                      edge_index=edge_index[SV], edge_attr=ea_sv_init.clone(),
                                      batch=batch_idx[V])
    timings["s2v_layer_single"] = _ev_time(_s2v_layer)

    # decoder
    def _decoder():
        return model.mlp_out(torch.cat([x_v_init, batch[V].x], dim=-1))
    timings["decoder"] = _ev_time(_decoder)

    return timings


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[profile] device={device}", flush=True)

    benchmark = data_mod.get_benchmark()
    run_dir = PROJECT_ROOT / "results" / "geompnn" / "seed0"
    simulator, _ = load_simulator(run_dir, benchmark, override_subsampling=None)
    simulator.model.eval()

    print("[profile] building full-mesh test loader (no subsample)", flush=True)
    full_loader = make_full_loader(simulator, benchmark._test_dataset)
    print(f"[profile] {len(full_loader)} sims in test split", flush=True)

    full_batch, n_volume = pick_full_sample(full_loader)
    n_surf = int(full_batch[SURFACE].x.shape[0])
    n_vol = int(full_batch[VOLUME].x.shape[0])
    print(f"[profile] picked sample: N_volume={n_vol}, N_surface={n_surf}", flush=True)

    warmup(simulator, full_batch, device, n=3)

    # Phase-level cuda-event timing
    block_timings = time_blocks(simulator, full_batch, device, repeats=5)
    print("[profile] block timings (ms):")
    for k, v in block_timings.items():
        print(f"  {k:40s} {v:8.3f}")

    # Phase-level timing inside one GNN forward (use vel x-velocity model)
    member = simulator.model[0]
    inputs = {name: g.clone().to(device) for name, g in full_batch.items()}
    inputs = member["x-velocity"].preprocess(inputs)
    phase_timings = _phase_time_inner(member["x-velocity"], inputs, repeats=5)
    print("[profile] phase timings within one GNN.forward (ms):")
    for k, v in phase_timings.items():
        print(f"  {k:40s} {v:8.3f}")

    # Full torch.profiler trace
    print("[profile] torch.profiler trace running…", flush=True)
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
        with_stack=False,
        with_modules=False,
    ) as prof:
        for _ in range(3):
            annotated_forward(simulator, full_batch, device)
    table_str = prof.key_averages().table(
        sort_by="cuda_time_total", row_limit=40
    )
    print("[profile] top ops by CUDA time:")
    print(table_str)

    out_text = OUT_DIR / "baseline_inference.txt"
    with out_text.open("w") as f:
        f.write(f"Sample: N_vol={n_vol}, N_surf={n_surf}\n\n")
        f.write("== Block timings (ms, mean of 5 reps) ==\n")
        for k, v in block_timings.items():
            f.write(f"  {k:40s} {v:8.3f}\n")
        f.write("\n== Per-phase within one GNN.forward (ms, mean of 5 reps) ==\n")
        for k, v in phase_timings.items():
            f.write(f"  {k:40s} {v:8.3f}\n")
        f.write("\n== top ops (cuda_time_total) ==\n")
        f.write(table_str)
    print(f"[profile] wrote {out_text}", flush=True)

    out_json = OUT_DIR / "baseline_inference.json"
    prof.export_chrome_trace(str(out_json))
    print(f"[profile] wrote {out_json}", flush=True)

    out_blocks = OUT_DIR / "baseline_per_phase.json"
    out_blocks.write_text(json.dumps({
        "n_volume": n_vol,
        "n_surface": n_surf,
        "block_timings_ms": block_timings,
        "phase_timings_ms": phase_timings,
    }, indent=2))
    print(f"[profile] wrote {out_blocks}", flush=True)


if __name__ == "__main__":
    main()

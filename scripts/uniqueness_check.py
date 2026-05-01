"""Verify the s2v bottleneck is structurally unique to GeoMPNN-on-AirfRANS.

Two checks per Contract C1(b):

(A) Source-state low-rank check
    Build the SVD spectrum of x[SURFACE] (1165 × 64) after the surface
    processor on an AirfRANS sample. Compare against:
      - a random 1165 × 64 Gaussian matrix (full rank, baseline).
      - the same surface state at multiple sample/sub-model combinations.

(B) Bipartite s2v structural check
    Run a Processor.forward() on:
      - the actual AirfRANS s2v structure (1165 src, ~180k tgt, k=8).
      - a uniform-random bipartite graph of the same shape (random edge_index).
    Compare wall time. The two should be similar (it's a fused MLP);
    the *uniqueness* claim is in the source-state low-rank property,
    not the kernel-time itself.

Outputs results/profile/uniqueness.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from geompnn import data as data_mod
from geompnn.eval import load_simulator
from geompnn.simulator import VOLUME, SURFACE, SURFACE2VOLUME

OUT = PROJECT_ROOT / "results" / "profile" / "uniqueness.json"


def _surface_state_after_processor(model, batch_):
    """Return (x_surf_init, x_surf_after_processor) on device."""
    from geompnn.simulator import VOLUME as V, SURFACE as S, SURFACE2VOLUME as SV

    inputs = {name: g.clone() for name, g in batch_.items()}
    inputs = model.preprocess(inputs)
    batch = {graph_name: graph.clone() for graph_name, graph in inputs.items()}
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
    x_surf_init = x[S].clone().detach()

    # Run the surface processor chain
    if not model.independence_map[SV]:
        for processor in model.processor[S]:
            x[S], edge_attr[S] = processor(x_source=x[S], x_target=x[S],
                                           edge_index=edge_index[S],
                                           edge_attr=edge_attr[S],
                                           batch=batch_idx[S])

    return x_surf_init, x[S].clone().detach()


def _spectrum(M):
    """Return singular values, normalized so s[0] = 1."""
    s = torch.linalg.svdvals(M.cpu().float())
    s = s / (s[0].item() + 1e-12)
    return s.tolist()


def _energy_fraction(s, k):
    """Fraction of squared spectral energy captured by top-k singular values."""
    s = torch.tensor(s)
    e_top = (s[:k] ** 2).sum().item()
    e_all = (s ** 2).sum().item()
    return e_top / e_all


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    benchmark = data_mod.get_benchmark()
    run_dir = PROJECT_ROOT / "results" / "geompnn" / "seed0"
    simulator, _ = load_simulator(run_dir, benchmark, override_subsampling=None)
    simulator.model.eval()

    full_loader = simulator.process_dataset(dataset=benchmark._test_dataset, training=False)
    full_loader = simulator.prep_loader(loader=full_loader, train=False, subsample=False)

    # Pick the largest sample
    largest = None
    largest_n = 0
    for batch in full_loader:
        n = batch[VOLUME].x.shape[0]
        if n > largest_n:
            largest_n = n
            largest = batch
    assert largest is not None
    batch = {name: g.clone().to(device) for name, g in largest.items()}
    n_vol = batch[VOLUME].x.shape[0]
    n_surf = batch[SURFACE].x.shape[0]
    print(f"sample: N_vol={n_vol}, N_surf={n_surf}")

    member = simulator.model[0]
    target_to_check = ["x-velocity", "pressure"]  # one vel-coord, one inlet-coord
    spectra = {}
    for tgt in target_to_check:
        with torch.no_grad():
            xs_init, xs_after = _surface_state_after_processor(member[tgt], batch)
        s_init = _spectrum(xs_init)
        s_after = _spectrum(xs_after)

        # Random reference: full-rank Gaussian matrix of same shape
        rand = torch.randn(*xs_after.shape)
        s_rand = _spectrum(rand)

        spectra[tgt] = {
            "shape": list(xs_after.shape),
            "spectrum_pre_surface_processor": s_init,
            "spectrum_post_surface_processor": s_after,
            "spectrum_random": s_rand,
            "energy_top_M": {
                "post_surface_processor": {
                    str(M): _energy_fraction(s_after, M)
                    for M in [1, 2, 4, 8, 16, 32, 48, 64]
                },
                "pre_surface_processor": {
                    str(M): _energy_fraction(s_init, M)
                    for M in [1, 2, 4, 8, 16, 32, 48, 64]
                },
                "random": {
                    str(M): _energy_fraction(s_rand, M)
                    for M in [1, 2, 4, 8, 16, 32, 48, 64]
                },
            },
        }

    # Bipartite kernel-time comparison
    kernel_times = bipartite_timing_compare(simulator, batch, device)

    out = {
        "sample": {"n_volume": int(n_vol), "n_surface": int(n_surf)},
        "spectra": spectra,
        "kernel_times": kernel_times,
    }
    OUT.write_text(json.dumps(out, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"wrote {OUT}")

    # Print summary
    for tgt, sp in spectra.items():
        e = sp["energy_top_M"]["post_surface_processor"]
        e_init = sp["energy_top_M"]["pre_surface_processor"]
        e_rand = sp["energy_top_M"]["random"]
        print(f"\n[{tgt}] surface state energy in top-M components:")
        for M in ["1", "4", "16", "32", "48", "64"]:
            print(f"  M={M:>2}: post-proc={e[M]:.4f} | pre-proc={e_init[M]:.4f} | random={e_rand[M]:.4f}")
    print("\nKernel-time comparison (ms):")
    for k, v in kernel_times.items():
        print(f"  {k:50s} {v:8.3f}")


def bipartite_timing_compare(simulator, batch, device):
    """Compare s2v_layer time on actual AirfRANS edges vs uniform-random edges."""
    from geompnn.simulator import VOLUME as V, SURFACE as S, SURFACE2VOLUME as SV

    member = simulator.model[0]
    model = member["x-velocity"]
    inputs = {name: g.clone() for name, g in batch.items()}
    inputs = model.preprocess(inputs)
    batch_inner = {graph_name: graph.clone() for graph_name, graph in inputs.items()}

    # Build the same state used by the s2v layer
    x = dict()
    edge_index = dict()
    edge_attr = dict()
    batch_idx = dict()
    for graph_name in V, S, SV:
        surf2vol = graph_name == SV
        surf = graph_name == S
        independent = model.independence_map[graph_name]
        if not surf2vol and not (surf and model.independence_map[SV]):
            x[graph_name] = model.node_embedding[graph_name](batch_inner[graph_name].x)
        else:
            x[graph_name] = None
        if not independent:
            edge_attr[graph_name] = model.edge_embedding[graph_name](batch_inner[graph_name].edge_attr)
            edge_index[graph_name] = batch_inner[graph_name].edge_index
        else:
            edge_attr[graph_name] = edge_index[graph_name] = None
        batch_idx[graph_name] = batch_inner[graph_name].batch
    if not model.independence_map[SV]:
        for processor in model.processor[S]:
            x[S], edge_attr[S] = processor(x_source=x[S], x_target=x[S],
                                           edge_index=edge_index[S],
                                           edge_attr=edge_attr[S],
                                           batch=batch_idx[S])

    x_v = x[V].clone()
    x_s = x[S].clone()
    ei_sv = edge_index[SV].clone()
    ea_sv = edge_attr[SV].clone()
    bi_v = batch_idx[V]

    # Build a uniform-random bipartite graph: same #edges, same target distribution (each volume has k=8 source picks), but random surface picks.
    n_v = x_v.shape[0]
    n_s = x_s.shape[0]
    k = ei_sv.shape[1] // n_v
    # Reuse the original target_inds layout (each volume has exactly k incoming edges)
    target_inds = ei_sv[1]  # (E,)
    rand_source = torch.randint(0, n_s, (target_inds.shape[0],), device=device, dtype=torch.long)
    ei_random = torch.stack([rand_source, target_inds], dim=0)

    # Random edge_attr (matching shape, drawn from same statistics as ea_sv)
    ea_random = ea_sv.clone()  # keep edge attr identical so we isolate gather-pattern impact

    s2v_layer = model.processor[SV][0]

    def _ev_time(fn, n=10):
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

    def actual():
        return s2v_layer(x_source=x_s, x_target=x_v.clone(),
                         edge_index=ei_sv, edge_attr=ea_sv.clone(),
                         batch=bi_v)

    def uniform_random():
        return s2v_layer(x_source=x_s, x_target=x_v.clone(),
                         edge_index=ei_random, edge_attr=ea_random.clone(),
                         batch=bi_v)

    # Warmup
    for _ in range(3):
        actual()
        uniform_random()
    torch.cuda.synchronize()

    return {
        "s2v_actual_AirfRANS": _ev_time(actual),
        "s2v_uniform_random_bipartite": _ev_time(uniform_random),
    }


if __name__ == "__main__":
    main()

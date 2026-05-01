# Surface-State Low-Rank S2V Kernel for GeoMPNN

A custom Triton kernel that accelerates inference of **GeoMPNN** —
the leading entry on the AirfRANS scarce-data track of the 2024 ML4CFD
benchmark — by exploiting a structural property of the surface-side
state: it is low-rank in feature space.

> This work is **under review as an abstract at CKC 2026**. For
> details, please contact the author at
> [sdmuhsin@gmail.com](mailto:sdmuhsin@gmail.com).

## Summary

Profiling the released GeoMPNN checkpoint shows that 65% of the GNN
forward pass on full-mesh AirfRANS samples (≈200,000 nodes) is spent
in the bipartite surface-to-volume message-passing layer. Each of
~200,000 volume nodes gathers from a fixed set of 1,165 surface
nodes. The post-surface-processor state x_surface (1,165 × 64) has
99% of its spectral energy in the top 16 singular components, while
a random matrix of the same shape requires all 64. We replace the
per-edge first-linear of the s2v EdgeModel with a rank-M
reconstruction of the source state, where M ∈ [1, 64] is a tunable
parameter. The replacement is implemented as two fused Triton
kernels per s2v layer.

## Headline results

| Run | Global ↑ | ΔGlobal | Per-field colors | test_mean s/sim | GNN forward ms |
|---|---:|---:|:---:|---:|---:|
| Baseline (eager GeoMPNN) | 53.347 | — | reference | 3.346 | 224 |
| Triton, M = 64 (no rank truncation) | **53.505** | +0.158 | identical | 3.075 | **146 (1.52×)** |

No per-field MSE color flips on either test or OOD splits. Smaller M
trades accuracy for additional inference speed; sweep results in
`results/kernel/M*/triton/score.json`.

## Repository layout

```
src/geompnn/
├── simulator.py                # GeoMPNN model + training/eval pipeline
├── kernels/
│   ├── s2v_lr_pytorch.py       # SVD plan + PyTorch reference of the LR s2v EdgeModel
│   └── s2v_lr_triton.py        # @triton.jit kernels (src dot + tgt+ea/W2 dot)
├── data.py, scoring.py, eval.py
└── configs/geompnn.json        # baseline GeoMPNN config (5.2 M params)

scripts/
├── profile_baseline.py         # per-phase timing + torch.profiler trace
├── uniqueness_check.py         # SVD spectrum + bipartite-kernel timing comparison
├── time_lr_single_sample.py    # single-sample wall-time benchmark across M
├── eval_lr.py                  # full LIPS eval pipeline with the LR kernel patched in
├── sweep_lr.sh                 # sequential sweep over M ∈ {64, 32, 16, 8, 4}
└── build_tradeoff.py           # aggregate per-M results into a markdown table

tests/
└── test_kernel_correctness.py  # five-test suite (exact-limit, error monotonicity, Triton vs PyTorch ref)

results/
├── geompnn/seed0/              # released GeoMPNN baseline (Global = 53.35)
├── profile/                    # baseline_per_phase.json, uniqueness.json
└── kernel/M{M}/triton/         # per-M score + eval blob from the sweep

llmdocs/kernel_design/
├── spec.md                     # algorithm spec + Triton 2.0 implementation notes
└── results.md                  # full results writeup
```

## Quick start

```bash
# 1. Reproduce the baseline (one A40-class GPU, ~10 hours)
bash scripts/setup.sh           # build venv, download AirfRANS dataset
source env/bin/activate
CUDA_VISIBLE_DEVICES=0 python -m geompnn.train --config configs/geompnn.json

# 2. Profile the baseline (verify the s2v bottleneck)
CUDA_VISIBLE_DEVICES=0 python scripts/profile_baseline.py
CUDA_VISIBLE_DEVICES=0 python scripts/uniqueness_check.py

# 3. Run the rank-M sweep
CUDA_VISIBLE_DEVICES=0 bash scripts/sweep_lr.sh   # ~3.5 hours

# 4. Build the trade-off table
python scripts/build_tradeoff.py > results/kernel/tradeoff.md

# 5. Verify kernel correctness
CUDA_VISIBLE_DEVICES=0 python tests/test_kernel_correctness.py
```

## Method

For each (sample, sub-model), after the four-layer surface processor:

1. Compute the SVD of x_surface ∈ R^{N_s × H} (N_s = 1165, H = 64).
   Truncate to top M:
   `x_surface ≈ coords @ basis`, with `coords ∈ R^{N_s × M}`,
   `basis ∈ R^{M × H}`. (Cost: ~1.85 ms.)
2. Pre-project per s2v layer i:
   `src_proj_i = W1s_i @ basis^T  ∈ R^{H × M}`.
3. Per edge in the Triton kernel:
   ```
   src_contrib  = src_proj_i @ coords[s]            (rank-M; tl.dot with K = M)
   hidden       = relu( src_contrib + W1t_i @ x_target[t] + W1e_i @ edge_attr + b1_i )
   edge_msg     = W2_i @ hidden + b2_i
   ```

The kernel uses two Triton launches per s2v layer because Triton 2.0's
TF32 MMA path errors when adding multiple `tl.dot` results in the same
kernel — see `llmdocs/kernel_design/spec.md` for the workarounds.

## Environment

- Python 3.10
- torch 2.0.1+cu118, triton 2.0.0, PyG 2.7.0, lips-benchmark[recommended]==0.2.7, airfrans 0.1.5.1
- Tested on NVIDIA A40 (CUDA 12.8 driver). Hidden dim H = 64,
  surface kNN k = 8, volume kNN k = 8, four message-passing layers.

## Citation

If you use this kernel, please cite the abstract (currently under
review):

```bibtex
@misc{muhsin2026geompnn_lr,
  author       = {S. D. Muhsin},
  title        = {Surface-State Low-Rank S2V Kernel for GeoMPNN},
  year         = {2026},
  howpublished = {Abstract under review at CKC 2026},
  note         = {\url{mailto:sdmuhsin@gmail.com}},
}
```

## Acknowledgements

Built on the released **GeoMPNN** code (Helwig et al., NeurIPS 2024
ML4CFD competition — Best Student Submission, 4th overall) and the
**AirfRANS** benchmark (Bonnet et al., NeurIPS 2022, Datasets &
Benchmarks Track) under the **2024 ML4CFD** scoring rubric.

## Contact

For data, additional results, or collaboration enquiries:
**sdmuhsin@gmail.com**.

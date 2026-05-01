"""
Simulator wrapper exposing BIRD via the AugmentedSimulator interface that
LIPS' AirfRANSBenchmark.evaluate_simulator() expects:
  - .name (str)
  - .train(dataset)
  - .predict(dataset, **kwargs) -> dict[field_name -> 1D ndarray]

Single-sample (batch=1) iteration:
  per simulation:
     concatenate inputs/targets, pull surface/volume tags, compute mean/std
     scalers from the full training dataset once at the top, then for each
     epoch shuffle simulations and run a 32_000-volume-node sub-sample step.
"""

from __future__ import annotations

import json
import time
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from .bird_model import BirdModel


_INPUT_FIELDS = (
    "x-position", "y-position",
    "x-inlet_velocity", "y-inlet_velocity",
    "distance_function",
    "x-normals", "y-normals",
)
_TARGET_FIELDS = ("x-velocity", "y-velocity", "pressure", "turbulent_viscosity")


def _slice_simulations(dataset):
    """Yield (start, end) per-simulation node-index ranges in dataset.data."""
    sizes = dataset.get_simulations_sizes()
    cur = 0
    for s in sizes:
        yield cur, cur + int(s)
        cur += int(s)


def _gather_sim_tensors(dataset, sim_range, device, target=True):
    """Return tensors for one simulation: (x_pos, n_surf, u_inf, nu, is_surf, y or None)."""
    s, e = sim_range
    data = dataset.data
    surface = dataset.extra_data["surface"][s:e].astype(bool)
    x_pos = np.stack([data["x-position"][s:e], data["y-position"][s:e]], axis=-1)
    n_surf = np.stack([data["x-normals"][s:e], data["y-normals"][s:e]], axis=-1)
    u_inf = np.array([data["x-inlet_velocity"][s:s + 1][0], data["y-inlet_velocity"][s:s + 1][0]],
                     dtype=np.float32)
    # AirfRANS encodes kinematic viscosity in the simulation name; the
    # `distance_function` channel is the SDF (signed distance to the airfoil).
    # The constant kinematic viscosity is derived from the simulation
    # parameters, but for training purposes we use a fixed nu = 1.5e-5
    # (matches AirfRANS default; if a per-sim nu is needed it should come
    # from the simulation's metadata, not from the SDF).
    nu = np.float32(1.5e-5)
    x_pos_t = torch.from_numpy(x_pos).float().to(device)
    n_surf_t = torch.from_numpy(n_surf).float().to(device)
    u_inf_t = torch.from_numpy(u_inf).float().to(device)
    nu_t = torch.tensor(nu, dtype=torch.float32, device=device)
    is_surf_t = torch.from_numpy(surface).to(device)
    if target:
        y = np.stack([data[f][s:e] for f in _TARGET_FIELDS], axis=-1)
        y_t = torch.from_numpy(y).float().to(device)
        return x_pos_t, n_surf_t, u_inf_t, nu_t, is_surf_t, y_t
    return x_pos_t, n_surf_t, u_inf_t, nu_t, is_surf_t, None


def _fit_scalers(dataset):
    """Compute per-field mean/std on training data. Returns (mu_y, sigma_y)."""
    targets = []
    for f in _TARGET_FIELDS:
        targets.append(dataset.data[f].astype(np.float64))
    Y = np.stack(targets, axis=-1)
    mu = Y.mean(axis=0)
    sigma = Y.std(axis=0).clip(min=1e-8)
    return mu.astype(np.float32), sigma.astype(np.float32)


class BirdSimulator:
    """LIPS-compatible simulator for BIRD."""

    def __init__(self, benchmark=None, **kwargs):
        self.name = kwargs.get("name", "bird")
        self.device = kwargs.get("device", "cuda")
        self.hidden_enc = int(kwargs.get("hidden_enc", 256))
        self.hidden_kernel = int(kwargs.get("hidden_kernel", 48))
        self.d = int(kwargs.get("d", 16))
        self.num_enc_layers = int(kwargs.get("num_enc_layers", 3))
        self.num_kernel_layers = int(kwargs.get("num_kernel_layers", 3))
        self.k_neighbors = int(kwargs.get("k_neighbors", 8))
        self.num_fields = len(_TARGET_FIELDS)
        self.batch_size = int(kwargs.get("batch_size", 1))
        self.subsampling = int(kwargs.get("subsampling", 32000))
        self.nb_epochs = int(kwargs.get("nb_epochs", 600))
        self.lr = float(kwargs.get("lr", 1e-3))
        self.chunk_size = int(kwargs.get("chunk_size", 4096))
        self.eval_chunk_size = int(kwargs.get("eval_chunk_size", 2048))
        self.use_bf16 = bool(kwargs.get("use_bf16", True))
        # If set, restrict the boundary integral to the topk nearest surface
        # nodes per query (boundary-only k-NN integration domain).
        self.topk_surface = kwargs.get("topk_surface", None)
        if self.topk_surface is not None:
            self.topk_surface = int(self.topk_surface)
        self.eval_every = int(kwargs.get("eval_every", 50))
        self.log_every = int(kwargs.get("log_every", 25))
        self.ckpt_path = kwargs.get("ckpt_path", None)
        self.predict_time: float = 0.0

        self._mu_y: np.ndarray | None = None
        self._sigma_y: np.ndarray | None = None
        self._predictions: Dict[str, Dict[str, np.ndarray]] = {}

        self.model = BirdModel(
            hidden_enc=self.hidden_enc,
            hidden_kernel=self.hidden_kernel,
            d=self.d,
            num_enc_layers=self.num_enc_layers,
            num_kernel_layers=self.num_kernel_layers,
            k_neighbors=self.k_neighbors,
            num_fields=self.num_fields,
        ).to(self.device)

    # -------------------------------------------------------------- training

    def train(self, dataset):
        self._mu_y, self._sigma_y = _fit_scalers(dataset)
        mu = torch.from_numpy(self._mu_y).to(self.device)
        sigma = torch.from_numpy(self._sigma_y).to(self.device)
        sim_ranges = list(_slice_simulations(dataset))
        nsims = len(sim_ranges)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        # Pre-stage all simulations on GPU once if memory permits; else load lazily.
        # Total volume node count for 103 sims is small (< few M nodes); fits.
        cached: list[tuple] = []
        for r in sim_ranges:
            cached.append(_gather_sim_tensors(dataset, r, self.device, target=True))

        print(f"[bird] training: {nsims} sims, {self.nb_epochs} epochs, "
              f"chunk={self.chunk_size}, subsample={self.subsampling}, "
              f"bf16={self.use_bf16}, params={sum(p.numel() for p in self.model.parameters()):,}",
              flush=True)

        rng = np.random.RandomState(0)
        loss_hist: list[float] = []
        t_start = time.time()
        for epoch in range(self.nb_epochs):
            self.model.train()
            order = rng.permutation(nsims)
            ep_loss = 0.0
            ep_steps = 0
            for sim_idx in order:
                x_pos, n_surf, u_inf, nu, is_surf, y = cached[sim_idx]
                N = x_pos.shape[0]
                Ns = is_surf.sum().item()
                Nv = N - Ns
                if Nv == 0 or Ns == 0:
                    continue
                # Subsample volume nodes; ALWAYS include all surface nodes in queries
                vol_idx_all = (~is_surf).nonzero(as_tuple=True)[0]
                k = min(self.subsampling, Nv)
                perm = torch.randperm(Nv, device=self.device)[:k]
                vol_idx = vol_idx_all[perm]
                surf_idx = is_surf.nonzero(as_tuple=True)[0]
                q_idx = torch.cat([vol_idx, surf_idx])
                y_q = (y[q_idx] - mu) / sigma  # normalize targets

                opt.zero_grad()
                x_s, n_s_t, psi = self.model.encode_boundary(
                    x_pos, n_surf, u_inf, nu, is_surf)
                Nq = q_idx.shape[0]
                chunks = list(range(0, Nq, self.chunk_size))
                step_loss = 0.0
                for ci, cs in enumerate(chunks):
                    ce = min(cs + self.chunk_size, Nq)
                    x_q_chunk = x_pos[q_idx[cs:ce]]
                    if self.use_bf16:
                        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                            pred = self.model.integrate_chunk(
                                x_q_chunk, x_s, n_s_t, psi, u_inf, nu,
                                topk=self.topk_surface)
                            pred = pred.float()
                            L = ((pred - y_q[cs:ce]) ** 2).mean() * (ce - cs) / Nq
                    else:
                        pred = self.model.integrate_chunk(
                            x_q_chunk, x_s, n_s_t, psi, u_inf, nu,
                            topk=self.topk_surface)
                        L = ((pred - y_q[cs:ce]) ** 2).mean() * (ce - cs) / Nq
                    if ci < len(chunks) - 1:
                        L.backward(retain_graph=True)
                    else:
                        L.backward()
                    step_loss += L.item()
                opt.step()
                ep_loss += step_loss
                ep_steps += 1
            ep_loss /= max(1, ep_steps)
            loss_hist.append(ep_loss)
            if (epoch + 1) % self.log_every == 0 or epoch == 0:
                el = time.time() - t_start
                print(f"[bird] epoch {epoch + 1}/{self.nb_epochs} loss={ep_loss:.5f} "
                      f"elapsed={el:.0f}s ({el/(epoch+1):.1f}s/ep)", flush=True)
            # Optional checkpoint
            if self.ckpt_path is not None and (epoch + 1) % max(self.eval_every, 1) == 0:
                ckpt = Path(self.ckpt_path) / "ckpt.pt"
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "model": self.model.state_dict(),
                    "mu_y": self._mu_y,
                    "sigma_y": self._sigma_y,
                    "epoch": epoch + 1,
                }, ckpt)
        # Final ckpt
        if self.ckpt_path is not None:
            ckpt = Path(self.ckpt_path) / "ckpt.pt"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model": self.model.state_dict(),
                "mu_y": self._mu_y,
                "sigma_y": self._sigma_y,
                "epoch": self.nb_epochs,
                "loss_hist": loss_hist,
            }, ckpt)
        print(f"[bird] training done. final epoch loss={loss_hist[-1]:.5f}", flush=True)

    # -------------------------------------------------------------- predict

    @torch.no_grad()
    def predict(self, dataset, **kwargs):
        if self._mu_y is None:
            raise RuntimeError("predict called before train()")
        mu = torch.from_numpy(self._mu_y).to(self.device)
        sigma = torch.from_numpy(self._sigma_y).to(self.device)
        sim_ranges = list(_slice_simulations(dataset))
        N_total = sum(e - s for s, e in sim_ranges)
        out = np.zeros((N_total, self.num_fields), dtype=np.float32)
        self.model.eval()
        for s, e in sim_ranges:
            x_pos, n_surf, u_inf, nu, is_surf, _ = _gather_sim_tensors(
                dataset, (s, e), self.device, target=False)
            N = x_pos.shape[0]
            x_s, n_s_t, psi = self.model.encode_boundary(
                x_pos, n_surf, u_inf, nu, is_surf)
            preds = torch.empty(N, self.num_fields, device=self.device, dtype=torch.float32)
            for cs in range(0, N, self.eval_chunk_size):
                ce = min(cs + self.eval_chunk_size, N)
                x_q = x_pos[cs:ce]
                if self.use_bf16:
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        p = self.model.integrate_chunk(
                            x_q, x_s, n_s_t, psi, u_inf, nu,
                            topk=self.topk_surface)
                        preds[cs:ce] = p.float()
                else:
                    preds[cs:ce] = self.model.integrate_chunk(
                        x_q, x_s, n_s_t, psi, u_inf, nu,
                        topk=self.topk_surface)
            preds = preds * sigma + mu
            out[s:e] = preds.cpu().numpy()
        out_dict = {f: out[:, i].astype(np.float32) for i, f in enumerate(_TARGET_FIELDS)}
        self._predictions[dataset.name] = out_dict
        return out_dict

    def load(self, ckpt_path: str | os.PathLike):
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self._mu_y = ckpt["mu_y"]
        self._sigma_y = ckpt["sigma_y"]

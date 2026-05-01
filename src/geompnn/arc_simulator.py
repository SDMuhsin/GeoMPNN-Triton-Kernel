"""LIPS-compatible simulator wrapper for ARC.

Mirrors `scan_simulator.py`'s structure. ARC is a *surface-first*
architecture: surface state is computed in a separate pathway, surface
pressure is read directly from a per-surface-node MLP, and volume fields
come from cross-attention to the K nearest surface anchors.

Same stability hardening as SCAN/HARM:
  * Gather-only aggregation in the cross-attention; FP32 inside index_add.
  * BF16 only inside transformer / cross-attn / message-passing MLPs.
  * Best-loss + last-epoch ckpt save policy.
  * Gradient clipping at max-norm 1.0.
  * Abort if loss > 1.5 × running-best for 50 consecutive epochs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .arc_model import ArcModel


_TARGET_FIELDS = ("x-velocity", "y-velocity", "pressure", "turbulent_viscosity")


def _slice_simulations(dataset):
    sizes = dataset.get_simulations_sizes()
    cur = 0
    for s in sizes:
        yield cur, cur + int(s)
        cur += int(s)


def _gather_sim_tensors(dataset, sim_range, device, target=True):
    s, e = sim_range
    data = dataset.data
    surface = dataset.extra_data["surface"][s:e].astype(bool)
    x_pos = np.stack([data["x-position"][s:e], data["y-position"][s:e]], axis=-1)
    n_surf = np.stack([data["x-normals"][s:e], data["y-normals"][s:e]], axis=-1)
    sdf = data["distance_function"][s:e]
    u_inf = np.array(
        [data["x-inlet_velocity"][s:s + 1][0], data["y-inlet_velocity"][s:s + 1][0]],
        dtype=np.float32,
    )
    nu = np.float32(1.5e-5)
    x_pos_t = torch.from_numpy(x_pos).float().to(device)
    n_surf_t = torch.from_numpy(n_surf).float().to(device)
    sdf_t = torch.from_numpy(sdf).float().to(device)
    u_inf_t = torch.from_numpy(u_inf).float().to(device)
    nu_t = torch.tensor(nu, dtype=torch.float32, device=device)
    is_surf_t = torch.from_numpy(surface).to(device)
    if target:
        y = np.stack([data[f][s:e] for f in _TARGET_FIELDS], axis=-1)
        y_t = torch.from_numpy(y).float().to(device)
        return x_pos_t, n_surf_t, sdf_t, u_inf_t, nu_t, is_surf_t, y_t
    return x_pos_t, n_surf_t, sdf_t, u_inf_t, nu_t, is_surf_t, None


def _fit_scalers(dataset):
    targets = []
    for f in _TARGET_FIELDS:
        targets.append(dataset.data[f].astype(np.float64))
    Y = np.stack(targets, axis=-1)
    mu = Y.mean(axis=0)
    sigma = Y.std(axis=0).clip(min=1e-8)
    return mu.astype(np.float32), sigma.astype(np.float32)


class ArcSimulator:
    """LIPS-compatible simulator for ARC."""

    def __init__(self, benchmark=None, **kwargs):
        self.name = kwargs.get("name", "arc")
        self.device = kwargs.get("device", "cuda")
        self.hidden = int(kwargs.get("hidden", 256))
        self.hidden_readout = int(kwargs.get("hidden_readout", 128))
        self.n_surf_layers = int(kwargs.get("n_surf_layers", 4))
        self.n_surf_tf_layers = int(kwargs.get("n_surf_tf_layers", 1))
        self.n_heads = int(kwargs.get("n_heads", 4))
        self.n_cross_layers = int(kwargs.get("n_cross_layers", 1))
        self.ffn_ratio = int(kwargs.get("ffn_ratio", 2))
        self.k_surf = int(kwargs.get("k_surf", 8))
        self.K_query = int(kwargs.get("K_query", 16))
        self.num_fields = len(_TARGET_FIELDS)
        # Training
        self.batch_size = int(kwargs.get("batch_size", 1))
        self.subsampling = int(kwargs.get("subsampling", 32000))
        self.nb_epochs = int(kwargs.get("nb_epochs", 600))
        self.lr = float(kwargs.get("lr", 1e-3))
        self.use_bf16 = bool(kwargs.get("use_bf16", True))
        self.grad_clip = float(kwargs.get("grad_clip", 1.0))
        self.eval_every = int(kwargs.get("eval_every", 50))
        self.log_every = int(kwargs.get("log_every", 25))
        self.eval_chunk_size = int(kwargs.get("eval_chunk_size", 16384))
        self.ckpt_path = kwargs.get("ckpt_path", None)
        self.abort_factor = float(kwargs.get("abort_factor", 1.5))
        self.abort_window = int(kwargs.get("abort_window", 50))
        self.predict_time: float = 0.0

        self._mu_y: Optional[np.ndarray] = None
        self._sigma_y: Optional[np.ndarray] = None
        self._predictions: Dict[str, Dict[str, np.ndarray]] = {}

        self.model = ArcModel(
            hidden=self.hidden,
            hidden_readout=self.hidden_readout,
            n_surf_layers=self.n_surf_layers,
            n_surf_tf_layers=self.n_surf_tf_layers,
            n_heads=self.n_heads,
            n_cross_layers=self.n_cross_layers,
            ffn_ratio=self.ffn_ratio,
            num_fields=self.num_fields,
            k_surf=self.k_surf,
            K_query=self.K_query,
        ).to(self.device)

    # -------------------------------------------------------------- training

    def train(self, dataset):
        self._mu_y, self._sigma_y = _fit_scalers(dataset)
        mu = torch.from_numpy(self._mu_y).to(self.device)
        sigma = torch.from_numpy(self._sigma_y).to(self.device)
        sim_ranges = list(_slice_simulations(dataset))
        nsims = len(sim_ranges)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        cached_sims = []
        for r in sim_ranges:
            cached_sims.append(_gather_sim_tensors(dataset, r, self.device, target=True))

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"[arc] training: {nsims} sims, {self.nb_epochs} epochs, "
              f"sub={self.subsampling}, params={n_params:,}, "
              f"H={self.hidden}, surf_L={self.n_surf_layers}, "
              f"K_query={self.K_query}, bf16={self.use_bf16}", flush=True)

        rng = np.random.RandomState(0)
        loss_hist: List[float] = []
        best_loss = float("inf")
        best_epoch = -1
        running_best = float("inf")
        consecutive_overshoot = 0
        t_start = time.time()
        for epoch in range(self.nb_epochs):
            self.model.train()
            order = rng.permutation(nsims)
            ep_loss = 0.0
            ep_steps = 0
            for sim_idx in order:
                x_pos, n_surf, sdf, u_inf, nu, is_surf, y = cached_sims[sim_idx]
                N = x_pos.shape[0]
                Ns = is_surf.sum().item()
                Nv = N - Ns
                if Nv == 0 or Ns == 0:
                    continue

                vol_idx_all = (~is_surf).nonzero(as_tuple=True)[0]
                k = min(self.subsampling, Nv)
                perm = torch.randperm(Nv, device=self.device)[:k]
                vol_idx = vol_idx_all[perm]
                surf_idx = is_surf.nonzero(as_tuple=True)[0]
                q_idx = torch.cat([vol_idx, surf_idx])
                y_q = (y[q_idx] - mu) / sigma

                opt.zero_grad(set_to_none=True)
                if self.use_bf16:
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        pred = self.model(x_pos, n_surf, is_surf, sdf, u_inf, nu,
                                          query_idx=q_idx)
                    pred = pred.float()
                else:
                    pred = self.model(x_pos, n_surf, is_surf, sdf, u_inf, nu,
                                      query_idx=q_idx)
                loss = ((pred - y_q) ** 2).mean()
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                   max_norm=self.grad_clip)
                opt.step()
                ep_loss += float(loss.detach())
                ep_steps += 1
            ep_loss /= max(1, ep_steps)
            loss_hist.append(ep_loss)
            if ep_loss < running_best:
                running_best = ep_loss
            if ep_loss < best_loss:
                best_loss = ep_loss
                best_epoch = epoch + 1
                if self.ckpt_path is not None:
                    self._save_ckpt(epoch + 1, loss_hist, fname="ckpt_best.pt",
                                    best_loss=best_loss, best_epoch=best_epoch)
            if self.ckpt_path is not None and (epoch + 1) % max(self.eval_every, 1) == 0:
                self._save_ckpt(epoch + 1, loss_hist, fname="ckpt_last.pt",
                                best_loss=best_loss, best_epoch=best_epoch)
            if (epoch + 1) % self.log_every == 0 or epoch == 0:
                el = time.time() - t_start
                print(f"[arc] epoch {epoch + 1}/{self.nb_epochs} loss={ep_loss:.5f} "
                      f"best={best_loss:.5f}@{best_epoch} elapsed={el:.0f}s "
                      f"({el/(epoch+1):.1f}s/ep)", flush=True)

            if running_best < float("inf") and ep_loss > self.abort_factor * running_best:
                consecutive_overshoot += 1
                if consecutive_overshoot >= self.abort_window:
                    print(f"[arc] ABORT: loss {ep_loss:.4f} > {self.abort_factor}× "
                          f"running_best {running_best:.4f} for {consecutive_overshoot} "
                          f"consecutive epochs.", flush=True)
                    break
            else:
                consecutive_overshoot = 0

        if self.ckpt_path is not None:
            self._save_ckpt(self.nb_epochs, loss_hist, fname="ckpt_last.pt",
                            best_loss=best_loss, best_epoch=best_epoch)
        best = Path(self.ckpt_path) / "ckpt_best.pt" if self.ckpt_path else None
        if best is not None and best.exists():
            self.load(str(best))
            print(f"[arc] loaded best ckpt at epoch {best_epoch} loss={best_loss:.5f}",
                  flush=True)
        if self.ckpt_path is not None and best is not None and best.exists():
            target = Path(self.ckpt_path) / "ckpt.pt"
            torch.save({
                "model": self.model.state_dict(),
                "mu_y": self._mu_y,
                "sigma_y": self._sigma_y,
                "epoch": best_epoch,
                "loss_hist": loss_hist,
                "best_loss": best_loss,
            }, target)
        print(f"[arc] training done. final={loss_hist[-1]:.5f} best={best_loss:.5f}@{best_epoch}",
              flush=True)

    def _save_ckpt(self, epoch: int, loss_hist: List[float], fname: str,
                   best_loss: float, best_epoch: int):
        path = Path(self.ckpt_path) / fname
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": self.model.state_dict(),
            "mu_y": self._mu_y,
            "sigma_y": self._sigma_y,
            "epoch": epoch,
            "loss_hist": loss_hist,
            "best_loss": best_loss,
            "best_epoch": best_epoch,
        }, path)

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
            x_pos, n_surf, sdf, u_inf, nu, is_surf, _ = _gather_sim_tensors(
                dataset, (s, e), self.device, target=False)
            N = x_pos.shape[0]
            preds = torch.empty(N, self.num_fields, device=self.device, dtype=torch.float32)
            # Chunk queries to bound memory in cross-attention
            for cs in range(0, N, self.eval_chunk_size):
                ce = min(cs + self.eval_chunk_size, N)
                q_idx = torch.arange(cs, ce, device=self.device)
                if self.use_bf16:
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        pred = self.model(x_pos, n_surf, is_surf, sdf, u_inf, nu,
                                          query_idx=q_idx)
                    preds[cs:ce] = pred.float()
                else:
                    preds[cs:ce] = self.model(x_pos, n_surf, is_surf, sdf, u_inf, nu,
                                              query_idx=q_idx)
            preds = preds * sigma + mu
            out[s:e] = preds.cpu().numpy()
        out_dict = {f: out[:, i].astype(np.float32) for i, f in enumerate(_TARGET_FIELDS)}
        self._predictions[dataset.name] = out_dict
        return out_dict

    def load(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self._mu_y = ckpt["mu_y"]
        self._sigma_y = ckpt["sigma_y"]

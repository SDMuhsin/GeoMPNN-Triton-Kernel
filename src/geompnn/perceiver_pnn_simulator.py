"""LIPS-compatible simulator for PERCEIVER-PNN.

Engineering-primitive inheritance (visible from baseline artifacts):
  * Sign-symmetric log on pressure: p_log = sign(p) * log(1 + |p|)
    (visible at simulator.py:820; standardised mean/std are visible in
    log_pressure_scaler/scaler_params.json: _m_y=0.7522, _std_y=5.9134).
    THIS replaces LIBRA's broken global log-shift recipe (Blacklist 5).
  * StandardScaler-style per-field standardisation, fitted on training data.
  * Per-field decomposition at the decoder level (4 cross-attn heads).

LIPS interface (mirrors arc_simulator.py): __init__, train, predict, load.
The predict() loop encodes latents once per sim and decodes in chunks for
memory; this is an efficiency improvement over arc_simulator's per-chunk
re-encoding without changing semantics.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .perceiver_pnn_model import PerceiverPnnModel


_TARGET_FIELDS = ("x-velocity", "y-velocity", "pressure", "turbulent_viscosity")
_PRESSURE_IDX = 2
# Channels that get the sign-symmetric log transform (ITERATION 2 fix).
# Velocity channels added: bimodal distribution (surface ~0, freestream ~freestream)
# was hurting raw-space MSE — the symlog compresses the range, mirroring the
# baseline's logscale_pressure trick (visible at simulator.py:820) for fields
# with wide dynamic range and signed values.
_SYMLOG_CHANNELS = (0, 1, 2)  # x-velocity, y-velocity, pressure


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


# ------------------------------------------------ target transforms

def _to_symlog(y: torch.Tensor) -> torch.Tensor:
    """Sign-symmetric log: y_log = sign(y) * log(1 + |y|).

    Inherited engineering primitive (simulator.py:820). Compresses dynamic
    range while keeping sign; y=0 -> 0.
    """
    return torch.sign(y) * torch.log1p(y.abs())


def _from_symlog(y_log: torch.Tensor) -> torch.Tensor:
    """Inverse of _to_symlog: y = sign(y_log) * (exp(|y_log|) - 1)."""
    return torch.sign(y_log) * (torch.expm1(y_log.abs()))


def _fit_scalers(dataset):
    """Per-field mean/std with sign-symlog applied to channels in _SYMLOG_CHANNELS.

    Returns mu_y (4,), sigma_y (4,) as float32 numpy arrays. Symlog-transformed
    channels' stats are computed in log space; raw-pass channels in raw space.
    """
    mu = np.zeros(4, dtype=np.float64)
    sigma = np.zeros(4, dtype=np.float64)
    for i, f in enumerate(_TARGET_FIELDS):
        d = dataset.data[f].astype(np.float64)
        if i in _SYMLOG_CHANNELS:
            d = np.sign(d) * np.log1p(np.abs(d))
        mu[i] = float(d.mean())
        sigma[i] = max(float(d.std()), 1e-8)
    return mu.astype(np.float32), sigma.astype(np.float32)


def _normalise_targets(y: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    y2 = y.clone()
    for c in _SYMLOG_CHANNELS:
        y2[..., c] = _to_symlog(y[..., c])
    return (y2 - mu) / sigma


def _denormalise_predictions(pred: torch.Tensor, mu: torch.Tensor,
                             sigma: torch.Tensor) -> torch.Tensor:
    out = pred * sigma + mu
    for c in _SYMLOG_CHANNELS:
        out[..., c] = _from_symlog(out[..., c])
    return out


# ----------------------------------------------------------- simulator

class PerceiverPnnSimulator:
    """LIPS-compatible simulator wrapping PerceiverPnnModel."""

    def __init__(self, benchmark=None, **kwargs):
        self.name = kwargs.get("name", "perceiver_pnn")
        self.device = kwargs.get("device", "cuda")
        # Architecture
        self.hidden = int(kwargs.get("hidden", 256))
        self.n_heads = int(kwargs.get("n_heads", 4))
        self.ffn_ratio = int(kwargs.get("ffn_ratio", 2))
        self.m_b = int(kwargs.get("m_b", 128))
        self.m_v = int(kwargs.get("m_v", 128))
        self.n_self_partitioned = int(kwargs.get("n_self_partitioned", 2))
        self.n_self_full = int(kwargs.get("n_self_full", 2))
        self.n_decoder_heads = int(kwargs.get("n_decoder_heads", 4))
        self.head_hidden = int(kwargs.get("head_hidden", 128))
        self.encode_subsample_v = int(kwargs.get("encode_subsample_v", 16384))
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

        self.model = PerceiverPnnModel(
            hidden=self.hidden,
            n_heads=self.n_heads,
            ffn_ratio=self.ffn_ratio,
            m_b=self.m_b,
            m_v=self.m_v,
            n_self_partitioned=self.n_self_partitioned,
            n_self_full=self.n_self_full,
            n_decoder_heads=self.n_decoder_heads,
            head_hidden=self.head_hidden,
            num_fields=self.num_fields,
            pressure_field_idx=_PRESSURE_IDX,
            encode_subsample_v=self.encode_subsample_v,
        ).to(self.device)

    # ----------------------------------------------------------- training

    def train(self, dataset):
        mu_np, sig_np = _fit_scalers(dataset)
        self._mu_y = mu_np
        self._sigma_y = sig_np
        mu = torch.from_numpy(mu_np).to(self.device)
        sigma = torch.from_numpy(sig_np).to(self.device)

        sim_ranges = list(_slice_simulations(dataset))
        nsims = len(sim_ranges)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        cached_sims = []
        for r in sim_ranges:
            cached_sims.append(_gather_sim_tensors(dataset, r, self.device, target=True))

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"[ppnn] training: {nsims} sims, {self.nb_epochs} epochs, "
              f"sub={self.subsampling}, params={n_params:,}, "
              f"H={self.hidden}, M_b={self.m_b}, M_v={self.m_v}, "
              f"L_self=({self.n_self_partitioned}+{self.n_self_full}), "
              f"bf16={self.use_bf16}", flush=True)
        print(f"[ppnn] mu_y={mu_np}, sigma_y={sig_np}", flush=True)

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
                y_q = _normalise_targets(y[q_idx], mu, sigma)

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
                print(f"[ppnn] epoch {epoch + 1}/{self.nb_epochs} loss={ep_loss:.5f} "
                      f"best={best_loss:.5f}@{best_epoch} elapsed={el:.0f}s "
                      f"({el/(epoch+1):.1f}s/ep)", flush=True)

            if running_best < float("inf") and ep_loss > self.abort_factor * running_best:
                consecutive_overshoot += 1
                if consecutive_overshoot >= self.abort_window:
                    print(f"[ppnn] ABORT: loss {ep_loss:.4f} > {self.abort_factor}× "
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
            print(f"[ppnn] loaded best ckpt at epoch {best_epoch} loss={best_loss:.5f}",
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
        print(f"[ppnn] training done. final={loss_hist[-1]:.5f} best={best_loss:.5f}@{best_epoch}",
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

    # ----------------------------------------------------------- predict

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
        # Use full-volume encoding at predict time (no subsampling).
        prev_sub = self.model.encode_subsample_v
        self.model.encode_subsample_v = -1
        try:
            for s, e in sim_ranges:
                x_pos, n_surf, sdf, u_inf, nu, is_surf, _ = _gather_sim_tensors(
                    dataset, (s, e), self.device, target=False)
                N = x_pos.shape[0]
                preds = torch.empty(N, self.num_fields, device=self.device,
                                    dtype=torch.float32)
                # Encode latents ONCE per sim.
                if self.use_bf16:
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        z_b, z_v, h_all = self.model.encode_latents(
                            x_pos, n_surf, is_surf, sdf, u_inf, nu)
                else:
                    z_b, z_v, h_all = self.model.encode_latents(
                        x_pos, n_surf, is_surf, sdf, u_inf, nu)
                for cs in range(0, N, self.eval_chunk_size):
                    ce = min(cs + self.eval_chunk_size, N)
                    q_idx = torch.arange(cs, ce, device=self.device)
                    h_q = h_all[q_idx]
                    q_is_surf = is_surf[q_idx]
                    if self.use_bf16:
                        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                            pred = self.model.decode_at_queries(z_b, z_v, h_q, q_is_surf)
                        preds[cs:ce] = pred.float()
                    else:
                        preds[cs:ce] = self.model.decode_at_queries(
                            z_b, z_v, h_q, q_is_surf)
                preds = _denormalise_predictions(preds, mu, sigma)
                out[s:e] = preds.cpu().numpy()
        finally:
            self.model.encode_subsample_v = prev_sub
        out_dict = {f: out[:, i].astype(np.float32) for i, f in enumerate(_TARGET_FIELDS)}
        self._predictions[dataset.name] = out_dict
        return out_dict

    def load(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self._mu_y = ckpt["mu_y"]
        self._sigma_y = ckpt["sigma_y"]

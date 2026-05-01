"""LIPS-compatible simulator for DNET.

Run-2 candidate 2. Structure mirrors perceiver_pnn_simulator.py with two
additions:
  * Per-training-sim auxiliary targets (drag, lift) computed from ground-truth
    surface pressure × normals (rough pressure-only integration; sufficient
    for rank supervision).
  * Per-training-sim surface arc-length ordering (sort surface nodes by angle
    around the airfoil centroid; approximates arc-length).

Loss = per-node MSE + lambda_aux * MSE(drag_pred, drag_true)
                    + lambda_aux * MSE(lift_pred, lift_true)

Engineering scaffolding inherited (lesson 3 from blacklist 6):
  * Sign-symmetric log on PRESSURE only (not velocity).
  * Standard scaling of all targets.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .dnet_model import DnetModel


_TARGET_FIELDS = ("x-velocity", "y-velocity", "pressure", "turbulent_viscosity")
_PRESSURE_IDX = 2
_SYMLOG_CHANNELS = (2,)  # pressure only (lesson 3 from blacklist 6)


def _slice_simulations(dataset):
    sizes = dataset.get_simulations_sizes()
    cur = 0
    for s in sizes:
        yield cur, cur + int(s)
        cur += int(s)


def _to_symlog(y):
    return torch.sign(y) * torch.log1p(y.abs())


def _from_symlog(y_log):
    return torch.sign(y_log) * (torch.expm1(y_log.abs()))


def _arc_length_order_surf(x_surf):
    """Order surface-node indices by angle around their centroid.

    x_surf: (Ns, 2) numpy or torch.
    Returns LongTensor of length Ns: permutation of [0,Ns) that places nodes
    in (counter-clockwise) order around the airfoil.
    """
    if isinstance(x_surf, np.ndarray):
        c = x_surf.mean(axis=0)
        ang = np.arctan2(x_surf[:, 1] - c[1], x_surf[:, 0] - c[0])
        return torch.from_numpy(np.argsort(ang)).long()
    c = x_surf.mean(dim=0)
    ang = torch.atan2(x_surf[:, 1] - c[1], x_surf[:, 0] - c[0])
    return torch.argsort(ang)


def _pressure_drag_lift(p_surf, n_surf, x_surf):
    """Pressure-only drag/lift via mid-point integration along surface.

    p_surf: (Ns,) ground-truth surface pressure.
    n_surf: (Ns, 2) outward normals.
    x_surf: (Ns, 2) coordinates.
    Returns (drag, lift) scalars (numpy).
    Approximates ds_i by half the sum of distances to neighboring surface
    nodes after arc-length ordering.
    """
    if isinstance(p_surf, torch.Tensor):
        p_surf = p_surf.detach().cpu().numpy()
    if isinstance(n_surf, torch.Tensor):
        n_surf = n_surf.detach().cpu().numpy()
    if isinstance(x_surf, torch.Tensor):
        x_surf = x_surf.detach().cpu().numpy()
    # Sort surface nodes by angle around centroid
    c = x_surf.mean(axis=0)
    ang = np.arctan2(x_surf[:, 1] - c[1], x_surf[:, 0] - c[0])
    perm = np.argsort(ang)
    p_sorted = p_surf[perm]
    n_sorted = n_surf[perm]
    x_sorted = x_surf[perm]
    # Closed-curve arc lengths
    Ns = x_sorted.shape[0]
    next_idx = (np.arange(Ns) + 1) % Ns
    prev_idx = (np.arange(Ns) - 1) % Ns
    edge_next = np.linalg.norm(x_sorted[next_idx] - x_sorted, axis=1)
    edge_prev = np.linalg.norm(x_sorted - x_sorted[prev_idx], axis=1)
    ds = 0.5 * (edge_next + edge_prev)
    drag = float(np.sum(p_sorted * n_sorted[:, 0] * ds))
    lift = float(np.sum(p_sorted * n_sorted[:, 1] * ds))
    return drag, lift


def _gather_sim_tensors(dataset, sim_range, device, target=True,
                       compute_aux=False):
    s, e = sim_range
    data = dataset.data
    surface = dataset.extra_data["surface"][s:e].astype(bool)
    x_pos_np = np.stack([data["x-position"][s:e], data["y-position"][s:e]], axis=-1)
    n_surf_np = np.stack([data["x-normals"][s:e], data["y-normals"][s:e]], axis=-1)
    sdf_np = data["distance_function"][s:e]
    u_inf_np = np.array(
        [data["x-inlet_velocity"][s:s + 1][0], data["y-inlet_velocity"][s:s + 1][0]],
        dtype=np.float32,
    )
    nu_np = np.float32(1.5e-5)

    # Surface arc-length ordering (over the surface-node subset; map back to
    # the full-array indices afterwards).
    surf_full_idx = np.where(surface)[0]
    if surf_full_idx.size > 0:
        arc_perm_local = _arc_length_order_surf(x_pos_np[surf_full_idx])
        surf_arc_order_full = surf_full_idx[arc_perm_local.numpy()]
    else:
        surf_arc_order_full = np.array([], dtype=np.int64)

    aux = (np.float32(0.0), np.float32(0.0))
    if target and compute_aux:
        # Ground-truth aux drag/lift from the training-set raw pressure.
        p_gt = data[_TARGET_FIELDS[_PRESSURE_IDX]][s:e]
        if surf_full_idx.size > 0:
            d, l = _pressure_drag_lift(
                p_gt[surf_full_idx],
                n_surf_np[surf_full_idx],
                x_pos_np[surf_full_idx],
            )
            aux = (np.float32(d), np.float32(l))

    x_pos_t = torch.from_numpy(x_pos_np).float().to(device)
    n_surf_t = torch.from_numpy(n_surf_np).float().to(device)
    sdf_t = torch.from_numpy(sdf_np).float().to(device)
    u_inf_t = torch.from_numpy(u_inf_np).float().to(device)
    nu_t = torch.tensor(nu_np, dtype=torch.float32, device=device)
    is_surf_t = torch.from_numpy(surface).to(device)
    surf_arc_t = torch.from_numpy(surf_arc_order_full.astype(np.int64)).to(device)

    if target:
        y = np.stack([data[f][s:e] for f in _TARGET_FIELDS], axis=-1)
        y_t = torch.from_numpy(y).float().to(device)
        aux_t = torch.tensor([aux[0], aux[1]], dtype=torch.float32, device=device)
        return (x_pos_t, n_surf_t, sdf_t, u_inf_t, nu_t, is_surf_t, surf_arc_t,
                y_t, aux_t)
    return (x_pos_t, n_surf_t, sdf_t, u_inf_t, nu_t, is_surf_t, surf_arc_t,
            None, None)


def _fit_scalers(dataset):
    mu = np.zeros(4, dtype=np.float64)
    sigma = np.zeros(4, dtype=np.float64)
    for i, f in enumerate(_TARGET_FIELDS):
        d = dataset.data[f].astype(np.float64)
        if i in _SYMLOG_CHANNELS:
            d = np.sign(d) * np.log1p(np.abs(d))
        mu[i] = float(d.mean())
        sigma[i] = max(float(d.std()), 1e-8)
    return mu.astype(np.float32), sigma.astype(np.float32)


def _fit_aux_scalers(aux_list):
    """Compute mean/std of pre-computed (drag, lift) over training sims."""
    a = np.asarray(aux_list, dtype=np.float64)   # (Nsims, 2)
    mu = a.mean(axis=0)
    sigma = a.std(axis=0).clip(min=1e-8)
    return mu.astype(np.float32), sigma.astype(np.float32)


def _normalise_targets(y, mu, sigma):
    y2 = y.clone()
    for c in _SYMLOG_CHANNELS:
        y2[..., c] = _to_symlog(y[..., c])
    return (y2 - mu) / sigma


def _denormalise_predictions(pred, mu, sigma):
    out = pred * sigma + mu
    for c in _SYMLOG_CHANNELS:
        out[..., c] = _from_symlog(out[..., c])
    return out


class DnetSimulator:
    def __init__(self, benchmark=None, **kwargs):
        self.name = kwargs.get("name", "dnet")
        self.device = kwargs.get("device", "cuda")
        self.hidden = int(kwargs.get("hidden", 256))
        self.n_heads = int(kwargs.get("n_heads", 4))
        self.ffn_ratio = int(kwargs.get("ffn_ratio", 2))
        self.m_summary = int(kwargs.get("m_summary", 64))
        self.n_self_summary = int(kwargs.get("n_self_summary", 2))
        self.head_hidden = int(kwargs.get("head_hidden", 192))
        self.n_decoder_layers = int(kwargs.get("n_decoder_layers", 1))
        self.surface_dim = int(kwargs.get("surface_dim", 192))
        self.n_surface_layers = int(kwargs.get("n_surface_layers", 3))
        self.aux_hidden = int(kwargs.get("aux_hidden", 128))
        self.encode_subsample_v = int(kwargs.get("encode_subsample_v", 16384))
        self.lambda_aux = float(kwargs.get("lambda_aux", 0.1))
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

        self._mu_y = None
        self._sigma_y = None
        self._mu_a = None
        self._sigma_a = None
        self._predictions = {}

        self.model = DnetModel(
            hidden=self.hidden,
            n_heads=self.n_heads,
            ffn_ratio=self.ffn_ratio,
            m_summary=self.m_summary,
            n_self_summary=self.n_self_summary,
            head_hidden=self.head_hidden,
            n_decoder_layers=self.n_decoder_layers,
            surface_dim=self.surface_dim,
            n_surface_layers=self.n_surface_layers,
            num_fields=self.num_fields,
            pressure_field_idx=_PRESSURE_IDX,
            encode_subsample_v=self.encode_subsample_v,
            aux_hidden=self.aux_hidden,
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
        aux_list = []
        for r in sim_ranges:
            t = _gather_sim_tensors(dataset, r, self.device, target=True,
                                    compute_aux=True)
            cached_sims.append(t)
            aux_list.append(t[8].cpu().numpy().tolist())   # (drag, lift)
        mu_a_np, sig_a_np = _fit_aux_scalers(aux_list)
        self._mu_a = mu_a_np
        self._sigma_a = sig_a_np
        mu_a = torch.from_numpy(mu_a_np).to(self.device)
        sigma_a = torch.from_numpy(sig_a_np).to(self.device)

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"[dnet] training: {nsims} sims, {self.nb_epochs} epochs, "
              f"sub={self.subsampling}, params={n_params:,}, "
              f"H={self.hidden}, M={self.m_summary}, lambda_aux={self.lambda_aux}, "
              f"bf16={self.use_bf16}", flush=True)
        print(f"[dnet] mu_y={mu_np}, sigma_y={sig_np}", flush=True)
        print(f"[dnet] mu_aux={mu_a_np}, sigma_aux={sig_a_np}", flush=True)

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
                t = cached_sims[sim_idx]
                x_pos, n_surf, sdf, u_inf, nu, is_surf, surf_arc, y, aux = t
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
                aux_norm = (aux - mu_a) / sigma_a   # (2,)

                opt.zero_grad(set_to_none=True)
                if self.use_bf16:
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        pred, dl = self.model(x_pos, n_surf, is_surf, sdf, u_inf, nu,
                                              query_idx=q_idx,
                                              surf_arc_order=surf_arc)
                    pred = pred.float()
                    dl = dl.float()
                else:
                    pred, dl = self.model(x_pos, n_surf, is_surf, sdf, u_inf, nu,
                                          query_idx=q_idx,
                                          surf_arc_order=surf_arc)
                node_loss = ((pred - y_q) ** 2).mean()
                aux_loss = ((dl - aux_norm) ** 2).mean()
                loss = node_loss + self.lambda_aux * aux_loss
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
                print(f"[dnet] epoch {epoch + 1}/{self.nb_epochs} loss={ep_loss:.5f} "
                      f"best={best_loss:.5f}@{best_epoch} elapsed={el:.0f}s "
                      f"({el/(epoch+1):.1f}s/ep)", flush=True)

            if running_best < float("inf") and ep_loss > self.abort_factor * running_best:
                consecutive_overshoot += 1
                if consecutive_overshoot >= self.abort_window:
                    print(f"[dnet] ABORT", flush=True)
                    break
            else:
                consecutive_overshoot = 0

        if self.ckpt_path is not None:
            self._save_ckpt(self.nb_epochs, loss_hist, fname="ckpt_last.pt",
                            best_loss=best_loss, best_epoch=best_epoch)
        best = Path(self.ckpt_path) / "ckpt_best.pt" if self.ckpt_path else None
        if best is not None and best.exists():
            self.load(str(best))
            print(f"[dnet] loaded best ckpt at epoch {best_epoch} loss={best_loss:.5f}",
                  flush=True)
        if self.ckpt_path is not None and best is not None and best.exists():
            torch.save({
                "model": self.model.state_dict(),
                "mu_y": self._mu_y, "sigma_y": self._sigma_y,
                "mu_a": self._mu_a, "sigma_a": self._sigma_a,
                "epoch": best_epoch, "loss_hist": loss_hist,
                "best_loss": best_loss,
            }, Path(self.ckpt_path) / "ckpt.pt")
        print(f"[dnet] training done. final={loss_hist[-1]:.5f} best={best_loss:.5f}@{best_epoch}",
              flush=True)

    def _save_ckpt(self, epoch, loss_hist, fname, best_loss, best_epoch):
        path = Path(self.ckpt_path) / fname
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": self.model.state_dict(),
            "mu_y": self._mu_y, "sigma_y": self._sigma_y,
            "mu_a": self._mu_a, "sigma_a": self._sigma_a,
            "epoch": epoch, "loss_hist": loss_hist,
            "best_loss": best_loss, "best_epoch": best_epoch,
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
        prev_sub = self.model.encode_subsample_v
        self.model.encode_subsample_v = -1
        try:
            for s, e in sim_ranges:
                t = _gather_sim_tensors(dataset, (s, e), self.device,
                                       target=False, compute_aux=False)
                x_pos, n_surf, sdf, u_inf, nu, is_surf, surf_arc, _, _ = t
                N = x_pos.shape[0]
                preds = torch.empty(N, self.num_fields, device=self.device,
                                    dtype=torch.float32)
                if self.use_bf16:
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        z, h_all = self.model.encode_summary(
                            x_pos, n_surf, is_surf, sdf, u_inf, nu)
                        # Surface refinement: compute once per sim.
                        surf_delta = (
                            self.model.surface_refine(h_all[surf_arc])
                            if surf_arc.numel() > 0 else None)
                else:
                    z, h_all = self.model.encode_summary(
                        x_pos, n_surf, is_surf, sdf, u_inf, nu)
                    surf_delta = (
                        self.model.surface_refine(h_all[surf_arc])
                        if surf_arc.numel() > 0 else None)
                # Build arc-position lookup
                arc_pos = torch.empty(N, device=self.device, dtype=torch.long)
                arc_pos.fill_(-1)
                if surf_arc.numel() > 0:
                    arc_pos[surf_arc] = torch.arange(surf_arc.numel(),
                                                     device=self.device)
                for cs in range(0, N, self.eval_chunk_size):
                    ce = min(cs + self.eval_chunk_size, N)
                    q_idx = torch.arange(cs, ce, device=self.device)
                    h_q = h_all[q_idx]
                    if self.use_bf16:
                        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                            pred = self.model.decode_fields_at(z, h_q)
                        pred = pred.float()
                    else:
                        pred = self.model.decode_fields_at(z, h_q)
                    if surf_delta is not None:
                        q_arc_pos = arc_pos[q_idx]
                        mask = (q_arc_pos >= 0)
                        if mask.any():
                            add = torch.zeros(q_idx.shape[0], device=self.device,
                                              dtype=pred.dtype)
                            add[mask] = surf_delta[q_arc_pos[mask]].squeeze(-1).float()
                            pred[..., _PRESSURE_IDX] = pred[..., _PRESSURE_IDX] + add
                    preds[cs:ce] = pred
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
        self._mu_a = ckpt.get("mu_a", None)
        self._sigma_a = ckpt.get("sigma_a", None)

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ProbeConfig


@dataclass
class SpectralSketch:

    module_names: List[str]
    eigenvalues: np.ndarray
    bulk_scale: np.ndarray
    omega: np.ndarray
    capacity: np.ndarray
    energy: np.ndarray
    rho: float
    pilot_norm: Optional[np.ndarray] = None
    ref_mean: Optional[np.ndarray] = None
    ref_energy: Optional[np.ndarray] = None
    ref_consistency: Optional[np.ndarray] = None
    step: int = 0
    discarded_energy_fraction: float = 0.0

    @property
    def saturation(self) -> np.ndarray:
        return self.energy / (self.energy + np.maximum(self.capacity, 1e-30))

    @property
    def effective_capacity(self) -> np.ndarray:
        return self.omega * (1.0 - self.saturation)


def _extract_layer_index(name: str) -> Optional[int]:
    m = re.search(r"(?:layers|blocks|h)\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def _spectral_elbow_value(eigvals: np.ndarray, energy_frac: float = 0.945) -> float:
    vals = np.clip(np.asarray(eigvals, dtype=np.float64), 0.0, None)
    vals = np.sort(vals)[::-1]
    total = vals.sum()
    if total <= 0.0 or len(vals) == 0:
        return 1.0
    cum = np.cumsum(vals) / total
    idx = int(np.searchsorted(cum, energy_frac))
    idx = max(0, min(idx, len(vals) - 1))
    return float(max(vals[idx], 1e-30))


class SpectralProbe:

    def __init__(
        self,
        model: nn.Module,
        config: Optional[ProbeConfig] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.cfg = config or ProbeConfig()
        self.device = device or next(model.parameters()).device
        self.compute_dtype = (
            torch.bfloat16
            if self.cfg.dtype == "bf16" and self.device.type == "cuda"
            else torch.float32
        )

        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self.module_names: List[str] = []
        self._modules: Dict[str, nn.Linear] = {}

        self._factors: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._basis: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._mode: str = "idle"
        self._ema_step_started: bool = False
        self._logical_batch_size: int = 1
        self._proj_cache: Dict[str, torch.Tensor] = {}
        self._corr_sums: Dict[str, torch.Tensor] = {}
        self._token_act_cache: Dict[str, torch.Tensor] = {}

        self.lam: Optional[torch.Tensor] = None
        self.bulk: Optional[torch.Tensor] = None
        self.omega: Optional[torch.Tensor] = None
        self.rho: float = 1.0
        self.capacity: Optional[torch.Tensor] = None
        self.energy: Optional[torch.Tensor] = None

        self.pilot_norm: Optional[torch.Tensor] = None
        self.ref_mean: Optional[torch.Tensor] = None
        self.ref_energy: Optional[torch.Tensor] = None
        self.ref_consistency: Optional[torch.Tensor] = None

        self._old_basis_snapshot: Optional[
            Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
        ] = None
        self._step: int = 0
        self.last_discarded_fraction: float = 0.0

        self._attach_hooks()

    def _attach_hooks(self) -> None:
        patterns = tuple(self.cfg.module_patterns)
        for name, mod in self.model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            leaf = name.split(".")[-1]
            if not any(leaf == p or p in name for p in patterns):
                continue
            if "lm_head" in name or "embed" in name or "wte" in name or "wpe" in name:
                continue
            layer_idx = _extract_layer_index(name)
            if layer_idx is not None and (layer_idx % self.cfg.layer_stride != 0):
                continue
            self._modules[name] = mod
            self.module_names.append(name)
            self.handles.append(mod.register_forward_hook(self._make_hook(name)))
        self.module_names.sort()
        if not self.handles:
            raise ValueError(
                f"SpectralProbe found 0 matching nn.Linear modules for patterns={patterns}"
            )

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self._proj_cache.clear()
        self._corr_sums.clear()
        self._token_act_cache.clear()

    def __enter__(self) -> "SpectralProbe":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _update_factor(self, key: Tuple[str, int], tensor: torch.Tensor) -> None:
        flat = tensor.detach().reshape(-1, tensor.shape[-1]).float()
        nonzero_mask = flat.abs().sum(dim=-1) > 0
        if nonzero_mask.any():
            flat = flat[nonzero_mask]
        n_tok = max(1, flat.shape[0])
        width = flat.shape[1]
        if key not in self._factors:
            sketch_dim = min(width, self.cfg.nystrom_dim)
            gen = torch.Generator(device=flat.device)
            gen.manual_seed(self.cfg.seed + (hash(key) & 0x7FFFFFFF))
            omega = torch.randn(width, sketch_dim, device=flat.device, generator=gen) / math.sqrt(
                sketch_dim
            )
            self._factors[key] = (omega, torch.zeros_like(omega))
        omega, y = self._factors[key]
        beta = self.cfg.ema_beta if not self._ema_step_started else 1.0
        alpha = (1.0 - self.cfg.ema_beta) / float(n_tok * self._logical_batch_size)
        y.addmm_(flat.T, flat @ omega, beta=beta, alpha=alpha)

    def _make_hook(self, name: str):
        def forward_hook(layer: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
            if self._mode == "idle":
                return
            a = inp[0].detach()
            if self._mode == "token_act":
                if name in self._basis:
                    U_A, _, idx_a, _ = self._basis[name]
                    with torch.no_grad():
                        proj_a = (a.to(dtype=self.compute_dtype) @ U_A).float()
                        self._token_act_cache[name] = proj_a[:, :, idx_a].detach().cpu()
                return
            if not out.requires_grad:
                return

            def backward_hook(grad_out: torch.Tensor):
                with torch.no_grad(), torch.amp.autocast(
                    device_type=self.device.type, enabled=False
                ):
                    d = grad_out.detach()
                    if self._mode in ("cov", "train"):
                        d_cov = d.float() * self._logical_batch_size if self._mode == "train" else d
                        self._update_factor((name, 0), a)
                        self._update_factor((name, 1), d_cov)
                    if self._mode == "cov":
                        return
                    U_A, U_S, idx_a, idx_s = self._basis[name]
                    x = (a.to(dtype=self.compute_dtype) @ U_A).float()
                    y = (d.to(dtype=self.compute_dtype) @ U_S).float()
                    g_proj = torch.bmm(x.transpose(1, 2), y)
                    if self._mode == "correct":
                        self._corr_sums[name].add_(g_proj.square().sum(dim=0))
                    elif self._mode in ("project", "train"):
                        self._proj_cache[name] = g_proj[:, idx_a, idx_s]

            out.register_hook(backward_hook)

        return forward_hook

    def _compute_loss_and_backward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        backward: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        emb = self.model.get_input_embeddings()(input_ids).detach()
        if backward:
            emb.requires_grad_(True)

        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.compute_dtype,
            enabled=(self.compute_dtype == torch.bfloat16),
        ):
            out = self.model(inputs_embeds=emb, attention_mask=attention_mask, use_cache=False)
            logits = out.logits

        shift_logits = logits[:, :-1, :].contiguous().float()
        if labels is None:
            shift_labels = input_ids[:, 1:].contiguous().clone()
            if attention_mask is not None:
                shift_mask = attention_mask[:, 1:].contiguous()
                shift_labels[shift_mask == 0] = -100
        else:
            shift_labels = labels[:, 1:].to(self.device).contiguous()

        tok_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(shift_labels.shape)

        valid_mask = (shift_labels != -100).float()
        tok_counts = valid_mask.sum(dim=1).clamp_min(1.0)
        per_ex_loss = tok_loss.sum(dim=1) / tok_counts

        if backward:
            per_ex_loss.sum().backward()

        return per_ex_loss.detach(), tok_counts.detach()

    def _extract_factor_eigenvectors(self, key: Tuple[str, int]) -> torch.Tensor:
        omega, y = self._factors[key]
        scale = y.abs().amax().clamp_min(1e-30)
        y_scaled = (y / scale).double()
        omega_d = omega.double()

        G = omega_d.T @ y_scaled
        G = 0.5 * (G + G.T)
        g_diag_scale = max(float(G.diagonal().abs().max().item()), 1e-12)
        G = G + (1e-6 * g_diag_scale) * torch.eye(G.shape[0], device=G.device, dtype=G.dtype)
        try:
            eig_g, vec_g = torch.linalg.eigh(G)
        except torch.linalg.LinAlgError:
            eig_g_c, vec_g_c = torch.linalg.eigh(G.cpu())
            eig_g, vec_g = eig_g_c.to(G.device), vec_g_c.to(G.device)
        eig_floor = max(float(eig_g[-1]) * 1e-6, 1e-12)
        eig_g_clamped = eig_g.clamp_min(eig_floor)
        Z = y_scaled @ (vec_g * eig_g_clamped.rsqrt())

        ZTZ = Z.T @ Z
        ZTZ = 0.5 * (ZTZ + ZTZ.T)
        z_diag_scale = max(float(ZTZ.diagonal().abs().max().item()), 1e-12)
        ZTZ = ZTZ + (1e-8 * z_diag_scale) * torch.eye(ZTZ.shape[0], device=ZTZ.device, dtype=ZTZ.dtype)
        try:
            l, B = torch.linalg.eigh(ZTZ)
        except torch.linalg.LinAlgError:
            l_c, B_c = torch.linalg.eigh(ZTZ.cpu())
            l, B = l_c.to(ZTZ.device), B_c.to(ZTZ.device)
        r = min(self.cfg.factor_rank, l.numel())
        l_top = l.flip(0)[:r]
        B_top = B.flip(1)[:, :r]
        l_floor = max(float(l_top[0]) * 1e-12, 1e-18)
        U = (Z @ B_top) * l_top.clamp_min(l_floor).rsqrt()
        U, _ = torch.linalg.qr(U, mode="reduced")
        return U.to(dtype=self.compute_dtype)

    def fit_basis(
        self,
        pilot_input_ids: torch.Tensor,
        pilot_attention_mask: Optional[torch.Tensor] = None,
        pilot_labels: Optional[torch.Tensor] = None,
        ref_input_ids: Optional[torch.Tensor] = None,
        ref_attention_mask: Optional[torch.Tensor] = None,
        ref_labels: Optional[torch.Tensor] = None,
        reset_factors: bool = True,
    ) -> SpectralSketch:
        was_training = self.model.training
        prev_req_grad = [p.requires_grad for p in self.model.parameters()]
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        if reset_factors:
            self._factors.clear()

        n_pilot = len(pilot_input_ids)
        bs = self.cfg.scan_batch_size
        split_pt = max(1, n_pilot // 2) if n_pilot >= 16 else n_pilot
        cov_slice = slice(0, split_pt)
        corr_slice = slice(split_pt, n_pilot) if n_pilot >= 16 else slice(0, n_pilot)

        self._mode = "cov"
        self._logical_batch_size = 1
        for start in range(cov_slice.start, cov_slice.stop, bs):
            end = min(start + bs, cov_slice.stop)
            self._ema_step_started = False
            am = pilot_attention_mask[start:end] if pilot_attention_mask is not None else None
            lb = pilot_labels[start:end] if pilot_labels is not None else None
            self._compute_loss_and_backward(pilot_input_ids[start:end], am, lb, backward=True)

        prev_basis = dict(self._basis) if self._basis else None
        prev_energy = self.energy.clone() if self.energy is not None else None

        self._corr_sums = {}
        for name in self.module_names:
            U_A = self._extract_factor_eigenvectors((name, 0))
            U_S = self._extract_factor_eigenvectors((name, 1))
            self._basis[name] = (U_A, U_S, None, None)
            self._corr_sums[name] = torch.zeros(
                U_A.shape[1], U_S.shape[1], device=self.device, dtype=torch.float32
            )

        self._mode = "correct"
        n_corr = corr_slice.stop - corr_slice.start
        for start in range(corr_slice.start, corr_slice.stop, bs):
            end = min(start + bs, corr_slice.stop)
            am = pilot_attention_mask[start:end] if pilot_attention_mask is not None else None
            lb = pilot_labels[start:end] if pilot_labels is not None else None
            self._compute_loss_and_backward(pilot_input_ids[start:end], am, lb, backward=True)

        k = self.cfg.rank_per_layer
        lam_list, bulk_list, omega_list = [], [], []
        for name in self.module_names:
            grid = self._corr_sums[name] / float(max(1, n_corr))
            flat_lam = grid.flatten()
            k_eff = min(k, flat_lam.numel())
            sorted_lam, order = torch.sort(flat_lam, descending=True)
            top_lam = sorted_lam[:k_eff].clamp_min(1e-30)
            if k_eff < k:
                pad_len = k - k_eff
                top_lam = F.pad(top_lam, (0, pad_len), value=1e-30)
                top_idx = F.pad(order[:k_eff], (0, pad_len), value=int(order[0]))
            else:
                top_idx = order[:k]

            r_s = grid.shape[1]
            idx_a = top_idx // r_s
            idx_s = top_idx % r_s
            U_A, U_S, _, _ = self._basis[name]
            self._basis[name] = (U_A, U_S, idx_a, idx_s)

            tail = sorted_lam[k_eff:] if flat_lam.numel() > k_eff else sorted_lam
            bulk_val = tail.median().clamp_min(1e-30)

            w_bulk = top_lam / (top_lam + bulk_val)

            if self.cfg.stiff_alpha > 0.0:
                elbow_val = _spectral_elbow_value(
                    sorted_lam.detach().cpu().numpy(), self.cfg.stiff_elbow_energy
                )
                w_stiff = 1.0 / (1.0 + self.cfg.stiff_alpha * (top_lam / elbow_val))
                w = w_bulk * w_stiff
            else:
                w = w_bulk

            lam_list.append(top_lam)
            bulk_list.append(bulk_val)
            omega_list.append(w)

        self._corr_sums.clear()
        self.lam = torch.stack(lam_list, dim=0)
        self.bulk = torch.stack(bulk_list, dim=0)
        self.omega = torch.stack(omega_list, dim=0)

        if prev_basis is not None and prev_energy is not None:
            self.energy, self.last_discarded_fraction = self._reproject_energy(
                prev_basis, prev_energy
            )
            self.capacity = (self.rho * self.lam).clamp_min(1e-30)
        else:
            pilot_proj, _, _ = self.project_dataset(
                pilot_input_ids, pilot_attention_mask, pilot_labels
            )
            p_norms = np.sqrt(np.sum(pilot_proj.astype(np.float64) ** 2, axis=-1) + 1e-12)
            tau_m = np.maximum(np.median(p_norms, axis=0), 1e-6).astype(np.float32)
            self.pilot_norm = torch.from_numpy(tau_m).to(self.device, dtype=torch.float32)

            pilot_q = self._projections_to_energy(pilot_proj)
            init_e = torch.from_numpy(pilot_q.sum(axis=0)).to(self.device, dtype=torch.float32)
            ratio = (init_e.double() / self.lam.double().clamp_min(1e-30)).median().item()
            target_s = min(max(self.cfg.pilot_target_saturation, 0.05), 0.95)
            self.rho = max(ratio * (1.0 - target_s) / target_s, 1e-12)
            self.capacity = (self.rho * self.lam).clamp_min(1e-30)
            self.energy = init_e

        if ref_input_ids is not None and len(ref_input_ids) > 0:
            self.set_reference(ref_input_ids, ref_attention_mask, ref_labels)

        self._mode = "idle"
        for p, rg in zip(self.model.parameters(), prev_req_grad):
            p.requires_grad_(rg)
        self.model.train(was_training)
        return self.snapshot()

    def _reproject_energy(
        self,
        old_basis: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        old_energy: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        new_e_list = []
        total_old = 0.0
        total_retained = 0.0
        for m_idx, name in enumerate(self.module_names):
            U_A_old, U_S_old, ia_old, is_old = old_basis[name]
            U_A_new, U_S_new, ia_new, is_new = self._basis[name]
            va_old = U_A_old[:, ia_old].float()
            vs_old = U_S_old[:, is_old].float()
            va_new = U_A_new[:, ia_new].float()
            vs_new = U_S_new[:, is_new].float()
            ov_a = va_new.T @ va_old
            ov_s = vs_new.T @ vs_old
            ov_sq = (ov_a * ov_s).square()
            e_old_m = old_energy[m_idx].float()
            e_new_m = ov_sq @ e_old_m
            new_e_list.append(e_new_m)
            total_old += float(e_old_m.sum().item())
            total_retained += float(e_new_m.sum().item())
        discarded = max(0.0, 1.0 - (total_retained / max(total_old, 1e-30)))
        return torch.stack(new_e_list, dim=0), discarded

    def _normalize_signed_projections(self, proj: np.ndarray) -> np.ndarray:
        if not self.cfg.normalize_projections:
            return proj
        p = proj.astype(np.float64, copy=False)
        norms_sq = np.sum(p * p, axis=-1, keepdims=True)
        if self.pilot_norm is not None:
            tau = self.pilot_norm.detach().cpu().numpy().astype(np.float64)[None, :, None]
        else:
            tau = np.maximum(np.median(np.sqrt(norms_sq + 1e-12), axis=0, keepdims=True), 1e-6)
        return (p / np.sqrt(tau * tau + norms_sq + 1e-12)).astype(np.float32)

    def _projections_to_energy(self, proj: np.ndarray) -> np.ndarray:
        p_hat = self._normalize_signed_projections(proj)
        if not self.cfg.use_signed_alignment or self.ref_mean is None:
            return p_hat * p_hat

        mu = self.ref_mean.detach().cpu().numpy()[None, :, :]
        kappa = self.ref_consistency.detach().cpu().numpy()[None, :, :]
        sign_mu = np.where(mu >= 0.0, 1.0, -1.0)
        aligned_pos = np.maximum(0.0, p_hat * sign_mu)
        return kappa * (aligned_pos * aligned_pos) + (1.0 - kappa) * (p_hat * p_hat)

    def set_reference(
        self,
        ref_input_ids: torch.Tensor,
        ref_attention_mask: Optional[torch.Tensor] = None,
        ref_labels: Optional[torch.Tensor] = None,
    ) -> None:
        proj, _, _ = self.project_dataset(ref_input_ids, ref_attention_mask, ref_labels)
        p_hat = self._normalize_signed_projections(proj)
        mu = p_hat.mean(axis=0)
        e_ref = (p_hat * p_hat).mean(axis=0)
        kappa = np.clip((mu * mu) / (e_ref + 1e-12), 0.0, 1.0)

        self.ref_mean = torch.from_numpy(mu).to(self.device, dtype=torch.float32)
        self.ref_energy = torch.from_numpy(e_ref).to(self.device, dtype=torch.float32)
        self.ref_consistency = torch.from_numpy(kappa).to(self.device, dtype=torch.float32)

    def project_dataset(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._basis:
            raise RuntimeError("Call fit_basis() before project_dataset().")

        was_training = self.model.training
        prev_req_grad = [p.requires_grad for p in self.model.parameters()]
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        bs = batch_size or self.cfg.scan_batch_size
        self._mode = "project"
        all_proj, all_loss, all_toks = [], [], []
        n = len(input_ids)
        for start in range(0, n, bs):
            end = min(start + bs, n)
            self._proj_cache.clear()
            am = attention_mask[start:end] if attention_mask is not None else None
            lb = labels[start:end] if labels is not None else None
            losses, toks = self._compute_loss_and_backward(
                input_ids[start:end], am, lb, backward=True
            )
            batch_proj = torch.stack([self._proj_cache[m] for m in self.module_names], dim=1)
            all_proj.append(batch_proj.detach().cpu().numpy().astype(np.float32))
            all_loss.append(losses.detach().cpu().numpy().astype(np.float32))
            all_toks.append(toks.detach().cpu().numpy().astype(np.float32))
        self._proj_cache.clear()
        self._mode = "idle"

        for p, rg in zip(self.model.parameters(), prev_req_grad):
            p.requires_grad_(rg)
        self.model.train(was_training)

        return (
            np.concatenate(all_proj, axis=0),
            np.concatenate(all_loss, axis=0),
            np.concatenate(all_toks, axis=0),
        )

    def token_activations_for_direction(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        module_idx: int,
        dir_idx: int,
    ) -> np.ndarray:
        target_name = self.module_names[module_idx]
        was_training = self.model.training
        self.model.eval()
        self._mode = "token_act"
        self._token_act_cache.clear()
        with torch.no_grad():
            ids_dev = input_ids.to(self.device)
            am_dev = attention_mask.to(self.device) if attention_mask is not None else None
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.compute_dtype,
                enabled=(self.compute_dtype == torch.bfloat16),
            ):
                _ = self.model(input_ids=ids_dev, attention_mask=am_dev, use_cache=False)
        acts = self._token_act_cache[target_name][:, :, dir_idx].abs().numpy()
        self._token_act_cache.clear()
        self._mode = "idle"
        self.model.train(was_training)
        return acts

    def begin_train_step(self, logical_batch_size: int) -> None:
        self._mode = "train"
        self._logical_batch_size = max(1, logical_batch_size)
        self._ema_step_started = False
        self._proj_cache.clear()

    def finish_train_microbatch(self) -> None:
        if self._mode != "train" or not self._proj_cache:
            return
        self._ema_step_started = True
        batch_proj = torch.stack([self._proj_cache[m] for m in self.module_names], dim=1)
        q_np = self._projections_to_energy(batch_proj.detach().cpu().numpy())
        q_sum = torch.from_numpy(q_np.sum(axis=0)).to(self.device, dtype=torch.float32)
        if self.energy is not None:
            self.energy.add_(q_sum)
        self._proj_cache.clear()

    def end_train_step(self) -> None:
        self._mode = "idle"
        self._step += 1

    @torch.no_grad()
    def project_weight_deltas(self, prev_weights: Dict[str, torch.Tensor]) -> np.ndarray:
        if not self._basis:
            raise RuntimeError("Call fit_basis() before project_weight_deltas().")
        coords = []
        for name in self.module_names:
            mod = self._modules[name]
            U_A, U_S, idx_a, idx_s = self._basis[name]
            dw = (mod.weight.detach() - prev_weights[name].to(self.device, dtype=mod.weight.dtype)).float()
            grid = U_S.float().T @ dw @ U_A.float()
            coords.append(grid[idx_s, idx_a].detach().cpu().numpy().astype(np.float32))
        return np.stack(coords, axis=0)

    def snapshot(self) -> SpectralSketch:
        return SpectralSketch(
            module_names=list(self.module_names),
            eigenvalues=self.lam.detach().cpu().numpy().copy(),
            bulk_scale=self.bulk.detach().cpu().numpy().copy(),
            omega=self.omega.detach().cpu().numpy().copy(),
            capacity=self.capacity.detach().cpu().numpy().copy(),
            energy=self.energy.detach().cpu().numpy().copy(),
            rho=float(self.rho),
            pilot_norm=(
                self.pilot_norm.detach().cpu().numpy().copy()
                if self.pilot_norm is not None
                else None
            ),
            ref_mean=(
                self.ref_mean.detach().cpu().numpy().copy() if self.ref_mean is not None else None
            ),
            ref_energy=(
                self.ref_energy.detach().cpu().numpy().copy()
                if self.ref_energy is not None
                else None
            ),
            ref_consistency=(
                self.ref_consistency.detach().cpu().numpy().copy()
                if self.ref_consistency is not None
                else None
            ),
            step=self._step,
            discarded_energy_fraction=float(self.last_discarded_fraction),
        )

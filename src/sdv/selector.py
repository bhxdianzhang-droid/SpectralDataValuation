from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .config import SelectionConfig
from .probe import SpectralSketch


@dataclass
class SelectionResult:
    method: str
    selected_indices: List[int]
    initial_scores: np.ndarray
    selected_marginal_gains: List[float]
    final_energy: np.ndarray
    final_saturation: np.ndarray
    utility_curve: List[float]
    head_coverage_curve: List[float]


def unit_layer_normalize(signed_proj: np.ndarray) -> np.ndarray:
    p = signed_proj.astype(np.float64, copy=False)
    norms = np.sqrt(np.sum(p * p, axis=-1, keepdims=True) + 1e-12)
    return p / norms


def compute_constructive_energy(
    signed_proj: np.ndarray,
    sketch: SpectralSketch,
    normalize_projections: bool = True,
    use_signed_alignment: bool = True,
    token_counts: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if normalize_projections:
        p_hat = unit_layer_normalize(signed_proj)
    else:
        p_hat = signed_proj.astype(np.float64, copy=False)

    omega = sketch.omega.astype(np.float64).copy()

    if use_signed_alignment and sketch.ref_mean is not None and sketch.ref_consistency is not None:
        mu = sketch.ref_mean.astype(np.float64)[None, :, :]
        kappa = sketch.ref_consistency.astype(np.float64)[None, :, :]
        e_ref = sketch.ref_energy.astype(np.float64)
        sign_mu = np.where(mu >= 0.0, 1.0, -1.0)
        aligned_pos = np.maximum(0.0, p_hat * sign_mu)
        q = kappa * (aligned_pos * aligned_pos) + (1.0 - kappa) * (p_hat * p_hat)
        ref_scale = float(np.median(e_ref)) + 1e-12
        ref_weight = (e_ref / (ref_scale + e_ref)) * (0.25 + 0.75 * sketch.ref_consistency.astype(np.float64))
        omega = omega * ref_weight

        N = p_hat.shape[0]
        w_flat = omega.reshape(-1)
        p_flat = p_hat.reshape(N, -1)
        mu_flat = sketch.ref_mean.astype(np.float64).reshape(-1)
        p_norm = np.sqrt(np.sum((p_flat * p_flat) * w_flat[None, :], axis=1) + 1e-12)
        mu_norm = float(np.sqrt(np.sum((mu_flat * mu_flat) * w_flat) + 1e-12))
        cos_align = (p_flat @ (w_flat * mu_flat)) / (p_norm * mu_norm)
        align_w = np.maximum(0.0, cos_align) ** 2
        q = q * align_w[:, None, None]
    else:
        q = p_hat * p_hat

    if normalize_projections and token_counts is not None:
        len_scale = np.clip(token_counts.astype(np.float64), 1.0, 384.0) / 256.0
        q = q * len_scale[:, None, None]

    N = q.shape[0]
    return q.reshape(N, -1), omega.reshape(-1)


def compute_learnability_gate(
    losses: np.ndarray,
    z_low: float = -2.0,
    z_high: float = 2.0,
    enabled: bool = True,
) -> np.ndarray:
    if not enabled or len(losses) < 8:
        return np.ones(len(losses), dtype=np.float64)
    med = float(np.median(losses))
    mad = float(np.median(np.abs(losses - med))) * 1.4826 + 1e-6
    z = (losses.astype(np.float64) - med) / mad
    excess = np.maximum(0.0, z - z_high) + np.maximum(0.0, z_low - z)
    return np.exp(-0.5 * (excess * excess))


class SDVSelector:
    def __init__(self, config: Optional[SelectionConfig] = None) -> None:
        self.cfg = config or SelectionConfig()

    def score_candidates(
        self,
        signed_proj: np.ndarray,
        losses: np.ndarray,
        token_counts: np.ndarray,
        sketch: SpectralSketch,
        normalize_projections: bool = True,
        use_signed_alignment: bool = True,
    ) -> Dict[str, np.ndarray]:
        Q, w_base = compute_constructive_energy(
            signed_proj,
            sketch,
            normalize_projections=normalize_projections,
            use_signed_alignment=use_signed_alignment,
            token_counts=token_counts,
        )
        w = w_base if self.cfg.use_eigenvalue_weighting else np.ones_like(w_base)
        c = np.maximum(sketch.capacity.reshape(-1).astype(np.float64), 1e-30) * self.cfg.rho_scale
        e = sketch.energy.reshape(-1).astype(np.float64)
        gate = compute_learnability_gate(
            losses,
            z_low=self.cfg.loss_z_low,
            z_high=self.cfg.loss_z_high,
            enabled=self.cfg.use_learnability_gate,
        )

        if self.cfg.use_saturation:
            rem = c / (c + e)
        else:
            rem = np.ones_like(c)

        first_order = (Q @ (w * rem)) * gate
        if self.cfg.use_saturation:
            denom = c + e
            exact = np.empty(len(Q), dtype=np.float64)
            cw = c * w
            for start in range(0, len(Q), 2048):
                end = min(start + 2048, len(Q))
                exact[start:end] = np.log1p(Q[start:end] / denom[None, :]) @ cw
            exact = exact * gate
        else:
            exact = first_order.copy()

        energy_only = (Q @ w) * gate

        return {
            "first_order_price": first_order,
            "exact_marginal": exact,
            "energy_only": energy_only,
            "learnability_gate": gate,
        }

    def select(
        self,
        signed_proj: np.ndarray,
        losses: np.ndarray,
        token_counts: np.ndarray,
        sketch: SpectralSketch,
        k_select: int,
        eligible_mask: Optional[np.ndarray] = None,
        normalize_projections: bool = True,
        use_signed_alignment: bool = True,
        device: Optional[torch.device] = None,
        method_name: str = "sdv",
    ) -> SelectionResult:
        N = len(signed_proj)
        if k_select <= 0 or k_select > N:
            raise ValueError(f"k_select={k_select} must be in [1, {N}]")

        Q_np, w_base = compute_constructive_energy(
            signed_proj,
            sketch,
            normalize_projections=normalize_projections,
            use_signed_alignment=use_signed_alignment,
            token_counts=token_counts,
        )
        w_np = w_base if self.cfg.use_eigenvalue_weighting else np.ones_like(w_base)
        c_np = (
            np.maximum(sketch.capacity.reshape(-1).astype(np.float64), 1e-30) * self.cfg.rho_scale
        )
        e_np = sketch.energy.reshape(-1).astype(np.float64).copy()
        gate_np = compute_learnability_gate(
            losses,
            z_low=self.cfg.loss_z_low,
            z_high=self.cfg.loss_z_high,
            enabled=self.cfg.use_learnability_gate,
        )
        Q_np = Q_np * gate_np[:, None]
        scale_np = np.ones(N, dtype=np.float64)

        mean_q_per_dir = np.maximum(Q_np.mean(axis=0), 1e-12)
        if normalize_projections:
            lam_flat = np.maximum(sketch.eigenvalues.reshape(-1).astype(np.float64), 1e-30)
            lam_norm = lam_flat / (np.median(lam_flat) + 1e-30)
            c_np = np.maximum(
                mean_q_per_dir * (0.20 * k_select) * np.sqrt(lam_norm) * self.cfg.rho_scale,
                1e-12,
            )
            if e_np.sum() > 0:
                init_s = sketch.saturation.reshape(-1).astype(np.float64)
                init_s = np.clip(init_s, 0.0, 0.85)
                e_np = c_np * init_s / np.maximum(1.0 - init_s, 1e-6)

        valid_np = (
            eligible_mask.copy().astype(bool)
            if eligible_mask is not None
            else np.ones(N, dtype=bool)
        )

        rem0 = (c_np / (c_np + e_np)) if self.cfg.use_saturation else np.ones_like(c_np)
        init_scores = (Q_np @ (w_np * rem0)) * scale_np

        if not self.cfg.use_saturation:
            scores_masked = np.where(valid_np, init_scores, -np.inf)
            chosen = np.argsort(-scores_masked, kind="stable")[:k_select].tolist()
            gains = [float(init_scores[i]) for i in chosen]
            e_final = e_np + Q_np[chosen].sum(axis=0)
            s_final = e_final / (e_final + c_np)
            return SelectionResult(
                method=method_name,
                selected_indices=chosen,
                initial_scores=init_scores,
                selected_marginal_gains=gains,
                final_energy=e_final.reshape(sketch.energy.shape),
                final_saturation=s_final.reshape(sketch.energy.shape),
                utility_curve=[],
                head_coverage_curve=[],
            )

        dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        Q_t = torch.from_numpy(Q_np.astype(np.float32)).to(dev)
        w_t = torch.from_numpy(w_np.astype(np.float32)).to(dev)
        c_t = torch.from_numpy(c_np.astype(np.float32)).to(dev)
        e_t = torch.from_numpy(e_np.astype(np.float32)).to(dev)
        scale_t = torch.from_numpy(scale_np.astype(np.float32)).to(dev)
        valid_t = torch.from_numpy(valid_np).to(dev)

        selected: List[int] = []
        gains: List[float] = []
        utility_curve: List[float] = []
        head_coverage_curve: List[float] = []

        cw_t = c_t * w_t
        w_sum = float(w_t.sum().item()) + 1e-12
        log_interval = max(1, k_select // 100)

        for step in range(k_select):
            denom = c_t + e_t
            eff_w = w_t * (c_t / denom)
            ub_scores = (Q_t @ eff_w) * scale_t
            ub_scores.masked_fill_(~valid_t, -float("inf"))

            if self.cfg.use_exact_marginal:
                shortlist_k = min(64, int(valid_t.sum().item()))
                top_vals, top_ids = torch.topk(ub_scores, k=shortlist_k)
                q_sub = Q_t[top_ids]
                exact_sub = (torch.log1p(q_sub / denom.unsqueeze(0)) @ cw_t) * scale_t[top_ids]
                best_local = int(torch.argmax(exact_sub).item())
                idx = int(top_ids[best_local].item())
                gain = float(exact_sub[best_local].item())
            else:
                idx = int(torch.argmax(ub_scores).item())
                gain = float(ub_scores[idx].item())

            selected.append(idx)
            gains.append(gain)
            valid_t[idx] = False
            e_t.add_(Q_t[idx])

            if (step + 1) % log_interval == 0 or step == k_select - 1:
                util = float((cw_t * torch.log1p(e_t / c_t)).sum().item())
                sat = e_t / (e_t + c_t)
                cov = float((w_t * sat).sum().item() / w_sum)
                utility_curve.append(util)
                head_coverage_curve.append(cov)

        e_final = e_t.detach().cpu().numpy().astype(np.float64)
        s_final = e_final / (e_final + c_np)
        return SelectionResult(
            method=method_name,
            selected_indices=selected,
            initial_scores=init_scores,
            selected_marginal_gains=gains,
            final_energy=e_final.reshape(sketch.energy.shape),
            final_saturation=s_final.reshape(sketch.energy.shape),
            utility_curve=utility_curve,
            head_coverage_curve=head_coverage_curve,
        )

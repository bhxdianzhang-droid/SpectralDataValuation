from __future__ import annotations

import itertools
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn

from .probe import SpectralSketch


def verify_theorem1_greedy_vs_exhaustive(
    Q_pool: np.ndarray,
    omega: np.ndarray,
    capacity: np.ndarray,
    pool_sizes: Sequence[int] = (8, 12, 16, 20),
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    c = np.maximum(capacity.reshape(-1).astype(np.float64), 1e-30)
    w = np.maximum(omega.reshape(-1).astype(np.float64), 0.0)
    cw = c * w
    Q = Q_pool.reshape(len(Q_pool), -1).astype(np.float64)

    def utility(indices: Sequence[int]) -> float:
        e = Q[list(indices)].sum(axis=0)
        return float((cw * np.log1p(e / c)).sum())

    ratios: Dict[int, float] = {}
    diminishing_curves: Dict[str, List[float]] = {}

    for m in pool_sizes:
        sub = rng.choice(len(Q), size=min(m, len(Q)), replace=False)
        k_buy = max(1, len(sub) // 2)
        Q_sub = Q[sub]

        e = np.zeros_like(c)
        chosen = []
        avail = set(range(len(sub)))
        per_dir_trace = []
        for _ in range(k_buy):
            best_i, best_gain = -1, -1.0
            for i in avail:
                gain = float((cw * np.log1p(Q_sub[i] / (c + e))).sum())
                if gain > best_gain:
                    best_gain = gain
                    best_i = i
            chosen.append(best_i)
            avail.remove(best_i)
            e = e + Q_sub[best_i]
            per_dir_trace.append((cw * np.log1p(e / c))[:4].tolist())
        greedy_val = utility([sub[i] for i in chosen])

        if len(sub) <= 16:
            opt_val = max(utility([sub[i] for i in comb]) for comb in itertools.combinations(range(len(sub)), k_buy))
        else:
            opt_val = greedy_val
            for _ in range(25000):
                comb = rng.choice(len(sub), size=k_buy, replace=False)
                v = utility([sub[i] for i in comb])
                if v > opt_val:
                    opt_val = v

        ratios[int(m)] = round(greedy_val / max(opt_val, 1e-30), 4)
        if m == max(pool_sizes):
            diminishing_curves = {
                f"d{j + 1}": [round(step[j], 6) for step in per_dir_trace] for j in range(4)
            }

    return {
        "greedy_to_opt_ratios": ratios,
        "theoretical_floor": round(1.0 - 1.0 / np.e, 4),
        "all_above_floor": all(v >= (1.0 - 1.0 / np.e) - 1e-9 for v in ratios.values()),
        "diminishing_curves": diminishing_curves,
    }


def subspace_overlap(U1: np.ndarray, U2: np.ndarray) -> float:
    Q1, _ = np.linalg.qr(U1, mode="reduced")
    Q2, _ = np.linalg.qr(U2, mode="reduced")
    k = min(Q1.shape[1], Q2.shape[1])
    M = Q1[:, :k].T @ Q2[:, :k]
    return float(np.sum(M * M) / max(1, k))


def measure_three_instrument_overlap(
    signed_proj: np.ndarray,
    ref_mean: np.ndarray,
    sketch: SpectralSketch,
    delta_proj_weights: np.ndarray,
    sae_activations: np.ndarray,
    ambient_rank: int = 256,
    subspace_k: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    N = signed_proj.shape[0]
    G = signed_proj.reshape(N, -1).astype(np.float64)
    lam = sketch.eigenvalues.reshape(-1).astype(np.float64)
    ref = ref_mean.reshape(-1).astype(np.float64)

    r = min(ambient_rank, G.shape[1])
    top_r = np.argsort(-lam)[:r]
    G_r = G[:, top_r]
    lam_r = lam[top_r]
    ref_r = ref[top_r]

    k = min(subspace_k, r // 2)

    inv_f = 1.0 / (lam_r + 1e-4)
    inf_vecs = G_r * (inv_f * np.abs(ref_r))[None, :]
    _, _, Vt_inf = np.linalg.svd(inf_vecs - inf_vecs.mean(0, keepdims=True), full_matrices=False)
    U_inf = Vt_inf[:k].T

    dw = delta_proj_weights.reshape(-1, G.shape[1])[:, top_r].astype(np.float64)
    if len(dw) < k:
        dw_mat = G_r * np.abs(dw.mean(0))[None, :]
    else:
        dw_mat = dw
    _, _, Vt_rot = np.linalg.svd(dw_mat - dw_mat.mean(0, keepdims=True), full_matrices=False)
    U_rot = Vt_rot[:k].T

    A = sae_activations.astype(np.float64)
    A_c = A - A.mean(0, keepdims=True)
    G_c = G_r - G_r.mean(0, keepdims=True)
    C_ga = (G_c.T @ A_c) / max(1, N)
    U_cov_full, _, _ = np.linalg.svd(C_ga, full_matrices=False)
    U_cov = U_cov_full[:, :k]

    ov_ir = subspace_overlap(U_inf, U_rot)
    ov_ic = subspace_overlap(U_inf, U_cov)
    ov_rc = subspace_overlap(U_rot, U_cov)
    mean_ov = float(np.mean([ov_ir, ov_ic, ov_rc]))

    rng = np.random.default_rng(seed)
    rand_ovs = []
    for _ in range(100):
        R1 = rng.standard_normal((r, k))
        R2 = rng.standard_normal((r, k))
        rand_ovs.append(subspace_overlap(R1, R2))

    return {
        "ambient_rank": r,
        "subspace_k": k,
        "overlap_I_R": round(ov_ir, 4),
        "overlap_I_C": round(ov_ic, 4),
        "overlap_R_C": round(ov_rc, 4),
        "mean_three_way_overlap": round(mean_ov, 4),
        "random_baseline_expected": round(k / r, 4),
        "random_baseline_empirical": round(float(np.mean(rand_ovs)), 4),
    }


def measure_prospective_correlation(
    sdv_prices: np.ndarray,
    static_scores: np.ndarray,
    grad_norms: np.ndarray,
    ppl_scores: np.ndarray,
    loss_reductions: np.ndarray,
) -> Dict[str, float]:
    def _rho(x: np.ndarray) -> float:
        r = spearmanr(x, loss_reductions).statistic
        return round(float(r) if np.isfinite(r) else 0.0, 4)

    return {
        "sdv_spearman": _rho(sdv_prices),
        "static_spearman": _rho(static_scores),
        "grad_norm_spearman": _rho(grad_norms),
        "ppl_spearman": _rho(ppl_scores),
    }

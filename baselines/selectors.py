from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sdv.probe import SpectralSketch
from sdv.selector import unit_layer_normalize


class SparseAutoencoder(nn.Module):
    def __init__(self, d_in: int, expansion: int = 8) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_in * expansion
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.encoder = nn.Linear(d_in, self.d_hidden)
        self.decoder = nn.Linear(self.d_hidden, d_in, bias=False)
        nn.init.kaiming_uniform_(self.encoder.weight, nonlinearity="relu")
        with torch.no_grad():
            self.decoder.weight.copy_(self.encoder.weight.T)
            self.decoder.weight.div_(self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-6))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.encoder(x - self.b_dec))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(x)
        x_hat = self.decoder(h) + self.b_dec
        return x_hat, h


def train_sae_and_select_fac(
    activations: np.ndarray,
    k_select: int,
    expansion: int = 4,
    l1_coeff: float = 1e-3,
    epochs: int = 15,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Tuple[List[int], SparseAutoencoder, np.ndarray]:
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    torch.manual_seed(seed)
    X = torch.from_numpy(activations.astype(np.float32)).to(dev)
    mean = X.mean(dim=0, keepdim=True)
    std = X.std(dim=0, keepdim=True).clamp_min(1e-5)
    X_norm = (X - mean) / std

    sae = SparseAutoencoder(X.shape[1], expansion=expansion).to(dev)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    bs = min(256, len(X_norm))
    sae.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X_norm), device=dev)
        for i in range(0, len(X_norm), bs):
            xb = X_norm[perm[i : i + bs]]
            x_hat, h = sae(xb)
            loss = F.mse_loss(x_hat, xb) + l1_coeff * h.abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                sae.decoder.weight.div_(
                    sae.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-6)
                )

    sae.eval()
    codes_list = []
    with torch.no_grad():
        for i in range(0, len(X_norm), 512):
            codes_list.append(sae.encode(X_norm[i : i + 512]))
    codes = torch.cat(codes_list, dim=0)

    thresholds = torch.quantile(codes, 0.75, dim=0, keepdim=True).clamp_min(1e-4)
    active = (codes > thresholds).to(torch.float32)

    covered = torch.zeros(active.shape[1], device=dev, dtype=torch.float32)
    valid = torch.ones(len(active), device=dev, dtype=torch.bool)
    selected: List[int] = []
    for _ in range(k_select):
        uncovered = 1.0 - covered
        gains = active @ uncovered
        gains.masked_fill_(~valid, -1.0)
        best = int(torch.argmax(gains).item())
        if gains[best].item() <= 0.0:
            covered.zero_()
            gains = active.sum(dim=1)
            gains.masked_fill_(~valid, -1.0)
            best = int(torch.argmax(gains).item())
        selected.append(best)
        valid[best] = False
        covered = torch.maximum(covered, active[best])

    return selected, sae, codes.detach().cpu().numpy()


class BaselineSelector:
    @staticmethod
    def select_random(n_pool: int, k_select: int, seed: int = 42) -> List[int]:
        rng = np.random.default_rng(seed)
        return rng.choice(n_pool, size=k_select, replace=False).tolist()

    @staticmethod
    def select_perplexity(losses: np.ndarray, k_select: int) -> List[int]:
        return np.argsort(losses, kind="stable")[:k_select].tolist()

    @staticmethod
    def select_dsir(
        pool_tokens: Sequence[Sequence[int]],
        target_tokens: Sequence[Sequence[int]],
        k_select: int,
        num_buckets: int = 1 << 18,
    ) -> Tuple[List[int], np.ndarray]:
        mask = np.uint64(num_buckets - 1)

        def _row_feats(row: Sequence[int]) -> np.ndarray:
            arr = np.asarray(row, dtype=np.uint64)
            arr = arr[arr > 0]
            if len(arr) == 0:
                return np.array([0], dtype=np.int32)
            unigrams = arr | np.uint64(1 << 63)
            if len(arr) > 1:
                bigrams = (arr[:-1] << np.uint64(32)) | arr[1:]
                z = np.concatenate((unigrams, bigrams))
            else:
                z = unigrams
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            return np.unique((z ^ (z >> np.uint64(31))) & mask).astype(np.int32)

        def _log_freq(rows: Sequence[Sequence[int]]) -> np.ndarray:
            df = np.zeros(num_buckets, dtype=np.int64)
            for r in rows:
                df[_row_feats(r)] += 1
            return np.log((df + 0.5) / (len(rows) + 1.0))

        log_ratio = _log_freq(target_tokens) - _log_freq(pool_tokens)
        scores = np.array([log_ratio[_row_feats(r)].sum() for r in pool_tokens], dtype=np.float64)
        selected = np.argsort(-scores, kind="stable")[:k_select].tolist()
        return selected, scores

    @staticmethod
    def select_doremi(
        pool_losses: np.ndarray,
        ref_losses: np.ndarray,
        domain_ids: np.ndarray,
        k_select: int,
        seed: int = 42,
        eta: float = 1.0,
    ) -> Tuple[List[int], Dict[int, float]]:
        rng = np.random.default_rng(seed)
        unique_domains = np.unique(domain_ids)
        excess = np.maximum(0.0, pool_losses.astype(np.float64) - ref_losses.astype(np.float64))
        weights = {}
        raw_w = []
        for d in unique_domains:
            mask = domain_ids == d
            mean_exc = float(excess[mask].mean()) if mask.any() else 0.0
            raw_w.append(mean_exc)
        raw_arr = np.asarray(raw_w, dtype=np.float64)
        raw_arr = raw_arr - raw_arr.max()
        probs = np.exp(eta * raw_arr)
        probs = probs / probs.sum()
        for d, p in zip(unique_domains, probs):
            weights[int(d)] = float(p)

        selected: List[int] = []
        counts = {int(d): int(round(k_select * weights[int(d)])) for d in unique_domains}
        diff = k_select - sum(counts.values())
        top_d = int(unique_domains[np.argmax(probs)])
        counts[top_d] = max(0, counts[top_d] + diff)

        used = set()
        for d in unique_domains:
            d_int = int(d)
            pool_d = np.where(domain_ids == d)[0]
            take = min(counts[d_int], len(pool_d))
            if take > 0:
                picks = rng.choice(pool_d, size=take, replace=False).tolist()
                selected.extend(picks)
                used.update(picks)

        if len(selected) < k_select:
            leftover = np.array([i for i in range(len(pool_losses)) if i not in used])
            extra = rng.choice(leftover, size=k_select - len(selected), replace=False).tolist()
            selected.extend(extra)
        return selected[:k_select], weights

    @staticmethod
    def select_less(
        signed_proj: np.ndarray,
        ref_mean: np.ndarray,
        k_select: int,
        proj_dim: int = 1024,
        seed: int = 42,
        pilot_norm: Optional[np.ndarray] = None,
    ) -> Tuple[List[int], np.ndarray]:
        N = signed_proj.shape[0]
        G = unit_layer_normalize(signed_proj).reshape(N, -1).astype(np.float32)
        g_ref = ref_mean.reshape(-1).astype(np.float32)
        D = G.shape[1]
        rng = np.random.default_rng(seed)
        if D > proj_dim:
            gamma = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(D, proj_dim)) / np.sqrt(
                proj_dim
            )
            G_low = G @ gamma
            r_low = g_ref @ gamma
        else:
            G_low = G
            r_low = g_ref

        g_norm = np.linalg.norm(G_low, axis=1) + 1e-12
        r_norm = float(np.linalg.norm(r_low)) + 1e-12
        cos_scores = (G_low @ r_low) / (g_norm * r_norm)
        selected = np.argsort(-cos_scores, kind="stable")[:k_select].tolist()
        return selected, cos_scores.astype(np.float64)

    @staticmethod
    def select_ekfac_influence(
        signed_proj: np.ndarray,
        sketch: SpectralSketch,
        k_select: int,
        eps: Optional[float] = None,
    ) -> Tuple[List[int], np.ndarray]:
        if sketch.ref_mean is None:
            raise ValueError("EK-FAC Influence requires sketch.ref_mean to be populated.")
        N = signed_proj.shape[0]
        G = unit_layer_normalize(signed_proj).reshape(N, -1).astype(np.float64)
        lam = sketch.eigenvalues.reshape(-1).astype(np.float64)
        ref = sketch.ref_mean.reshape(-1).astype(np.float64)
        damp = float(np.median(lam)) + 1e-12 if (eps is None or eps <= 0) else max(float(eps), float(np.median(lam)))
        inv_precond = ref / (lam + damp)
        scores = G @ inv_precond
        selected = np.argsort(-scores, kind="stable")[:k_select].tolist()
        return selected, scores

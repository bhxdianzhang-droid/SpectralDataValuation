from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn

from baselines.selectors import BaselineSelector, train_sae_and_select_fac
from sdv.config import ProbeConfig, SelectionConfig
from sdv.diagnostics import (
    measure_prospective_correlation,
    measure_three_instrument_overlap,
    subspace_overlap,
    verify_theorem1_greedy_vs_exhaustive,
)
from sdv.probe import SpectralProbe
from sdv.selector import SDVSelector
from sdv.synthesizer import DeepSeekClient, PairwiseJudge


class _TinyBlock(nn.Module):
    def __init__(self, d: int = 32):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d, d, bias=False)
        self.self_attn.o_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(d, d * 2, bias=False)
        self.mlp.down_proj = nn.Linear(d * 2, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.self_attn.o_proj(torch.tanh(self.self_attn.q_proj(x)))
        x = x + h
        m = self.mlp.down_proj(torch.relu(self.mlp.up_proj(x)))
        return x + m


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32, n_layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyBlock(d) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.config = type("Cfg", (), {"use_cache": False})()

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, labels=None, use_cache=False):
        x = inputs_embeds if inputs_embeds is not None else self.embed(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return type("Out", (), {"logits": logits, "loss": loss})()


def test_ekfac_projection_matches_exact_autograd():
    torch.manual_seed(0)
    model = _TinyLM(vocab=64, d=24, n_layers=2)
    ids = torch.randint(1, 64, (24, 16))
    mask = torch.ones_like(ids)
    cfg = ProbeConfig(
        rank_per_layer=8,
        factor_rank=16,
        nystrom_dim=24,
        dtype="fp32",
        scan_batch_size=4,
        normalize_projections=False,
        use_signed_alignment=False,
    )
    with SpectralProbe(model, cfg, device=torch.device("cpu")) as probe:
        probe.fit_basis(ids[:16], mask[:16])
        proj, losses, toks = probe.project_dataset(ids[16:20], mask[16:20])
        assert proj.shape == (4, len(probe.module_names), 8)
        assert np.isfinite(proj).all()
        assert np.all(toks == 15)

        for p in model.parameters():
            p.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        x0 = ids[16:17]
        out = model(input_ids=x0, labels=x0)
        out.loss.backward()

        max_rel_err = 0.0
        for m_idx, name in enumerate(probe.module_names):
            mod = probe._modules[name]
            G = mod.weight.grad.detach().float()
            U_A, U_S, ia, is_ = probe._basis[name]
            exact_grid = U_S.float().T @ G @ U_A.float()
            exact_vec = exact_grid[is_, ia].numpy()
            hook_vec = proj[0, m_idx]
            rel_err = np.linalg.norm(exact_vec - hook_vec) / (np.linalg.norm(exact_vec) + 1e-8)
            max_rel_err = max(max_rel_err, float(rel_err))
        assert max_rel_err < 1e-4, f"Projection mismatch: max_rel_err={max_rel_err}"


def test_theorem1_submodular_greedy_bound_and_refresh():
    torch.manual_seed(7)
    model = _TinyLM(vocab=64, d=24, n_layers=2)
    ids = torch.randint(1, 64, (40, 16))
    mask = torch.ones_like(ids)
    cfg = ProbeConfig(rank_per_layer=8, factor_rank=16, nystrom_dim=24, dtype="fp32", scan_batch_size=8)

    with SpectralProbe(model, cfg, device=torch.device("cpu")) as probe:
        sketch0 = probe.fit_basis(ids[:16], mask[:16], ref_input_ids=ids[16:24], ref_attention_mask=mask[16:24])
        proj, losses, toks = probe.project_dataset(ids[24:], mask[24:])

        selector = SDVSelector(SelectionConfig(use_exact_marginal=True, use_saturation=True))
        scores = selector.score_candidates(proj, losses, toks, sketch0)
        assert np.all(scores["first_order_price"] >= scores["exact_marginal"] - 1e-10)

        res = selector.select(proj, losses, toks, sketch0, k_select=6, device=torch.device("cpu"))
        assert len(res.selected_indices) == 6
        assert len(set(res.selected_indices)) == 6
        assert all(
            res.utility_curve[i + 1] >= res.utility_curve[i] - 1e-7
            for i in range(len(res.utility_curve) - 1)
        )

        Q = np.maximum(proj ** 2, 0.0)
        th1 = verify_theorem1_greedy_vs_exhaustive(
            Q, sketch0.omega, sketch0.capacity, pool_sizes=(8, 10, 12), seed=7
        )
        assert th1["all_above_floor"], f"Greedy violated 1-1/e floor: {th1}"

        sketch1 = probe.fit_basis(ids[8:24], mask[8:24], reset_factors=False)
        assert np.isfinite(sketch1.energy).all()
        assert 0.0 <= sketch1.discarded_energy_fraction <= 1.0


def test_all_baselines_and_three_instrument_overlap():
    rng = np.random.default_rng(123)
    N, M, k = 80, 4, 8
    proj = rng.standard_normal((N, M, k)).astype(np.float32)
    losses = rng.uniform(1.0, 5.0, size=N).astype(np.float32)
    toks = np.full(N, 128.0, dtype=np.float32)
    tokens_list = [rng.integers(1, 500, size=32).tolist() for _ in range(N)]
    ref_tokens = [rng.integers(1, 500, size=32).tolist() for _ in range(12)]
    domains = rng.integers(0, 4, size=N)

    from sdv.probe import SpectralSketch

    lam = np.sort(rng.uniform(0.1, 5.0, size=(M, k)), axis=-1)[:, ::-1]
    sketch = SpectralSketch(
        module_names=[f"m{i}" for i in range(M)],
        eigenvalues=lam,
        bulk_scale=np.full(M, 0.2),
        omega=lam / (lam + 0.2),
        capacity=lam * 2.0,
        energy=lam * 0.5,
        rho=2.0,
        ref_mean=rng.standard_normal((M, k)).astype(np.float32),
        ref_energy=rng.uniform(0.1, 1.0, size=(M, k)).astype(np.float32),
        ref_consistency=rng.uniform(0.2, 0.9, size=(M, k)).astype(np.float32),
    )

    k_sel = 10
    r_idx = BaselineSelector.select_random(N, k_sel, seed=17)
    p_idx = BaselineSelector.select_perplexity(losses, k_sel)
    d_idx, _ = BaselineSelector.select_dsir(tokens_list, ref_tokens, k_sel)
    m_idx, _ = BaselineSelector.select_doremi(losses, losses * 0.9, domains, k_sel)
    l_idx, _ = BaselineSelector.select_less(proj, sketch.ref_mean, k_sel, proj_dim=16)
    e_idx, _ = BaselineSelector.select_ekfac_influence(proj, sketch, k_sel)
    acts = rng.standard_normal((N, 16)).astype(np.float32)
    f_idx, _, sae_codes = train_sae_and_select_fac(
        acts, k_sel, expansion=2, epochs=3, device=torch.device("cpu")
    )

    for idxs in (r_idx, p_idx, d_idx, m_idx, l_idx, e_idx, f_idx):
        assert len(idxs) == k_sel and len(set(idxs)) == k_sel

    ov = measure_three_instrument_overlap(
        proj, sketch.ref_mean, sketch, proj[:10], sae_codes, ambient_rank=24, subspace_k=6
    )
    assert 0.0 <= ov["mean_three_way_overlap"] <= 1.0


def test_pairwise_judge_position_debiasing():

    class _MockClient:
        model = "deepseek-flash"

        def chat(self, messages, **_kwargs):
            rec = __import__("json").loads(messages[-1]["content"])
            a = 9 if "GOOD" in rec["A"] else 6
            b = 9 if "GOOD" in rec["B"] else 6
            return f'{{"A": {a}, "B": {b}}}'

    judge = PairwiseJudge(_MockClient(), max_workers=2)
    res = judge.evaluate(
        prompts=["p1", "p2", "p3"],
        candidate_answers=["GOOD ans", "same", "bad"],
        reference_answers=["bad", "same", "GOOD ans"],
    )
    assert res["win_rate_pct"] == 50.0
    assert res["n_pairs"] == 3

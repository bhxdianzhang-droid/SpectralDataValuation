from __future__ import annotations

import argparse
import copy
import gc
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.stats import spearmanr
import torch

from baselines.selectors import train_sae_and_select_fac
from sdv.config import ProbeConfig, SelectionConfig
from sdv.data import load_json, save_json
from sdv.diagnostics import (
    measure_prospective_correlation,
    measure_three_instrument_overlap,
    verify_theorem1_greedy_vs_exhaustive,
)
from sdv.models import extract_mid_layer_activations, load_model_and_tokenizer, tokenize_texts
from sdv.probe import SpectralProbe
from sdv.selector import SDVSelector


@torch.no_grad()
def per_example_losses(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    batch_size: int = 8,
    dtype: str = "bf16",
) -> np.ndarray:
    device = next(model.parameters()).device
    compute_dtype = torch.bfloat16 if (dtype == "bf16" and device.type == "cuda") else torch.float32
    model.eval()
    out_losses = []
    for start in range(0, len(input_ids), batch_size):
        end = min(start + batch_size, len(input_ids))
        ids = input_ids[start:end].to(device)
        am = attention_mask[start:end].to(device)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=compute_dtype,
            enabled=(compute_dtype == torch.bfloat16),
        ):
            logits = model(input_ids=ids, attention_mask=am, use_cache=False).logits
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = ids[:, 1:].contiguous().clone()
        shift_labels[am[:, 1:] == 0] = -100
        tok_l = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(shift_labels.shape)
        valid = (shift_labels != -100).float()
        ex_l = tok_l.sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        out_losses.append(ex_l.cpu().numpy())
    return np.concatenate(out_losses, axis=0)


def run_prospective_for_model(
    model_path: str,
    model_label: str,
    pool_texts: List[str],
    ref_texts: List[str],
    n_candidates: int = 384,
    window_steps: int = 30,
    lr: float = 2e-5,
    max_seq_len: int = 384,
    dtype: str = "bf16",
    seed: int = 42,
) -> Dict[str, Any]:
    print(f"\n--- RQ1 Prospective Validation: {model_label} ({model_path}) ---", flush=True)
    torch.manual_seed(seed)
    model, tok = load_model_and_tokenizer(model_path, dtype=dtype, local_files_only=True)

    pilot_texts = pool_texts[:64]
    win_texts = pool_texts[64 : 64 + 256]
    cand_texts = pool_texts[320 : 320 + n_candidates]

    p_ids, p_am = tokenize_texts(tok, pilot_texts, max_seq_len=max_seq_len)
    r_ids, r_am = tokenize_texts(tok, ref_texts[:64], max_seq_len=max_seq_len)
    w_ids, w_am = tokenize_texts(tok, win_texts, max_seq_len=max_seq_len)
    c_ids, c_am = tokenize_texts(tok, cand_texts, max_seq_len=max_seq_len)

    probe_cfg = ProbeConfig(
        rank_per_layer=64,
        dtype=dtype,
        scan_batch_size=8,
        max_seq_len=max_seq_len,
        seed=seed,
    )
    selector = SDVSelector(SelectionConfig(use_exact_marginal=True, use_saturation=True))

    with SpectralProbe(model, probe_cfg) as probe:
        sketch0 = probe.fit_basis(p_ids, p_am, ref_input_ids=r_ids, ref_attention_mask=r_am)
        proj0, loss0_cand, toks0 = probe.project_dataset(c_ids, c_am)
        scores0 = selector.score_candidates(proj0, loss0_cand, toks0, sketch0)

    grad_norms0 = np.sqrt(np.sum(proj0.reshape(len(proj0), -1) ** 2, axis=1) + 1e-12)
    static_scores0 = scores0["energy_only"]
    sdv_prices0 = scores0["exact_marginal"]
    fo_prices0 = scores0["first_order_price"]
    ppl_scores0 = -loss0_cand

    th1 = verify_theorem1_greedy_vs_exhaustive(
        np.maximum(proj0 ** 2, 0.0),
        sketch0.omega,
        sketch0.capacity,
        pool_sizes=(8, 12, 16, 20),
        seed=seed,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    compute_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
    device = next(model.parameters()).device

    ckpt_points = [12, 24, window_steps]
    ckpt_trajectory = []
    overlap_stages = []

    prev_losses = per_example_losses(model, c_ids, c_am, batch_size=8, dtype=dtype)
    start_losses = prev_losses.copy()
    prev_sdv_price = sdv_prices0.copy()
    probed_names = set(sketch0.module_names)
    init_probed_weights = {
        n: m.weight.detach().cpu().clone()
        for n, m in model.named_modules()
        if n in probed_names
    }
    step_weight_deltas_raw: List[Dict[str, torch.Tensor]] = []
    prev_step_weights = {n: w.clone() for n, w in init_probed_weights.items()}

    frozen_static = static_scores0.copy()
    frozen_grad = grad_norms0.copy()
    frozen_ppl = ppl_scores0.copy()

    model.train()
    for p in model.parameters():
        p.requires_grad_(True)

    for step in range(1, window_steps + 1):
        idx_start = ((step - 1) * 8) % len(w_ids)
        b_ids = w_ids[idx_start : idx_start + 8].to(device)
        b_am = w_am[idx_start : idx_start + 8].to(device)
        if step % 3 == 0:
            r_s = ((step // 3 - 1) * 8) % len(r_ids)
            b_ids = r_ids[r_s : r_s + 8].to(device)
            b_am = r_am[r_s : r_s + 8].to(device)
        lbl = b_ids.clone()
        lbl[b_am == 0] = -100
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type="cuda", dtype=compute_dtype, enabled=(compute_dtype == torch.bfloat16)
        ):
            loss = model(input_ids=b_ids, attention_mask=b_am, labels=lbl, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in ckpt_points:
            cur_losses = per_example_losses(model, c_ids, c_am, batch_size=8, dtype=dtype)
            window_reduction = prev_losses - cur_losses
            corrs = measure_prospective_correlation(
                prev_sdv_price, frozen_static, frozen_grad, frozen_ppl, window_reduction
            )
            corrs["step"] = step
            corrs["mean_loss_reduction"] = round(float(window_reduction.mean()), 5)
            ckpt_trajectory.append(corrs)

            with SpectralProbe(model, probe_cfg) as probe:
                cur_sketch = probe.fit_basis(p_ids, p_am, ref_input_ids=r_ids, ref_attention_mask=r_am)
                cur_proj, cur_l, cur_t = probe.project_dataset(c_ids, c_am)
                cur_scores = selector.score_candidates(cur_proj, cur_l, cur_t, cur_sketch)
                dw_cum = probe.project_weight_deltas(init_probed_weights)[None, :, :]

            acts = extract_mid_layer_activations(model, c_ids, c_am, batch_size=16, dtype=dtype)
            _, _, sae_codes = train_sae_and_select_fac(
                acts, k_select=32, expansion=2, epochs=25, seed=seed
            )
            ov = measure_three_instrument_overlap(
                cur_proj,
                cur_sketch.ref_mean,
                cur_sketch,
                dw_cum,
                sae_codes,
                ambient_rank=min(256, cur_proj.shape[1] * cur_proj.shape[2]),
                subspace_k=32,
                seed=seed,
            )
            ov["step"] = step
            overlap_stages.append(ov)

            prev_losses = cur_losses
            prev_sdv_price = cur_scores["exact_marginal"]
            model.train()
            for p in model.parameters():
                p.requires_grad_(True)

    total_reduction = start_losses - prev_losses
    overall_corrs = measure_prospective_correlation(
        sdv_prices0, static_scores0, grad_norms0, ppl_scores0, total_reduction
    )

    fo_exact_rho = float(spearmanr(fo_prices0, sdv_prices0).statistic)

    result = {
        "model": model_label,
        "n_candidates": n_candidates,
        "overall_prospective_correlation": overall_corrs,
        "first_order_vs_exact_spearman": round(fo_exact_rho, 4),
        "checkpoint_trajectory": ckpt_trajectory,
        "three_instrument_overlap": overlap_stages,
        "theorem1_check": th1,
        "scatter_sample": {
            "sdv_price": [round(float(x), 6) for x in sdv_prices0[:120]],
            "first_order_price": [round(float(x), 6) for x in fo_prices0[:120]],
            "loss_reduction": [round(float(x), 6) for x in total_reduction[:120]],
        },
    }
    print(
        f"  [{model_label}] Overall prospective rho: SDV={overall_corrs['sdv_spearman']:.3f}, "
        f"Static={overall_corrs['static_spearman']:.3f}, Grad={overall_corrs['grad_norm_spearman']:.3f}, "
        f"PPL={overall_corrs['ppl_spearman']:.3f} | 3-way overlap={overlap_stages[-1]['mean_three_way_overlap']:.3f} "
        f"(rand={overlap_stages[-1]['random_baseline_empirical']:.3f})",
        flush=True,
    )

    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("results/rq1_prospective.json"))
    args = parser.parse_args()

    math_data = load_json(args.data_dir / "math.json")
    pool_texts = [r["text"] for r in math_data["pool"]]
    ref_texts = math_data["reference"]

    def _resolve(local_name: str, hf_id: str) -> str:
        p = args.models_dir / local_name
        return str(p) if p.exists() else hf_id

    results: Dict[str, Any] = {}
    specs = [
        ("Pythia-70M", _resolve("pythia-70m", "EleutherAI/pythia-70m"), "fp32", 1e-4),
        ("Pythia-160M", _resolve("pythia-160m", "EleutherAI/pythia-160m"), "fp32", 6e-5),
        ("OLMo-2-1B", _resolve("OLMo-2-0425-1B-mid", "allenai/OLMo-2-0425-1B"), "bf16", 1.5e-5),
    ]
    for label, path, dt, lr in specs:
        results[label] = run_prospective_for_model(
            model_path=path,
            model_label=label,
            pool_texts=pool_texts,
            ref_texts=ref_texts,
            dtype=dt,
            lr=lr,
        )
        save_json(args.out, results)

    print(f"\nSaved RQ1 prospective validation results -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

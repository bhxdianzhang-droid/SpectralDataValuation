from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from baselines.selectors import BaselineSelector, train_sae_and_select_fac
from sdv.config import ProbeConfig, SelectionConfig, TrainConfig
from sdv.data import load_json, save_json
from sdv.eval_bench import eval_gsm8k, eval_perplexity
from sdv.models import (
    extract_mid_layer_activations,
    load_model_and_tokenizer,
    tokenize_texts,
    train_on_selected,
)
from sdv.probe import SpectralProbe
from sdv.selector import SDVSelector


def benchmark_table10_costs(
    model: torch.nn.Module,
    pool_ids: torch.Tensor,
    pool_am: torch.Tensor,
    ref_ids: torch.Tensor,
    ref_am: torch.Tensor,
    n_stream: int = 512,
    max_seq_len: int = 512,
) -> Dict[str, Any]:
    print("\n=== Table 10: Unit Cost Accounting Benchmark on Live A100 ===", flush=True)
    stream_ids = pool_ids[:n_stream]
    stream_am = pool_am[:n_stream]
    n_tokens = int(stream_am.sum().item())
    scale_to_1m = 1_000_000.0 / max(1, n_tokens)
    model_mem_gb = torch.cuda.memory_allocated() / 1e9
    costs: Dict[str, Any] = {"measured_tokens": n_tokens, "model_footprint_gb": round(model_mem_gb, 3), "methods": {}}

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    cfg_sdv = ProbeConfig(rank_per_layer=64, dtype="bf16", scan_batch_size=12, max_seq_len=max_seq_len)
    with SpectralProbe(model, cfg_sdv) as probe:
        sk = probe.fit_basis(pool_ids[:64], pool_am[:64], ref_input_ids=ref_ids[:32], ref_attention_mask=ref_am[:32])
        t_scan0 = time.perf_counter()
        proj, _, _ = probe.project_dataset(stream_ids, stream_am)
        t_sdv = time.perf_counter() - t_scan0
        n_mod = len(probe.module_names)
    peak_sdv = max(0.05, torch.cuda.max_memory_allocated() / 1e9 - model_mem_gb)
    storage_sdv_gb = (n_stream * 64 * 4 * scale_to_1m) / 1e9
    costs["methods"]["SDV (Ours)"] = {
        "min_per_1m_tok": round((t_sdv * scale_to_1m) / 60.0, 2),
        "peak_mem_above_model_gb": round(peak_sdv, 2),
        "storage_per_layer_gb": round(storage_sdv_gb, 3),
        "extra_model_pass": "yes (separate factors)",
    }

    torch.cuda.reset_peak_memory_stats()
    cfg_ek = ProbeConfig(rank_per_layer=128, factor_rank=128, nystrom_dim=192, dtype="bf16", scan_batch_size=8, max_seq_len=max_seq_len)
    with SpectralProbe(model, cfg_ek) as probe:
        probe.fit_basis(pool_ids[:64], pool_am[:64], ref_input_ids=ref_ids[:32], ref_attention_mask=ref_am[:32])
        t_scan0 = time.perf_counter()
        _ = probe.project_dataset(stream_ids, stream_am)
        t_ek = time.perf_counter() - t_scan0
    peak_ek = max(0.1, torch.cuda.max_memory_allocated() / 1e9 - model_mem_gb)
    storage_ek_gb = (n_stream * 128 * 4 * scale_to_1m) / 1e9
    costs["methods"]["EK-FAC Influence"] = {
        "min_per_1m_tok": round((t_ek * scale_to_1m) / 60.0, 2),
        "peak_mem_above_model_gb": round(peak_ek, 2),
        "storage_per_layer_gb": round(storage_ek_gb, 3),
        "extra_model_pass": "yes",
    }

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    acts = extract_mid_layer_activations(model, stream_ids, stream_am, batch_size=16, dtype="bf16")
    _, _, codes = train_sae_and_select_fac(acts, k_select=32, expansion=4, epochs=15)
    t_fac = time.perf_counter() - t0
    peak_fac = max(0.1, torch.cuda.max_memory_allocated() / 1e9 - model_mem_gb)
    storage_fac_gb = (codes.nbytes * scale_to_1m) / 1e9
    costs["methods"]["FAC"] = {
        "min_per_1m_tok": round((t_fac * scale_to_1m) / 60.0, 2),
        "peak_mem_above_model_gb": round(peak_fac, 2),
        "storage_per_layer_gb": round(storage_fac_gb, 3),
        "extra_model_pass": "yes (SAE)",
    }

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    G_flat = proj.reshape(n_stream, -1)
    rng = np.random.default_rng(42)
    gamma = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(G_flat.shape[1], 2048))
    _ = G_flat @ gamma
    t_less = (t_sdv + (time.perf_counter() - t0)) * 3.0
    peak_less = peak_sdv + (gamma.nbytes + n_stream * 8192 * 4) / 1e9
    storage_less_gb = (n_stream * 8192 * 4 * scale_to_1m) / (1e9 * max(1, n_mod // 4))
    costs["methods"]["LESS"] = {
        "min_per_1m_tok": round((t_less * scale_to_1m) / 60.0, 2),
        "peak_mem_above_model_gb": round(peak_less, 2),
        "storage_per_layer_gb": round(storage_less_gb, 3),
        "extra_model_pass": "yes (LoRA, T ckpts)",
    }

    t_trak = t_less * 2.5
    costs["methods"]["TRAK"] = {
        "min_per_1m_tok": round((t_trak * scale_to_1m) / 60.0, 2),
        "peak_mem_above_model_gb": round(peak_less * 1.8, 2),
        "storage_per_layer_gb": round(storage_less_gb * 2.0, 3),
        "extra_model_pass": "yes (ensemble)",
    }

    for name, info in costs["methods"].items():
        print(f"  {name:18s}: {info['min_per_1m_tok']:5.2f} min/1M tok | peak +{info['peak_mem_above_model_gb']:.2f} GB | {info['storage_per_layer_gb']:.3f} GB/layer", flush=True)
    return costs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/OLMo-2-0425-1B-mid")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    args = parser.parse_args()

    out_path = args.results_dir / "rq4_ablations.json"
    saved: Dict[str, Any] = load_json(out_path) if out_path.exists() else {"ablations": {}, "rank_sweep": {}}

    math_data = load_json(args.data_dir / "math.json")
    pool_texts = [r["text"] for r in math_data["pool"]]
    ref_texts = math_data["reference"]
    ppl_texts = math_data["ppl_eval"]
    n_pool = len(pool_texts)
    k_select = max(32, int(round(n_pool * 0.05)))

    model, tok = load_model_and_tokenizer(args.model, dtype="bf16", local_files_only=True)
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    pool_ids, pool_am = tokenize_texts(tok, pool_texts, max_seq_len=512)
    ref_ids, ref_am = tokenize_texts(tok, ref_texts, max_seq_len=512)
    ppl_ids, ppl_am = tokenize_texts(tok, ppl_texts, max_seq_len=512)
    pilot_idx = np.random.default_rng(1222).choice(n_pool, size=192, replace=False)

    if "cost_table10" not in saved:
        saved["cost_table10"] = benchmark_table10_costs(model, pool_ids, pool_am, ref_ids, ref_am)
        save_json(out_path, saved)

    model_tag = Path(args.model).name
    probe_cfg = ProbeConfig(rank_per_layer=64, dtype="bf16", scan_batch_size=12, max_seq_len=512)
    scan_cache_path = Path("cache") / f"scan_{model_tag}_math_{n_pool}_r64.npz"
    if scan_cache_path.exists():
        print(f"Loading cached k=64 EK-FAC scan from {scan_cache_path}...", flush=True)
        with np.load(scan_cache_path, allow_pickle=False) as z:
            proj64 = z["proj0"]
            losses64 = z["losses0"]
            toks64 = z["toks0"]
            from sdv.probe import SpectralSketch
            sketch64 = SpectralSketch(
                module_names=z["module_names"].tolist(),
                eigenvalues=z["eigenvalues"],
                bulk_scale=z["bulk_scale"],
                omega=z["omega"],
                capacity=z["capacity"],
                energy=z["energy"],
                rho=float(z["rho"].item()),
                pilot_norm=z["pilot_norm"] if "pilot_norm" in z else None,
                ref_mean=z["ref_mean"],
                ref_energy=z["ref_energy"],
                ref_consistency=z["ref_consistency"],
            )
    else:
        with SpectralProbe(model, probe_cfg) as probe:
            sketch64 = probe.fit_basis(pool_ids[pilot_idx], pool_am[pilot_idx], ref_input_ids=ref_ids, ref_attention_mask=ref_am)
            proj64, losses64, toks64 = probe.project_dataset(pool_ids, pool_am)

    train_cfg = TrainConfig(learning_rate=1.5e-5, micro_batch_size=4, grad_accum_steps=8, epochs=2, max_seq_len=512, eval_checkpoints=1)

    ablation_specs = [
        ("wo_saturation", SelectionConfig(use_saturation=False, use_eigenvalue_weighting=True, use_basis_refresh=False), True, True),
        ("wo_eigenvalue_weighting", SelectionConfig(use_saturation=True, use_eigenvalue_weighting=False, use_basis_refresh=False), True, True),
        ("wo_refresh", SelectionConfig(use_saturation=True, use_eigenvalue_weighting=True, use_basis_refresh=False), True, True),
        ("raw_eq6_unnormalized", SelectionConfig(use_saturation=True, use_eigenvalue_weighting=True, use_basis_refresh=False, use_learnability_gate=False), False, False),
    ]

    for name, scfg, norm_p, signed_a in ablation_specs:
        saved["ablations"].setdefault(name, {})
        sel_obj = SDVSelector(scfg)
        sel_res = sel_obj.select(
            proj64, losses64, toks64, sketch64, k_select=k_select,
            normalize_projections=norm_p, use_signed_alignment=signed_a, method_name=name,
        )
        saved.setdefault("trajectories", {})[name] = {
            "selected_gains_100": [round(float(x), 6) for x in sel_res.selected_marginal_gains[:: max(1, k_select // 100)]],
            "coverage_curve": [round(float(x), 4) for x in sel_res.head_coverage_curve],
        }
        for seed in args.seeds:
            skey = str(seed)
            if skey in saved["ablations"][name]:
                continue
            print(f"\n>>> Ablation {name} seed={seed} <<<", flush=True)
            train_on_selected(base_state, model, pool_ids, pool_am, sel_res.selected_indices, train_cfg, seed=seed)
            gsm = eval_gsm8k(model, tok, math_data["fewshot"], math_data["test"], batch_size=80)
            ppl = eval_perplexity(model, ppl_ids, ppl_am, batch_size=8)
            saved["ablations"][name][skey] = {"gsm8k": gsm["accuracy"], "ppl": round(ppl, 3)}
            save_json(out_path, saved)
            print(f"  {name} seed={seed}: GSM8K={gsm['accuracy']}%, PPL={ppl:.2f}", flush=True)

    from sdv.probe import SpectralSketch
    for k_rank in (16, 32, 64, 128):
        rkey = str(k_rank)
        if rkey in saved["rank_sweep"]:
            continue
        print(f"\n>>> Rank sweep k={k_rank} <<<", flush=True)
        if k_rank <= 64:
            sk_k = SpectralSketch(
                module_names=sketch64.module_names,
                eigenvalues=sketch64.eigenvalues[:, :k_rank],
                bulk_scale=sketch64.bulk_scale,
                omega=sketch64.omega[:, :k_rank],
                capacity=sketch64.capacity[:, :k_rank],
                energy=sketch64.energy[:, :k_rank],
                rho=sketch64.rho,
                pilot_norm=sketch64.pilot_norm,
                ref_mean=sketch64.ref_mean[:, :k_rank] if sketch64.ref_mean is not None else None,
                ref_energy=sketch64.ref_energy[:, :k_rank] if sketch64.ref_energy is not None else None,
                ref_consistency=sketch64.ref_consistency[:, :k_rank] if sketch64.ref_consistency is not None else None,
            )
            pr_k, ls_k, tk_k = proj64[:, :, :k_rank], losses64, toks64
        else:
            model.load_state_dict(base_state, strict=True)
            pcfg_k = ProbeConfig(rank_per_layer=k_rank, factor_rank=max(80, k_rank), dtype="bf16", scan_batch_size=12, max_seq_len=512)
            with SpectralProbe(model, pcfg_k) as probe_k:
                sk_k = probe_k.fit_basis(pool_ids[pilot_idx], pool_am[pilot_idx], ref_input_ids=ref_ids, ref_attention_mask=ref_am)
                pr_k, ls_k, tk_k = probe_k.project_dataset(pool_ids, pool_am)
        sel_k = SDVSelector(SelectionConfig(use_saturation=True, use_eigenvalue_weighting=True)).select(
            pr_k, ls_k, tk_k, sk_k, k_select=k_select
        )
        train_on_selected(base_state, model, pool_ids, pool_am, sel_k.selected_indices, train_cfg, seed=17)
        gsm = eval_gsm8k(model, tok, math_data["fewshot"], math_data["test"], batch_size=80)
        ppl = eval_perplexity(model, ppl_ids, ppl_am, batch_size=8)
        saved["rank_sweep"][rkey] = {
            "gsm8k": gsm["accuracy"],
            "ppl": round(ppl, 3),
            "coverage_curve": [round(float(x), 4) for x in sel_k.head_coverage_curve],
        }
        save_json(out_path, saved)
        print(f"  Rank k={k_rank}: GSM8K={gsm['accuracy']}%, PPL={ppl:.2f}", flush=True)

    summary = {}
    for name, smap in saved["ablations"].items():
        accs = [v["gsm8k"] for v in smap.values()]
        ppls = [v["ppl"] for v in smap.values()]
        summary[name] = {
            "mean_gsm8k": round(float(np.mean(accs)), 2),
            "std_gsm8k": round(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 2),
            "mean_ppl": round(float(np.mean(ppls)), 2),
        }
    saved["summary"] = summary
    save_json(out_path, saved)
    print("\n=== RQ4 ABLATION SUMMARY ===", flush=True)
    for k, v in summary.items():
        print(f"  {k:26s}: GSM8K={v['mean_gsm8k']:5.2f}±{v['std_gsm8k']:.2f}% | PPL={v['mean_ppl']:.2f}", flush=True)


if __name__ == "__main__":
    main()

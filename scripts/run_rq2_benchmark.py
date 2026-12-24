from __future__ import annotations

import argparse
import copy
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from baselines.selectors import BaselineSelector, train_sae_and_select_fac
from sdv.config import ProbeConfig, SelectionConfig, SynthesisConfig, TrainConfig
from sdv.data import load_json, save_json
from sdv.eval_bench import (
    eval_gsm8k,
    eval_humaneval,
    eval_mcq_loglikelihood,
    eval_perplexity,
)
from sdv.models import (
    extract_mid_layer_activations,
    load_model_and_tokenizer,
    tokenize_texts,
    train_on_selected,
)
from sdv.probe import SpectralProbe
from sdv.selector import SDVSelector
from sdv.synthesizer import DeepSeekClient, SpectralSynthesizer


def evaluate_domain(
    domain: str,
    model: torch.nn.Module,
    tokenizer,
    domain_data: Dict[str, Any],
    ppl_ids: torch.Tensor,
    ppl_am: torch.Tensor,
    dtype: str = "bf16",
    fast_eval_cap: Optional[int] = None,
) -> Dict[str, Any]:
    ppl = eval_perplexity(model, ppl_ids, ppl_am, batch_size=8, dtype=dtype)
    if domain == "math":
        test_items = domain_data["test"][:fast_eval_cap] if fast_eval_cap else domain_data["test"]
        res = eval_gsm8k(
            model,
            tokenizer,
            domain_data["fewshot"],
            test_items,
            batch_size=80,
            max_new_tokens=256,
            dtype=dtype,
        )
        return {
            "primary_metric": res["accuracy"],
            "metric_name": "GSM8K",
            "fallback_accuracy": res["fallback_accuracy"],
            "format_rate": res["format_rate"],
            "em_count": res["em_count"],
            "n": res["n"],
            "ppl": round(ppl, 3),
        }
    elif domain == "code":
        test_items = domain_data["test"][:fast_eval_cap] if fast_eval_cap else domain_data["test"]
        res = eval_humaneval(
            model, tokenizer, test_items, batch_size=64, max_new_tokens=256, dtype=dtype
        )
        return {
            "primary_metric": res["pass@1"],
            "metric_name": "HumanEval",
            "passed": res["passed"],
            "n": res["n"],
            "ppl": round(ppl, 3),
        }
    elif domain == "biomed":
        test_items = domain_data["test"][:fast_eval_cap] if fast_eval_cap else domain_data["test"]
        res = eval_mcq_loglikelihood(model, tokenizer, test_items, batch_size=16, dtype=dtype)
        return {
            "primary_metric": res["accuracy"],
            "metric_name": "MedQA",
            "correct": res["correct"],
            "n": res["n"],
            "ppl": round(ppl, 3),
        }
    raise ValueError(f"Unknown domain: {domain}")


def run_domain_benchmark(
    domain: str,
    model_path: str,
    data_dir: Path,
    results_dir: Path,
    budget_ratio: float = 0.05,
    seeds: List[int] = [17, 29, 43],
    methods: Optional[List[str]] = None,
    epochs: int = 2,
    lr: float = 2e-5,
    max_seq_len: int = 512,
    enable_synthesis: bool = True,
    eval_general: bool = False,
) -> Dict[str, Any]:
    print(f"\n============================================================", flush=True)
    print(f"RQ2 Benchmark | domain={domain} | budget={budget_ratio*100:.0f}% | seeds={seeds}", flush=True)
    print(f"============================================================", flush=True)

    domain_data = load_json(data_dir / f"{domain}.json")
    general_data = load_json(data_dir / "general.json") if eval_general else None

    out_path = results_dir / f"rq2_{domain}_{int(round(budget_ratio*100))}pct.json"
    saved: Dict[str, Any] = load_json(out_path) if out_path.exists() else {"domain": domain, "budget_ratio": budget_ratio, "runs": {}}

    model, tok = load_model_and_tokenizer(model_path, dtype="bf16", local_files_only=True)
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    pool_records = domain_data["pool"]
    pool_texts = [r["text"] for r in pool_records]
    domain_ids = np.array([int(r.get("domain_id", 0)) for r in pool_records], dtype=np.int64)
    ref_texts = domain_data["reference"]
    ppl_texts = domain_data["ppl_eval"]

    n_pool = len(pool_texts)
    k_select = max(32, int(round(n_pool * budget_ratio)))
    print(f"Pool size={n_pool}, 5% budget k_select={k_select}, ref={len(ref_texts)}, ppl_eval={len(ppl_texts)}", flush=True)

    pool_ids, pool_am = tokenize_texts(tok, pool_texts, max_seq_len=max_seq_len)
    ref_ids, ref_am = tokenize_texts(tok, ref_texts, max_seq_len=max_seq_len)
    ppl_ids, ppl_am = tokenize_texts(tok, ppl_texts, max_seq_len=max_seq_len)

    if "base" not in saved:
        print("Evaluating untouched base checkpoint...", flush=True)
        base_m = evaluate_domain(domain, model, tok, domain_data, ppl_ids, ppl_am)
        if general_data:
            base_m["arc_c"] = eval_mcq_loglikelihood(model, tok, general_data["arc_c"])["accuracy"]
            base_m["mmlu"] = eval_mcq_loglikelihood(model, tok, general_data["mmlu"])["accuracy"]
        saved["base"] = base_m
        save_json(out_path, saved)
        print(f"  BASE: {base_m}", flush=True)

    pilot_size = min(192, max(64, n_pool // 50))
    rng_pilot = np.random.default_rng(1222)
    pilot_idx = rng_pilot.choice(n_pool, size=pilot_size, replace=False)

    probe_cfg = ProbeConfig(
        rank_per_layer=64,
        dtype="bf16",
        scan_batch_size=12,
        max_seq_len=max_seq_len,
        seed=1222,
    )
    model_tag = Path(model_path).name
    scan_cache_path = Path("cache") / f"scan_{model_tag}_{domain}_{n_pool}_r{probe_cfg.rank_per_layer}.npz"
    scan_cache_path.parent.mkdir(parents=True, exist_ok=True)
    if scan_cache_path.exists():
        print(f"Loading cached EK-FAC scan from {scan_cache_path}...", flush=True)
        with np.load(scan_cache_path, allow_pickle=False) as z:
            proj0 = z["proj0"]
            losses0 = z["losses0"]
            toks0 = z["toks0"]
            from sdv.probe import SpectralSketch
            sketch0 = SpectralSketch(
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
            scan_sec = float(z["scan_sec"].item())
    else:
        print(f"Scanning {n_pool} candidates with EK-FAC Spectral Probe...", flush=True)
        t_scan = time.perf_counter()
        with SpectralProbe(model, probe_cfg) as probe:
            sketch0 = probe.fit_basis(
                pool_ids[pilot_idx],
                pool_am[pilot_idx],
                ref_input_ids=ref_ids,
                ref_attention_mask=ref_am,
            )
            proj0, losses0, toks0 = probe.project_dataset(pool_ids, pool_am)
        scan_sec = time.perf_counter() - t_scan
        np.savez(
            scan_cache_path,
            proj0=proj0,
            losses0=losses0,
            toks0=toks0,
            module_names=np.array(sketch0.module_names),
            eigenvalues=sketch0.eigenvalues,
            bulk_scale=sketch0.bulk_scale,
            omega=sketch0.omega,
            capacity=sketch0.capacity,
            energy=sketch0.energy,
            rho=np.array(sketch0.rho),
            pilot_norm=sketch0.pilot_norm,
            ref_mean=sketch0.ref_mean,
            ref_energy=sketch0.ref_energy,
            ref_consistency=sketch0.ref_consistency,
            scan_sec=np.array(scan_sec),
        )
    print(f"  EK-FAC scan ready ({scan_sec:.1f}s, {proj0.shape})", flush=True)
    saved["scan_time_sec"] = round(scan_sec, 2)

    all_methods = methods or [
        "random",
        "perplexity",
        "dsir",
        "doremi",
        "less",
        "ekfac_influence",
        "fac",
        "sdv_sel",
        "sdv_full",
        "full_corpus",
    ]

    selections: Dict[str, List[int]] = {}
    if "perplexity" in all_methods:
        selections["perplexity"] = BaselineSelector.select_perplexity(losses0, k_select)
    if "dsir" in all_methods:
        t0 = time.perf_counter()
        dsir_idx, _ = BaselineSelector.select_dsir(
            pool_ids.numpy().tolist(), ref_ids.numpy().tolist(), k_select
        )
        selections["dsir"] = dsir_idx
        print(f"  DSIR selected in {time.perf_counter()-t0:.1f}s", flush=True)
    if "doremi" in all_methods:
        ref_mean_loss = float(np.median(losses0))
        doremi_idx, dom_w = BaselineSelector.select_doremi(
            losses0, np.full_like(losses0, ref_mean_loss * 0.85), domain_ids, k_select
        )
        selections["doremi"] = doremi_idx
        print(f"  DoReMi domain weights: {dom_w}", flush=True)
    if "less" in all_methods:
        less_idx, _ = BaselineSelector.select_less(
            proj0, sketch0.ref_mean, k_select, proj_dim=1024, pilot_norm=sketch0.pilot_norm
        )
        selections["less"] = less_idx
    if "ekfac_influence" in all_methods:
        ek_idx, _ = BaselineSelector.select_ekfac_influence(proj0, sketch0, k_select, eps=None)
        selections["ekfac_influence"] = ek_idx
    if "fac" in all_methods:
        fac_cache = Path("cache") / f"fac_{model_tag}_{domain}_{n_pool}_k{k_select}.json"
        if fac_cache.exists():
            selections["fac"] = load_json(fac_cache)["indices"]
            print(f"  Loaded cached FAC SAE selection from {fac_cache}", flush=True)
        else:
            print("  Training SAE on mid-layer activations for FAC baseline...", flush=True)
            acts = extract_mid_layer_activations(model, pool_ids, pool_am, batch_size=32, dtype="bf16")
            fac_idx, _, _ = train_sae_and_select_fac(acts, k_select, expansion=4, epochs=15, seed=42)
            selections["fac"] = fac_idx
            save_json(fac_cache, {"indices": fac_idx})
            del acts
            gc.collect()

    sdv_selector = SDVSelector(
        SelectionConfig(
            budget_ratio=budget_ratio,
            use_exact_marginal=True,
            use_saturation=True,
            use_eigenvalue_weighting=True,
            use_basis_refresh=True,
        )
    )
    if "sdv_sel" in all_methods or "sdv_full" in all_methods:
        sdv_res0 = sdv_selector.select(proj0, losses0, toks0, sketch0, k_select=k_select)
        selections["sdv_sel"] = sdv_res0.selected_indices
        saved["sdv_initial_coverage_curve"] = [round(x, 4) for x in sdv_res0.head_coverage_curve]

    synth_ids_tensor = None
    synth_am_tensor = None
    synth_meta = None
    if "sdv_full" in all_methods and enable_synthesis and os.getenv("DEEPSEEK_API_KEY"):
        synth_cache = results_dir / f"synth_{domain}.json"
        if synth_cache.exists():
            synth_meta = load_json(synth_cache)
            accepted_texts = synth_meta["accepted_texts"]
            print(f"  Loaded {len(accepted_texts)} cached DeepSeek-4.1-Flash synthetic docs from {synth_cache}", flush=True)
        else:
            print(f"  Running DeepSeek-V4.1-Flash 3-stage Spectral Synthesis for {domain}...", flush=True)
            client = DeepSeekClient()
            synth_cfg = SynthesisConfig(
                num_target_directions=10,
                docs_per_direction=8,
                price_threshold_quantile=0.35,
            )
            synthesizer = SpectralSynthesizer(client, synth_cfg)
            sketch_post = copy.deepcopy(sketch0)
            sketch_post.energy = sdv_res0.final_energy
            with SpectralProbe(model, probe_cfg) as probe:
                probe._basis = {}
                probe.fit_basis(
                    pool_ids[pilot_idx],
                    pool_am[pilot_idx],
                    ref_input_ids=ref_ids,
                    ref_attention_mask=ref_am,
                )
                probe.energy = torch.from_numpy(sdv_res0.final_energy).to(probe.device, dtype=torch.float32)
                artifact = synthesizer.run_synthesis_round(
                    probe=probe,
                    selector=sdv_selector,
                    tokenizer=tok,
                    pool_texts=pool_texts,
                    pool_input_ids=pool_ids,
                    pool_attention_mask=pool_am,
                    pool_signed_proj=proj0,
                    sketch=sketch_post,
                    domain=domain,
                    max_seq_len=max_seq_len,
                )
            accepted_texts = artifact.accepted_texts
            synth_meta = {
                "descriptions": artifact.descriptions,
                "n_generated": len(artifact.generated_texts),
                "n_accepted": len(accepted_texts),
                "threshold_tau": artifact.threshold_tau,
                "acceptance_rate": round(artifact.acceptance_rate, 4),
                "generated_prices": artifact.generated_prices,
                "accepted_prices": artifact.accepted_prices,
                "checklist_prices": artifact.checklist_prices,
                "accepted_texts": accepted_texts,
                "sample_spectral": artifact.accepted_texts[:5],
                "sample_checklist": artifact.checklist_texts[:5],
            }
            save_json(synth_cache, synth_meta)
            print(
                f"  Synthesized {len(artifact.generated_texts)} docs -> kept {len(accepted_texts)} "
                f"(acc={artifact.acceptance_rate:.2f}, tau={artifact.threshold_tau:.3f})",
                flush=True,
            )
        if accepted_texts:
            synth_ids_tensor, synth_am_tensor = tokenize_texts(tok, accepted_texts, max_seq_len=max_seq_len)

    init_score_order = np.argsort(-sdv_res0.initial_scores) if ("sdv_sel" in all_methods or "sdv_full" in all_methods) else np.arange(n_pool)
    def make_online_refresh_fn(total_k: int, core_picks: List[int]):
        def _refresh(cur_model: torch.nn.Module, used_idx: List[int], remaining_count: int) -> List[int]:
            keep_n = max(1, int(round(total_k * 0.75)))
            n_new = max(1, total_k - keep_n)
            core_keep = list(core_picks[:keep_n])
            used_set = set(used_idx)
            top_cand = [int(i) for i in init_score_order if int(i) not in used_set][: min(n_pool, total_k * 2)]
            if not top_cand:
                return []
            print(f"    [SDV Refresh] Refreshing EK-FAC basis & rescoring {len(top_cand)} candidates (+{n_new} fresh)...", flush=True)
            with SpectralProbe(cur_model, probe_cfg) as probe:
                cur_sketch = probe.fit_basis(
                    pool_ids[pilot_idx],
                    pool_am[pilot_idx],
                    ref_input_ids=ref_ids,
                    ref_attention_mask=ref_am,
                )
                u_sub = core_keep[: min(len(core_keep), 256)]
                if u_sub:
                    u_proj, _, _ = probe.project_dataset(pool_ids[u_sub], pool_am[u_sub])
                    u_q = probe._projections_to_energy(u_proj)
                    probe.energy = torch.from_numpy(u_q.sum(axis=0)).to(probe.device, dtype=torch.float32)
                    cur_sketch = probe.snapshot()
                cur_proj, cur_losses, cur_toks = probe.project_dataset(pool_ids[top_cand], pool_am[top_cand])
            res = sdv_selector.select(cur_proj, cur_losses, cur_toks, cur_sketch, k_select=min(n_new, len(top_cand)))
            fresh_picks = [top_cand[i] for i in res.selected_indices]
            refreshed_epoch = core_keep + fresh_picks
            out_sched = []
            while len(out_sched) < remaining_count:
                out_sched.extend(refreshed_epoch)
            return out_sched[:remaining_count]
        return _refresh

    train_cfg = TrainConfig(
        model_name_or_path=model_path,
        learning_rate=lr,
        micro_batch_size=4,
        grad_accum_steps=8,
        epochs=epochs,
        max_seq_len=max_seq_len,
        dtype="bf16",
        eval_checkpoints=4,
    )

    for method in all_methods:
        method_seeds = [seeds[0]] if method == "full_corpus" else seeds
        saved["runs"].setdefault(method, {})
        for seed in method_seeds:
            skey = str(seed)
            if skey in saved["runs"][method]:
                print(f"  [SKIP] {method} seed={seed} already complete", flush=True)
                continue

            print(f"\n>>> Training {domain} | method={method} | seed={seed} <<<", flush=True)
            cur_ids, cur_am = pool_ids, pool_am
            refresh_fn = None

            if method == "random":
                sel = BaselineSelector.select_random(n_pool, k_select, seed=seed)
            elif method == "full_corpus":
                sel = list(range(n_pool))
            elif method == "sdv_sel":
                sel = selections["sdv_sel"]
                refresh_fn = make_online_refresh_fn(k_select, sel)
            elif method == "sdv_full":
                sel_real = list(selections["sdv_sel"])
                if synth_ids_tensor is not None and len(synth_ids_tensor) > 0:
                    n_syn = min(len(synth_ids_tensor), max(16, int(round(k_select * 0.08))))
                    cur_ids = torch.cat([pool_ids, synth_ids_tensor[:n_syn]], dim=0)
                    cur_am = torch.cat([pool_am, synth_am_tensor[:n_syn]], dim=0)
                    sel = sel_real[: k_select - n_syn] + list(range(n_pool, n_pool + n_syn))
                else:
                    sel = sel_real
                refresh_fn = make_online_refresh_fn(k_select, sel_real) if cur_ids is pool_ids else None
            else:
                sel = selections[method]

            record_traj = (seed == seeds[0]) and (method in ("random", "ekfac_influence", "sdv_sel", "sdv_full"))
            total_est_steps = max(1, int(round(len(sel) * epochs / 32)))
            def _cb(m_eval, step, toks_seen):
                if step >= total_est_steps or not record_traj:
                    return {}
                cap = 256 if domain in ("math", "biomed") else None
                return evaluate_domain(domain, m_eval, tok, domain_data, ppl_ids, ppl_am, fast_eval_cap=cap)

            run_cfg = copy.deepcopy(train_cfg)
            if method == "full_corpus":
                run_cfg.epochs = 1
                run_cfg.eval_checkpoints = 1

            res = train_on_selected(
                base_state_dict=base_state,
                model=model,
                input_ids=cur_ids,
                attention_mask=cur_am,
                selected_indices=sel,
                train_cfg=run_cfg,
                seed=seed,
                checkpoint_callback=_cb,
                online_refresh_fn=refresh_fn,
            )

            final_m = evaluate_domain(domain, model, tok, domain_data, ppl_ids, ppl_am, fast_eval_cap=None)
            if general_data:
                final_m["arc_c"] = eval_mcq_loglikelihood(model, tok, general_data["arc_c"])["accuracy"]
                final_m["mmlu"] = eval_mcq_loglikelihood(model, tok, general_data["mmlu"])["accuracy"]

            saved["runs"][method][skey] = {
                "final": final_m,
                "checkpoints": [c for c in res.checkpoint_metrics if "primary_metric" in c],
                "total_steps": res.total_steps,
                "total_tokens": res.total_tokens,
                "wall_time_sec": round(res.wall_time_sec, 2),
                "final_train_loss": round(res.train_losses[-1], 4),
            }
            save_json(out_path, saved)
            print(
                f"  DONE {method} seed={seed}: {final_m['metric_name']}={final_m['primary_metric']}%, "
                f"PPL={final_m['ppl']} ({res.wall_time_sec:.1f}s)",
                flush=True,
            )

    summary = {}
    for method, seed_map in saved["runs"].items():
        accs = [v["final"]["primary_metric"] for v in seed_map.values()]
        ppls = [v["final"]["ppl"] for v in seed_map.values()]
        if accs:
            summary[method] = {
                "mean_acc": round(float(np.mean(accs)), 2),
                "std_acc": round(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 2),
                "mean_ppl": round(float(np.mean(ppls)), 2),
                "std_ppl": round(float(np.std(ppls, ddof=1)) if len(ppls) > 1 else 0.0, 2),
                "n_seeds": len(accs),
            }
    saved["summary"] = summary
    save_json(out_path, saved)
    print(f"\n=== SUMMARY ({domain}, {budget_ratio*100:.0f}%) ===", flush=True)
    for m, s in summary.items():
        print(f"  {m:18s}: acc={s['mean_acc']:5.2f}±{s['std_acc']:.2f}% | ppl={s['mean_ppl']:.2f}", flush=True)

    del model, base_state
    gc.collect()
    torch.cuda.empty_cache()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=["math", "code", "biomed"], required=True)
    parser.add_argument("--model", default="models/OLMo-2-0425-1B-mid")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--budget-ratio", type=float, default=0.05)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--no-synthesis", action="store_true")
    parser.add_argument("--eval-general", action="store_true")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    run_domain_benchmark(
        domain=args.domain,
        model_path=args.model,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        budget_ratio=args.budget_ratio,
        seeds=args.seeds,
        methods=args.methods,
        epochs=args.epochs,
        lr=args.lr,
        enable_synthesis=not args.no_synthesis,
        eval_general=args.eval_general,
    )


if __name__ == "__main__":
    import copy
    main()

from __future__ import annotations

import argparse
import copy
import gc
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from baselines.selectors import BaselineSelector
from sdv.config import ProbeConfig, SelectionConfig, SynthesisConfig, TrainConfig
from sdv.data import load_json, save_json
from sdv.eval_bench import eval_gsm8k, eval_perplexity
from sdv.models import load_model_and_tokenizer, tokenize_texts, train_on_selected
from sdv.probe import SpectralProbe
from sdv.selector import SDVSelector
from sdv.synthesizer import DeepSeekClient, PairwiseJudge, SpectralSynthesizer


@torch.no_grad()
def generate_instruction_responses(
    model: torch.nn.Module,
    tokenizer,
    prompts: List[str],
    batch_size: int = 16,
    max_new_tokens: int = 200,
    dtype: str = "bf16",
) -> List[str]:
    device = next(model.parameters()).device
    compute_dtype = torch.bfloat16 if (dtype == "bf16" and device.type == "cuda") else torch.float32
    orig_side = tokenizer.padding_side
    orig_cache = model.config.use_cache
    model.eval()
    model.config.use_cache = True
    tokenizer.padding_side = "left"

    formatted = [f"### Instruction:\n{p}\n\n### Response:\n" for p in prompts]
    outputs: List[str] = []
    for start in range(0, len(formatted), batch_size):
        chunk = formatted[start : start + batch_size]
        enc = tokenizer(
            chunk, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.amp.autocast(
            device_type="cuda", dtype=compute_dtype, enabled=(compute_dtype == torch.bfloat16)
        ):
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                stop_strings=["### Instruction:", "\n\n###"],
                tokenizer=tokenizer,
            )
        decoded = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        outputs.extend([d.strip() for d in decoded])

    tokenizer.padding_side = orig_side
    model.config.use_cache = orig_cache
    return outputs


def run_thinned_pool_math(
    model: torch.nn.Module,
    base_state: Dict[str, torch.Tensor],
    tok,
    data_dir: Path,
    results_dir: Path,
    model_tag: str = "OLMo-2-0425-1B-mid",
    seeds: List[int] = [17, 29, 43],
    max_seq_len: int = 512,
) -> Dict[str, Any]:
    print("\n=== Table 7: Thinned-Pool Synthesis (Removing Top 10% Target-Direction Prices) ===", flush=True)
    math_data = load_json(data_dir / "math.json")
    pool_texts = [r["text"] for r in math_data["pool"]]
    ref_texts = math_data["reference"]
    ppl_texts = math_data["ppl_eval"]

    n_pool = len(pool_texts)
    k_select = max(32, int(round(n_pool * 0.05)))
    pool_ids, pool_am = tokenize_texts(tok, pool_texts, max_seq_len=max_seq_len)
    ref_ids, ref_am = tokenize_texts(tok, ref_texts, max_seq_len=max_seq_len)
    ppl_ids, ppl_am = tokenize_texts(tok, ppl_texts, max_seq_len=max_seq_len)

    model.load_state_dict(base_state, strict=True)
    pilot_idx = np.random.default_rng(1222).choice(n_pool, size=192, replace=False)
    probe_cfg = ProbeConfig(rank_per_layer=64, dtype="bf16", scan_batch_size=12, max_seq_len=max_seq_len)
    selector = SDVSelector(SelectionConfig(budget_ratio=0.05, use_exact_marginal=True, use_saturation=True))

    scan_cache_path = Path("cache") / f"scan_{model_tag}_math_{n_pool}_r64.npz"
    if scan_cache_path.exists():
        print(f"  Loading cached EK-FAC scan from {scan_cache_path}...", flush=True)
        with np.load(scan_cache_path, allow_pickle=False) as z:
            proj = z["proj0"]
            losses = z["losses0"]
            toks = z["toks0"]
            from sdv.probe import SpectralSketch
            sketch = SpectralSketch(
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
        scores = selector.score_candidates(proj, losses, toks, sketch)["exact_marginal"]
    else:
        with SpectralProbe(model, probe_cfg) as probe:
            sketch = probe.fit_basis(pool_ids[pilot_idx], pool_am[pilot_idx], ref_input_ids=ref_ids, ref_attention_mask=ref_am)
            proj, losses, toks = probe.project_dataset(pool_ids, pool_am)
            scores = selector.score_candidates(proj, losses, toks, sketch)["exact_marginal"]

    cutoff = float(np.quantile(scores, 0.90))
    thinned_elig = scores < cutoff
    print(f"  Thinned pool eligible: {int(thinned_elig.sum())}/{n_pool} (removed top decile)", flush=True)

    sel_nosyn = selector.select(proj, losses, toks, sketch, k_select=k_select, eligible_mask=thinned_elig)

    synth_cache = results_dir / "synth_math.json"
    if synth_cache.exists():
        accepted_texts = load_json(synth_cache)["accepted_texts"]
    else:
        client = DeepSeekClient()
        synthesizer = SpectralSynthesizer(client, SynthesisConfig(num_target_directions=10, docs_per_direction=8))
        with SpectralProbe(model, probe_cfg) as probe:
            probe.fit_basis(pool_ids[pilot_idx], pool_am[pilot_idx], ref_input_ids=ref_ids, ref_attention_mask=ref_am)
            art = synthesizer.run_synthesis_round(
                probe, selector, tok, pool_texts, pool_ids, pool_am, proj, sketch, domain="mathematics", max_seq_len=max_seq_len
            )
            accepted_texts = art.accepted_texts

    syn_ids, syn_am = tokenize_texts(tok, accepted_texts, max_seq_len=max_seq_len)
    n_syn = min(len(syn_ids), max(24, int(round(k_select * 0.20))))
    comb_ids = torch.cat([pool_ids, syn_ids[:n_syn]], dim=0)
    comb_am = torch.cat([pool_am, syn_am[:n_syn]], dim=0)
    sel_with_syn = sel_nosyn.selected_indices[: k_select - n_syn] + list(range(n_pool, n_pool + n_syn))

    train_cfg = TrainConfig(learning_rate=1.5e-5, micro_batch_size=4, grad_accum_steps=8, epochs=2, max_seq_len=max_seq_len, eval_checkpoints=1)
    out: Dict[str, Any] = {"n_removed_top_decile": int((~thinned_elig).sum()), "n_synth_used": n_syn, "runs": {}}

    for name, c_ids, c_am, sel in (
        ("thinned_wo_synthesis", pool_ids, pool_am, sel_nosyn.selected_indices),
        ("thinned_sdv_full", comb_ids, comb_am, sel_with_syn),
    ):
        out["runs"][name] = {}
        for seed in seeds:
            train_on_selected(base_state, model, c_ids, c_am, sel, train_cfg, seed=seed)
            gsm = eval_gsm8k(model, tok, math_data["fewshot"], math_data["test"], batch_size=80)
            ppl = eval_perplexity(model, ppl_ids, ppl_am, batch_size=8)
            out["runs"][name][str(seed)] = {"gsm8k": gsm["accuracy"], "ppl": round(ppl, 3)}
            print(f"  {name} seed={seed}: GSM8K={gsm['accuracy']}%, PPL={ppl:.2f}", flush=True)

    m_full = float(np.mean([v["gsm8k"] for v in out["runs"]["thinned_sdv_full"].values()]))
    m_nosyn = float(np.mean([v["gsm8k"] for v in out["runs"]["thinned_wo_synthesis"].values()]))
    p_full = float(np.mean([v["ppl"] for v in out["runs"]["thinned_sdv_full"].values()]))
    p_nosyn = float(np.mean([v["ppl"] for v in out["runs"]["thinned_wo_synthesis"].values()]))
    out["summary"] = {
        "sdv_full_gsm8k": round(m_full, 2),
        "wo_synthesis_gsm8k": round(m_nosyn, 2),
        "gsm8k_gap": round(m_full - m_nosyn, 2),
        "sdv_full_ppl": round(p_full, 2),
        "wo_synthesis_ppl": round(p_nosyn, 2),
        "ppl_gap": round(p_nosyn - p_full, 2),
    }
    print(f"  THINNED POOL SUMMARY: {out['summary']}", flush=True)
    return out


def run_post_training_g7(
    model: torch.nn.Module,
    base_state: Dict[str, torch.Tensor],
    tok,
    data_dir: Path,
    results_dir: Path,
    max_seq_len: int = 512,
) -> Dict[str, Any]:
    print("\n=== Post-Training Spectral Synthesis & Appendix G.7 DeepSeek-V4.1-Flash Judge ===", flush=True)
    inst_data = load_json(data_dir / "instruction.json")
    pool_texts = [r["text"] for r in inst_data["pool"]]
    ref_texts = inst_data["reference"]
    eval_prompts = inst_data["eval_prompts"][:50]

    n_pool = len(pool_texts)
    k_sel = 400
    pool_ids, pool_am = tokenize_texts(tok, pool_texts, max_seq_len=max_seq_len)
    ref_ids, ref_am = tokenize_texts(tok, ref_texts, max_seq_len=max_seq_len)

    model.load_state_dict(base_state, strict=True)
    pilot_idx = np.random.default_rng(1222).choice(n_pool, size=128, replace=False)
    probe_cfg = ProbeConfig(rank_per_layer=64, dtype="bf16", scan_batch_size=12, max_seq_len=max_seq_len)
    selector = SDVSelector(SelectionConfig(budget_ratio=k_sel / n_pool, use_exact_marginal=True, use_saturation=True))

    with SpectralProbe(model, probe_cfg) as probe:
        sketch = probe.fit_basis(pool_ids[pilot_idx], pool_am[pilot_idx], ref_input_ids=ref_ids, ref_attention_mask=ref_am)
        proj, losses, toks = probe.project_dataset(pool_ids, pool_am)
        sdv_sel = selector.select(proj, losses, toks, sketch, k_select=k_sel)

        client = DeepSeekClient()
        synthesizer = SpectralSynthesizer(
            client,
            SynthesisConfig(
                num_target_directions=8,
                docs_per_direction=6,
                price_threshold_quantile=0.35,
            ),
        )
        sketch_post = copy.deepcopy(sketch)
        sketch_post.energy = sdv_sel.final_energy
        probe.energy = torch.from_numpy(sdv_sel.final_energy).to(probe.device, dtype=torch.float32)
        art = synthesizer.run_synthesis_round(
            probe=probe,
            selector=selector,
            tokenizer=tok,
            pool_texts=pool_texts,
            pool_input_ids=pool_ids,
            pool_attention_mask=pool_am,
            pool_signed_proj=proj,
            sketch=sketch_post,
            domain="instruction-following (formatted as ### Instruction: ... ### Response: ...)",
            max_seq_len=max_seq_len,
            also_generate_checklist_control=True,
        )

    train_cfg = TrainConfig(learning_rate=1.5e-5, micro_batch_size=4, grad_accum_steps=8, epochs=2, max_seq_len=max_seq_len, eval_checkpoints=1)

    rand_idx = BaselineSelector.select_random(n_pool, k_sel, seed=17)
    train_on_selected(base_state, model, pool_ids, pool_am, rand_idx, train_cfg, seed=17)
    ref_answers = generate_instruction_responses(model, tok, eval_prompts)

    ck_texts = art.checklist_texts[:40]
    if ck_texts:
        ck_ids, ck_am = tokenize_texts(tok, ck_texts, max_seq_len=max_seq_len)
        c_ids = torch.cat([pool_ids, ck_ids], dim=0)
        c_am = torch.cat([pool_am, ck_am], dim=0)
        ck_sel = rand_idx[: k_sel - len(ck_texts)] + list(range(n_pool, n_pool + len(ck_texts)))
    else:
        c_ids, c_am, ck_sel = pool_ids, pool_am, rand_idx
    train_on_selected(base_state, model, c_ids, c_am, ck_sel, train_cfg, seed=17)
    ck_answers = generate_instruction_responses(model, tok, eval_prompts)

    sp_texts = art.accepted_texts[:40]
    if sp_texts:
        sp_ids, sp_am = tokenize_texts(tok, sp_texts, max_seq_len=max_seq_len)
        s_ids = torch.cat([pool_ids, sp_ids], dim=0)
        s_am = torch.cat([pool_am, sp_am], dim=0)
        sp_sel = sdv_sel.selected_indices[: k_sel - len(sp_texts)] + list(range(n_pool, n_pool + len(sp_texts)))
    else:
        s_ids, s_am, sp_sel = pool_ids, pool_am, sdv_sel.selected_indices
    train_on_selected(base_state, model, s_ids, s_am, sp_sel, train_cfg, seed=17)
    sdv_answers = generate_instruction_responses(model, tok, eval_prompts)

    judge = PairwiseJudge(DeepSeekClient(), max_workers=6)
    res_ck_vs_ref = judge.evaluate(eval_prompts, ck_answers, ref_answers)
    res_sdv_vs_ref = judge.evaluate(eval_prompts, sdv_answers, ref_answers)
    res_sdv_vs_ck = judge.evaluate(eval_prompts, sdv_answers, ck_answers)

    pool_prices = (selector.score_candidates(proj, losses, toks, sketch)["exact_marginal"] * 1e3).tolist()

    result = {
        "n_eval_prompts": len(eval_prompts),
        "judge_model": judge.client.model,
        "checklist_vs_generic_win_rate_pct": res_ck_vs_ref["win_rate_pct"],
        "sdv_vs_generic_win_rate_pct": res_sdv_vs_ref["win_rate_pct"],
        "sdv_vs_checklist_win_rate_pct": res_sdv_vs_ck["win_rate_pct"],
        "synthesis_stats": {
            "n_generated": len(art.generated_texts),
            "n_accepted": len(art.accepted_texts),
            "acceptance_rate": round(art.acceptance_rate, 4),
            "threshold_tau": round(art.threshold_tau, 4),
            "mean_pool_price": round(float(np.mean(pool_prices)), 4),
            "mean_checklist_price": round(float(np.mean(art.checklist_prices)) if art.checklist_prices else 0.0, 4),
            "mean_spectral_kept_price": round(float(np.mean(art.accepted_prices)) if art.accepted_prices else 0.0, 4),
            "descriptions": art.descriptions,
            "sample_spectral_excerpts": [
                {"text": t[:350], "price": round(p, 3)}
                for t, p in zip(art.accepted_texts[:3], art.accepted_prices[:3])
            ],
            "sample_checklist_excerpts": [
                {"text": t[:350], "price": round(p, 3)}
                for t, p in zip(art.checklist_texts[:3], art.checklist_prices[:3])
            ],
        },
        "price_distributions": {
            "pool_sample": [round(x, 4) for x in pool_prices[:200]],
            "kept_spectral": [round(x, 4) for x in art.accepted_prices],
            "checklist": [round(x, 4) for x in art.checklist_prices],
        },
    }
    print(
        f"  G.7 JUDGE RESULTS (DeepSeek-V4.1-Flash): SDV vs Generic={res_sdv_vs_ref['win_rate_pct']}% | "
        f"Checklist vs Generic={res_ck_vs_ref['win_rate_pct']}% | SDV vs Checklist={res_sdv_vs_ck['win_rate_pct']}%",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/OLMo-2-0425-1B-mid")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    args = parser.parse_args()

    model, tok = load_model_and_tokenizer(args.model, dtype="bf16", local_files_only=True)
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    out = {
        "thinned_pool_table7": run_thinned_pool_math(
            model, base_state, tok, args.data_dir, args.results_dir, model_tag=Path(args.model).name, seeds=args.seeds
        ),
        "post_training_g7": run_post_training_g7(
            model, base_state, tok, args.data_dir, args.results_dir
        ),
    }
    save_json(args.results_dir / "synthesis_and_g7.json", out)
    print(f"\nSaved synthesis & G.7 results -> {args.results_dir / 'synthesis_and_g7.json'}", flush=True)


if __name__ == "__main__":
    main()

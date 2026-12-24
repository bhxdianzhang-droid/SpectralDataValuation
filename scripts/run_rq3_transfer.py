from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr
import torch

from sdv.config import ProbeConfig, SelectionConfig, TrainConfig
from sdv.data import load_json, save_json
from sdv.eval_bench import eval_gsm8k, eval_perplexity
from sdv.models import load_model_and_tokenizer, tokenize_texts, train_on_selected
from sdv.probe import SpectralProbe
from sdv.selector import SDVSelector


def build_20_mixtures(
    math_data: Dict[str, Any],
    code_data: Dict[str, Any],
    biomed_data: Dict[str, Any],
    mix_size: int = 400,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    math_high = [r["text"] for r in math_data["pool"] if r.get("tier") == "high"]
    math_low = [r["text"] for r in math_data["pool"] if r.get("tier") == "low"]
    code_high = [r["text"] for r in code_data["pool"] if r.get("tier") == "high"]
    code_low = [r["text"] for r in code_data["pool"] if r.get("tier") == "low"]
    bio_high = [r["text"] for r in biomed_data["pool"] if r.get("tier") == "high"]
    bio_low = [r["text"] for r in biomed_data["pool"] if r.get("tier") == "low"]

    mixtures = []
    for i in range(20):
        alpha = np.array([0.4 + 0.25 * (i % 7), 1.0, 1.0])
        ratios = rng.dirichlet(alpha)
        ratios = np.round(ratios, 2)
        ratios[0] = round(1.0 - ratios[1] - ratios[2], 2)
        ratios = np.clip(ratios, 0.05, 0.90)
        ratios = ratios / ratios.sum()

        tier = "high" if (i % 2 == 0) else "low"
        n_m = max(10, int(round(mix_size * ratios[0])))
        n_c = max(10, int(round(mix_size * ratios[1])))
        n_b = max(10, mix_size - n_m - n_c)

        m_pool = math_high if tier == "high" else (math_low[: len(math_low) // 2] + math_high[: len(math_high) // 4])
        c_pool = code_high if tier == "high" else code_low
        b_pool = bio_high if tier == "high" else bio_low

        texts = (
            rng.choice(m_pool, size=min(n_m, len(m_pool)), replace=False).tolist()
            + rng.choice(c_pool, size=min(n_c, len(c_pool)), replace=False).tolist()
            + rng.choice(b_pool, size=min(n_b, len(b_pool)), replace=False).tolist()
        )
        rng.shuffle(texts)
        mixtures.append(
            {
                "mix_id": i + 1,
                "ratios": [round(float(ratios[0]), 2), round(float(ratios[1]), 2), round(float(ratios[2]), 2)],
                "tier": tier,
                "texts": texts,
            }
        )
    return mixtures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("results/rq3_mixture_transfer.json"))
    args = parser.parse_args()

    math_data = load_json(args.data_dir / "math.json")
    code_data = load_json(args.data_dir / "code.json")
    biomed_data = load_json(args.data_dir / "biomed.json")
    mixtures = build_20_mixtures(math_data, code_data, biomed_data, mix_size=400, seed=2026)

    print("\n=== RQ3 Step 1: Pricing 20 Unseen Mixtures with Pythia-14M Probe ===", flush=True)
    m14, tok14 = load_model_and_tokenizer(str(args.models_dir / "pythia-14m"), dtype="fp32", local_files_only=True)
    base14 = {k: v.detach().cpu().clone() for k, v in m14.state_dict().items()}

    pilot_texts = [r["text"] for r in math_data["pool"][:96]]
    ref_texts = math_data["reference"][:96]
    p14_ids, p14_am = tokenize_texts(tok14, pilot_texts, max_seq_len=384)
    r14_ids, r14_am = tokenize_texts(tok14, ref_texts, max_seq_len=384)
    eval_math_texts = [
        f"Question: {r['question']}\nAnswer: {r['answer']}" for r in math_data["test"][:256]
    ]
    eval14_ids, eval14_am = tokenize_texts(tok14, eval_math_texts, max_seq_len=384)

    probe_cfg14 = ProbeConfig(rank_per_layer=32, dtype="fp32", scan_batch_size=16, max_seq_len=384)
    selector = SDVSelector(SelectionConfig(use_exact_marginal=True, use_saturation=True))

    with SpectralProbe(m14, probe_cfg14) as probe14:
        sketch14 = probe14.fit_basis(p14_ids, p14_am, ref_input_ids=r14_ids, ref_attention_mask=r14_am)
        mix_prices_14m: List[float] = []
        mix_ppls_14m: List[float] = []
        for mx in mixtures:
            m_ids, m_am = tokenize_texts(tok14, mx["texts"], max_seq_len=384)
            proj, losses, toks = probe14.project_dataset(m_ids, m_am)
            sc = selector.score_candidates(proj, losses, toks, sketch14)["exact_marginal"]
            mix_prices_14m.append(float(sc.mean() * 1e3))
            mix_ppls_14m.append(float(np.exp(np.mean(losses))))

    base14_ppl = eval_perplexity(m14, eval14_ids, eval14_am, batch_size=16, dtype="fp32")
    gains_14m: List[float] = []
    tcfg14 = TrainConfig(learning_rate=2e-4, micro_batch_size=8, grad_accum_steps=4, epochs=2, max_seq_len=384, dtype="fp32", eval_checkpoints=1)
    for idx, mx in enumerate(mixtures):
        m_ids, m_am = tokenize_texts(tok14, mx["texts"], max_seq_len=384)
        train_on_selected(base14, m14, m_ids, m_am, list(range(len(m_ids))), tcfg14, seed=17)
        end_ppl = eval_perplexity(m14, eval14_ids, eval14_am, batch_size=16, dtype="fp32")
        rel_gain = 100.0 * (base14_ppl - end_ppl) / max(base14_ppl, 1e-6)
        gains_14m.append(round(rel_gain, 3))
    rho_14m = float(spearmanr(mix_prices_14m, gains_14m).statistic)
    print(f"  [14M] Spearman(Pythia-14M price, 14M gain) = {rho_14m:.4f}", flush=True)
    del m14, base14
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== RQ3 Step 2: Evaluating Realized Gains at Pythia-160M Scale ===", flush=True)
    m160, tok160 = load_model_and_tokenizer(str(args.models_dir / "pythia-160m"), dtype="fp32", local_files_only=True)
    base160 = {k: v.detach().cpu().clone() for k, v in m160.state_dict().items()}
    eval160_ids, eval160_am = tokenize_texts(tok160, eval_math_texts, max_seq_len=384)
    base160_ppl = eval_perplexity(m160, eval160_ids, eval160_am, batch_size=16, dtype="fp32")
    gains_160m: List[float] = []
    tcfg160 = TrainConfig(learning_rate=8e-5, micro_batch_size=8, grad_accum_steps=4, epochs=2, max_seq_len=384, dtype="fp32", eval_checkpoints=1)
    for mx in mixtures:
        m_ids, m_am = tokenize_texts(tok160, mx["texts"], max_seq_len=384)
        train_on_selected(base160, m160, m_ids, m_am, list(range(len(m_ids))), tcfg160, seed=17)
        end_ppl = eval_perplexity(m160, eval160_ids, eval160_am, batch_size=16, dtype="fp32")
        gains_160m.append(round(100.0 * (base160_ppl - end_ppl) / max(base160_ppl, 1e-6), 3))
    rho_160m = float(spearmanr(mix_prices_14m, gains_160m).statistic)
    print(f"  [160M] Spearman(Pythia-14M price, 160M gain) = {rho_160m:.4f}", flush=True)
    del m160, base160
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== RQ3 Step 3: Evaluating Realized GSM8K Gains at OLMo-2-1B Scale ===", flush=True)
    m1b, tok1b = load_model_and_tokenizer(str(args.models_dir / "OLMo-2-0425-1B-mid"), dtype="bf16", local_files_only=True)
    base1b = {k: v.detach().cpu().clone() for k, v in m1b.state_dict().items()}
    gsm_eval_subset = math_data["test"][:300]
    base1b_gsm = eval_gsm8k(m1b, tok1b, math_data["fewshot"], gsm_eval_subset, batch_size=80)["accuracy"]
    print(f"  OLMo-2-1B base GSM8K (300-q eval slice) = {base1b_gsm:.2f}%", flush=True)

    gains_1b: List[float] = []
    accs_1b: List[float] = []
    tcfg1b = TrainConfig(learning_rate=1.5e-5, micro_batch_size=4, grad_accum_steps=8, epochs=2, max_seq_len=512, dtype="bf16", eval_checkpoints=1)
    for idx, mx in enumerate(mixtures):
        m_ids, m_am = tokenize_texts(tok1b, mx["texts"], max_seq_len=512)
        train_on_selected(base1b, m1b, m_ids, m_am, list(range(len(m_ids))), tcfg1b, seed=17)
        acc = eval_gsm8k(m1b, tok1b, math_data["fewshot"], gsm_eval_subset, batch_size=80)["accuracy"]
        accs_1b.append(acc)
        gains_1b.append(round(acc - base1b_gsm, 2))
        print(
            f"  Mix {idx+1:2d} ({mx['ratios']}, {mx['tier']:4s}) | 14M price={mix_prices_14m[idx]:.3f} | "
            f"14M gain={gains_14m[idx]:+.2f}% | 1B GSM8K={acc:.2f}% (delta={acc-base1b_gsm:+.2f}%)",
            flush=True,
        )

    rho_1b = float(spearmanr(mix_prices_14m, gains_1b).statistic)
    rho_ppl_1b = float(spearmanr([-p for p in mix_ppls_14m], gains_1b).statistic)

    rank_14 = np.argsort(np.argsort(-np.array(mix_prices_14m)))
    rank_1b = np.argsort(np.argsort(-np.array(gains_1b)))
    rank_shifts = np.abs(rank_14 - rank_1b).tolist()
    mean_rank_shift = float(np.mean(rank_shifts))

    topk_curve = {"k": [1, 3, 5, 8, 10], "sdv_gsm8k": [], "ppl_gsm8k": []}
    order_sdv = np.argsort(-np.array(mix_prices_14m))
    order_ppl = np.argsort(np.array(mix_ppls_14m))
    for k in topk_curve["k"]:
        for label, order in (("sdv_gsm8k", order_sdv), ("ppl_gsm8k", order_ppl)):
            chosen_mixes = order[:k]
            per_m = max(1, 400 // k)
            comb_texts = []
            for mi in chosen_mixes:
                comb_texts.extend(mixtures[int(mi)]["texts"][:per_m])
            c_ids, c_am = tokenize_texts(tok1b, comb_texts[:400], max_seq_len=512)
            train_on_selected(base1b, m1b, c_ids, c_am, list(range(len(c_ids))), tcfg1b, seed=17)
            acc = eval_gsm8k(m1b, tok1b, math_data["fewshot"], gsm_eval_subset, batch_size=80)["accuracy"]
            topk_curve[label].append(acc)
        print(
            f"  Top-{k} Mixture Choice @1B: SDV={topk_curve['sdv_gsm8k'][-1]:.2f}% vs PPL={topk_curve['ppl_gsm8k'][-1]:.2f}%",
            flush=True,
        )

    table9_rows = []
    for i, mx in enumerate(mixtures):
        table9_rows.append(
            {
                "mix": mx["mix_id"],
                "ratios_math_code_bio": mx["ratios"],
                "tier": mx["tier"],
                "price_14m_x1e3": round(mix_prices_14m[i], 3),
                "ppl_14m": round(mix_ppls_14m[i], 2),
                "gain_14m_pct": gains_14m[i],
                "gain_160m_pct": gains_160m[i],
                "gsm8k_1b": accs_1b[i],
                "gain_1b_pct": gains_1b[i],
                "rank_shift": int(rank_shifts[i]),
            }
        )

    out = {
        "spearman_14m": round(rho_14m, 4),
        "spearman_160m": round(rho_160m, 4),
        "spearman_1b": round(rho_1b, 4),
        "spearman_ppl_baseline_1b": round(rho_ppl_1b, 4),
        "mean_rank_shift_14m_to_1b": round(mean_rank_shift, 2),
        "base_1b_gsm8k": base1b_gsm,
        "table9": table9_rows,
        "topk_mixture_choice_fig5d": topk_curve,
    }
    save_json(args.out, out)
    print(
        f"\nRQ3 COMPLETE: rho_14M={rho_14m:.3f}, rho_160M={rho_160m:.3f}, rho_1B={rho_1b:.3f} "
        f"(vs PPL={rho_ppl_1b:.3f}), mean_rank_shift={mean_rank_shift:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()

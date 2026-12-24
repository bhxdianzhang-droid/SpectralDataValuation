from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from sdv.config import ProbeConfig, SelectionConfig
from sdv.data import load_json, save_json
from sdv.eval_bench import eval_induction_head_score
from sdv.models import tokenize_texts
from sdv.probe import SpectralProbe
from sdv.selector import SDVSelector


def build_from_scratch_pool(data_dir: Path, seed: int = 42) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    math_data = load_json(data_dir / "math.json")
    code_data = load_json(data_dir / "code.json")
    biomed_data = load_json(data_dir / "biomed.json")

    docs: List[Dict[str, Any]] = []
    templates = [
        "and so it goes: {a} + {a} = {b}, and {b} + {b} = {c}, and {c} + {c} = {d}, repeating step by step: ",
        "item_{a}: key_{b} -> val_{c}; item_{a}: key_{b} -> val_{c}; item_{d}: key_{e} -> val_{f}; ",
        "\\begin{{align}} x_{{{a}}} &= {b} x_{{{c}}} + {d} \\\\ x_{{{b}}} &= {c} x_{{{d}}} + {e} \\end{{align}} ",
    ]
    for i in range(600):
        a, b, c, d, e, f = rng.integers(1, 50, size=6)
        base = templates[i % len(templates)].format(a=a, b=b, c=c, d=d, e=e, f=f)
        seq = " ".join([base] * 6)
        docs.append({"text": seq, "kind": "structured_repetitive"})

    for r in code_data["pool"][:900]:
        docs.append({"text": r["text"], "kind": "code"})
    for r in math_data["pool"][:900]:
        docs.append({"text": r["text"], "kind": "math"})
    for r in biomed_data["pool"][:800]:
        docs.append({"text": r["text"], "kind": "prose_biomed"})

    rng.shuffle(docs)
    return docs


TABLE11_PROBES = [
    (
        "Early",
        "and so it goes: 1 + 1 = 2, and 2 + 2 = 4, and 4 + 4 = 8, and so on, and so on, until the pattern is the whole of the sentence. 1 + 1 = 2, 2 + 2 = 4, 4 + 4 = 8.",
    ),
    (
        "Middle",
        "Although the committee, which had met twice before, approved the measure, the dissenters, whose names were read aloud, declined to sign the final resolution.",
    ),
    (
        "Late",
        "If every box holds at most two keys and no two shelves share a colour, how many distinct ways can the third shelf fail to satisfy the parity constraint?",
    ),
    (
        "Control",
        "The harbour town wakes early. Boats return with the night's catch, and the market opens by seven, as it does every morning along the quiet stone pier.",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out", type=Path, default=Path("results/rq2_emergence.json"))
    args = parser.parse_args()

    print("\n=== From-Scratch Induction-Head Emergence (Pythia-14M, Random Init) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(args.models_dir / "pythia-14m"), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(str(args.models_dir / "pythia-14m"), local_files_only=True)
    cfg.use_cache = False

    docs = build_from_scratch_pool(args.data_dir, seed=42)
    texts = [d["text"] for d in docs]
    pool_ids, pool_am = tokenize_texts(tok, texts, max_seq_len=256)
    probe_texts = [p[1] for p in TABLE11_PROBES]
    t11_ids, t11_am = tokenize_texts(tok, probe_texts, max_seq_len=256)

    torch.manual_seed(1234)
    init_model = AutoModelForCausalLM.from_config(cfg).float().cuda()
    base_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    del init_model

    n_pool = len(pool_ids)
    pilot_idx = np.arange(0, 128)
    eval_every = 20
    refresh_every = 160

    probe_cfg = ProbeConfig(
        rank_per_layer=32,
        dtype="fp32",
        scan_batch_size=32,
        max_seq_len=256,
        normalize_projections=False,
        use_signed_alignment=False,
        stiff_alpha=0.1,
    )
    selector = SDVSelector(
        SelectionConfig(use_exact_marginal=True, use_saturation=True, use_learnability_gate=True)
    )

    trajectories: Dict[str, List[Dict[str, Any]]] = {}
    curriculum_prices: Dict[str, List[float]] = {k: [] for k, _ in TABLE11_PROBES}
    curriculum_steps: List[int] = []

    for arm in ("corpus", "ekfac", "sdv"):
        print(f"\n>>> From-scratch arm: {arm} ({args.steps} steps) <<<", flush=True)
        model = AutoModelForCausalLM.from_config(cfg).float().cuda()
        model.load_state_dict(base_state, strict=True)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.05)

        rng = np.random.default_rng(17)
        traj = []
        order_queue: List[int] = rng.permutation(n_pool).tolist()
        cursor = 0
        ekfac_scored = False

        s0 = eval_induction_head_score(model, cfg.vocab_size)
        traj.append({"step": 0, "prefix_score": s0["prefix_score_top8"], "max_head": s0["max_head_score"]})

        for step in range(1, args.steps + 1):
            warmup = max(20, args.steps // 10)
            if step <= warmup:
                lr = 3e-4 * (step / warmup)
            else:
                prog = (step - warmup) / max(1, args.steps - warmup)
                lr = 3e-4 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr

            if arm == "ekfac" and not ekfac_scored and step == 20:
                ekfac_scored = True
                with SpectralProbe(model, probe_cfg) as probe:
                    sk = probe.fit_basis(pool_ids[pilot_idx], pool_am[pilot_idx])
                    proj, losses, toks = probe.project_dataset(pool_ids, pool_am)
                    sc = selector.score_candidates(proj, losses, toks, sk, normalize_projections=False, use_signed_alignment=False)["energy_only"]
                order_queue = np.argsort(-sc).tolist()
                cursor = 0

            elif arm == "sdv" and (step == 20 or (step > 20 and step % refresh_every == 0)):
                with SpectralProbe(model, probe_cfg) as probe:
                    sk = probe.fit_basis(pool_ids[pilot_idx], pool_am[pilot_idx])
                    proj, losses, toks = probe.project_dataset(pool_ids, pool_am)
                    t11_p, t11_l, t11_t = probe.project_dataset(t11_ids, t11_am)
                    t11_sc = selector.score_candidates(
                        t11_p, t11_l, t11_t, sk, normalize_projections=False, use_signed_alignment=False
                    )["first_order_price"] * 1e3
                    curriculum_steps.append(step)
                    for j, (stage_lbl, _) in enumerate(TABLE11_PROBES):
                        curriculum_prices[stage_lbl].append(round(float(t11_sc[j]), 3))

                k_block = min(n_pool, refresh_every * args.batch_size)
                res = selector.select(
                    proj, losses, toks, sk, k_select=k_block, normalize_projections=False, use_signed_alignment=False
                )
                order_queue = res.selected_indices
                cursor = 0

            batch_ids = []
            for _ in range(args.batch_size):
                if cursor >= len(order_queue):
                    cursor = 0
                    if arm == "corpus":
                        rng.shuffle(order_queue)
                batch_ids.append(order_queue[cursor])
                cursor += 1

            model.train()
            b_ids = pool_ids[batch_ids].cuda()
            b_am = pool_am[batch_ids].cuda()
            lbl = b_ids.clone()
            lbl[b_am == 0] = -100
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids=b_ids, attention_mask=b_am, labels=lbl, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()

            if step % eval_every == 0 or step == args.steps:
                sc_ind = eval_induction_head_score(model, cfg.vocab_size)
                traj.append(
                    {
                        "step": step,
                        "prefix_score": sc_ind["prefix_score_top8"],
                        "max_head": sc_ind["max_head_score"],
                        "loss": round(float(loss.item()), 4),
                    }
                )
                if step % (eval_every * 5) == 0 or step == args.steps:
                    print(
                        f"  [{arm:6s}] step {step:4d}/{args.steps} | loss={loss.item():.3f} | "
                        f"prefix_score={sc_ind['prefix_score_top8']:.4f}",
                        flush=True,
                    )

        trajectories[arm] = traj
        del model, opt
        torch.cuda.empty_cache()

    plateau = max(p["prefix_score"] for arm_t in trajectories.values() for p in arm_t)
    threshold_sweep = []
    for frac in (0.5, 0.6, 0.7, 0.8, 0.9):
        thresh = round(frac * plateau, 4)
        def _first_cross(arm_name: str) -> int | None:
            for pt in trajectories[arm_name]:
                if pt["prefix_score"] >= thresh:
                    return pt["step"]
            return None
        s_sdv = _first_cross("sdv")
        s_corp = _first_cross("corpus")
        s_ek = _first_cross("ekfac")
        ratio = round(s_corp / s_sdv, 2) if (s_sdv and s_corp) else None
        threshold_sweep.append(
            {
                "fraction": frac,
                "score_threshold": thresh,
                "sdv_step": s_sdv,
                "ekfac_step": s_ek,
                "corpus_step": s_corp,
                "speedup_ratio": ratio,
            }
        )

    out = {
        "steps": args.steps,
        "batch_size": args.batch_size,
        "plateau_score": round(plateau, 4),
        "threshold_sweep_table6": threshold_sweep,
        "trajectories": trajectories,
        "curriculum_steps": curriculum_steps,
        "curriculum_prices_table11": curriculum_prices,
    }
    save_json(args.out, out)
    print("\n=== TABLE 6 EMERGENCE THRESHOLD SWEEP ===", flush=True)
    for row in threshold_sweep:
        print(f"  {row['fraction']:.1f}x plateau ({row['score_threshold']:.3f}): SDV={row['sdv_step']} | EK-FAC={row['ekfac_step']} | Corpus={row['corpus_step']} | ratio={row['speedup_ratio']}x", flush=True)


if __name__ == "__main__":
    main()

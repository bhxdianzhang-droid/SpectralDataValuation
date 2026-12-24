from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def _load(p: Path) -> Dict[str, Any] | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> None:
    res_dir = Path("results")
    lines = ["# Spectral Data Valuation (SDV) — Empirical Summary\n"]
    summary_payload: Dict[str, Any] = {}

    rq1_data: Dict[str, Any] = {}
    for fname in ("rq1_prospective.json", "rq1_prospective_mid.json"):
        d = _load(res_dir / fname)
        if not d:
            continue
        rq1_data[fname] = {}
        lines.append(f"## RQ1: Prospective Validity (`{fname}`)\n")
        lines.append("| Model | SDV ρ | Static ρ | GradNorm ρ | PPL ρ | 3-Way Overlap (Rand) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for m, info in d.items():
            c = info["overall_prospective_correlation"]
            ov = info["three_instrument_overlap"][-1] if info.get("three_instrument_overlap") else {}
            rq1_data[fname][m] = {
                "sdv_spearman": c["sdv_spearman"],
                "static_spearman": c["static_spearman"],
                "grad_norm_spearman": c["grad_norm_spearman"],
                "ppl_spearman": c["ppl_spearman"],
                "mean_three_way_overlap": ov.get("mean_three_way_overlap", 0.0),
                "random_baseline": ov.get("random_baseline_empirical", 0.125),
            }
            lines.append(
                f"| {m} | **{c['sdv_spearman']:.3f}** | {c['static_spearman']:.3f} | "
                f"{c['grad_norm_spearman']:.3f} | {c['ppl_spearman']:.3f} | "
                f"{ov.get('mean_three_way_overlap', 0):.3f} ({ov.get('random_baseline_empirical', 0.125):.3f}) |"
            )
        lines.append("")
    summary_payload["rq1"] = rq1_data

    rq2_data: Dict[str, Any] = {}
    for dom, tag in (("math", "5pct"), ("biomed", "5pct"), ("code", "5pct"), ("math", "25pct")):
        d = _load(res_dir / f"rq2_{dom}_{tag}.json")
        if not d:
            continue
        key = f"{dom}_{tag}"
        rq2_data[key] = {
            "base": d.get("base", {}),
            "summary": d.get("summary", {}),
        }
        lines.append(f"## RQ2: {dom.upper()} ({tag}) — Base={d.get('base', {}).get('primary_metric')}%\n")
        lines.append("| Method | Mean Acc (%) | Std | Mean PPL | Seeds |")
        lines.append("|---|---:|---:|---:|---:|")
        for m, s in d.get("summary", {}).items():
            lines.append(
                f"| {m} | **{s['mean_acc']:.2f}** | ±{s['std_acc']:.2f} | {s['mean_ppl']:.2f} | {s['n_seeds']} |"
            )
        lines.append("")
    summary_payload["rq2"] = rq2_data

    sg = _load(res_dir / "synthesis_and_g7.json")
    if sg:
        g7 = sg.get("post_training_g7", {})
        summary_payload["synthesis_and_g7"] = {
            "thinned_pool": sg.get("thinned_pool_table7", {}).get("summary", {}),
            "g7_judge": {
                "judge_model": g7.get("judge_model"),
                "n_eval_prompts": g7.get("n_eval_prompts"),
                "sdv_vs_generic_win_rate_pct": g7.get("sdv_vs_generic_win_rate_pct"),
                "checklist_vs_generic_win_rate_pct": g7.get("checklist_vs_generic_win_rate_pct"),
                "sdv_vs_checklist_win_rate_pct": g7.get("sdv_vs_checklist_win_rate_pct"),
            },
        }
        lines.append("## Spectral Synthesis & Position-Debiased Judge\n")
        lines.append(f"- **Thinned-Pool Control**: `{sg.get('thinned_pool_table7', {}).get('summary')}`")
        lines.append(
            f"- **Judge (`{g7.get('judge_model')}`)**: "
            f"SDV vs Generic = **{g7.get('sdv_vs_generic_win_rate_pct')}%**, "
            f"Checklist vs Generic = {g7.get('checklist_vs_generic_win_rate_pct')}%, "
            f"SDV vs Checklist = **{g7.get('sdv_vs_checklist_win_rate_pct')}%**\n"
        )

    r3 = _load(res_dir / "rq3_mixture_transfer.json")
    if r3:
        summary_payload["rq3_transfer"] = {
            "spearman_14m": r3["spearman_14m"],
            "spearman_160m": r3["spearman_160m"],
            "spearman_1b": r3["spearman_1b"],
            "spearman_ppl_baseline_1b": r3["spearman_ppl_baseline_1b"],
            "mean_rank_shift_14m_to_1b": r3["mean_rank_shift_14m_to_1b"],
        }
        lines.append("## RQ3: Cross-Scale Mixture Transfer\n")
        lines.append(
            f"- **Spearman ρ**: 14M = **{r3['spearman_14m']}**, 160M = **{r3['spearman_160m']}**, "
            f"1B = **{r3['spearman_1b']}** (vs PPL baseline = {r3['spearman_ppl_baseline_1b']}), "
            f"Mean Rank Shift (14M→1B) = **{r3['mean_rank_shift_14m_to_1b']}**\n"
        )

    em = _load(res_dir / "rq2_emergence.json")
    if em:
        summary_payload["emergence"] = {
            "steps": em.get("steps"),
            "batch_size": em.get("batch_size"),
            "plateau_score": em.get("plateau_score"),
            "final_losses": {
                arm: rows[-1].get("loss") for arm, rows in em.get("trajectories", {}).items() if rows
            },
        }
        lines.append(f"## From-Scratch Emergence (plateau={em['plateau_score']})\n")
        lines.append("| Plateau Frac | Threshold | SDV Step | EK-FAC Step | Corpus Step | Speedup |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for row in em.get("threshold_sweep_table6", []):
            lines.append(
                f"| {row['fraction']:.1f}× | {row['score_threshold']:.3f} | {row['sdv_step']} | "
                f"{row['ekfac_step']} | {row['corpus_step']} | **{row['speedup_ratio']}×** |"
            )
        lines.append("")

    r4 = _load(res_dir / "rq4_ablations.json")
    if r4:
        summary_payload["rq4_ablations"] = {
            "ablations": r4.get("summary", {}),
            "rank_sweep": {k: v["gsm8k"] for k, v in r4.get("rank_sweep", {}).items()},
            "cost_accounting": r4.get("cost_table10", {}).get("methods", {}),
        }
        lines.append("## RQ4: Ablations, Rank Sweep, & Cost Accounting\n")
        for k, v in r4.get("summary", {}).items():
            lines.append(f"- `{k}`: GSM8K = **{v['mean_gsm8k']}±{v['std_gsm8k']}%**, PPL = {v['mean_ppl']}")
        lines.append(f"- Rank sweep: `{ {k: v['gsm8k'] for k, v in r4.get('rank_sweep', {}).items()} }`")
        lines.append("\n### Unit Cost Accounting (A100-80GB)\n")
        lines.append("| Method | Min / 1M tok | Peak VRAM (+GB) | Storage / Layer (GB) |")
        lines.append("|---|---:|---:|---:|")
        for nm, c in r4.get("cost_table10", {}).get("methods", {}).items():
            lines.append(
                f"| {nm} | {c['min_per_1m_tok']} | {c['peak_mem_above_model_gb']} | {c['storage_per_layer_gb']} |"
            )
        lines.append("")

    (res_dir / "FINAL_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    (res_dir / "benchmark_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote {res_dir / 'FINAL_SUMMARY.md'} and {res_dir / 'benchmark_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

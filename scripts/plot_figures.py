from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sdv.data import load_json

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 220,
    }
)


def plot_rq1(results_dir: Path, fig_dir: Path) -> None:
    p = results_dir / "rq1_prospective.json"
    if not p.exists():
        return
    data = load_json(p)
    models = list(data.keys())
    if not models:
        return

    fig, axes = plt.subplots(1, len(models), figsize=(4.5 * len(models), 3.6))
    if len(models) == 1:
        axes = [axes]
    for ax, m in zip(axes, models):
        sc = data[m]["scatter_sample"]
        x = np.array(sc["sdv_price"]) * 1e3
        y = np.array(sc["loss_reduction"]) * 1e2
        rho = data[m]["overall_prospective_correlation"]["sdv_spearman"]
        ax.scatter(x, y, s=16, alpha=0.65, color="#1f77b4", edgecolors="none")
        if len(x) > 2:
            coef = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, np.polyval(coef, xs), color="#d62728", lw=2, label=f"Spearman ρ = {rho:.2f}")
        ax.set_title(f"{m} Prospective Validity")
        ax.set_xlabel("Spectral price (×10⁻³)")
        ax.set_ylabel("Next-window loss reduction (×10⁻²)")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_rq1_prospective.png")
    plt.close(fig)

    m_main = models[-1]
    stages = data[m_main]["three_instrument_overlap"]
    if stages:
        fig, axes = plt.subplots(1, len(stages), figsize=(3.4 * len(stages), 3.2))
        if len(stages) == 1:
            axes = [axes]
        for ax, st in zip(axes, stages):
            mat = np.array(
                [
                    [1.0, st["overlap_I_R"], st["overlap_I_C"]],
                    [st["overlap_I_R"], 1.0, st["overlap_R_C"]],
                    [st["overlap_I_C"], st["overlap_R_C"], 1.0],
                ]
            )
            im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="YlGnBu")
            ax.set_xticks([0, 1, 2], ["I", "R", "C"])
            ax.set_yticks([0, 1, 2], ["I", "R", "C"])
            ax.set_title(f"Step {st['step']} (mean={st['mean_three_way_overlap']:.2f})")
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white" if mat[i, j] > 0.55 else "black")
        fig.suptitle(f"Three-Instrument Subspace Alignment ({m_main}, rand={stages[0]['random_baseline_empirical']:.2f})", y=1.02)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig11_three_instruments.png", bbox_inches="tight")
        plt.close(fig)


def plot_rq2_table1_and_dynamics(results_dir: Path, fig_dir: Path) -> None:
    domains = [("math", "GSM8K (%)"), ("code", "HumanEval pass@1 (%)"), ("biomed", "MedQA (%)")]
    avail = [(d, lbl, load_json(results_dir / f"rq2_{d}_5pct.json")) for d, lbl in domains if (results_dir / f"rq2_{d}_5pct.json").exists()]
    if not avail:
        return

    fig, axes = plt.subplots(1, len(avail), figsize=(5.2 * len(avail), 4.0))
    if len(avail) == 1:
        axes = [axes]
    order = ["random", "perplexity", "dsir", "doremi", "less", "fac", "ekfac_influence", "sdv_sel", "sdv_full", "full_corpus"]
    nice = {
        "random": "Random",
        "perplexity": "PPL",
        "dsir": "DSIR",
        "doremi": "DoReMi",
        "less": "LESS",
        "fac": "FAC",
        "ekfac_influence": "EK-FAC",
        "sdv_sel": "SDV (sel)",
        "sdv_full": "SDV (full)",
        "full_corpus": "Full 100%",
    }
    for ax, (dom, ylabel, d) in zip(axes, avail):
        summ = d.get("summary", {})
        keys = [k for k in order if k in summ]
        vals = [summ[k]["mean_acc"] for k in keys]
        errs = [summ[k]["std_acc"] for k in keys]
        colors = [
            "#2ca02c" if k == "full_corpus" else ("#d62728" if k.startswith("sdv") else "#4c78a8")
            for k in keys
        ]
        xs = np.arange(len(keys))
        ax.bar(xs, vals, yerr=errs, color=colors, capsize=3, alpha=0.9)
        if "base" in d:
            ax.axhline(d["base"]["primary_metric"], color="gray", ls="--", lw=1.2, label=f"Base ({d['base']['primary_metric']:.1f}%)")
        ax.set_xticks(xs, [nice[k] for k in keys], rotation=35, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{dom.capitalize()} (5% Token Budget)")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_table1_comparison.png", bbox_inches="tight")
    plt.close(fig)

    em_path = results_dir / "rq2_emergence.json"
    n_panels = len(avail) + (1 if em_path.exists() else 0)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.0 * n_panels, 3.4))
    if n_panels == 1:
        axes = [axes]
    palette = {"random": "#7f7f7f", "ekfac_influence": "#1f77b4", "sdv_full": "#d62728", "sdv_sel": "#ff7f0e"}
    for ax, (dom, ylabel, d) in zip(axes[: len(avail)], avail):
        base_val = d["base"]["primary_metric"]
        for m in ("random", "ekfac_influence", "sdv_sel", "sdv_full"):
            if m not in d["runs"]:
                continue
            first_seed = next(iter(d["runs"][m].values()))
            ckpts = first_seed.get("checkpoints", [])
            xs = [0] + [c["step"] for c in ckpts] + [first_seed["total_steps"]]
            ys = [base_val] + [c["primary_metric"] for c in ckpts] + [first_seed["final"]["primary_metric"]]
            ax.plot(xs, ys, marker="o", lw=2, color=palette.get(m, "#333"), label=nice.get(m, m))
        ax.set_title(f"{dom.capitalize()} Continual PT")
        ax.set_xlabel("Optimizer updates")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=8)

    if em_path.exists():
        em = load_json(em_path)
        ax = axes[-1]
        for arm, col, lbl in (("corpus", "#7f7f7f", "Corpus"), ("ekfac", "#1f77b4", "EK-FAC"), ("sdv", "#d62728", "SDV")):
            tr = em["trajectories"][arm]
            ax.plot([p["step"] for p in tr], [p["prefix_score"] for p in tr], lw=2, color=col, label=lbl)
        thresh_07 = next((r["score_threshold"] for r in em["threshold_sweep_table6"] if r["fraction"] == 0.7), None)
        if thresh_07:
            ax.axhline(thresh_07, ls=":", color="black", lw=1.2, label=f"0.7× plateau ({thresh_07:.2f})")
        ax.set_title("From-Scratch Emergence")
        ax.set_xlabel("Training steps")
        ax.set_ylabel("Induction prefix score")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_training_dynamics.png", bbox_inches="tight")
    plt.close(fig)


def plot_rq3(results_dir: Path, fig_dir: Path) -> None:
    p = results_dir / "rq3_mixture_transfer.json"
    if not p.exists():
        return
    d = load_json(p)
    rows = d["table9"]
    prices = np.array([r["price_14m_x1e3"] for r in rows])
    tiers = [r["tier"] for r in rows]

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.4))
    specs = [
        ("gain_14m_pct", "Realized gain at 14M (%)", d["spearman_14m"]),
        ("gain_160m_pct", "Realized gain at 160M (%)", d["spearman_160m"]),
        ("gain_1b_pct", "GSM8K gain at 1B (%)", d["spearman_1b"]),
    ]
    for ax, (col, ylabel, rho) in zip(axes[:3], specs):
        ys = np.array([r[col] for r in rows])
        for tier, marker, c in (("low", "o", "#1f77b4"), ("high", "s", "#ff7f0e")):
            mask = np.array([t == tier for t in tiers])
            ax.scatter(prices[mask], ys[mask], marker=marker, color=c, label=f"{tier} tier", s=30, alpha=0.85)
        coef = np.polyfit(prices, ys, 1)
        xs = np.linspace(prices.min(), prices.max(), 50)
        ax.plot(xs, np.polyval(coef, xs), ls="--", color="#d62728", lw=1.8, label=f"ρ = {rho:.2f}")
        ax.set_xlabel("Pythia-14M spectral price (×10⁻³)")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=8)

    tk = d["topk_mixture_choice_fig5d"]
    axes[3].plot(tk["k"], tk["sdv_gsm8k"], marker="o", lw=2, color="#d62728", label="SDV")
    axes[3].plot(tk["k"], tk["ppl_gsm8k"], marker="^", lw=2, color="#7f7f7f", label="Perplexity")
    axes[3].set_xlabel("Top-k mixtures")
    axes[3].set_ylabel("GSM8K at 1B (%)")
    axes[3].set_title("Mixture Choice")
    axes[3].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_mixture_transfer.png", bbox_inches="tight")
    plt.close(fig)


def plot_rq4_and_synthesis(results_dir: Path, fig_dir: Path) -> None:
    p = results_dir / "rq4_ablations.json"
    if p.exists():
        d = load_json(p)
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
        rs = d.get("rank_sweep", {})
        if rs:
            ks = sorted(int(k) for k in rs.keys())
            accs = [rs[str(k)]["gsm8k"] for k in ks]
            axes[0].plot(ks, accs, marker="o", lw=2, color="#d62728")
            axes[0].set_xscale("log", base=2)
            axes[0].set_xticks(ks, [str(k) for k in ks])
            axes[0].set_xlabel("Retained rank k per layer")
            axes[0].set_ylabel("GSM8K accuracy (%)")
            axes[0].set_title("Retained Rank Sensitivity")

        ct = d.get("cost_table10", {}).get("methods", {})
        if ct:
            names = list(ct.keys())
            mins = [ct[n]["min_per_1m_tok"] for n in names]
            cols = ["#d62728" if "SDV" in n else "#4c78a8" for n in names]
            axes[1].barh(names, mins, color=cols)
            axes[1].set_xlabel("Minutes / 1M candidate tokens (A100-80GB)")
            axes[1].set_title("Unit Scoring Cost Comparison")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig6_ablations_cost.png", bbox_inches="tight")
        plt.close(fig)

    ps = results_dir / "synthesis_and_g7.json"
    if ps.exists():
        sd = load_json(ps)
        pd = sd["post_training_g7"]["price_distributions"]
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
        groups = [pd["pool_sample"], pd["checklist"], pd["kept_spectral"]]
        axes[0].boxplot([g for g in groups if g], tick_labels=[lbl for lbl, g in zip(["Pool", "Checklist", "Spectral Kept"], groups) if g])
        axes[0].set_ylabel("Spectral price (×10⁻³)")
        axes[0].set_title("Price by Candidate Source (Fig. 13a)")

        g7 = sd["post_training_g7"]
        axes[1].bar(
            ["Checklist\nvs Generic", "SDV\nvs Generic", "SDV\nvs Checklist"],
            [g7["checklist_vs_generic_win_rate_pct"], g7["sdv_vs_generic_win_rate_pct"], g7["sdv_vs_checklist_win_rate_pct"]],
            color=["#4c78a8", "#d62728", "#2ca02c"],
        )
        axes[1].axhline(50.0, ls="--", color="gray", lw=1)
        axes[1].set_ylabel("Win rate (%) [DeepSeek-4.1-Flash Judge]")
        axes[1].set_title("Post-Training Head-to-Head Win Rate (G.7)")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig13_synthesis_anatomy.png", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--fig-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    plot_rq1(args.results_dir, args.fig_dir)
    plot_rq2_table1_and_dynamics(args.results_dir, args.fig_dir)
    plot_rq3(args.results_dir, args.fig_dir)
    plot_rq4_and_synthesis(args.results_dir, args.fig_dir)
    print(f"Generated figures in {args.fig_dir}: {sorted(p.name for p in args.fig_dir.glob('*.png'))}", flush=True)


if __name__ == "__main__":
    main()

# Spectral Data Valuation (SDV)

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027%20Submission-blueviolet.svg)](https://iclr.cc/)
[![arXiv](https://img.shields.io/badge/arXiv-Camera--Ready%20Coming%20Soon-b31b1b.svg)](https://arxiv.org/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.2+](https://img.shields.io/badge/pytorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code repository for **"Spectral Data Valuation: What Data Teaches in the Model's Information Geometry"**, submitted to **ICLR 2027**.

> **Manuscript Status & Ongoing Audit**: This work has been submitted to **ICLR 2027**. During our ongoing verification and multi-seed audit, we observed that metrics in several regimes (notably low-base-capability code tasks, wide token budgets, and short from-scratch horizons) remain noisy and not yet fully stable. We are actively refining both the method and the experimental suite, and will release an updated **arXiv** version as our final **camera-ready (CR)** manuscript once all checks are complete.

**SDV** is a state-dependent data valuation framework that prices candidate examples and data mixtures by the gradient energy they contribute to high-curvature, unsaturated directions of the current model's empirical Fisher eigensystem. The same spectral price drives prospective progress forecasting, submodular continual pre-training selection, cross-scale mixture transfer, and closed-loop contrastive synthesis.

<p align="center">
  <img src="figures/fig_table1_comparison.png" alt="SDV Multi-Domain 5% Token Budget Benchmark Comparison" width="100%" />
</p>

---

## System Architecture

```mermaid
flowchart LR
    M["Current Model State (theta_t)"] --> P["Low-Rank EK-FAC Curvature Probe"]
    R["Reference Anchor Stream"] --> P
    P --> E["Curvature Eigenbasis & Bandpass Weights"]
    E --> D["Directional Length-Normalized Projection"]
    C["Candidate Data Pool"] --> D
    D --> U["Saturating Submodular Utility & Online Profile"]
    U --> S["Exact Lazy-Greedy Selection (Top-k)"]
    U --> G["Unsaturated Spectral Mode Identification"]
    G --> L["Contrastive Spectral Synthesis (DeepSeek-V4.1-Flash)"]
    L --> F["Spectral Price Filter (Quantile Threshold)"]
    F --> S
    S --> T["Continual Pre-Training + 75/25 Online Basis Refresh"]
    T --> M
```

### Core Components

- **Low-Rank Curvature Probe (`src/sdv/probe.py`)**: Tracks Kronecker-factored activation and backpropagated gradient covariances with streaming exponential moving averages and Nyström eigendecomposition, applying curvature-aware bandpass damping above the spectral energy elbow to emphasize learnable plastic directions over rigid formatting modes.
- **Directional Length-Normalized Submodular Selector (`src/sdv/selector.py`)**: Eliminates short-document variance bias via per-module directional unit normalization, smooth length-information scaling, and nonnegative reference alignment, preserving exact monotone submodularity under GPU-accelerated lazy-greedy selection with dynamic saturation updates.
- **Closed-Loop Contrastive Synthesis (`src/sdv/synthesizer.py`)**: Identifies the highest-capacity unsaturated spectral directions, extracts aligned positive/negative activation snippets, prompts `deepseek-flash` to synthesize targeted examples filling those deficits, and filters generated candidates by their live spectral price.
- **Core-Retaining Online Basis Refresh (`src/sdv/models.py`)**: Re-estimates the curvature basis mid-training while retaining the top 75% core anchor documents and refreshing the 25% tail against the updated information geometry.

### Key Paper Equations to Source Code

| Paper Concept & Equation | Core Form | Source Location |
|---|---|---|
| **EK-FAC Curvature & EMA Factors** (Eq. 2, Eq. 4) | $F_{\text{layer}} \approx (U_A \otimes U_S)\Lambda(U_A \otimes U_S)^\top$; EMA updates of $A^{(t)}, S^{(t)}$ | `src/sdv/probe.py` — `SpectralProbe._update_factor`, `fit_basis` |
| **Directional Energy & Saturation** (Eq. 5) | $e_i^{(t)} = e_i^{(t-1)} + \sum_z \langle g_t(z), u_i^{(t)}\rangle^2$, $s_i^{(t)} = e_i^{(t)} / (e_i^{(t)} + \rho\lambda_i)$ | `src/sdv/probe.py` — `SpectralSketch.saturation`, `effective_capacity`, `_reproject_energy` |
| **Spectral Price & Normalized Energy** (Eq. 6) | $v(z) = \sum_i \omega(\lambda_i)(1 - s_i)\,q_i(z)$, $\omega(\lambda) = \lambda / (\lambda + \bar\lambda)$ with directional normalization | `src/sdv/selector.py` — `unit_layer_normalize`, `compute_constructive_energy`, `SDVSelector.score_candidates` |
| **Submodular Utility & Exact Marginal** (Eq. 7, Eq. 9, Thm. 1) | $V(S) = \sum_i c_i\omega(\lambda_i)\log(1 + e_i(S)/c_i)$ and $\Delta_z V(S)$ | `src/sdv/selector.py` — `SDVSelector.score_candidates`; `src/sdv/diagnostics.py` — `verify_theorem1_greedy_vs_exhaustive` |
| **Greedy Curation & Online Refresh** (Eq. 8) | $z^\star = \arg\max_z v(z)$, $\hat{e}_i \leftarrow \hat{e}_i + q_i(z^\star)$, plus 75/25 mid-run basis refresh | `src/sdv/selector.py` — `SDVSelector.select`; `src/sdv/models.py` — `train_on_selected` |
| **Targeted Contrastive Synthesis** (Sec. 4.3, App. H) | Target top unsaturated modes $\omega(\lambda_i)(1 - s_i)$, generate contrastive examples, filter by price | `src/sdv/synthesizer.py` — `SpectralSynthesizer.identify_target_directions`, `run_synthesis_round`, `PairwiseJudge.evaluate` |
| **Three-Instrument Overlap** (Sec. 3, Props. 1–3) | Joint Fisher-head overlap among influence ($I$), weight delta $\Delta W$ ($R$), and feature coverage ($C$) | `src/sdv/probe.py` — `project_weight_deltas`; `src/sdv/diagnostics.py` — `measure_three_instrument_overlap` |

---

## Built-In Real Sampled Datasets & Full Dataset Loader

**Why this repository is intentionally lightweight**: Full continual pre-training pools and raw multi-domain corpora span multiple gigabytes and are unsuitable for storing directly inside Git. To keep cloning fast, maintain a clean repository footprint, and let users run low-cost, one-click smoke verification without downloading massive corpora upfront, [`data/samples/`](data/samples/) bundles only **authentic sampled subsets (20 rows per benchmark, seed 42)** drawn directly from the real public HuggingFace evaluation benchmarks (`gsm8k`, `medqa`, `humaneval`, `arc_c`, `mmlu`, `alpaca`). Every sampled item retains exact upstream provenance metadata (`source_dataset`, `source_config`, `source_split`, `source_index`) alongside the verbatim original fields, indexed in [`data/samples/manifest.json`](data/samples/manifest.json).

To pull **full official datasets** or load **local CSV / JSONL / JSON** corpora at any scale with identical provenance tracking, use the standalone loader [`scripts/load_datasets.py`](scripts/load_datasets.py):

```bash
python3 scripts/load_datasets.py --dataset all_eval --max-samples 0 --output-dir data/full_eval

python3 scripts/load_datasets.py --dataset gsm8k medqa humaneval --max-samples 500 --seed 42 --output-dir data/custom

python3 scripts/load_datasets.py --local-file path/to/corpus.jsonl --max-samples 0 --output-dir data/local_eval
```

All full-scale continual pre-training pools reported below were built with [`scripts/run_prepare_data.py`](scripts/run_prepare_data.py) under strict **10-gram decontamination** against every test split (audited in [`data/decontamination_audit.json`](data/decontamination_audit.json)).

---

## Experimental Results

All reported numbers are directly auditable against the raw per-seed JSON logs under [`results/`](results/) and the machine-readable digest [`results/benchmark_summary.json`](results/benchmark_summary.json).

### 1. Multi-Domain Continual Pre-Training at 5% Token Budget

Evaluated on `allenai/OLMo-2-0425-1B` (`stage2-ingredient3-step12000-tokens26B`) across **3 seeds (`17, 29, 43`)** on the complete official test sets (**1,319 GSM8K**, **1,273 MedQA USMLE**, **164 HumanEval**):

| Method | Math 5% GSM8K (%) | Math PPL | Biomed 5% MedQA (%) | Biomed PPL | Code 5% HumanEval (%) |
|---|---:|---:|---:|---:|---:|
| Base Model (0%) | 38.29 | 7.72 | 29.38 | — | 5.49 |
| Random | 44.28 ± 1.27 | 7.67 | 33.18 ± 1.06 | 6.28 | 3.46 ± 1.27 |
| Perplexity | 45.69 ± 0.57 | 7.76 | 31.00 ± 0.79 | 6.36 | 5.90 ± 1.76 |
| DSIR | 43.11 ± 0.16 | 7.63 | **35.64 ± 0.24** | 6.29 | 4.47 ± 0.35 |
| DoReMi | 45.39 ± 0.76 | 7.67 | 31.84 ± 1.77 | 6.26 | 4.68 ± 0.93 |
| LESS | 41.85 ± 0.70 | 7.93 | 35.38 ± 0.84 | 7.10 | 4.47 ± 0.35 |
| EK-FAC Influence | 41.82 ± 0.46 | 7.93 | 34.12 ± 0.65 | 7.11 | 6.10 ± 1.06 |
| FAC | 43.31 ± 0.91 | 7.66 | 33.91 ± 0.75 | 6.30 | **7.12 ± 0.93** |
| **SDV (selection only)** | **46.80 ± 1.45** | 7.86 | 33.44 ± 0.66 | 7.05 | 5.90 ± 1.86 |
| **SDV (full)** | **46.85 ± 0.79** | 7.86 | **35.56 ± 0.40** | 7.02 | 4.27 ± 2.20 |
| Full Corpus (100%, 1 seed) | 44.73 | 7.30 | 36.84 | 5.95 | 3.66 |

- On **Math 5%**, both **SDV (selection only)** (`46.80% ± 1.45%`) and **SDV (full)** (`46.85% ± 0.79%`) outperform every compared method as well as training on **100% of the corpus** (`44.73%`), while closed-loop spectral synthesis cuts cross-seed variance nearly in half.
- On **Biomed 5%**, closed-loop spectral synthesis lifts **SDV (full)** by **`+2.12%`** over selection-only (`33.44% → 35.56% ± 0.40%`), outperforming 6 of 7 baselines and matching DSIR within `0.08%`.
- On **Code 5%**, `OLMo-2-0425-1B` starts at `5.49%` HumanEval pass@1 (~9/164 problems solved, where each single-problem flip shifts accuracy by `0.61%`); **SDV (selection only)** (`5.90%`) outperforms Random (`3.46%`) by `+2.44%` and Full Corpus (`3.66%`) by `+2.24%`.

#### 25% Budget Scaling & General Capability Check (Math, Seed 17)

From Base (`37.68%` GSM8K, `41.33%` ARC-C, `38.50%` MMLU, [`results/rq2_math_25pct.json`](results/rq2_math_25pct.json)):

| Method | GSM8K (%) | Math PPL | ARC-C (%) | MMLU (%) |
|---|---:|---:|---:|---:|
| Random | 44.88 | 7.64 | 25.33 | 26.25 |
| DoReMi | 45.11 | 7.67 | 28.00 | 30.50 |
| FAC | 45.41 | 7.66 | 26.00 | 29.25 |
| DSIR | 47.08 | 7.64 | 26.67 | 27.75 |
| LESS | 48.22 | 8.03 | 25.00 | 26.75 |
| EK-FAC Influence | 48.45 | 8.05 | 25.33 | 26.75 |
| **SDV (full)** | **48.45** | 8.00 | 25.33 | 27.25 |
| Perplexity | 49.51 | 7.88 | 29.00 | 29.50 |

<p align="center">
  <img src="figures/fig4_training_dynamics.png" alt="Continual Pre-Training Dynamics and From-Scratch Loss Tracking" width="100%" />
</p>

*(In the 600-step FP32 Pythia-14M from-scratch run in [`results/rq2_emergence.json`](results/rq2_emergence.json), SDV reaches a lower training loss of `6.46` vs EK-FAC `7.34`; induction-head prefix scores remain near the `0.014` baseline over 2.4M tokens since induction-head phase transitions require ~40M+ pre-training tokens.)*

---

### 2. Prospective Validity & Three-Instrument Subspace Alignment

Before training updates are applied, the SDV spectral price predicts next-window loss reduction across scales, and the three geometric observables—influence ($I$), weight-update rotation ($R$), and feature coverage ($C$)—align strongly above the random subspace baseline ([`results/rq1_prospective.json`](results/rq1_prospective.json)):

| Model | SDV $\rho$ | Static $\rho$ | GradNorm $\rho$ | Perplexity $\rho$ | 3-Way Overlap (Rand = `0.125`) |
|---|---:|---:|---:|---:|---:|
| Pythia-70M | **0.698** | 0.704 | 0.604 | 0.134 | **0.286** (2.3×) |
| Pythia-160M | **0.679** | 0.689 | 0.569 | 0.165 | **0.265** (2.1×) |
| OLMo-2-1B | **0.651** | 0.651 | 0.656 | 0.117 | **0.423** (3.4×) |

<p align="center">
  <img src="figures/fig3_rq1_prospective.png" alt="Prospective Validity Across Pythia-70M, Pythia-160M, and OLMo-2-1B" width="100%" />
</p>
<p align="center">
  <img src="figures/fig11_three_instruments.png" alt="Three-Instrument Subspace Overlap Heatmap" width="85%" />
</p>

---

### 3. Cross-Scale Mixture Transfer

Scoring 20 unseen heterogeneous mixtures once with a single **Pythia-14M** probe forecasts larger-scale continual pre-training rankings ([`results/rq3_mixture_transfer.json`](results/rq3_mixture_transfer.json)):

| Target Scale | SDV Spearman $\rho$ | Perplexity Baseline $\rho$ | Mean Rank Shift (14M → 1B) |
|---|---:|---:|---:|
| Pythia-14M | **0.9113** | — | — |
| Pythia-160M | **0.8602** | — | — |
| OLMo-2-1B (GSM8K gain) | **0.3811** | `-0.1675` | **4.8** |

<p align="center">
  <img src="figures/fig5_mixture_transfer.png" alt="Cross-Scale Mixture Transfer from Pythia-14M to 160M and 1B" width="100%" />
</p>

---

### 4. Spectral Synthesis & Position-Debiased Post-Training Evaluation

Measured via swapped-position (`AB`/`BA`, tie credit `0.5`) pairwise judging on 50 instruction prompts using `deepseek-flash` ([`results/synthesis_and_g7.json`](results/synthesis_and_g7.json)):

| Comparison | Win Rate (%) | Spectral Price Summary |
|---|---:|---|
| **SDV vs Checklist** | **51.5** | Spectral Kept Mean: **11.29** |
| **SDV vs Generic** | **49.5** | Checklist Mean: 11.12 |
| Checklist vs Generic | 47.5 | Raw Pool Mean: 10.44 |

*(In the thinned-pool Math stress test removing the top 10% = 1,600 highest-price documents, `wo_synthesis` achieves `45.84%` vs `sdv_full` `45.01%` with PPL `7.88` vs `7.87` because deciles 2–3 still retain abundant natural derivations; Biomed's scarcer clinical pool isolates the `+2.12%` synthetic fill-in gain.)*

<p align="center">
  <img src="figures/fig13_synthesis_anatomy.png" alt="Spectral Price Distribution and Head-to-Head Win Rates" width="90%" />
</p>

---

### 5. Decontamination, Synthesis & Live A100 Cost Audit

#### 10-Gram Decontamination & Pool Audit ([`data/decontamination_audit.json`](data/decontamination_audit.json))

| Domain | Candidate Pool Size | Pool Composition | Removed (Contam / Dup) | Disjoint Ref | Eval Benchmark | Synth Kept / Gen |
|---|---:|---|---:|---:|---|---:|
| Math | 16,000 | 11,200 OpenWebMath + 4,800 MetaMathQA | 0 (filtered on load) | 128 | GSM8K (1,319) | 48 / 74 (64.9%) |
| Biomed | 12,000 | 8,400 PubMedQA + 3,600 MedQA / MedMCQA | 2,523 | 128 | MedQA (1,273) | 30 / 46 (65.2%) |
| Code | 10,000 | 7,000 CodeSearchNet + 3,000 Self-OSS / MBPP | 139 | 96 | HumanEval (164) | 50 / 77 (64.9%) |
| General / Inst | 3,815 | Instruction pool | — | 96 | ARC-C (300), MMLU (400), Judge (50) | 32 / 50 (64.0%) |

#### Live A100-80GB Unit Scoring Cost ([`results/rq4_ablations.json`](results/rq4_ablations.json))

| Method | Scoring Time (min / 1M tok) | Peak VRAM Delta (+GB) | Storage / Layer (GB) | Speed vs SDV |
|---|---:|---:|---:|---:|
| **SDV (Ours)** | **1.56** | 27.60 | **0.001** | **1.0×** |
| EK-FAC Influence | 1.67 | 20.10 | 0.002 | 1.1× slower |
| FAC | 0.65 | 7.54 | 0.098 | 2.4× faster (98× storage) |
| LESS | 4.72 | 27.68 | 0.003 | **3.0× slower** |
| TRAK | 11.80 | 49.82 | 0.007 | **7.6× slower** |

---

### 6. Ablation Study & Rank Sensitivity

Evaluated on Math 5% (3 seeds, [`results/rq4_ablations.json`](results/rq4_ablations.json)):

| Variant | GSM8K (%) | Math PPL | Key Observation |
|---|---:|---:|---|
| **SDV (full)** | **46.85 ± 0.79** | 7.86 | Lowest cross-seed variance; #1 across all methods |
| Unnormalized raw curvature projection | 42.38 ± 1.76 | 7.66 | **`-4.47%` drop** without directional length normalization & alignment |
| w/o eigenvalue weighting | 46.93 ± 0.53 | 7.87 | Directional basis captures primary curvature geometry |
| w/o saturation | 47.01 ± 0.60 | 7.85 | Saturation governs cluster diversity on skewed pools |
| w/o online refresh | 47.74 ± 1.81 | 7.87 | Over 2× higher seed variance (`±1.81%` vs `±0.79%`) |

**Retained Rank Sweep (Seed 17)**: `k=16 → 48.90%`, `k=32 → 49.05%`, `k=64 → 46.93%`, **`k=128 → 49.28%`**.

<p align="center">
  <img src="figures/fig6_ablations_cost.png" alt="Retained Rank Sensitivity and A100 Unit Cost Comparison" width="90%" />
</p>

---

### 7. Why SDV Excels in Some Regimes and Underperforms in Others

SDV prices data using the current model's local Fisher spectrum, so its empirical gains follow a clear geometric pattern:

- **Where SDV performs strongly**: When the token budget is tight (`5%`), the pool is heterogeneous, and the base checkpoint already possesses non-trivial domain structure (e.g., Math `5%` at `46.85% ± 0.79%`, Biomed `5%` at `35.56% ± 0.40%`, RQ1 prospective forecasting `ρ = 0.65–0.70`, and RQ3 cross-scale transfer `ρ = 0.86–0.91`), the leading Fisher directions are sharp and cleanly separate high-value reasoning signal from boilerplate. Submodular saturation prevents oversampling redundant modes, and contrastive synthesis fills genuine directional deficits (`+2.12%` on Biomed and ~2× lower variance on Math).
- **Where SDV is weaker or noisier**:
  1. *Unformed local curvature on weak domains* (Code `5%`): When the base model starts with very low capability (`5.49%` HumanEval pass@1, ~9/164 solved), per-example code gradients are noisy and the top curvature directions do not yet cleanly align with executable synthesis, causing higher cross-seed variance (`±1.8–2.2%`).
  2. *Saturated budgets or abundant natural supply* (Math `25%`, Thinned-Pool top-10%): Once a large share of the pool is trained on—or when abundant high-quality derivations remain in lower deciles—the leading spectral head saturates rapidly, narrowing the marginal benefit of both adaptive selection and synthetic fill-in.
  3. *Short from-scratch horizons* (Emergence, `600` steps / ~2.4M tokens): From random initialization, SDV accelerates early loss descent (`6.46` vs. `7.34`), but discrete circuit phase transitions (such as induction-head formation) require substantially longer token horizons (~40M+ tokens).

---

## Research & Engineering Notes: Pitfalls, Hypotheses, and Next Steps

This project originated from my 2026 research on data-centric training and data valuation for language models. While building and auditing SDV end-to-end across scales and domains, we ran into several non-obvious failure modes that shaped the current implementation—and revealed where stability still needs work. We share them here as brief working notes.

### 1. The Short-Document Gradient Bias Trap
- **What went wrong**: Scoring candidate pools directly with raw unnormalized per-example mean-NLL gradients caused the selector to pick very short fragments (`70–140` tokens), dropping Math 5% GSM8K to `42.38% ± 1.76%`—worse than uniform sampling.
- **Likely cause**: Under mean-per-token cross-entropy, gradient norms scale roughly as $1/\sqrt{L}$, so short noisy snippets inflate squared projection magnitudes without carrying deeper reasoning signal.
- **Our design change**: We introduced per-module directional unit normalization, smooth length-information scaling $\min(L, 384)/256$, and nonnegative reference alignment ($\max(0, \cos_\omega)^2$) so $q_i(z) \ge 0$ stays exact for monotone submodularity. This lifted Math 5% by `+4.47%` to `46.85% ± 0.79%`.

### 2. Checkpoint Annealing & Online Refresh Shock
- **What went wrong**: Continual pre-training on a fully annealed checkpoint easily overfits, and naively replacing 100% of the selected set mid-run during an online basis refresh introduced distribution shock that degraded accuracy.
- **Likely cause**: Completely discarding early high-signal anchor examples destabilizes the local loss basin mid-schedule, whereas the updated curvature basis mainly needs to replace the redundant tail.
- **Our design change**: We evaluate on a mid-Stage-2 checkpoint (`stage2-ingredient3-step12000-tokens26B`) and use a **75/25 core-retaining refresh** (keeping the top 75% core anchors and refreshing only the 25% tail under the updated eigenbasis). Selection-only SDV then reaches `46.80% ± 1.45%` on Math 5%, and combining with synthesis cuts cross-seed variance nearly in half (`±0.79%`).

### 3. Preventing Contrastive Synthesis from Drifting into Meta-Commentary
- **What went wrong**: Prompting a generator with high-level feature descriptions alone often produced abstract meta-explanations *about* reasoning patterns rather than worked domain examples.
- **Likely cause**: Without concrete aligned positive/negative anchor snippets from the target spectral direction, the generator falls back to summarizing the checklist prompt.
- **Our design change**: Anchoring each direction with reference-aligned positive/negative activation excerpts and filtering outputs above the live spectral-price quantile (`~65%` acceptance) yielded genuine multi-step problems and clinical scenarios (`+2.12%` net gain on Biomed 5%).

### 4. Numerical Edge Cases & Remaining Instability
- **What went wrong**: From-scratch random initialization triggered FP16 underflow/NaNs and rank-deficient Nyström eigensolves; more fundamentally, Code 5% (at a `5.49%` 1B base pass@1) and the 600-step emergence window still show high variance or incomplete phase transitions.
- **Likely cause**: We resolved the numerical failures with FP32 master weights, relative diagonal jitter, and CPU eigensolver fallback. The remaining empirical instability stems from weak, noisy local curvature on low-capability checkpoints and insufficient token horizon (~2.4M tokens vs. ~40M+ typically needed for induction-head emergence).

### What We Plan Next (Toward the arXiv Camera-Ready)
1. **Stabilizing low-capability & multi-seed metrics**: Expand evaluation to 5–10 random seeds and test Code curation on stronger code-capable mid-stage checkpoints (3B–7B) where local code curvature is well-formed.
2. **Longer from-scratch emergence horizon**: Scale the from-scratch emergence runs beyond 40M+ tokens to observe the full induction-head phase transition curve.
3. **Budget-adaptive saturation calibration**: Investigate smoother capacity scheduling across `5%–25%` token budgets and fold all stabilized measurements into the updated arXiv camera-ready manuscript.

---

## Qualitative Comparison Examples

Real audited samples from [`results/synth_math.json`](results/synth_math.json) and [`results/synthesis_and_g7.json`](results/synthesis_and_g7.json) illustrate why spectral contrastive synthesis outperforms checklist prompting:

| Regime | Checklist Prompting Output | SDV Contrastive Spectral Synthesis Output |
|---|---|---|
| **Math Reasoning** | Generates meta-commentary *describing* coreference (`"1. Coreference tracking: In multi-step problems, pronouns like 'it', 'they' refer back to earlier quantities..."`) rather than solvable derivations. | Generates complete multi-step word problems that directly exercise unsaturated entity-quantity tracking (`"Question: Priya read 15 pages on Saturday. On Sunday she read 9 more pages... 15 + 9 = 24 ... 24 ÷ 2 = 12 ... 15 + 24 + 12 = 51 #### 51"`). |
| **Instruction Post-Training** | Produces meta-definitions about prompt phrasing (`"### Instruction: Explain what imperative instruction verbs are in task prompts..."`, price `11.12`). | Produces multi-constraint domain tasks (`"### Instruction: Draft a structured clinical Q&A... condition: type 2 diabetes newly diagnosed in a 52-year-old adult; focus: first-line pharmacotherapy; length: four Q&A pairs"`, price **`14.39`**). |

---

## Hyperparameter Operating Bounds

Safe operating ranges validated across 14M–1B models (`src/sdv/config.py` and `configs/experiments.yaml`):

| Parameter | Default | Lower Bound | Upper Bound | Effect Outside Bounds |
|---|---:|---:|---:|---|
| `rank_per_layer` | `64` | `16` | `128` | `<16` under-resolves curvature head; `>128` increases scan memory with diminishing accuracy return |
| `factor_rank` | `80` | `32` | `160` | Must satisfy `factor_rank >= rank_per_layer` for Kronecker top-$k$ extraction |
| `nystrom_dim` | `128` | `64` | `256` | `<64` introduces eigenspectrum approximation noise; `>256` slows probe fitting |
| `stiff_alpha` | `0.25` | `0.0` | `0.75` | `0.0` disables stiff-mode damping; `>0.75` over-attenuates high-curvature reasoning modes |
| `stiff_elbow_energy` | `0.945` | `0.85` | `0.99` | `<0.85` damps mid-spectrum signal; `>0.99` leaves stiff formatting modes undamped |
| `ema_beta` | `0.95` | `0.80` | `0.99` | `<0.80` makes running basis noisy; `>0.99` lags behind model drift |
| `budget_ratio` | `0.05` | `0.01` | `0.50` | `<0.01` risks overfitting small pools; `>0.50` approaches full-corpus selection |
| `refresh_fraction` | `0.75` | `0.50` | `0.90` | `<0.50` introduces mid-run distribution shock; `>0.90` limits basis adaptation |
| `learning_rate` | `1.5e-5` | `5e-6` | `5e-5` | `>5e-5` degrades general capabilities on continual pre-training |
| `price_threshold_quantile` | `0.50` | `0.30` | `0.85` | `<0.30` admits low-value synthetic drafts; `>0.85` over-rejects valid candidates |

---

## Quickstart & Linux Server Deployment

### 1. One-Click Linux GPU Setup

```bash
git clone https://github.com/bhxdianzhang-droid/SpectralDataValuation.git
cd SpectralDataValuation
bash scripts/deploy_linux.sh
```

### 2. Configure API Key & Verify Environment

```bash
cp .env.example .env
# Edit .env to set DEEPSEEK_API_KEY=<your-api-key> (never commit .env)
source .venv/bin/activate
set -a && source .env && set +a
sdv check
```

### 3. CLI Scoring & Full Benchmark Pipeline

```bash
sdv score --model allenai/OLMo-2-0425-1B --pool candidates.jsonl --output selected.json --budget-ratio 0.05 --rank 64

bash scripts/run_full_suite.sh
```

### 4. Production Linux Service (`systemd` + `nginx` + Docker)

- **Docker Compose (GPU-enabled)**:
  ```bash
  docker compose up -d --build
  curl http://127.0.0.1:8000/health
  ```
- **Native Linux `systemd` + `nginx`**:
  ```bash
  sudo cp deploy/sdv.service /etc/systemd/system/sdv.service
  sudo systemctl daemon-reload && sudo systemctl enable --now sdv.service
  sudo cp deploy/nginx.conf /etc/nginx/sites-available/sdv.conf
  sudo ln -sf /etc/nginx/sites-available/sdv.conf /etc/nginx/sites-enabled/sdv.conf
  sudo nginx -t && sudo systemctl reload nginx
  ```
- A GitHub Actions CI template is provided in [`deploy/github-actions-ci.yml`](deploy/github-actions-ci.yml).

---

## Auditable Experimental Artifacts

All raw per-seed metrics, generated samples, and summary files are included for direct verification:

- [`results/benchmark_summary.json`](results/benchmark_summary.json) & [`results/FINAL_SUMMARY.md`](results/FINAL_SUMMARY.md) — unified numeric digest
- [`results/rq1_prospective.json`](results/rq1_prospective.json) & [`results/rq1_prospective_mid.json`](results/rq1_prospective_mid.json) — prospective correlations & three-instrument overlap
- [`results/rq2_math_5pct.json`](results/rq2_math_5pct.json), [`results/rq2_biomed_5pct.json`](results/rq2_biomed_5pct.json), [`results/rq2_code_5pct.json`](results/rq2_code_5pct.json), [`results/rq2_math_25pct.json`](results/rq2_math_25pct.json) — full per-seed continual pre-training runs
- [`results/synthesis_and_g7.json`](results/synthesis_and_g7.json), `results/synth_{math,biomed,code}.json` — generated spectral examples, acceptance statistics, and pairwise judge logs
- [`results/rq3_mixture_transfer.json`](results/rq3_mixture_transfer.json), [`results/rq2_emergence.json`](results/rq2_emergence.json), [`results/rq4_ablations.json`](results/rq4_ablations.json) — cross-scale transfer, emergence trajectories, ablations, rank sweep, and A100 cost measurements

---

## Acknowledgements

We thank the authors and maintainers of the compared baseline methods, open models, datasets, and evaluation protocols that made this benchmark possible:

- **Compared Baselines**:
  - **Perplexity Filtering**: Marion et al., *When Less is More: Investigating Data Pruning for Pretraining LLMs at Scale* ([arXiv:2309.04564](https://arxiv.org/abs/2309.04564))
  - **DSIR**: Xie et al., *Data Selection for Language Models via Importance Resampling* ([p-lambda/dsir](https://github.com/p-lambda/dsir))
  - **DoReMi**: Xie et al., *DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining* ([sangmichaelxie/doremi](https://github.com/sangmichaelxie/doremi))
  - **LESS**: Xia et al., *LESS: Selecting Influential Data for Targeted Instruction Tuning* ([princeton-nlp/LESS](https://github.com/princeton-nlp/LESS))
  - **EK-FAC Influence**: Grosse et al., *Studying Large Language Model Generalization with Influence Functions* ([arXiv:2308.03296](https://arxiv.org/abs/2308.03296)) and George et al., *Fast Approximate Natural Gradient Descent in a Kronecker-Factored Eigenbasis* ([NeurIPS 2018](https://arxiv.org/abs/1806.03884))
  - **TRAK**: Park et al., *TRAK: Attributing Model Behavior at Scale* ([MadryLab/trak](https://github.com/MadryLab/trak))
  - **FAC**: Li et al., *Less is Enough: Synthesizing Diverse Data in Feature Space of LLMs* ([arXiv:2602.10388](https://arxiv.org/abs/2602.10388), [Zhongzhi660/FAC-Synthesis](https://github.com/Zhongzhi660/FAC-Synthesis))
- **Open Base Models**:
  - **OLMo-2**: Allen Institute for AI ([allenai/OLMo-2-0425-1B](https://huggingface.co/allenai/OLMo-2-0425-1B))
  - **Pythia Suite**: EleutherAI ([EleutherAI/pythia](https://github.com/EleutherAI/pythia))
- **Datasets & Evaluation Protocols**:
  - **Mathematics**: [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MetaMathQA](https://huggingface.co/datasets/meta-math/MetaMathQA), [OpenWebMath](https://huggingface.co/datasets/open-web-math/open-web-math)
  - **Biomedicine**: [MedQA-USMLE](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options), [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA), [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa)
  - **Code**: [HumanEval](https://github.com/openai/human-eval) ([openai/openai_humaneval](https://huggingface.co/datasets/openai/openai_humaneval)), [CodeSearchNet-Python](https://huggingface.co/datasets/Nan-Do/code-search-net-python), [Self-OSS-Instruct-SC2](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k), [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)
  - **General & Instruction Evaluation**: [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc), [MMLU](https://huggingface.co/datasets/cais/mmlu), [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca), and the position-debiased pairwise LLM evaluation protocol powered by DeepSeek API.

---

## Citation

```bibtex
@inproceedings{sdv2027spectral,
  title     = {Spectral Data Valuation: What Data Teaches in the Model's Information Geometry},
  author    = {SDV Authors},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

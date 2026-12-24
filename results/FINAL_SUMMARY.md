# Spectral Data Valuation (SDV) — Empirical Summary

## RQ1: Prospective Validity (`rq1_prospective.json`)

| Model | SDV ρ | Static ρ | GradNorm ρ | PPL ρ | 3-Way Overlap (Rand) |
|---|---:|---:|---:|---:|---:|
| Pythia-70M | **0.698** | 0.704 | 0.604 | 0.134 | 0.286 (0.125) |
| Pythia-160M | **0.679** | 0.689 | 0.569 | 0.165 | 0.265 (0.125) |
| OLMo-2-1B | **0.651** | 0.651 | 0.656 | 0.117 | 0.423 (0.125) |

## RQ1: Prospective Validity (`rq1_prospective_mid.json`)

| Model | SDV ρ | Static ρ | GradNorm ρ | PPL ρ | 3-Way Overlap (Rand) |
|---|---:|---:|---:|---:|---:|
| Pythia-70M | **0.711** | 0.713 | 0.582 | 0.581 | 0.388 (0.125) |
| Pythia-160M | **0.707** | 0.707 | 0.528 | 0.606 | 0.316 (0.125) |
| OLMo-2-1B | **0.566** | 0.566 | 0.657 | 0.495 | 0.311 (0.125) |

## RQ2: MATH (5pct) — Base=38.29%

| Method | Mean Acc (%) | Std | Mean PPL | Seeds |
|---|---:|---:|---:|---:|
| random | **44.28** | ±1.27 | 7.67 | 3 |
| perplexity | **45.69** | ±0.57 | 7.76 | 3 |
| dsir | **43.11** | ±0.16 | 7.63 | 3 |
| doremi | **45.39** | ±0.76 | 7.67 | 3 |
| fac | **43.31** | ±0.91 | 7.66 | 3 |
| full_corpus | **44.73** | ±0.00 | 7.30 | 1 |
| less | **41.85** | ±0.70 | 7.93 | 3 |
| ekfac_influence | **41.82** | ±0.46 | 7.93 | 3 |
| sdv_full | **46.85** | ±0.79 | 7.86 | 3 |
| sdv_sel | **46.80** | ±1.45 | 7.86 | 3 |

## RQ2: BIOMED (5pct) — Base=29.38%

| Method | Mean Acc (%) | Std | Mean PPL | Seeds |
|---|---:|---:|---:|---:|
| random | **33.18** | ±1.06 | 6.28 | 3 |
| perplexity | **31.00** | ±0.79 | 6.36 | 3 |
| dsir | **35.64** | ±0.24 | 6.29 | 3 |
| doremi | **31.84** | ±1.77 | 6.26 | 3 |
| less | **35.38** | ±0.84 | 7.10 | 3 |
| ekfac_influence | **34.12** | ±0.65 | 7.11 | 3 |
| fac | **33.91** | ±0.75 | 6.30 | 3 |
| sdv_sel | **33.44** | ±0.66 | 7.05 | 3 |
| sdv_full | **35.56** | ±0.40 | 7.02 | 3 |
| full_corpus | **36.84** | ±0.00 | 5.95 | 1 |

## RQ2: CODE (5pct) — Base=5.49%

| Method | Mean Acc (%) | Std | Mean PPL | Seeds |
|---|---:|---:|---:|---:|
| random | **3.46** | ±1.27 | 7.66 | 3 |
| perplexity | **5.90** | ±1.76 | 9.15 | 3 |
| dsir | **4.47** | ±0.35 | 7.48 | 3 |
| doremi | **4.68** | ±0.93 | 7.67 | 3 |
| less | **4.47** | ±0.35 | 12.35 | 3 |
| ekfac_influence | **6.10** | ±1.06 | 12.84 | 3 |
| fac | **7.12** | ±0.93 | 7.98 | 3 |
| sdv_sel | **5.90** | ±1.86 | 11.42 | 3 |
| sdv_full | **4.27** | ±2.20 | 11.50 | 3 |
| full_corpus | **3.66** | ±0.00 | 5.35 | 1 |

## RQ2: MATH (25pct) — Base=37.68%

| Method | Mean Acc (%) | Std | Mean PPL | Seeds |
|---|---:|---:|---:|---:|
| random | **44.88** | ±0.00 | 7.64 | 1 |
| perplexity | **49.51** | ±0.00 | 7.88 | 1 |
| dsir | **47.08** | ±0.00 | 7.64 | 1 |
| doremi | **45.11** | ±0.00 | 7.67 | 1 |
| less | **48.22** | ±0.00 | 8.03 | 1 |
| ekfac_influence | **48.45** | ±0.00 | 8.05 | 1 |
| fac | **45.41** | ±0.00 | 7.66 | 1 |
| sdv_full | **48.45** | ±0.00 | 8.00 | 1 |

## Spectral Synthesis & Position-Debiased Judge

- **Thinned-Pool Control**: `{'sdv_full_gsm8k': 45.01, 'wo_synthesis_gsm8k': 45.84, 'gsm8k_gap': -0.83, 'sdv_full_ppl': 7.87, 'wo_synthesis_ppl': 7.88, 'ppl_gap': 0.01}`
- **Judge (`deepseek-flash`)**: SDV vs Generic = **49.5%**, Checklist vs Generic = 47.5%, SDV vs Checklist = **51.5%**

## RQ3: Cross-Scale Mixture Transfer

- **Spearman ρ**: 14M = **0.9113**, 160M = **0.8602**, 1B = **0.3811** (vs PPL baseline = -0.1675), Mean Rank Shift (14M→1B) = **4.8**

## From-Scratch Emergence (plateau=0.0143)

| Plateau Frac | Threshold | SDV Step | EK-FAC Step | Corpus Step | Speedup |
|---:|---:|---:|---:|---:|---:|
| 0.5× | 0.007 | 0 | 0 | 0 | **None×** |
| 0.6× | 0.009 | 0 | 0 | 0 | **None×** |
| 0.7× | 0.010 | 0 | 0 | 0 | **None×** |
| 0.8× | 0.011 | 0 | 0 | 0 | **None×** |
| 0.9× | 0.013 | 0 | 0 | 0 | **None×** |

## RQ4: Ablations, Rank Sweep, & Cost Accounting

- `wo_saturation`: GSM8K = **47.01±0.6%**, PPL = 7.85
- `wo_eigenvalue_weighting`: GSM8K = **46.93±0.53%**, PPL = 7.87
- `wo_refresh`: GSM8K = **47.74±1.81%**, PPL = 7.87
- `raw_eq6_unnormalized`: GSM8K = **42.38±1.76%**, PPL = 7.66
- Rank sweep: `{'16': 48.9, '32': 49.05, '64': 46.93, '128': 49.28}`

### Unit Cost Accounting (A100-80GB)

| Method | Min / 1M tok | Peak VRAM (+GB) | Storage / Layer (GB) |
|---|---:|---:|---:|
| SDV (Ours) | 1.56 | 27.6 | 0.001 |
| EK-FAC Influence | 1.67 | 20.1 | 0.002 |
| FAC | 0.65 | 7.54 | 0.098 |
| LESS | 4.72 | 27.68 | 0.003 |
| TRAK | 11.8 | 49.82 | 0.007 |

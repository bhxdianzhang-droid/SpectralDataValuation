from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ProbeConfig:

    rank_per_layer: int = 64
    factor_rank: int = 80
    nystrom_dim: int = 128
    ema_beta: float = 0.95
    refresh_steps: int = 500
    damping_eps: float = 1e-5
    stiff_alpha: float = 0.25
    stiff_elbow_energy: float = 0.945
    normalize_projections: bool = True
    use_signed_alignment: bool = True
    module_patterns: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "query_key_value",
            "dense",
            "dense_h_to_4h",
            "dense_4h_to_h",
            "c_attn",
            "c_proj",
            "c_fc",
        ]
    )
    layer_stride: int = 1
    dtype: str = "bf16"
    scan_batch_size: int = 8
    max_seq_len: int = 512
    pilot_target_saturation: float = 0.5
    seed: int = 42


@dataclass
class SelectionConfig:

    budget_ratio: float = 0.05
    use_exact_marginal: bool = True
    use_saturation: bool = True
    use_eigenvalue_weighting: bool = True
    use_basis_refresh: bool = True
    use_learnability_gate: bool = True
    loss_z_low: float = -10.0
    loss_z_high: float = 1.5
    num_rounds: int = 2
    refresh_fraction: float = 0.75
    pilot_target_saturation: float = 0.5
    rho_scale: float = 0.05
    negative_penalty: float = 0.0


@dataclass
class TrainConfig:

    model_name_or_path: str = "allenai/OLMo-2-0425-1B"
    learning_rate: float = 2e-5
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.05
    lr_schedule: str = "cosine"
    micro_batch_size: int = 4
    grad_accum_steps: int = 8
    epochs: int = 2
    max_seq_len: int = 512
    dtype: str = "bf16"
    gradient_checkpointing: bool = False
    seeds: List[int] = field(default_factory=lambda: [17, 29, 43])
    eval_checkpoints: int = 4


@dataclass
class SynthesisConfig:

    api_base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    temperature: float = 0.9
    top_p: float = 0.95
    judge_temperature: float = 0.0
    num_target_directions: int = 12
    snippets_per_direction: int = 5
    contrastive_pairs_per_direction: int = 3
    docs_per_direction: int = 8
    price_threshold_quantile: float = 0.50
    price_threshold_abs: Optional[float] = None
    synth_budget_fraction: float = 0.15
    max_workers: int = 6
    timeout_sec: int = 90
    max_retries: int = 3

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

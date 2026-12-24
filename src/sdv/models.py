from __future__ import annotations

import copy
import gc
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ProbeConfig, SelectionConfig, TrainConfig
from .probe import SpectralProbe, SpectralSketch
from .selector import SDVSelector


def load_model_and_tokenizer(
    model_name_or_path: str,
    dtype: str = "bf16",
    device: str = "cuda",
    local_files_only: bool = False,
) -> Tuple[nn.Module, Any]:
    tok = AutoTokenizer.from_pretrained(
        model_name_or_path, local_files_only=local_files_only, trust_remote_code=False
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    load_dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        local_files_only=local_files_only,
        torch_dtype=load_dtype,
        attn_implementation="sdpa",
    ).to(device)
    model.config.use_cache = False
    return model, tok


def tokenize_texts(
    tokenizer,
    texts: Sequence[str],
    max_seq_len: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    enc = tokenizer(
        list(texts),
        truncation=True,
        max_length=max_seq_len,
        padding="max_length",
        return_tensors="pt",
    )
    tokenizer.padding_side = orig_side
    return enc["input_ids"], enc["attention_mask"]


@torch.no_grad()
def extract_mid_layer_activations(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    layer_fraction: float = 0.65,
    batch_size: int = 16,
    dtype: str = "bf16",
) -> np.ndarray:
    device = next(model.parameters()).device
    compute_dtype = torch.bfloat16 if (dtype == "bf16" and device.type == "cuda") else torch.float32
    was_training = model.training
    model.eval()

    layers = None
    for attr_path in (
        ("model", "layers"),
        ("gpt_neox", "layers"),
        ("transformer", "h"),
    ):
        obj = model
        for a in attr_path:
            obj = getattr(obj, a, None)
            if obj is None:
                break
        if obj is not None:
            layers = obj
            break
    if layers is None:
        raise ValueError("Could not locate transformer layer list on model.")

    target_idx = min(len(layers) - 1, max(0, int(len(layers) * layer_fraction)))
    captured: List[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h.detach().float())

    handle = layers[target_idx].register_forward_hook(_hook)
    feats = []
    try:
        for start in range(0, len(input_ids), batch_size):
            end = min(start + batch_size, len(input_ids))
            captured.clear()
            ids = input_ids[start:end].to(device)
            am = attention_mask[start:end].to(device)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=compute_dtype,
                enabled=(compute_dtype == torch.bfloat16),
            ):
                _ = model(input_ids=ids, attention_mask=am, use_cache=False)
            h = captured[0]
            mask = am.unsqueeze(-1).float()
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            feats.append(pooled.cpu().numpy().astype(np.float32))
    finally:
        handle.remove()
        model.train(was_training)
    return np.concatenate(feats, axis=0)


@dataclass
class TrainRunResult:

    method: str
    seed: int
    total_steps: int
    total_tokens: int
    train_losses: List[float]
    checkpoint_metrics: List[Dict[str, Any]]
    final_metrics: Dict[str, Any]
    wall_time_sec: float


def train_on_selected(
    base_state_dict: Dict[str, torch.Tensor],
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    selected_indices: Sequence[int],
    train_cfg: TrainConfig,
    seed: int = 17,
    labels: Optional[torch.Tensor] = None,
    checkpoint_callback: Optional[Callable[[nn.Module, int, int], Dict[str, Any]]] = None,
    online_refresh_fn: Optional[
        Callable[[nn.Module, List[int], int], List[int]]
    ] = None,
) -> TrainRunResult:
    t0 = time.perf_counter()
    device = next(model.parameters()).device
    compute_dtype = (
        torch.bfloat16
        if (train_cfg.dtype == "bf16" and device.type == "cuda")
        else torch.float32
    )

    model.load_state_dict(base_state_dict, strict=True)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    if train_cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    sel_list = list(selected_indices)
    n_sel = len(sel_list)
    eff_bs = train_cfg.micro_batch_size * train_cfg.grad_accum_steps

    examples_per_epoch = n_sel
    total_examples = examples_per_epoch * train_cfg.epochs
    total_steps = max(1, math.ceil(total_examples / eff_bs))
    warmup_steps = max(1, int(total_steps * train_cfg.warmup_ratio))

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        betas=train_cfg.betas,
        eps=train_cfg.eps,
        weight_decay=train_cfg.weight_decay,
        fused=(device.type == "cuda"),
    )

    schedule: List[int] = []
    for _ in range(train_cfg.epochs):
        perm = rng.permutation(sel_list).tolist()
        schedule.extend(perm)

    ckpt_steps = set()
    if checkpoint_callback is not None and train_cfg.eval_checkpoints > 1:
        for q in range(1, train_cfg.eval_checkpoints):
            ckpt_steps.add(max(1, int(round(total_steps * q / train_cfg.eval_checkpoints))))

    refresh_step = max(1, total_steps // 2) if online_refresh_fn is not None else -1
    refreshed = False

    train_losses: List[float] = []
    checkpoint_metrics: List[Dict[str, Any]] = []
    tokens_consumed = 0
    cursor = 0
    used_unique: List[int] = []

    for step in range(1, total_steps + 1):
        if step <= warmup_steps:
            lr = train_cfg.learning_rate * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr = train_cfg.learning_rate * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        batch_ids = []
        for _ in range(eff_bs):
            if cursor >= len(schedule):
                cursor = 0
                rng.shuffle(schedule)
            batch_ids.append(schedule[cursor])
            cursor += 1
        used_unique.extend(batch_ids)

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        n_micro = math.ceil(len(batch_ids) / train_cfg.micro_batch_size)
        for m_start in range(0, len(batch_ids), train_cfg.micro_batch_size):
            sub_idx = batch_ids[m_start : m_start + train_cfg.micro_batch_size]
            sub_ids = input_ids[sub_idx].to(device)
            sub_am = attention_mask[sub_idx].to(device)
            if labels is not None:
                sub_lbl = labels[sub_idx].to(device)
            else:
                sub_lbl = sub_ids.clone()
                sub_lbl[sub_am == 0] = -100

            with torch.amp.autocast(
                device_type=device.type,
                dtype=compute_dtype,
                enabled=(compute_dtype == torch.bfloat16),
            ):
                out = model(input_ids=sub_ids, attention_mask=sub_am, labels=sub_lbl, use_cache=False)
                loss = out.loss / float(n_micro)
            loss.backward()
            step_loss += float(loss.detach().item())
            tokens_consumed += int(sub_am.sum().item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.max_grad_norm)
        opt.step()
        train_losses.append(step_loss)

        if not refreshed and step == refresh_step and online_refresh_fn is not None:
            refreshed = True
            remaining_count = max(eff_bs, len(schedule) - cursor)
            new_picks = online_refresh_fn(model, list(dict.fromkeys(used_unique)), remaining_count)
            if new_picks:
                rng.shuffle(new_picks)
                schedule = schedule[:cursor] + new_picks
            model.train()

        if step in ckpt_steps and checkpoint_callback is not None:
            model.eval()
            metrics = checkpoint_callback(model, step, tokens_consumed)
            metrics["step"] = step
            metrics["tokens"] = tokens_consumed
            checkpoint_metrics.append(metrics)
            model.train()

    opt.zero_grad(set_to_none=True)
    del opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model.eval()
    final_metrics = (
        checkpoint_callback(model, total_steps, tokens_consumed)
        if checkpoint_callback is not None
        else {}
    )
    final_metrics["step"] = total_steps
    final_metrics["tokens"] = tokens_consumed

    return TrainRunResult(
        method="",
        seed=seed,
        total_steps=total_steps,
        total_tokens=tokens_consumed,
        train_losses=train_losses,
        checkpoint_metrics=checkpoint_metrics,
        final_metrics=final_metrics,
        wall_time_sec=time.perf_counter() - t0,
    )

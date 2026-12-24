from __future__ import annotations

import concurrent.futures
import math
import multiprocessing
import re
import signal
import subprocess
import sys
import tempfile
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_RE = r"[-+]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"


def _normalize_number(s: str) -> Optional[str]:
    try:
        cleaned = s.replace(",", "").replace("$", "").strip().rstrip(".")
        val = Decimal(cleaned)
        norm = val.normalize()
        s_out = format(norm, "f")
        if "." in s_out:
            s_out = s_out.rstrip("0").rstrip(".")
        return s_out
    except (InvalidOperation, ValueError):
        return None


def extract_gsm8k_answer(text: str) -> Tuple[Optional[str], Optional[str]]:
    seg = re.split(r"\n(?:Question:|Q:|\n\n)", text)[0]
    strict_hits = re.findall(r"####\s*[$]?\s*(" + NUM_RE + r")", seg)
    all_hits = re.findall(NUM_RE, seg)
    strict = _normalize_number(strict_hits[-1]) if strict_hits else None
    fallback = _normalize_number(all_hits[-1]) if all_hits else None
    return strict, fallback


@torch.no_grad()
def eval_perplexity(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    batch_size: int = 8,
    dtype: str = "bf16",
) -> float:
    device = next(model.parameters()).device
    compute_dtype = torch.bfloat16 if (dtype == "bf16" and device.type == "cuda") else torch.float32
    was_training = model.training
    model.eval()

    total_nll = 0.0
    total_toks = 0
    for start in range(0, len(input_ids), batch_size):
        end = min(start + batch_size, len(input_ids))
        ids = input_ids[start:end].to(device)
        am = attention_mask[start:end].to(device)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=compute_dtype,
            enabled=(compute_dtype == torch.bfloat16),
        ):
            logits = model(input_ids=ids, attention_mask=am, use_cache=False).logits
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = ids[:, 1:].contiguous().clone()
        shift_labels[am[:, 1:] == 0] = -100
        loss_sum = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        )
        n_valid = int((shift_labels != -100).sum().item())
        total_nll += float(loss_sum.item())
        total_toks += n_valid

    model.train(was_training)
    return math.exp(min(total_nll / max(1, total_toks), 20.0))


@torch.no_grad()
def eval_gsm8k(
    model: nn.Module,
    tokenizer,
    fewshot_demos: Sequence[Dict[str, str]],
    test_items: Sequence[Dict[str, str]],
    batch_size: int = 64,
    max_new_tokens: int = 256,
    dtype: str = "bf16",
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    compute_dtype = torch.bfloat16 if (dtype == "bf16" and device.type == "cuda") else torch.float32
    was_training = model.training
    orig_side = tokenizer.padding_side
    orig_cache = model.config.use_cache

    model.eval()
    model.config.use_cache = True
    tokenizer.padding_side = "left"
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    prefix = "".join(
        f"Question: {d['question'].strip()}\nAnswer: {re.sub(r'<<.*?>>', '', d['answer']).strip()}\n\n"
        for d in fewshot_demos[:8]
    )
    prompts = [f"{prefix}Question: {r['question'].strip()}\nAnswer:" for r in test_items]
    golds = [_normalize_number(r["answer"].split("####")[-1].strip()) for r in test_items]

    lengths = [len(x) for x in tokenizer(prompts, add_special_tokens=False)["input_ids"]]
    order = sorted(range(len(prompts)), key=lambda i: lengths[i])

    strict_correct = 0
    fallback_correct = 0
    formatted = 0
    predictions: List[Optional[Dict[str, Any]]] = [None] * len(prompts)

    for start in range(0, len(order), batch_size):
        ids = order[start : start + batch_size]
        batch_prompts = [prompts[i] for i in ids]
        enc = tokenizer(
            batch_prompts,
            padding=True,
            truncation=True,
            max_length=1792,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(device)
        in_len = enc["input_ids"].shape[1]

        with torch.amp.autocast(
            device_type=device.type,
            dtype=compute_dtype,
            enabled=(compute_dtype == torch.bfloat16),
        ):
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                stop_strings=["\nQuestion:", "\nQ:", "\n\n"],
                tokenizer=tokenizer,
            )
        decoded = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for idx, text in zip(ids, decoded):
            strict, fb = extract_gsm8k_answer(text)
            gold = golds[idx]
            em = int(strict is not None and gold is not None and strict == gold)
            fb_ok = int(fb is not None and gold is not None and fb == gold)
            strict_correct += em
            fallback_correct += fb_ok
            formatted += int(strict is not None)
            predictions[idx] = {
                "id": idx,
                "gold": gold,
                "strict": strict,
                "fallback": fb,
                "em": em,
            }

    tokenizer.padding_side = orig_side
    model.config.use_cache = orig_cache
    model.train(was_training)

    n = len(test_items)
    return {
        "n": n,
        "em_count": strict_correct,
        "accuracy": round(100.0 * strict_correct / max(1, n), 2),
        "fallback_accuracy": round(100.0 * fallback_correct / max(1, n), 2),
        "format_rate": round(100.0 * formatted / max(1, n), 2),
    }


def _truncate_python_completion(completion: str) -> str:
    stop_patterns = ["\ndef ", "\nclass ", "\nif __name__", "\n# Test", "\nprint(", "\n```"]
    cut = len(completion)
    for sp in stop_patterns:
        pos = completion.find(sp)
        if pos != -1 and pos < cut:
            cut = pos
    return completion[:cut]


def _run_humaneval_test(program: str, timeout_sec: float = 3.0) -> bool:
    try:
        proc = subprocess.run(
            [sys.executable, "-c", program],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            check=False,
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False


@torch.no_grad()
def eval_humaneval(
    model: nn.Module,
    tokenizer,
    problems: Sequence[Dict[str, str]],
    batch_size: int = 32,
    max_new_tokens: int = 256,
    dtype: str = "bf16",
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    compute_dtype = torch.bfloat16 if (dtype == "bf16" and device.type == "cuda") else torch.float32
    was_training = model.training
    orig_side = tokenizer.padding_side
    orig_cache = model.config.use_cache

    model.eval()
    model.config.use_cache = True
    tokenizer.padding_side = "left"
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = [p["prompt"] for p in problems]
    lengths = [len(x) for x in tokenizer(prompts, add_special_tokens=False)["input_ids"]]
    order = sorted(range(len(prompts)), key=lambda i: lengths[i])

    completions: List[str] = [""] * len(problems)
    for start in range(0, len(order), batch_size):
        ids = order[start : start + batch_size]
        batch_prompts = [prompts[i] for i in ids]
        enc = tokenizer(
            batch_prompts,
            padding=True,
            truncation=True,
            max_length=1024,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.amp.autocast(
            device_type=device.type,
            dtype=compute_dtype,
            enabled=(compute_dtype == torch.bfloat16),
        ):
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        decoded = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for idx, text in zip(ids, decoded):
            completions[idx] = _truncate_python_completion(text)

    tokenizer.padding_side = orig_side
    model.config.use_cache = orig_cache
    model.train(was_training)

    programs = [
        prob["prompt"]
        + comp
        + "\n\n"
        + prob["test"]
        + f"\ncheck({prob['entry_point']})\n"
        for prob, comp in zip(problems, completions)
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        passed = sum(int(ok) for ok in pool.map(_run_humaneval_test, programs))

    n = len(problems)
    return {
        "n": n,
        "passed": passed,
        "pass@1": round(100.0 * passed / max(1, n), 2),
    }


@torch.no_grad()
def eval_mcq_loglikelihood(
    model: nn.Module,
    tokenizer,
    items: Sequence[Dict[str, Any]],
    batch_size: int = 32,
    dtype: str = "bf16",
    length_norm: bool = True,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    compute_dtype = torch.bfloat16 if (dtype == "bf16" and device.type == "cuda") else torch.float32
    was_training = model.training
    orig_side = tokenizer.padding_side
    model.eval()
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    flat_texts = []
    flat_prefix_lens = []
    flat_meta = []
    for i, item in enumerate(items):
        p_ids = tokenizer(item["prompt"], add_special_tokens=False)["input_ids"]
        for c_idx, ch in enumerate(item["choices"]):
            c_ids = tokenizer(ch, add_special_tokens=False)["input_ids"]
            if not c_ids:
                c_ids = [tokenizer.eos_token_id]
            full_ids = (p_ids + c_ids)[-1024:]
            c_len = min(len(c_ids), len(full_ids) - 1)
            p_len = len(full_ids) - c_len
            flat_texts.append(full_ids)
            flat_prefix_lens.append(p_len)
            flat_meta.append((i, c_idx))

    scores = np.full((len(items), max(len(it["choices"]) for it in items)), -1e9, dtype=np.float64)
    for start in range(0, len(flat_texts), batch_size):
        end = min(start + batch_size, len(flat_texts))
        chunk = flat_texts[start:end]
        max_l = max(len(x) for x in chunk)
        ids = torch.full((len(chunk), max_l), tokenizer.pad_token_id, dtype=torch.long, device=device)
        am = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
        for j, seq in enumerate(chunk):
            ids[j, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            am[j, : len(seq)] = 1

        with torch.amp.autocast(
            device_type=device.type,
            dtype=compute_dtype,
            enabled=(compute_dtype == torch.bfloat16),
        ):
            logits = model(input_ids=ids, attention_mask=am, use_cache=False).logits
        targets = ids[:, 1:].contiguous()
        shift_logits = logits[:, :-1, :].contiguous()
        tok_lp = -F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            targets.view(-1),
            reduction="none",
        ).float().view(targets.shape)

        for j in range(len(chunk)):
            item_i, ch_i = flat_meta[start + j]
            seq_len = len(chunk[j])
            p_len = flat_prefix_lens[start + j]
            s_pos = max(0, p_len - 1)
            e_pos = max(s_pos + 1, seq_len - 1)
            cont_lp = tok_lp[j, s_pos:e_pos]
            val = float(cont_lp.mean().item() if length_norm else cont_lp.sum().item())
            scores[item_i, ch_i] = val

    tokenizer.padding_side = orig_side
    model.train(was_training)

    preds = np.argmax(scores, axis=1)
    correct = sum(int(preds[i] == items[i]["label"]) for i in range(len(items)))
    n = len(items)
    return {
        "n": n,
        "correct": correct,
        "accuracy": round(100.0 * correct / max(1, n), 2),
    }


@torch.no_grad()
def eval_induction_head_score(
    model: nn.Module,
    vocab_size: int,
    seq_half_len: int = 50,
    num_sequences: int = 32,
    top_k_heads: int = 8,
    seed: int = 1234,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    was_training = model.training
    prev_attn = getattr(model.config, "_attn_implementation", None)
    model.eval()

    rng = np.random.default_rng(seed)
    lo = min(100, max(1, vocab_size // 10))
    hi = max(lo + 10, vocab_size - 100)
    half = rng.integers(lo, hi, size=(num_sequences, seq_half_len))
    bos = rng.integers(lo, hi, size=(num_sequences, 1))
    seq = np.concatenate([bos, half, half], axis=1)
    input_ids = torch.from_numpy(seq).long().to(device)

    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation("eager")
        except Exception:
            pass

    out = model(input_ids=input_ids, output_attentions=True, use_cache=False)
    attns = out.attentions
    if attns is None or attns[0] is None:
        raise RuntimeError("Model did not return attention weights for induction-head scoring.")

    L = seq_half_len
    q_idx = torch.arange(1 + L, 1 + 2 * L - 1, device=device)
    k_idx = q_idx - L + 1

    head_scores = []
    for layer_attn in attns:
        scores_bh = layer_attn[:, :, q_idx, k_idx].mean(dim=(0, 2))
        head_scores.extend(scores_bh.detach().cpu().float().tolist())

    if prev_attn and hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation(prev_attn)
        except Exception:
            pass
    model.train(was_training)

    sorted_scores = sorted(head_scores, reverse=True)
    top_mean = float(np.mean(sorted_scores[: min(top_k_heads, len(sorted_scores))]))
    return {
        "prefix_score_top8": round(top_mean, 4),
        "max_head_score": round(float(sorted_scores[0]), 4),
        "num_heads": len(head_scores),
    }

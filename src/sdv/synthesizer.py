from __future__ import annotations

import concurrent.futures
import http.client
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np
import torch

from .config import SynthesisConfig
from .probe import SpectralProbe, SpectralSketch
from .selector import SDVSelector

PROMPT_H1 = """You are analyzing an internal feature of a language model. Below are {n} text snippets that activate this feature most strongly, each with the activating tokens marked by **asterisks**.

Snippets:
{top_activating_snippets}

Describe in one sentence the shared pattern that these snippets express. Focus on the structural or semantic property that the marked tokens have in common. Answer with the description only."""

PROMPT_H2 = """You are given a feature description and two text snippets.

Feature: {feature_description}
Snippet A: {positive_snippet}
Snippet B: {negative_snippet}

Snippet A expresses the feature and Snippet B is a minimally different text that does not. Explain in one sentence what was changed between B and A to express the feature. Answer with the explanation only."""

PROMPT_H3 = """You are a data synthesis engine. Your goal is to write training documents that express a specific pattern.

Pattern: {feature_description}
Here are {m} example pairs. In each pair, the second text expresses the pattern and the first does not:
{contrastive_pairs}

Write {j} new documents of 250 to 500 words in the {domain} domain. Each document must express the pattern naturally and repeatedly, match the structural conventions of the Positive examples (e.g., worked Question/Answer steps ending in #### <number> for mathematics, clean AST-valid Python functions with docstrings for code, or structured clinical Q&A for biomedicine), include concrete worked steps or executable details where appropriate, vary in topic and register, and avoid copying phrases from the examples. Separate documents with the delimiter <DOC>."""

JUDGE_SYSTEM_PROMPT = """You are an impartial judge comparing two assistant responses to the same user instruction.
Evaluate correctness, reasoning depth, helpfulness, clarity, and completeness.
Ignore response length bias and presentation position.
Score each response independently with an integer from 1 (poor) to 10 (excellent). Equal scores are allowed.
Respond ONLY with a valid JSON object of the exact form {"A": <int>, "B": <int>}."""


class DeepSeekClient:

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: int = 90,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "Missing DeepSeek API key. Set DEEPSEEK_API_KEY in environment or .env."
            )
        self.base_url = (base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")).rstrip(
            "/"
        )
        self.model = model or os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        parsed = urlparse(self.base_url)
        self._host = parsed.netloc
        self._base_path = parsed.path.rstrip("/")

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.9,
        top_p: float = 0.95,
        max_tokens: int = 2048,
        json_mode: bool = False,
        disable_thinking: bool = True,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if disable_thinking:
            payload["thinking"] = {"type": "disabled"}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        route = f"{self._base_path}/chat/completions"

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            conn = http.client.HTTPSConnection(self._host, timeout=self.timeout_sec)
            try:
                conn.request("POST", route, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status == 200:
                    data = json.loads(raw.decode("utf-8"))
                    return data["choices"][0]["message"]["content"].strip()
                last_err = RuntimeError(
                    f"DeepSeek HTTP {resp.status}: {raw.decode('utf-8', errors='replace')[:300]}"
                )
            except Exception as exc:
                last_err = exc
            finally:
                conn.close()
            time.sleep(min(2.0 ** attempt, 8.0))

        raise RuntimeError(f"DeepSeek request failed after {self.max_retries} retries: {last_err}")


@dataclass
class SynthesisArtifact:

    target_directions: List[Tuple[int, int]]
    descriptions: List[str]
    generated_texts: List[str]
    generated_prices: List[float]
    accepted_texts: List[str]
    accepted_prices: List[float]
    threshold_tau: float
    acceptance_rate: float
    checklist_texts: List[str]
    checklist_prices: List[float]


def _highlight_top_tokens(
    tokenizer,
    token_ids: Sequence[int],
    token_scores: np.ndarray,
    top_k_spans: int = 8,
    max_chars: int = 500,
) -> str:
    ids = [int(t) for t in token_ids if int(t) != tokenizer.pad_token_id]
    L = min(len(ids), len(token_scores))
    if L == 0:
        return ""
    scores = token_scores[:L]
    thresh = float(np.quantile(scores, max(0.0, 1.0 - top_k_spans / max(L, 1))))
    pieces = []
    for idx in range(L):
        tok_str = tokenizer.decode([ids[idx]], skip_special_tokens=True)
        if not tok_str:
            continue
        if scores[idx] >= thresh and tok_str.strip():
            pieces.append(f"**{tok_str.strip()}** ")
        else:
            pieces.append(tok_str)
    text = "".join(pieces).strip()
    return text[:max_chars]


class SpectralSynthesizer:

    def __init__(
        self,
        client: DeepSeekClient,
        config: Optional[SynthesisConfig] = None,
    ) -> None:
        self.client = client
        self.cfg = config or SynthesisConfig()

    def identify_target_directions(
        self,
        sketch: SpectralSketch,
        num_directions: Optional[int] = None,
    ) -> List[Tuple[int, int]]:
        n_dir = num_directions or self.cfg.num_target_directions
        eff = sketch.effective_capacity.copy()
        if sketch.ref_energy is not None:
            e_ref = sketch.ref_energy
            eff = eff * (e_ref / (np.median(e_ref) + e_ref + 1e-12))
        flat_order = np.argsort(-eff.flatten())
        M, K = eff.shape
        chosen: List[Tuple[int, int]] = []
        seen_modules: Dict[int, int] = {}
        for idx in flat_order:
            m_idx, d_idx = divmod(int(idx), K)
            if seen_modules.get(m_idx, 0) >= 2:
                continue
            chosen.append((m_idx, d_idx))
            seen_modules[m_idx] = seen_modules.get(m_idx, 0) + 1
            if len(chosen) >= n_dir:
                break
        return chosen

    def run_synthesis_round(
        self,
        probe: SpectralProbe,
        selector: SDVSelector,
        tokenizer,
        pool_texts: Sequence[str],
        pool_input_ids: torch.Tensor,
        pool_attention_mask: torch.Tensor,
        pool_signed_proj: np.ndarray,
        sketch: SpectralSketch,
        domain: str = "mathematics",
        max_seq_len: int = 512,
        also_generate_checklist_control: bool = True,
    ) -> SynthesisArtifact:
        target_dirs = self.identify_target_directions(sketch)
        p_norm = pool_signed_proj / np.sqrt(
            np.sum(pool_signed_proj * pool_signed_proj, axis=-1, keepdims=True) + 1e-12
        )
        if sketch.ref_mean is not None:
            p_f = p_norm.reshape(len(p_norm), -1).astype(np.float64)
            mu_f = sketch.ref_mean.reshape(-1).astype(np.float64)
            cos_ref = (p_f @ mu_f) / (
                np.linalg.norm(p_f, axis=1) * (float(np.linalg.norm(mu_f)) + 1e-12) + 1e-12
            )
            align_bonus = np.maximum(0.0, cos_ref) ** 2
        else:
            align_bonus = np.ones(len(p_norm), dtype=np.float64)

        dir_prompts_h3: List[Tuple[Tuple[int, int], str, str]] = []
        descriptions: List[str] = []

        for m_idx, d_idx in target_dirs:
            dir_scores = p_norm[:, m_idx, d_idx].astype(np.float64)
            if sketch.ref_mean is not None and sketch.ref_mean[m_idx, d_idx] < 0:
                dir_scores = -dir_scores
            pos_rank_scores = np.maximum(0.0, dir_scores) * align_bonus
            order = np.argsort(-pos_rank_scores)
            pos_ids = order[: self.cfg.snippets_per_direction].tolist()
            neg_start = max(len(order) // 2, self.cfg.snippets_per_direction)
            neg_ids = order[neg_start : neg_start + self.cfg.contrastive_pairs_per_direction].tolist()

            pos_tok_ids = pool_input_ids[pos_ids]
            pos_attn = pool_attention_mask[pos_ids]
            tok_acts = probe.token_activations_for_direction(pos_tok_ids, pos_attn, m_idx, d_idx)

            highlighted = []
            for j, pid in enumerate(pos_ids):
                snip = _highlight_top_tokens(tokenizer, pool_input_ids[pid].tolist(), tok_acts[j])
                highlighted.append(f"{j + 1}. {snip}")

            prompt_h1 = PROMPT_H1.format(
                n=len(highlighted), top_activating_snippets="\n".join(highlighted)
            )
            desc = self.client.chat(
                [{"role": "user", "content": prompt_h1}],
                temperature=0.3,
                top_p=0.9,
                max_tokens=128,
            )
            descriptions.append(desc)

            pair_blocks = []
            for p_id, n_id in zip(pos_ids[: self.cfg.contrastive_pairs_per_direction], neg_ids):
                pos_txt = pool_texts[p_id][:450].strip()
                neg_txt = pool_texts[n_id][:450].strip()
                p_h2 = PROMPT_H2.format(
                    feature_description=desc, positive_snippet=pos_txt, negative_snippet=neg_txt
                )
                expl = self.client.chat(
                    [{"role": "user", "content": p_h2}],
                    temperature=0.3,
                    top_p=0.9,
                    max_tokens=128,
                )
                pair_blocks.append(
                    f"Negative: {neg_txt}\nPositive: {pos_txt}\nKey difference: {expl}"
                )

            p_h3 = PROMPT_H3.format(
                feature_description=desc,
                m=len(pair_blocks),
                contrastive_pairs="\n\n".join(pair_blocks),
                j=self.cfg.docs_per_direction,
                domain=domain,
            )
            dir_prompts_h3.append(((m_idx, d_idx), desc, p_h3))

        def _gen_one(item: Tuple[Tuple[int, int], str, str]) -> List[str]:
            _, _, prompt = item
            raw = self.client.chat(
                [{"role": "user", "content": prompt}],
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                max_tokens=4096,
            )
            docs = [d.strip() for d in raw.split("<DOC>") if len(d.strip()) >= 80]
            return docs

        generated_texts: List[str] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.cfg.max_workers) as pool:
            for docs in pool.map(_gen_one, dir_prompts_h3):
                generated_texts.extend(docs)

        checklist_texts: List[str] = []
        if also_generate_checklist_control and descriptions:
            checklist_prompt = (
                f"Write {min(24, max(8, len(generated_texts) // 2))} short educational {domain} "
                f"explanations covering these topics: {'; '.join(descriptions[:6])}. "
                "Separate documents with <DOC>."
            )
            raw_ck = self.client.chat(
                [{"role": "user", "content": checklist_prompt}],
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                max_tokens=4096,
            )
            checklist_texts = [d.strip() for d in raw_ck.split("<DOC>") if len(d.strip()) >= 60]

        def _score_texts(texts: List[str]) -> np.ndarray:
            if not texts:
                return np.array([], dtype=np.float64)
            enc = tokenizer(
                texts,
                truncation=True,
                max_length=max_seq_len,
                padding="max_length",
                return_tensors="pt",
            )
            proj, losses, toks = probe.project_dataset(enc["input_ids"], enc["attention_mask"])
            scores = selector.score_candidates(
                proj,
                losses,
                toks,
                sketch,
                normalize_projections=probe.cfg.normalize_projections,
                use_signed_alignment=probe.cfg.use_signed_alignment,
            )
            return scores["exact_marginal"] * 1e3

        gen_prices = _score_texts(generated_texts)
        ck_prices = _score_texts(checklist_texts)

        if len(gen_prices) > 0:
            if self.cfg.price_threshold_abs is not None:
                tau = float(self.cfg.price_threshold_abs)
            else:
                tau = float(np.quantile(gen_prices, self.cfg.price_threshold_quantile))
            keep_mask = gen_prices >= tau
            if keep_mask.sum() < max(1, len(gen_prices) // 5):
                tau = float(np.quantile(gen_prices, 0.50))
                keep_mask = gen_prices >= tau
            accepted_texts = [t for t, k in zip(generated_texts, keep_mask) if k]
            accepted_prices = [float(p) for p, k in zip(gen_prices, keep_mask) if k]
        else:
            tau = 0.0
            accepted_texts, accepted_prices = [], []

        acc_rate = len(accepted_texts) / max(1, len(generated_texts))
        return SynthesisArtifact(
            target_directions=target_dirs,
            descriptions=descriptions,
            generated_texts=generated_texts,
            generated_prices=[float(x) for x in gen_prices],
            accepted_texts=accepted_texts,
            accepted_prices=accepted_prices,
            threshold_tau=tau,
            acceptance_rate=acc_rate,
            checklist_texts=checklist_texts,
            checklist_prices=[float(x) for x in ck_prices],
        )


class PairwiseJudge:

    def __init__(self, client: DeepSeekClient, max_workers: int = 8) -> None:
        self.client = client
        self.max_workers = max_workers

    def _judge_single_order(self, prompt: str, ans_a: str, ans_b: str) -> Tuple[int, int]:
        user_msg = json.dumps({"instruction": prompt, "A": ans_a, "B": ans_b}, ensure_ascii=False)
        for _ in range(2):
            try:
                reply = self.client.chat(
                    [
                        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=128,
                    json_mode=True,
                )
                m = re.search(r"\{.*\}", reply, re.DOTALL)
                obj = json.loads(m.group(0) if m else reply)
                return int(obj["A"]), int(obj["B"])
            except Exception:
                m_a = re.search(r'"A"\s*:\s*(\d+)', reply) if "reply" in locals() else None
                m_b = re.search(r'"B"\s*:\s*(\d+)', reply) if "reply" in locals() else None
                if m_a and m_b:
                    return int(m_a.group(1)), int(m_b.group(1))
        return 5, 5

    def evaluate(
        self,
        prompts: Sequence[str],
        candidate_answers: Sequence[str],
        reference_answers: Sequence[str],
    ) -> Dict[str, Any]:
        assert len(prompts) == len(candidate_answers) == len(reference_answers)

        def _eval_pair(idx: int) -> Dict[str, Any]:
            p, cand, ref = prompts[idx], candidate_answers[idx], reference_answers[idx]
            a0, b0 = self._judge_single_order(p, cand, ref)
            a1, b1 = self._judge_single_order(p, ref, cand)
            w0 = 1.0 if a0 > b0 else (0.0 if a0 < b0 else 0.5)
            w1 = 1.0 if b1 > a1 else (0.0 if b1 < a1 else 0.5)
            return {
                "id": idx,
                "ab": (a0, b0),
                "ba": (a1, b1),
                "credit": 0.5 * (w0 + w1),
                "cand_mean_score": 0.5 * (a0 + b1),
                "ref_mean_score": 0.5 * (b0 + a1),
            }

        records: List[Dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for rec in pool.map(_eval_pair, range(len(prompts))):
                records.append(rec)

        win_rate = 100.0 * sum(r["credit"] for r in records) / max(1, len(records))
        return {
            "judge_model": self.client.model,
            "n_pairs": len(records),
            "win_rate_pct": round(win_rate, 2),
            "mean_candidate_score": round(
                float(np.mean([r["cand_mean_score"] for r in records])), 3
            ),
            "mean_reference_score": round(
                float(np.mean([r["ref_mean_score"] for r in records])), 3
            ),
            "records": records,
        }

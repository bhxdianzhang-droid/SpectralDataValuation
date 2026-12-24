from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


class Decontaminator:

    def __init__(self, eval_texts: Sequence[str], ngram_n: int = 10) -> None:
        self.ngram_n = ngram_n
        self.shingles: Set[str] = set()
        self.exact_norms: Set[str] = set()
        for t in eval_texts:
            norm = _normalize_text(t)
            if len(norm) >= 24:
                self.exact_norms.add(norm[:160])
            words = norm.split()
            for i in range(max(0, len(words) - ngram_n + 1)):
                self.shingles.add(" ".join(words[i : i + ngram_n]))

    def is_contaminated(self, text: str) -> bool:
        norm = _normalize_text(text)
        if not norm:
            return True
        if len(norm) >= 24 and norm[:160] in self.exact_norms:
            return True
        words = norm.split()
        if len(words) < self.ngram_n:
            return False
        for i in range(len(words) - self.ngram_n + 1):
            if " ".join(words[i : i + self.ngram_n]) in self.shingles:
                return True
        return False

    def filter_records(
        self, records: Sequence[Dict[str, Any]], text_key: str = "text"
    ) -> Tuple[List[Dict[str, Any]], int]:
        kept: List[Dict[str, Any]] = []
        removed = 0
        seen_hashes: Set[str] = set()
        for rec in records:
            txt = rec.get(text_key, "")
            if not txt or len(txt.strip()) < 40:
                removed += 1
                continue
            h = hashlib.sha256(_normalize_text(txt).encode()).hexdigest()
            if h in seen_hashes or self.is_contaminated(txt):
                removed += 1
                continue
            seen_hashes.add(h)
            kept.append(rec)
        return kept, removed


def format_gsm8k_doc(question: str, answer: str) -> str:
    clean_ans = re.sub(r"<<.*?>>", "", answer).strip()
    return f"Question: {question.strip()}\nAnswer: {clean_ans}"


def format_medqa_item(row: Dict[str, Any]) -> Dict[str, Any]:
    q = row["question"].strip()
    opts = row["options"]
    if isinstance(opts, dict):
        keys = ["A", "B", "C", "D"]
        opt_list = [opts[k].strip() for k in keys if k in opts]
        ans_idx_raw = row.get("answer_idx", row.get("answer", "A"))
        if isinstance(ans_idx_raw, str) and ans_idx_raw.strip() in keys:
            label = keys.index(ans_idx_raw.strip())
        elif isinstance(ans_idx_raw, int):
            label = ans_idx_raw
        else:
            label = 0
    else:
        opt_list = [str(x).strip() for x in opts[:4]]
        label = int(row.get("label", 0))
    letters = ["A", "B", "C", "D"][: len(opt_list)]
    opt_block = "\n".join(f"{L}. {txt}" for L, txt in zip(letters, opt_list))
    prompt = f"Medical Question: {q}\n{opt_block}\nAnswer:"
    choices = [f" {L}" for L in letters]
    train_text = f"{prompt} {letters[label]}. {opt_list[label]}"
    return {
        "prompt": prompt,
        "choices": choices,
        "label": label,
        "train_text": train_text,
        "question": q,
    }


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())

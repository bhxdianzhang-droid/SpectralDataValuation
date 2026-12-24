from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from sdv.data import Decontaminator, format_gsm8k_doc, format_medqa_item, save_json


def _download_matching(repo_id: str, pattern_substrings: List[str], cache_dir: Path) -> Optional[Path]:
    endpoint = os.getenv("HF_ENDPOINT", "https://hf-mirror.com")
    api = HfApi(endpoint=endpoint)
    try:
        files = api.list_repo_files(repo_id, repo_type="dataset")
    except Exception as exc:
        print(f"  [WARN] list_repo_files({repo_id}) failed: {exc}", flush=True)
        return None
    target = None
    for f in files:
        if all(sub in f for sub in pattern_substrings):
            target = f
            break
    if target is None:
        print(f"  [WARN] No file matching {pattern_substrings} in {repo_id}: {files[:10]}", flush=True)
        return None
    try:
        local = hf_hub_download(
            repo_id=repo_id,
            filename=target,
            repo_type="dataset",
            local_dir=str(cache_dir / repo_id.replace("/", "__")),
            endpoint=endpoint,
        )
        return Path(local)
    except Exception as exc:
        print(f"  [WARN] hf_hub_download({repo_id}/{target}) failed: {exc}", flush=True)
        return None


def _read_parquet_rows(path: Path, max_rows: Optional[int] = None) -> List[Dict[str, Any]]:
    pf = pq.ParquetFile(path)
    out: List[Dict[str, Any]] = []
    for batch in pf.iter_batches(batch_size=2048):
        out.extend(batch.to_pylist())
        if max_rows is not None and len(out) >= max_rows:
            return out[:max_rows]
    return out


def _read_jsonl_rows(path: Path, max_rows: Optional[int] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
            if max_rows is not None and len(out) >= max_rows:
                break
    return out


def build_math_data(data_dir: Path, cache_dir: Path, local_cache_dir: Path, seed: int = 42) -> Dict[str, Any]:
    print("\n=== Building Mathematics Pool & GSM8K Eval ===", flush=True)
    rng = random.Random(seed)

    gsm_train_pq = local_cache_dir / "gsm-train.parquet"
    gsm_test_pq = local_cache_dir / "gsm-test.parquet"
    if not gsm_train_pq.exists():
        gsm_train_pq = _download_matching("openai/gsm8k", ["main/train", ".parquet"], cache_dir)
    if not gsm_test_pq.exists():
        gsm_test_pq = _download_matching("openai/gsm8k", ["main/test", ".parquet"], cache_dir)

    gsm_train = _read_parquet_rows(gsm_train_pq)
    gsm_test = _read_parquet_rows(gsm_test_pq)
    assert len(gsm_test) == 1319, f"Expected 1319 GSM8K test items, got {len(gsm_test)}"

    fewshot = [{"question": r["question"], "answer": r["answer"]} for r in gsm_train[:8]]
    test_items = [{"question": r["question"], "answer": r["answer"]} for r in gsm_test]
    decontam = Decontaminator([r["question"] for r in test_items], ngram_n=10)

    ref_texts: List[str] = []
    reasoning_records: List[Dict[str, Any]] = []
    mm_json = cache_dir / "metamath" / "MetaMathQA-395K.json"
    if not mm_json.exists():
        dl_mm = _download_matching("meta-math/MetaMathQA", ["MetaMathQA-395K.json"], cache_dir)
        if dl_mm is not None:
            mm_json = dl_mm
    if mm_json.exists():
        mm_raw = json.loads(mm_json.read_text(encoding="utf-8", errors="ignore"))
        rng.shuffle(mm_raw)
        mm_clean_docs: List[str] = []
        seen_q = set()
        for r in mm_raw:
            if "GSM" not in str(r.get("type", "")):
                continue
            q = str(r.get("query", "")).strip()
            resp = str(r.get("response", "")).strip()
            m_ans = re.search(r"The answer is:\s*([-+]?[\d,\.]+)", resp)
            if not m_ans or len(resp) < 120 or len(q) < 20:
                continue
            q_key = q.lower()[:120]
            if q_key in seen_q or decontam.is_contaminated(q):
                continue
            seen_q.add(q_key)
            ans = m_ans.group(1).rstrip(".")
            resp_clean = re.sub(
                r"The answer is:\s*[-+]?[\d,\.]+\.?\s*$", f"#### {ans}", resp
            ).strip()
            if "####" not in resp_clean:
                resp_clean = resp_clean + f"\n#### {ans}"
            mm_clean_docs.append(f"Question: {q}\nAnswer: {resp_clean}")
            if len(mm_clean_docs) >= 5600:
                break
        ref_texts = mm_clean_docs[:128]
        for idx, doc in enumerate(mm_clean_docs[128:]):
            reasoning_records.append(
                {"text": doc, "domain_id": 2 if (idx % 2 == 0) else 3, "tier": "high"}
            )
        print(f"  Loaded {len(mm_clean_docs)} strictly decontaminated MetaMathQA CoT derivations", flush=True)

    if len(ref_texts) < 128:
        ref_texts = [format_gsm8k_doc(r["question"], r["answer"]) for r in gsm_train[8:136]]
    if len(reasoning_records) < 4800:
        for idx, r in enumerate(gsm_train[136:]):
            dom = 2 if (idx % 2 == 0) else 3
            reasoning_records.append(
                {"text": format_gsm8k_doc(r["question"], r["answer"]), "domain_id": dom, "tier": "high"}
            )

    owm_texts: List[str] = []
    owm_pq = local_cache_dir / "open-web-math.parquet"
    if owm_pq.exists():
        pf = pq.ParquetFile(owm_pq)
        for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
            for txt in batch.column(0).to_pylist():
                if txt and 150 <= len(txt) <= 8000:
                    owm_texts.append(txt[:2400])
                if len(owm_texts) >= 14000:
                    break
            if len(owm_texts) >= 14000:
                break

    rng.shuffle(owm_texts)
    ppl_eval_clean, _ = decontam.filter_records([{"text": t} for t in owm_texts[:700]])
    ppl_eval_texts = [r["text"] for r in ppl_eval_clean[:512]]
    owm_pool_texts = owm_texts[700:]

    rng.shuffle(reasoning_records)
    reasoning_clean, rem_r = decontam.filter_records(reasoning_records)

    web_records: List[Dict[str, Any]] = []
    for txt in owm_pool_texts:
        dom = 1 if ("theorem" in txt.lower() or "proof" in txt.lower() or "\\begin{" in txt) else 0
        web_records.append({"text": txt, "domain_id": dom, "tier": "low"})
    web_clean, rem_w = decontam.filter_records(web_records)

    n_reason = min(4800, len(reasoning_clean))
    n_web = min(16000 - n_reason, len(web_clean))
    pool = web_clean[:n_web] + reasoning_clean[:n_reason]
    rng.shuffle(pool)

    out = {
        "domain": "math",
        "pool": pool,
        "reference": ref_texts,
        "fewshot": fewshot,
        "test": test_items,
        "ppl_eval": ppl_eval_texts,
        "stats": {
            "pool_size": len(pool),
            "web_count": n_web,
            "reasoning_count": n_reason,
            "removed_contaminated_or_dup": rem_r + rem_w,
            "test_size": len(test_items),
            "reference_size": len(ref_texts),
        },
    }
    save_json(data_dir / "math.json", out)
    print(f"  Saved math.json: {out['stats']}", flush=True)
    return out["stats"]


def build_code_data(data_dir: Path, cache_dir: Path, seed: int = 42) -> Dict[str, Any]:
    print("\n=== Building Code (Python) Pool & HumanEval Eval ===", flush=True)
    rng = random.Random(seed + 1)

    he_pq = _download_matching("openai/openai_humaneval", ["test", ".parquet"], cache_dir)
    assert he_pq is not None, "Failed to download HumanEval"
    he_rows = _read_parquet_rows(he_pq)
    he_problems = [
        {
            "task_id": r["task_id"],
            "prompt": r["prompt"],
            "test": r["test"],
            "entry_point": r["entry_point"],
        }
        for r in he_rows
    ]
    assert len(he_problems) == 164

    decontam_texts = [p["prompt"] for p in he_problems] + [f"def {p['entry_point']}(" for p in he_problems]
    decontam = Decontaminator(decontam_texts, ngram_n=8)
    he_eps = {p["entry_point"] for p in he_problems if len(p["entry_point"]) >= 5}

    def _has_he(txt: str) -> bool:
        return any(f"def {ep}(" in txt for ep in he_eps)

    def _format_clean_pep257_func(code_raw: str, desc: str = "") -> Optional[str]:
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", code_raw, flags=re.DOTALL | re.IGNORECASE)
        src = blocks[0].strip() if blocks else code_raw.strip()
        if any(bad in src for bad in ("tkinter", "flask", "django", "matplotlib", "input(", "open(", "requests.")):
            return None
        if "def " not in src or "return " not in src or len(src) < 60 or len(src) > 2200:
            return None
        try:
            tree = ast.parse(src)
        except SyntaxError:
            return None
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if not funcs:
            return None
        fn = funcs[0]
        if _has_he(src):
            return None
        has_doc = ast.get_docstring(fn) is not None
        if not has_doc and desc:
            lines = src.splitlines()
            for li, ln in enumerate(lines):
                if ln.lstrip().startswith(f"def {fn.name}(") and ln.rstrip().endswith(":"):
                    safe_desc = desc.replace('"""', "'''").strip()[:360]
                    lines.insert(li + 1, f'    """{safe_desc}"""')
                    src = "\n".join(lines)
                    break
        try:
            ast.parse(src)
        except SyntaxError:
            return None
        return src + "\n"

    ref_texts: List[str] = []
    algo_records: List[Dict[str, Any]] = []

    sc2_pq = cache_dir / "sc2" / "data" / "train-00000-of-00001.parquet"
    if not sc2_pq.exists():
        dl_sc2 = _download_matching("bigcode/self-oss-instruct-sc2-exec-filter-50k", ["train", ".parquet"], cache_dir)
        if dl_sc2 is not None:
            sc2_pq = dl_sc2
    if sc2_pq.exists():
        sc2_rows = _read_parquet_rows(sc2_pq, max_rows=18000)
        rng.shuffle(sc2_rows)
        for idx, row in enumerate(sc2_rows):
            inst = str(row.get("instruction", "")).strip()
            resp = str(row.get("response", "")).strip()
            clean_fn = _format_clean_pep257_func(resp, inst)
            if clean_fn is None:
                continue
            if len(ref_texts) < 96:
                ref_texts.append(clean_fn)
            else:
                algo_records.append({"text": clean_fn, "domain_id": 2 if (idx % 2 == 0) else 3, "tier": "high"})
            if len(algo_records) >= 3500:
                break
        print(f"  Loaded {len(algo_records)} AST-verified StarCoder2 exec-filter Python functions (+{len(ref_texts)} ref)", flush=True)

    mbpp_pq = _download_matching("google-research-datasets/mbpp", ["full/train", ".parquet"], cache_dir)
    if mbpp_pq is None:
        mbpp_pq = _download_matching("google-research-datasets/mbpp", ["train", ".parquet"], cache_dir)
    if mbpp_pq is not None:
        for idx, row in enumerate(_read_parquet_rows(mbpp_pq)):
            desc = str(row.get("text", row.get("prompt", ""))).strip()
            code = str(row.get("code", "")).strip()
            clean_fn = _format_clean_pep257_func(code, desc)
            if clean_fn is None:
                continue
            if len(ref_texts) < 96:
                ref_texts.append(clean_fn)
            else:
                algo_records.append({"text": clean_fn, "domain_id": 2, "tier": "high"})

    general_records: List[Dict[str, Any]] = []
    for repo_id, patterns, text_cols in (
        ("Nan-Do/code-search-net-python", ["train", ".parquet"], ("code", "whole_func_string", "text")),
        ("flytech/python-codes-25k", ["train", ".parquet"], ("output", "code", "text")),
        ("sahil2801/CodeAlpaca-20k", ["train", ".parquet"], ("output", "text")),
        ("iamtarun/python_code_instructions_18k_alpaca", ["train", ".parquet"], ("output",)),
    ):
        f_path = _download_matching(repo_id, patterns, cache_dir)
        if f_path is None:
            continue
        rows = _read_parquet_rows(f_path, max_rows=10000) if str(f_path).endswith(".parquet") else _read_jsonl_rows(f_path, max_rows=10000)
        for row in rows:
            txt = ""
            for col in text_cols:
                val = row.get(col)
                if val:
                    txt = str(val).strip()
                    break
            if len(txt) < 100 or _has_he(txt):
                continue
            dom = 1 if ("class " in txt or "import " in txt) else 0
            general_records.append({"text": txt[:2000], "domain_id": dom, "tier": "low"})
            if len(general_records) >= 8000:
                break
        print(f"  Loaded {len(general_records)} general Python files (via {repo_id})", flush=True)
        if len(general_records) >= 7500:
            break

    rng.shuffle(algo_records)
    rng.shuffle(general_records)
    algo_clean, rem1 = decontam.filter_records(algo_records)
    gen_clean, rem2 = decontam.filter_records(general_records)

    ppl_eval_texts = [r["text"] for r in gen_clean[:256]]
    gen_pool = gen_clean[256:]

    if len(ref_texts) < 96:
        need = 96 - len(ref_texts)
        ref_texts.extend([r["text"] for r in algo_clean[:need]])
        algo_clean = algo_clean[need:]

    n_algo = min(3000, len(algo_clean))
    n_gen = min(10000 - n_algo, len(gen_pool))
    pool = gen_pool[:n_gen] + algo_clean[:n_algo]
    rng.shuffle(pool)

    out = {
        "domain": "code",
        "pool": pool,
        "reference": ref_texts[:96],
        "test": he_problems,
        "ppl_eval": ppl_eval_texts,
        "stats": {
            "pool_size": len(pool),
            "general_count": n_gen,
            "algo_count": n_algo,
            "removed_contaminated_or_dup": rem1 + rem2,
            "test_size": len(he_problems),
            "reference_size": len(ref_texts[:96]),
        },
    }
    save_json(data_dir / "code.json", out)
    print(f"  Saved code.json: {out['stats']}", flush=True)
    return out["stats"]


def build_biomed_data(data_dir: Path, cache_dir: Path, seed: int = 42) -> Dict[str, Any]:
    print("\n=== Building Biomedical Pool & MedQA Eval ===", flush=True)
    rng = random.Random(seed + 2)

    mq_train_f = _download_matching("GBaker/MedQA-USMLE-4-options", ["train", ".jsonl"], cache_dir)
    mq_test_f = _download_matching("GBaker/MedQA-USMLE-4-options", ["test", ".jsonl"], cache_dir)
    assert mq_train_f is not None and mq_test_f is not None, "Failed to download MedQA"

    medqa_train_raw = _read_jsonl_rows(mq_train_f)
    medqa_test_raw = _read_jsonl_rows(mq_test_f)
    test_items = [format_medqa_item(r) for r in medqa_test_raw]
    train_formatted = [format_medqa_item(r) for r in medqa_train_raw]

    decontam = Decontaminator([r["question"] for r in test_items], ngram_n=10)
    ref_texts = [r["train_text"] for r in train_formatted[:128]]

    clinical_records: List[Dict[str, Any]] = [
        {"text": r["train_text"], "domain_id": 2, "tier": "high"} for r in train_formatted[128:4000]
    ]

    mcqa_pq = _download_matching("openlifescienceai/medmcqa", ["train", ".parquet"], cache_dir)
    if mcqa_pq is not None:
        letters = ["A", "B", "C", "D"]
        added = 0
        for row in _read_parquet_rows(mcqa_pq, max_rows=5000):
            q = str(row.get("question", "")).strip()
            opts = [str(row.get(k, "")).strip() for k in ("opa", "opb", "opc", "opd")]
            cop = row.get("cop", -1)
            exp = str(row.get("exp", "") or "").strip()
            if not q or cop not in (0, 1, 2, 3) or not all(opts):
                continue
            opt_block = "\n".join(f"{L}. {o}" for L, o in zip(letters, opts))
            txt = f"Medical Question: {q}\n{opt_block}\nAnswer: {letters[cop]}. {opts[cop]}"
            if exp and len(exp) > 20:
                txt += f"\nExplanation: {exp[:500]}"
            clinical_records.append({"text": txt, "domain_id": 3, "tier": "high"})
            added += 1
            if added >= 2500:
                break
        print(f"  Loaded {added} MedMCQA train docs", flush=True)

    pubmed_records: List[Dict[str, Any]] = []
    pm_pq = _download_matching("qiaojin/PubMedQA", ["pqa_artificial", ".parquet"], cache_dir)
    if pm_pq is not None:
        for row in _read_parquet_rows(pm_pq, max_rows=10000):
            ctx = row.get("context", {})
            ctxs = ctx.get("contexts", []) if isinstance(ctx, dict) else []
            q = str(row.get("question", "")).strip()
            la = str(row.get("long_answer", "")).strip()
            txt = f"Title/Question: {q}\nAbstract: {' '.join(ctxs)}\nConclusion: {la}"
            if len(txt) >= 120:
                dom = 1 if ("clinical" in txt.lower() or "patient" in txt.lower()) else 0
                pubmed_records.append({"text": txt[:2000], "domain_id": dom, "tier": "low"})
        print(f"  Loaded {len(pubmed_records)} PubMedQA abstracts", flush=True)

    rng.shuffle(clinical_records)
    rng.shuffle(pubmed_records)
    clin_clean, rem1 = decontam.filter_records(clinical_records)
    pm_clean, rem2 = decontam.filter_records(pubmed_records)

    ppl_eval_texts = [r["text"] for r in pm_clean[:256]]
    pm_pool = pm_clean[256:]

    n_clin = min(3600, len(clin_clean))
    n_pm = min(12000 - n_clin, len(pm_pool))
    pool = pm_pool[:n_pm] + clin_clean[:n_clin]
    rng.shuffle(pool)

    out = {
        "domain": "biomed",
        "pool": pool,
        "reference": ref_texts,
        "test": test_items,
        "ppl_eval": ppl_eval_texts,
        "stats": {
            "pool_size": len(pool),
            "pubmed_count": n_pm,
            "clinical_count": n_clin,
            "removed_contaminated_or_dup": rem1 + rem2,
            "test_size": len(test_items),
            "reference_size": len(ref_texts),
        },
    }
    save_json(data_dir / "biomed.json", out)
    print(f"  Saved biomed.json: {out['stats']}", flush=True)
    return out["stats"]


def build_general_and_instruction_data(data_dir: Path, cache_dir: Path, seed: int = 42) -> Dict[str, Any]:
    print("\n=== Building ARC-C, MMLU, and Post-Training Instruction Pool ===", flush=True)
    rng = random.Random(seed + 3)

    arc_items: List[Dict[str, Any]] = []
    arc_pq = _download_matching("allenai/ai2_arc", ["ARC-Challenge/test", ".parquet"], cache_dir)
    if arc_pq is not None:
        letters = ["A", "B", "C", "D"]
        for row in _read_parquet_rows(arc_pq):
            ch = row["choices"]
            labels, texts = ch["label"], ch["text"]
            ans = row["answerKey"]
            if ans not in labels or len(labels) != 4:
                continue
            idx = labels.index(ans)
            opt_block = "\n".join(f"{L}. {t}" for L, t in zip(letters, texts))
            arc_items.append(
                {
                    "prompt": f"Question: {row['question'].strip()}\n{opt_block}\nAnswer:",
                    "choices": [f" {L}" for L in letters],
                    "label": idx,
                }
            )
    rng.shuffle(arc_items)
    arc_items = arc_items[:300]

    mmlu_items: List[Dict[str, Any]] = []
    mmlu_pq = _download_matching("cais/mmlu", ["all/validation", ".parquet"], cache_dir)
    if mmlu_pq is not None:
        letters = ["A", "B", "C", "D"]
        for row in _read_parquet_rows(mmlu_pq):
            opts = row["choices"]
            if len(opts) != 4:
                continue
            opt_block = "\n".join(f"{L}. {o}" for L, o in zip(letters, opts))
            mmlu_items.append(
                {
                    "prompt": f"Question: {row['question'].strip()}\n{opt_block}\nAnswer:",
                    "choices": [f" {L}" for L in letters],
                    "label": int(row["answer"]),
                }
            )
    rng.shuffle(mmlu_items)
    mmlu_items = mmlu_items[:400]
    save_json(data_dir / "general.json", {"arc_c": arc_items, "mmlu": mmlu_items})

    inst_records: List[Dict[str, Any]] = []
    alp_pq = _download_matching("tatsu-lab/alpaca", ["train", ".parquet"], cache_dir)
    if alp_pq is not None:
        for row in _read_parquet_rows(alp_pq, max_rows=5000):
            inst = str(row.get("instruction", "")).strip()
            inp = str(row.get("input", "")).strip()
            out_txt = str(row.get("output", "")).strip()
            if len(inst) < 15 or len(out_txt) < 40:
                continue
            prompt = f"{inst}\n{inp}".strip() if inp else inst
            inst_records.append(
                {
                    "prompt": prompt,
                    "response": out_txt,
                    "text": f"### Instruction:\n{prompt}\n\n### Response:\n{out_txt}",
                    "domain_id": 0,
                }
            )

    rng.shuffle(inst_records)
    eval_prompts = [r["prompt"] for r in inst_records[:60]]
    ref_inst = [r["text"] for r in inst_records[60:156]]
    inst_pool = inst_records[156:4156]
    save_json(
        data_dir / "instruction.json",
        {"pool": inst_pool, "reference": ref_inst, "eval_prompts": eval_prompts},
    )
    stats = {
        "arc_c": len(arc_items),
        "mmlu": len(mmlu_items),
        "inst_pool": len(inst_pool),
        "inst_eval_prompts": len(eval_prompts),
    }
    print(f"  Saved general.json & instruction.json: {stats}", flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/hf_raw"))
    parser.add_argument("--local-cache-dir", type=Path, default=Path("cache/local"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    audit = {
        "math": build_math_data(args.data_dir, args.cache_dir, args.local_cache_dir, args.seed),
        "code": build_code_data(args.data_dir, args.cache_dir, args.seed),
        "biomed": build_biomed_data(args.data_dir, args.cache_dir, args.seed),
        "general_inst": build_general_and_instruction_data(args.data_dir, args.cache_dir, args.seed),
    }
    save_json(args.data_dir / "decontamination_audit.json", audit)
    print("\nALL DATA PREPARED & DECONTAMINATED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()

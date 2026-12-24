from __future__ import annotations

import argparse
import csv
import json
import os
import random
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DATASET_REGISTRY: Dict[str, Dict[str, Any]] = {
    "gsm8k": {
        "hf_id": "openai/gsm8k",
        "config": "main",
        "split": "test",
        "domain": "math",
        "license": "MIT",
        "url": "https://huggingface.co/datasets/openai/gsm8k",
    },
    "medqa": {
        "hf_id": "GBaker/MedQA-USMLE-4-options",
        "config": "default",
        "split": "test",
        "domain": "biomed",
        "license": "MIT",
        "url": "https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options",
    },
    "humaneval": {
        "hf_id": "openai/openai_humaneval",
        "config": "openai_humaneval",
        "split": "test",
        "domain": "code",
        "license": "MIT",
        "url": "https://huggingface.co/datasets/openai/openai_humaneval",
    },
    "arc_c": {
        "hf_id": "allenai/ai2_arc",
        "config": "ARC-Challenge",
        "split": "test",
        "domain": "general",
        "license": "CC-BY-SA-4.0",
        "url": "https://huggingface.co/datasets/allenai/ai2_arc",
    },
    "mmlu": {
        "hf_id": "cais/mmlu",
        "config": "all",
        "split": "test",
        "domain": "general",
        "license": "MIT",
        "url": "https://huggingface.co/datasets/cais/mmlu",
    },
    "alpaca": {
        "hf_id": "tatsu-lab/alpaca",
        "config": "default",
        "split": "train",
        "domain": "instruction",
        "license": "CC-BY-NC-4.0",
        "url": "https://huggingface.co/datasets/tatsu-lab/alpaca",
    },
    "metamath": {
        "hf_id": "meta-math/MetaMathQA",
        "config": "default",
        "split": "train",
        "domain": "math_pool",
        "license": "MIT",
        "url": "https://huggingface.co/datasets/meta-math/MetaMathQA",
    },
    "pubmedqa": {
        "hf_id": "qiaojin/PubMedQA",
        "config": "pqa_labeled",
        "split": "train",
        "domain": "biomed_pool",
        "license": "MIT",
        "url": "https://huggingface.co/datasets/qiaojin/PubMedQA",
    },
    "codesearchnet": {
        "hf_id": "Nan-Do/code-search-net-python",
        "config": "default",
        "split": "train",
        "domain": "code_pool",
        "license": "MIT",
        "url": "https://huggingface.co/datasets/Nan-Do/code-search-net-python",
    },
}


def _fetch_hf_rows_api(
    hf_id: str,
    config: str,
    split: str,
    offset: int,
    length: int,
) -> Tuple[List[Dict[str, Any]], int]:
    base = os.getenv("HF_DATASETS_SERVER", "https://datasets-server.huggingface.co")
    params = urllib.parse.urlencode(
        {
            "dataset": hf_id,
            "config": config,
            "split": split,
            "offset": offset,
            "length": min(length, 100),
        }
    )
    url = f"{base.rstrip('/')}/rows?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "sdv-dataset-loader/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    rows = data.get("rows", [])
    total = int(data.get("num_rows_total", len(rows)))
    return rows, total


def _load_via_hf_datasets(
    hf_id: str,
    config: Optional[str],
    split: str,
    max_samples: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], int]:
    from datasets import load_dataset

    load_cfg = None if (not config or config == "default") else config
    ds = load_dataset(hf_id, load_cfg, split=split)
    total = len(ds)
    if max_samples <= 0 or max_samples >= total:
        indices = list(range(total))
    else:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(total), max_samples))

    records: List[Dict[str, Any]] = []
    for idx in indices:
        row = dict(ds[idx])
        records.append(
            {
                "source_dataset": hf_id,
                "source_config": config or "default",
                "source_split": split,
                "source_index": int(idx),
                "record": row,
            }
        )
    return records, total


def load_hf_dataset(
    name: str,
    max_samples: int = 0,
    seed: int = 42,
    split_override: Optional[str] = None,
    prefer_api: bool = False,
) -> Dict[str, Any]:
    if name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{name}'. Choices: {sorted(DATASET_REGISTRY.keys())}")
    spec = DATASET_REGISTRY[name]
    hf_id = spec["hf_id"]
    config = spec["config"]
    split = split_override or spec["split"]

    records: List[Dict[str, Any]] = []
    total_available = 0

    if prefer_api and 0 < max_samples <= 100:
        try:
            probe_rows, total_available = _fetch_hf_rows_api(hf_id, config, split, 0, min(100, max_samples))
            if total_available <= 100:
                rng = random.Random(seed)
                chosen = sorted(rng.sample(range(len(probe_rows)), min(max_samples, len(probe_rows))))
                for i in chosen:
                    item = probe_rows[i]
                    records.append(
                        {
                            "source_dataset": hf_id,
                            "source_config": config,
                            "source_split": split,
                            "source_index": int(item["row_idx"]),
                            "record": item["row"],
                        }
                    )
            else:
                rng = random.Random(seed)
                stride = max(1, total_available // max_samples)
                target_indices = [min(total_available - 1, i * stride + rng.randrange(stride)) for i in range(max_samples)]
                target_indices = sorted(set(target_indices))
                for idx in target_indices:
                    rows, _ = _fetch_hf_rows_api(hf_id, config, split, idx, 1)
                    if rows:
                        records.append(
                            {
                                "source_dataset": hf_id,
                                "source_config": config,
                                "source_split": split,
                                "source_index": int(rows[0]["row_idx"]),
                                "record": rows[0]["row"],
                            }
                        )
        except Exception:
            records = []

    if not records:
        records, total_available = _load_via_hf_datasets(hf_id, config, split, max_samples, seed)

    return {
        "dataset_key": name,
        "source_dataset": hf_id,
        "source_config": config,
        "source_split": split,
        "source_url": spec["url"],
        "license": spec["license"],
        "domain": spec["domain"],
        "total_source_rows": total_available,
        "sampled_rows": len(records),
        "sampling_seed": seed,
        "items": records,
    }


def load_local_file(
    local_path: Path,
    max_samples: int = 0,
    seed: int = 42,
    split_name: str = "local",
) -> Dict[str, Any]:
    if not local_path.exists():
        raise FileNotFoundError(f"Local dataset file not found: {local_path}")

    suffix = local_path.suffix.lower()
    raw_rows: List[Dict[str, Any]] = []
    if suffix == ".jsonl":
        for line in local_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw_rows.append(json.loads(line))
    elif suffix == ".json":
        obj = json.loads(local_path.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            raw_rows = obj
        elif isinstance(obj, dict) and "items" in obj:
            raw_rows = obj["items"]
        else:
            raise ValueError("JSON file must be a list of records or contain an 'items' list.")
    elif suffix == ".csv":
        with local_path.open("r", encoding="utf-8", newline="") as f:
            raw_rows = list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported local file extension '{suffix}'. Use .jsonl, .json, or .csv.")

    total = len(raw_rows)
    if max_samples <= 0 or max_samples >= total:
        indices = list(range(total))
    else:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(total), max_samples))

    records = [
        {
            "source_dataset": local_path.name,
            "source_config": "local",
            "source_split": split_name,
            "source_index": int(i),
            "record": raw_rows[i],
        }
        for i in indices
    ]
    return {
        "dataset_key": local_path.stem,
        "source_dataset": local_path.name,
        "source_config": "local",
        "source_split": split_name,
        "total_source_rows": total,
        "sampled_rows": len(records),
        "sampling_seed": seed,
        "items": records,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="load_datasets.py",
        description="Load full or sampled real datasets from HuggingFace or local CSV/JSONL with provenance.",
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        choices=sorted(DATASET_REGISTRY.keys()) + ["all_eval"],
        help="HuggingFace dataset keys to download (use 'all_eval' for gsm8k medqa humaneval arc_c mmlu alpaca).",
    )
    parser.add_argument("--local-file", type=Path, default=None, help="Load from local .csv, .jsonl, or .json file.")
    parser.add_argument("--split", type=str, default=None, help="Optional split override.")
    parser.add_argument("--max-samples", type=int, default=0, help="Max rows to keep (0 = full dataset).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed.")
    parser.add_argument("--prefer-api", action="store_true", help="Use lightweight HF Datasets Server API for small samples.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/loaded"), help="Output directory for JSON files.")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, Any]] = []

    if args.local_file is not None:
        payload = load_local_file(
            args.local_file,
            max_samples=args.max_samples,
            seed=args.seed,
            split_name=args.split or "local",
        )
        out_path = args.output_dir / f"{payload['dataset_key']}.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] {payload['dataset_key']}: {payload['sampled_rows']}/{payload['total_source_rows']} rows -> {out_path}")
        return 0

    if not args.dataset:
        parser.error("Specify --dataset or --local-file.")

    targets: List[str] = []
    for d in args.dataset:
        if d == "all_eval":
            targets.extend(["gsm8k", "medqa", "humaneval", "arc_c", "mmlu", "alpaca"])
        else:
            targets.append(d)
    targets = list(dict.fromkeys(targets))

    for name in targets:
        payload = load_hf_dataset(
            name,
            max_samples=args.max_samples,
            seed=args.seed,
            split_override=args.split,
            prefer_api=args.prefer_api,
        )
        suffix = f"_sample_{payload['sampled_rows']}" if args.max_samples > 0 else "_full"
        out_path = args.output_dir / f"{name}{suffix}.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        manifest.append(
            {
                "dataset_key": name,
                "source_dataset": payload["source_dataset"],
                "source_config": payload["source_config"],
                "source_split": payload["source_split"],
                "source_url": payload["source_url"],
                "license": payload["license"],
                "total_source_rows": payload["total_source_rows"],
                "sampled_rows": payload["sampled_rows"],
                "sampling_seed": payload["sampling_seed"],
                "file": out_path.name,
            }
        )
        print(f"[OK] {name} ({payload['source_dataset']} [{payload['source_split']}]): {payload['sampled_rows']}/{payload['total_source_rows']} -> {out_path}", flush=True)

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"datasets": manifest}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Manifest written -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

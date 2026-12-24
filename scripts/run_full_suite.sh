#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [ -f ".env" ]; then
    set -a
    source .env
    set +a
fi

PY="${SDV_PYTHON:-python3}"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
LOCK_FILE="${SDV_GPU_LOCK:-}"

run_gpu_stage() {
    local name="$1"
    shift
    echo ""
    echo "============================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] STAGE: $name"
    echo "============================================================"
    if [ -n "$LOCK_FILE" ]; then
        flock "$LOCK_FILE" "$PY" -u "$@" 2>&1 | tee "logs/${name}.log"
    else
        "$PY" -u "$@" 2>&1 | tee "logs/${name}.log"
    fi
}

mkdir -p logs results figures models

"$PY" - <<'PYEOF'
from pathlib import Path
from huggingface_hub import snapshot_download

models_dir = Path("models")
specs = [
    ("allenai/OLMo-2-0425-1B", "stage2-ingredient3-step12000-tokens26B", "OLMo-2-0425-1B-mid"),
    ("EleutherAI/pythia-14m", "main", "pythia-14m"),
    ("EleutherAI/pythia-70m", "main", "pythia-70m"),
    ("EleutherAI/pythia-160m", "main", "pythia-160m"),
]
for repo_id, rev, local_name in specs:
    dst = models_dir / local_name
    if not (dst / "config.json").exists():
        print(f"[Download] {repo_id}@{rev} -> {dst}", flush=True)
        snapshot_download(repo_id=repo_id, revision=rev, local_dir=str(dst))
PYEOF

if [ ! -f "data/math.json" ]; then
    "$PY" -u scripts/run_prepare_data.py 2>&1 | tee logs/prepare_data.log
fi

run_gpu_stage "rq1_prospective" scripts/run_rq1_prospective.py
run_gpu_stage "rq2_math_5pct"   scripts/run_rq2_benchmark.py --domain math --model models/OLMo-2-0425-1B-mid --budget-ratio 0.05 --lr 1.5e-5 --epochs 2 --seeds 17 29 43
run_gpu_stage "rq2_biomed_5pct" scripts/run_rq2_benchmark.py --domain biomed --model models/OLMo-2-0425-1B-mid --budget-ratio 0.05 --lr 1.5e-5 --epochs 2 --seeds 17 29 43
run_gpu_stage "rq2_code_5pct"   scripts/run_rq2_benchmark.py --domain code --model models/OLMo-2-0425-1B-mid --budget-ratio 0.05 --lr 2.0e-5 --epochs 3 --seeds 17 29 43
run_gpu_stage "rq2_math_25pct"  scripts/run_rq2_benchmark.py --domain math --model models/OLMo-2-0425-1B-mid --budget-ratio 0.25 --lr 1.5e-5 --epochs 2 --seeds 17 --eval-general --methods random perplexity dsir doremi less ekfac_influence fac sdv_full
run_gpu_stage "synthesis_g7"    scripts/run_synthesis_g7.py --model models/OLMo-2-0425-1B-mid --seeds 17 29 43
run_gpu_stage "rq3_transfer"    scripts/run_rq3_transfer.py
run_gpu_stage "rq2_emergence"   scripts/run_emergence.py --steps 600 --batch-size 16
run_gpu_stage "rq4_ablations"   scripts/run_rq4_ablations.py --model models/OLMo-2-0425-1B-mid --seeds 17 29 43

"$PY" -u scripts/summarize_all.py
"$PY" -u scripts/plot_figures.py
echo "[$(date '+%Y-%m-%d %H:%M:%S')] ALL SDV STAGES COMPLETE!"

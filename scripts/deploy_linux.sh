#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

echo "[SDV Deploy] Workspace: $REPO_DIR"
python3 --version
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv || true

if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi

source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[dev]"

pytest -q tests/
sdv check --skip-api

echo "[SDV Deploy] Deployment complete."
echo "  1. cp .env.example .env && set DEEPSEEK_API_KEY in .env"
echo "  2. source .venv/bin/activate && set -a && source .env && set +a"
echo "  3. python3 scripts/load_datasets.py --dataset all_eval --max-samples 20 --output-dir data/samples"
echo "  4. bash scripts/run_full_suite.sh"
echo "  5. sdv serve --host 0.0.0.0 --port 8000"

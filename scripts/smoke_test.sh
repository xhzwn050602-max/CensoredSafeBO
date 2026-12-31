#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
else
  PY="python"
fi

SMOKE_DIR="${SMOKE_DIR:-/tmp/smoke_test_run}"
rm -rf "$SMOKE_DIR"
mkdir -p "$SMOKE_DIR"

echo "[1/3] Running CPU smoke test (configs/exp_001.yaml, --max_steps 2)..."
"$PY" scripts/train.py \
  --config configs/exp_001.yaml \
  --out_dir "$SMOKE_DIR/exp_001" \
  --max_steps 2 \
  --device cpu

echo "[2/3] Running LIBERO-128 replay smoke test (configs/exp_002_libero_replay.yaml, --max_steps 2)..."
"$PY" scripts/train.py \
  --config configs/exp_002_libero_replay.yaml \
  --out_dir "$SMOKE_DIR/exp_002" \
  --max_steps 2 \
  --device cpu

echo "[3/3] Running mathematical & Tobit-GP unit tests..."
"$PY" scripts/train.py \
  --config configs/exp_001.yaml \
  --out_dir "$SMOKE_DIR/unit_tests" \
  --task unit_tests \
  --device cpu

echo "Verifying standardized output contract..."
"$PY" - "$SMOKE_DIR" <<'PYEOF'
import json
import sys
from pathlib import Path
import yaml

base = Path(sys.argv[1])
for sub in ("exp_001", "exp_002", "unit_tests"):
    run_dir = base / sub
    for fname in ("config.yaml", "meta.json", "train.log", "metrics.json"):
        p = run_dir / fname
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty artifact: {p}"
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert isinstance(cfg, dict) and "task" in cfg, f"Invalid config.yaml in {run_dir}"
    assert meta.get("status") == "completed", f"Unexpected meta status in {run_dir}: {meta}"
    assert "git" in meta and "commit" in meta["git"], f"Missing git metadata in {run_dir}"
    assert metrics.get("status") == "completed", f"Unexpected metrics status in {run_dir}: {metrics}"
    print(f"  OK {sub}: task={metrics['task']} elapsed={metrics.get('elapsed_seconds')}s primary={metrics.get('best_val_metric')}")
PYEOF

echo "ALL SMOKE CHECKS PASSED ($SMOKE_DIR)."

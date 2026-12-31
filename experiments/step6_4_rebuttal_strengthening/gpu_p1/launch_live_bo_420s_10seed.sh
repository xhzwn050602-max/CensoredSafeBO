#!/usr/bin/env bash
set -euo pipefail

out="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
reference="$(cd -- "$out/../../step6_2_online_libero" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$out" MPLCONFIGDIR="$out/.mpl" NUMBA_CACHE_DIR="$out/.numba"
policy_python="$(sed -n 's/^policy_python: //p' "$out/live_bo_420s_10seed.yaml")"

case "${1:-}" in
    --verify-only)
        "$policy_python" -B "$out/run_live_online_bo_420s_10seed.py" --resume --verify-only
        PYTHONPATH="$reference/.step62d_deps${PYTHONPATH:+:$PYTHONPATH}" \
            "$policy_python" -B "$out/audit_live_bo_420s_10seed.py"
        ;;
    --resume)
        exec "$policy_python" -u -B "$out/resume_live_bo_420s_10seed.py"
        ;;
    "")
        exec "$policy_python" -u -B "$out/run_live_online_bo_420s_10seed.py"
        ;;
    *)
        printf 'Usage: bash %s [--resume | --verify-only]\n' "$0" >&2
        exit 2
        ;;
esac

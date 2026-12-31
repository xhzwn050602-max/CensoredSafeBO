#!/usr/bin/env bash
set -euo pipefail

out="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
stem="$out/live_bo_420s_10seed"
launch="$out/launch_live_bo_420s_10seed.sh"

if [[ ! -s "$stem.pid" ]]; then
    printf 'No live runner PID is recorded.\n' >&2
    exit 1
fi

pid="$(cat "$stem.pid")"
if [[ ! "$pid" =~ ^[0-9]+$ ]]; then
    printf 'Invalid live runner PID.\n' >&2
    exit 1
fi

runner_alive() {
    local state
    state="$(ps -o stat= -p "$1" 2>/dev/null || true)"
    [[ -n "$state" && "$state" != Z* ]] || return 1
    tr '\0' ' ' < "/proc/$1/cmdline" | grep -E '(/| )(run|resume)_live_bo_420s_10seed\.py|/run_live_online_bo_420s_10seed\.py' > /dev/null
}

for attempt in 0 1 2 3; do
    while runner_alive "$pid"; do
        sleep 15
    done
    if [[ -s "${stem}_report.md" ]]; then
        bash "$launch" --verify-only
        exit
    fi
    if (( attempt == 3 )); then
        printf 'The runner exhausted its three recovery attempts.\n' >&2
        exit 1
    fi
    if tail -n 20 "${stem}_run.log" | grep -Eq 'Protected Step 6.2 directory changed|protocol changed|Initial-state SHA-256 mismatch'; then
        printf 'Runner stopped on an integrity error.\n' >&2
        exit 1
    fi
    printf 'Restarting the runner from durable checkpoints (%s/3).\n' "$((attempt + 1))"
    bash "$launch" --resume >> "${stem}_run.log" 2>&1 &
    pid=$!
    printf '%s\n' "$pid" > "$stem.pid"
done

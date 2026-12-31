"""Resume or audit the active 420 s run while preserving completed checkpoints."""

import json
import sys

import run_live_online_bo_420s_10seed as experiment


def main():
    last_completed = 0
    write_json = experiment.write_json

    def persist(path, value):
        nonlocal last_completed
        if path == experiment.SUMMARY:
            if path.exists():
                current = json.loads(path.read_bytes())
                last_completed = max(last_completed, current["pairs_completed"])
            completed = value["pairs_completed"]
            if completed < last_completed:
                return
            last_completed = completed
        write_json(path, value)

    experiment.write_json = persist
    if "--resume" not in sys.argv:
        sys.argv.append("--resume")
    experiment.main()


if __name__ == "__main__":
    main()
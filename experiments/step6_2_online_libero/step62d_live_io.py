"""Validation and durable checkpointing for the two live Step 6.2-D studies."""

import fcntl
import json
import math
import os
import re
from contextlib import contextmanager

from online_libero_runner import CAP


def check_trace(row, hashes, allow_empty=False):
    json.dumps(row, allow_nan=False)
    key = row["task_id"], row["state_id"]
    digest = row["init_state_hash"]
    if not re.fullmatch(r"[0-9a-f]{64}", digest) or hashes.setdefault(key, digest) != digest:
        raise ValueError(f"Initial-state SHA-256 mismatch for {key}")
    n = row["steps"]
    fields = ("step_forces", "step_grasp_forces", "step_jerks", "step_cum_wall_s", "step_is_underrun")
    if not int(not allow_empty) <= n <= CAP or any(len(row[field]) != n for field in fields):
        raise ValueError(f"Invalid trace length for {key}")
    wall = row["real_wall_seconds"]
    if not 0 < row["wall_seconds"] <= wall:
        raise ValueError(f"Invalid stopwatch interval for {key}")
    calls = row["calls"]
    if (row["vla_calls"] != len(calls)
            or sum(c["delay_executed"] + c["fresh_executed"] for c in calls) != n
            or (calls and calls[0]["delay_executed"] != row["cold_delay"])
            or sum(c["underrun_steps"] for c in calls[1:]) != row["steady_underrun_steps"]
            or sum(row["step_is_underrun"][row["cold_delay"]:]) != row["steady_underrun_steps"]):
        raise ValueError(f"Inconsistent call and step counts for {key}")
    if not math.isclose(row["steady_underrun_ratio"],
                        row["steady_underrun_steps"] / max(1, n - row["cold_delay"])):
        raise ValueError(f"Invalid steady underrun ratio for {key}")
    for field, trace in (("peak_contact_force", "step_forces"), ("max_eef_jerk", "step_jerks"),
                         ("peak_gripper_object_force", "step_grasp_forces")):
        if row[field] != max(row[trace], default=0.0):
            raise ValueError(f"Invalid {field} for {key}")
    for field, trace, limit in (("cum_excess_force", "step_forces", 50.0),
                                ("cum_excess_jerk", "step_jerks", 55.0)):
        if not math.isclose(row[field], sum(max(0.0, value - limit) for value in row[trace])):
            raise ValueError(f"Invalid {field} for {key}")
    if row["aborted"] != (row["abort_reason"] is not None):
        raise ValueError(f"Inconsistent abort for {key}")
    if row["abort_step"] != (n if row["aborted"] else None):
        raise ValueError(f"Inconsistent abort step for {key}")


@contextmanager
def open_ledger(path, resume):
    with path.open("a+b", buffering=0) as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        data = stream.read()
        if data and not resume:
            raise FileExistsError(f"{path.name} already exists. Use --resume.")
        if data and not data.endswith(b"\n"):
            keep = data.rfind(b"\n") + 1
            with path.with_suffix(".partial").open("ab") as archive:
                archive.write(data[keep:] + b"\n")
                archive.flush()
                os.fsync(archive.fileno())
            stream.truncate(keep)
            os.fsync(stream.fileno())
            data = data[:keep]
        yield stream, [json.loads(line) for line in data.splitlines()]


def append_episode(stream, row):
    data = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
    if stream.write(data) != len(data):
        raise OSError("Short episode ledger write")
    os.fsync(stream.fileno())

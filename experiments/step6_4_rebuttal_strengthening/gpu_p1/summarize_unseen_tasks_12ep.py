"""Summarize the expanded LIBERO split and the archived initial-state split."""

from pathlib import Path

from online_libero_runner import write_json
from run_generalization_eval import BENCHMARK, summarize

OUT = Path(__file__).resolve().parent


def pooled_metrics(first, second):
    """Pool the reference summary fields over episodes from both splits."""
    n = first["episodes"] + second["episodes"]
    result = {
        key: first[key] + second[key]
        for key in first
        if key not in {"average_peak_contact_force", "guards"}
    }
    result["average_peak_contact_force"] = sum(
        group["episodes"] * group["average_peak_contact_force"] for group in (first, second)
    ) / n
    result["guards"] = {}
    for guard, a in first["guards"].items():
        b = second["guards"][guard]
        safe = a["safe_episodes"] + b["safe_episodes"]
        safe_success = a["safe_successes"] + b["safe_successes"]
        result["guards"][guard] = {
            **{key: a[key] + b[key] for key in a if key not in {
                "true_safety", "safe_success", "feasible_rate_75", "feasible_safe_success_75", "guarded_aborts",
            }},
            "true_safety": safe / n,
            "safe_success": safe_success / n,
            "feasible_rate_75": int(safe / n >= 0.75),
            "feasible_safe_success_75": safe_success / n if safe / n >= 0.75 else 0.0,
            "guarded_aborts": {
                reason: count + b["guarded_aborts"][reason] for reason, count in a["guarded_aborts"].items()
            },
        }
    return result


def result_table(groups):
    lines = [
        "| (s, K) | Episodes | Raw success | Guard-3 safe | Guard-3 safe success | "
        "Guard-4 safe | Guard-4 safe success | Damage raw / G3 / G4 | Underrun raw / G3 / G4 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for config, group in groups.items():
        n = group["episodes"]
        g3, g4 = (group["guards"][str(guard)] for guard in (3, 4))
        cells = (
            config, str(n), f"{group['raw_successes'] / n:.1%}", f"{g3['true_safety']:.1%}",
            f"{g3['safe_success']:.1%}", f"{g4['true_safety']:.1%}", f"{g4['safe_success']:.1%}",
            " / ".join(f"{value:,.2f}" for value in (
                group["cumulative_excess_force"], g3["guarded_excess_force"], g4["guarded_excess_force"],
            )),
            " / ".join(str(value) for value in (
                group["steady_underrun_steps"], g3["guarded_steady_underrun_steps"],
                g4["guarded_steady_underrun_steps"],
            )),
        )
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def write_reports(rows, protocol, fingerprint, hashes, ledger_digest, baseline):
    scenarios = protocol["scenarios"]
    if len(rows) != len(protocol["plan"]) or set(hashes) != set(scenarios):
        raise ValueError("Cannot summarize an incomplete expanded split")
    expanded = {}
    replay_safe = {}
    for config in BENCHMARK:
        matching = [row for row in rows if (row["s"], row["K"]) == config]
        if len(matching) != len(scenarios):
            raise ValueError(f"Wrong episode count for {config}")
        key = str(config)
        expanded[key] = summarize(matching)
        replay_safe[key] = {
            str(guard): sum(row["guarded_replay"][str(guard)]["safe"] for row in matching)
            for guard in (3, 4)
        }

    archive = baseline["splits"]["unseen_initial_states"]
    archived_n = sum(group["episodes"] for group in archive.values())
    if archived_n != 20 or not expanded.keys() <= archive.keys():
        raise ValueError("Expected the 20 archived initial-state episodes and all benchmark configs")
    pooled = {key: pooled_metrics(archive[key], group) for key, group in expanded.items()}
    wall = rows[-1]["collection_wall_seconds"]
    rollout_wall = sum(row["real_wall_seconds"] for row in rows)
    result = dict(
        protocol=protocol, protocol_sha256=fingerprint, complete=True, episode_count=len(rows),
        episode_ledger_sha256=ledger_digest,
        collection_wall_seconds=wall, rollout_wall_seconds=rollout_wall,
        paired_init_hashes={f"{task},{state}": digest for (task, state), digest in hashes.items()},
        archived_initial_state_episode_count=archived_n,
        comparison_episode_count=archived_n + len(rows),
        pooled_matched_episode_count=sum(group["episodes"] for group in pooled.values()),
        splits={"unseen_tasks": expanded, "unseen_initial_states": archive, "pooled_matched_configs": pooled},
        replay_safe_episode_counts=replay_safe,
    )
    write_json(OUT / "unseen_tasks_12ep_summary.json", result)
    lines = [
        "# P1 GPU Part 1 — Expanded unseen-task generalization",
        "",
        f"SmolVLA ran live on the RTX 4080 SUPER for {len(rows)} full-horizon LIBERO-Spatial episodes "
        "across Tasks 4–7 and States 0–2. Each configuration covered all 12 scenarios. "
        "All four configurations matched the settled-state SHA-256 on every scenario. "
        "The four scenarios shared with the earlier unseen-task split also matched the archived hashes.",
        "",
        f"Total collection wall time was **{wall:.2f} s** including model loading, warmup, and simulator "
        f"startup and teardown. Timed rollouts summed to **{rollout_wall:.2f} s**. "
        "On resume, the collection stopwatch continues from the last saved episode.",
        "",
        "Safe and safe success use the full-horizon definitions from the reference evaluator. "
        "Success requires task completion. Damage sums per-step contact force in excess of 50 N. "
        "Underrun counts steady steps after cold start. G3 and G4 damage and underrun use the exact "
        "early-abort prefixes of the live traces.",
        "",
        "## Expanded unseen tasks",
        "",
        *result_table(expanded),
        "",
        "## Archived unseen initial states",
        "",
        "The read-only archive contains 20 episodes across five configurations. "
        "Configuration (14, 4) was evaluated only in the archive.",
        "",
        *result_table(archive),
        "",
        "## Pooled results for matched configurations",
        "",
        "Each matched configuration contributes 12 expanded unseen-task episodes and four archived "
        "unseen-initial-state episodes. The pooled rates weight each episode equally. "
        "The two splits have different sources of held-out variation.",
        "",
        *result_table(pooled),
        "",
    ]
    report = OUT / "unseen_tasks_12ep_report.md"
    temp = report.with_suffix(".md.tmp")
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(report)
    print(f"Completed {len(rows)} episodes in {wall:.2f}s ({rollout_wall:.2f}s in rollouts).", flush=True)

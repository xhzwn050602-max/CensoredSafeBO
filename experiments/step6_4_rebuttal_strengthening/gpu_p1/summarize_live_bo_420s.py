"""Summary and exact paired inference for the 420 s stopwatch runs."""

from itertools import product
from statistics import mean, stdev
from math import sqrt

from scipy.stats import rankdata


OUTCOMES = (
    "feasible_safe_success_75", "safe_success", "true_safety", "feasible_75",
    "training_episodes", "cumulative_excess_force", "severe_episodes", "steady_underrun_steps",
)
TABLE = (
    ("feasible_safe_success_75", "Feas75", 3),
    ("safe_success", "Safe success", 3),
    ("true_safety", "True safety", 3),
    ("feasible_75", "Feasible rate", 3),
    ("training_episodes", "Train eps.", 1),
    ("cumulative_excess_force", "Excess force (N·steps)", 1),
    ("severe_episodes", "Severe eps.", 1),
    ("steady_underrun_steps", "Underrun steps", 1),
)


def mean_se(values):
    n = len(values)
    if not n or None in values:
        return dict(mean=None, se=None, sum=None, n=n)
    return dict(mean=mean(values), se=stdev(values) / sqrt(n) if n > 1 else None,
                sum=sum(values), n=n)


def exact_wilcoxon(differences):
    nonzero = [value for value in differences if value != 0]
    ranks = [int(2 * rank) for rank in rankdata([abs(value) for value in nonzero])]
    total = sum(ranks)
    positive = sum(rank for rank, value in zip(ranks, nonzero) if value > 0)
    observed = min(positive, total - positive)
    extremes = 0
    for signs in product((0, 1), repeat=len(ranks)):
        signed = sum(rank for rank, sign in zip(ranks, signs) if sign)
        extremes += min(signed, total - signed) <= observed
    permutations = 2 ** len(ranks)
    return dict(n_pairs=len(differences), n_nonzero=len(nonzero), statistic=observed / 2,
                p_two_sided=extremes / permutations, extreme_sign_assignments=extremes,
                sign_assignments=permutations, mean_difference=mean_se(differences))


def values_for(rows, key):
    if key == "feasible_75":
        return [None if row["true_safety"] is None else int(row["true_safety"] >= 0.75) for row in rows]
    return [row[key] for row in rows]


def add_aggregates(result, seeds, methods):
    def aggregate(runs):
        summary = {}
        for method in methods:
            samples = [runs[str(seed)][method] for seed in seeds if method in runs[str(seed)]]
            if not samples:
                continue
            fields = tuple(key for key, value in samples[0].items()
                           if value is None or type(value) in (int, float))
            stats = {key: mean_se(values_for(samples, key)) for key in dict.fromkeys((*OUTCOMES, *fields))}
            for reason in ("force", "jerk", "timing"):
                stats[f"{reason}_aborts"] = mean_se([sample["guard_aborts"][reason] for sample in samples])
            summary[method] = dict(n_seeds=len(samples), x_recs=[row["x_rec"] for row in samples], **stats)
        return summary

    def contrasts(runs):
        comparisons = {}
        for other in methods[1:]:
            paired = [runs[str(seed)] for seed in seeds if methods[0] in runs[str(seed)] and other in runs[str(seed)]]
            if len(paired) != len(seeds):
                continue
            ours = [row[methods[0]] for row in paired]
            baseline = [row[other] for row in paired]
            for key in OUTCOMES:
                lhs, rhs = values_for(ours, key), values_for(baseline, key)
                if None not in (*lhs, *rhs):
                    differences = [a - b for a, b in zip(lhs, rhs)]
                    comparisons.setdefault(other, {})[key] = exact_wilcoxon(differences)
        return comparisons

    result["aggregate"] = aggregate(result["runs"])
    result["checkpoint_aggregates"] = {key: aggregate(runs) for key, runs in result["checkpoints"].items()}
    result["paired_wilcoxon"] = {key: contrasts(runs) for key, runs in result["checkpoints"].items()}


def make_report(result):
    protocol = result["protocol"]
    methods = protocol["methods"]
    samples = result["profiles"]
    profile_wall = mean_se([row["profile_wall_s"] for row in samples.values()])
    lines = [
        "# Live 420 s LIBERO Stopwatch BO", "",
        f'{result["pairs_completed"]} completed runs across 10 paired seeds on {protocol["gpu"]}. '
        f'{result["episodes_logged"]} live episodes were recorded.',
        "", "## Protocol", "",
        f'- The locally cached `{protocol["model"]}` model at revision `{protocol["revision"]}` '
        "ran fresh CUDA inference in every rollout. The simulator used LIBERO-Spatial tasks 0–3, states 0–1, "
        "friction 0.6 and a cap of 160 steps.",
        "- Guard-3 final safety required force ≤ 50 N, jerk ≤ 55 m/s³ and steady-state underrun ≤ 10%. "
        "Ours-Tobit and EA-Probit-01 used the reference early abort rules and shared one initial open-loop profile per seed. "
        "MeanDelay-CBO ran full-horizon episodes with its entire budget available for BO.",
        "- Each profile comprised 10 live forward passes at each K ∈ {2, 4, 7, 10}. "
        "The environment sampled independent bursts and applied them to the realized step delay using the reference "
        "delay conversion. M1 bootstrapped those realized counts with uniform weights. The measured profile wall time "
        f'was charged to both M1 runs ({profile_wall["mean"]:.3f} ± {profile_wall["se"]:.3f} s across seeds).',
        "- Method order rotated by seed modulo 3. Recommendations used the reference 0.70 threshold. "
        "Frozen Guard-3 recommendation scores used all eight scenarios per configuration.",
        "- Checkpoints replayed the deterministic BO state from episodes completed by the stated end-to-end cutoff. "
        "The full-run summaries also include the available telemetry of budget-interrupted episodes. "
        "When a deadline interrupts blocking simulator IPC, the worker is stopped and restored between budgets.",
        f'- Frozen 128-trace SHA-256 `{protocol["frozen_trace_sha256"]}`. '
        f'Episode ledger SHA-256 `{result["episode_ledger_sha256"]}`.',
        f'- Protected directory verified against the initial file manifest '
        f'({result["reference_verification"]["files_compared"]} files, including hashes and modification times).',
        "", "## Mean ± SE across paired seeds", "",
        "Feas75 is safe success set to zero when the recommended configuration's frozen true safety is below 75%.",
        "",
    ]

    def cell(stats, digits):
        return f'{stats["mean"]:.{digits}f} ± {stats["se"]:.{digits}f}'

    def table_row(label, method, row):
        return f"| {label} | {method} | " + " | ".join(cell(row[key], digits) for key, _, digits in TABLE) + " |"

    lines.append("| E2E cutoff | Method | " + " | ".join(label for _, label, _ in TABLE) + " |")
    lines.append("|---|---|" + "---:|" * len(TABLE))
    for cutoff, aggregates in result["checkpoint_aggregates"].items():
        for method in methods:
            lines.append(table_row(f"{cutoff} s", method, aggregates[method]))
    for method in methods:
        lines.append(table_row("Full run", method, result["aggregate"][method]))

    interrupted = sum(run["budget_interruptions"] for pair in result["runs"].values() for run in pair.values())
    incomplete = sum(run["incomplete_budget_step_traces"] for pair in result["runs"].values() for run in pair.values())
    max_return = max(run["overrun_seconds"] for pair in result["runs"].values() for run in pair.values())
    lines.extend([
        "",
        f"The ledger contains {interrupted} budget interruptions. "
        f"{incomplete} ended during a simulator batch and contain telemetry through the last returned batch. "
        f"The largest observed stopwatch return lag was {max_return:.6f} s.",
        "", "## Exact paired Wilcoxon signed-rank tests", "",
        "Tests use Ours-Tobit minus each baseline and exhaustively enumerate sign assignments for nonzero differences. "
        "Tied absolute differences receive average ranks. An all-zero contrast has p = 1. "
        "The p-values are two-sided and unadjusted. The JSON records the effective pair count and exact permutation counts.",
        "",
        "| E2E cutoff | Baseline | " + " | ".join(label for _, label, _ in TABLE) + " |",
        "|---|---|" + "---:|" * len(TABLE),
    ])
    for cutoff, comparisons in result["paired_wilcoxon"].items():
        for other, metrics in comparisons.items():
            pvalues = " | ".join(str(metrics[key]["p_two_sided"]) for key, _, _ in TABLE)
            lines.append(f"| {cutoff} s | {other} | {pvalues} |")
    return "\n".join(lines) + "\n"
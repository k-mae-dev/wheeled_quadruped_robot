
"""Analyze push response by disturbance direction and magnitude."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
import statistics

VALID_STATUSES = {
    "within_threshold",
    "recovered",
    "not_recovered",
    "terminated",
}
def classify_combined_speed(row):
    """Classify horizontal push magnitude into speed intervals."""

    v = row["vxy"]

    if v < 0.2:
        return "01: 0.0 - 0.2"
    elif v < 0.3:
        return "02: 0.2 - 0.3"
    elif v < 0.4:
        return "03: 0.3 - 0.4"
    elif v < 0.5:
        return "04: 0.4 - 0.5"
    elif v < 0.6:
        return "05: 0.5 - 0.6"
    else:
        return "06: 0.6+"


def summarize(rows, label, classifier):
    groups = defaultdict(list)

    for row in rows:
        groups[classifier(row)].append(row)

    print(f"\n=== {label} ===")
    print(
        f"{'Group':<22} {'Events':>7} "
        f"{'Terminated':>11} {'Rate':>9} "
        f"{'Avg peak':>10}"
    )

    for name, items in sorted(groups.items()):
        total = len(items)
        terminated = sum(
            row["status"] == "terminated"
            for row in items
        )

        peaks = [
            float(row["peak_tilt_deg"])
            for row in items
            if row["peak_tilt_deg"]
        ]

        avg_peak = (
            sum(peaks) / len(peaks)
            if peaks else float("nan")
        )

        print(
            f"{name:<22} {total:>7} "
            f"{terminated:>11} "
            f"{terminated / total * 100:>8.1f}% "
            f"{avg_peak:>9.2f}"
        )

def analyze_pre_push_state(
    rows,
    states_path,
    output_path,
    speed_min=0.5,
    speed_max=0.6,
):
    """Compare robot states before pushes by evaluation outcome."""

    # Index states by environment ID and global step.
    states = {}

    with states_path.open(
        newline="", encoding="utf-8"
    ) as f:
        for state in csv.DictReader(f):
            key = (
                int(state["env_id"]),
                int(state["global_step"]),
            )
            states[key] = state

    results = []
    skipped = 0

    for row in rows:
        vxy = row["vxy"]

        if not speed_min <= vxy < speed_max:
            continue

        env_id = int(row["env_id"])
        episode_id = int(row["episode_id"])
        push_step = int(row["push_step"])

        # states.csv is recorded before env.step().
        # The push is applied near the end of env.step().
        state = states.get((env_id, push_step - 1))

        # Exclude missing states and episode-boundary cases.
        if (
            state is None
            or int(state["episode_id"]) != episode_id
        ):
            skipped += 1
            continue

        wx = float(state["ang_vel_x"])
        wy = float(state["ang_vel_y"])
        wz = float(state["ang_vel_z"])

        results.append({
            "env_id": env_id,
            "episode_id": episode_id,
            "push_step": push_step,
            "vxy": vxy,
            "status": row["status"],
            "terminated": int(row["status"] == "terminated"),
            "pre_tilt_deg": float(state["tilt_deg"]),
            "pre_ang_vel_x": wx,
            "pre_ang_vel_y": wy,
            "pre_ang_vel_z": wz,
            "pre_ang_vel_xy": math.hypot(wx, wy),
        })

    fields = [
        "env_id",
        "episode_id",
        "push_step",
        "vxy",
        "status",
        "terminated",
        "pre_tilt_deg",
        "pre_ang_vel_x",
        "pre_ang_vel_y",
        "pre_ang_vel_z",
        "pre_ang_vel_xy",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    print("\n=== Pre-push state comparison ===")
    print(f"Speed range: {speed_min} <= vxy < {speed_max} m/s")
    print(f"Matched events: {len(results)}")
    print(f"Skipped (missing or episode mismatch): {skipped}")

    if not results:
        return

    metrics = [
        ("pre_tilt_deg", "Tilt", "deg"),
        ("pre_ang_vel_x", "Angular X", "rad/s"),
        ("pre_ang_vel_y", "Angular Y", "rad/s"),
        ("pre_ang_vel_xy", "Angular XY", "rad/s"),
    ]

    for terminated, label in [
        (0, "Not terminated"),
        (1, "Terminated"),
    ]:
        group = [
            r for r in results
            if r["terminated"] == terminated
        ]

        print(f"\n--- {label}: {len(group)} events ---")

        if not group:
            continue

        print(f"{'Metric':<16} {'Mean':>10} {'Median':>10}")

        for key, metric_name, unit in metrics:
            values = [r[key] for r in group]

            print(
                f"{metric_name:<16} "
                f"{statistics.mean(values):>10.4f} "
                f"{statistics.median(values):>10.4f} "
                f"{unit}"
            )

    print(f"\nSaved: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.35,
        help="Threshold for strong X/Y disturbances (m/s).",
    )
    parser.add_argument(
        "--combined-threshold",
        type=float,
        default=0.5,
        help="Threshold for strong combined XY disturbances (m/s).",
    )
    parser.add_argument(
        "--states",
        type=Path,
        default=None,
        help="Path to states.csv for pre-push state analysis.",
    )

    parser.add_argument(
        "--speed-min",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--speed-max",
        type=float,
        default=0.6,
    )
    args = parser.parse_args()

    if args.threshold <= 0 or args.combined_threshold <= 0:
        parser.error("Thresholds must be positive.")

    with args.csv.open(
        newline="", encoding="utf-8"
    ) as f:
        rows = list(csv.DictReader(f))

    valid = [
        row for row in rows
        if row["status"] in VALID_STATUSES
    ]

    for row in valid:
        row["vx"] = float(row["push_vel_x"])
        row["vy"] = float(row["push_vel_y"])

        # Magnitude of the horizontal velocity disturbance.
        row["vxy"] = math.hypot(row["vx"], row["vy"])

    excluded = len(rows) - len(valid)

    print(f"Total push events: {len(rows)}")
    print(f"Evaluable events: {len(valid)}")
    print(f"Excluded (insufficient/no data): {excluded}")

    if not valid:
        print("No evaluable events.")
        return

    # Existing analyses.
    summarize(
        valid,
        "X direction",
        lambda r: (
            "X positive" if r["vx"] >= 0
            else "X negative"
        ),
    )

    summarize(
        valid,
        "Y direction",
        lambda r: (
            "Y positive" if r["vy"] >= 0
            else "Y negative"
        ),
    )

    summarize(
        valid,
        "X magnitude",
        lambda r: (
            "X strong" if abs(r["vx"]) >= args.threshold
            else "X weak"
        ),
    )

    summarize(
        valid,
        "Y magnitude",
        lambda r: (
            "Y strong" if abs(r["vy"]) >= args.threshold
            else "Y weak"
        ),
    )

    summarize(
        valid,
        "Y direction + magnitude",
        lambda r: (
            ("Y+" if r["vy"] >= 0 else "Y-")
            + (
                " strong"
                if abs(r["vy"]) >= args.threshold
                else " weak"
            )
        ),
    )

    # NEW: Cross-classification of X and Y magnitudes.
    def classify_xy(row):
        x_group = (
            "Strong" if abs(row["vx"]) >= args.threshold
            else "Weak"
        )
        y_group = (
            "Strong" if abs(row["vy"]) >= args.threshold
            else "Weak"
        )
        return f"X:{x_group} Y:{y_group}"

    summarize(
        valid,
        "X/Y magnitude combination",
        classify_xy,
    )

    # NEW: Combined horizontal disturbance magnitude.
    summarize(
        valid,
        "Combined XY magnitude",
        lambda r: (
            "XY strong"
            if r["vxy"] >= args.combined_threshold
            else "XY weak"
        ),
    )
    summarize(
        valid,
        "Combined XY speed intervals (m/s)",
        classify_combined_speed,
    )
    print("\nThreshold settings:")
    print(f"  X/Y individual: {args.threshold:.3f} m/s")
    print(f"  XY combined:    {args.combined_threshold:.3f} m/s")

    if args.states is not None:
        if args.speed_min >= args.speed_max:
            parser.error("--speed-min must be smaller than --speed-max")

        analyze_pre_push_state(
            rows=valid,
            states_path=args.states,
            output_path=args.states.parent / "pre_push_comparison.csv",
            speed_min=args.speed_min,
            speed_max=args.speed_max,
        )
if __name__ == "__main__":
    main()

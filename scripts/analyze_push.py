
"""Analyze balance recovery after push events."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def analyze(data_dir, dt, threshold, hold_s, peak_s, window_s):
    states = read_csv(data_dir / "states.csv")
    events = read_csv(data_dir / "push_events.csv")
    episodes = read_csv(data_dir / "episodes.csv")

    # Index states by environment and episode.
    state_index = defaultdict(list)
    for row in states:
        key = (int(row["env_id"]), int(row["episode_id"]))
        state_index[key].append({
            "step": int(row["global_step"]),
            "tilt": float(row["tilt_deg"]),
        })

    for samples in state_index.values():
        samples.sort(key=lambda x: x["step"])

    # Identify completed episodes.
    episode_index = {
        (int(e["env_id"]), int(e["episode_id"])): e
        for e in episodes
    }

    # Analyze one disturbance at a time.
    hold_steps = max(1, round(hold_s / dt))
    peak_steps = round(peak_s / dt)
    window_steps = round(window_s / dt)

    results = []

    for i, event in enumerate(events):
        env_id = int(event["env_id"])
        episode_id = int(event["episode_id"])
        push_step = int(event["global_step"])
        key = (env_id, episode_id)

        # Do not mix responses to consecutive pushes.
        next_push = None
        for other in events[i + 1:]:
            if (
                int(other["env_id"]) == env_id
                and int(other["episode_id"]) == episode_id
            ):
                next_push = int(other["global_step"])
                break

        end_step = push_step + window_steps
        if next_push is not None:
            end_step = min(end_step, next_push - 1)

        samples = [
            s for s in state_index.get(key, [])
            if push_step <= s["step"] <= end_step
        ]

        result = {
            "env_id": env_id,
            "episode_id": episode_id,
            "push_step": push_step,
            "push_time_s": event["global_time_s"],
            "push_vel_x": event["push_vel_x"],
            "push_vel_y": event["push_vel_y"],
            "peak_tilt_deg": "",
            "peak_time_after_push_s": "",
            "recovery_time_after_push_s": "",
            "recovery_time_after_peak_s": "",
            "status": "",
        }

        if not samples:
            result["status"] = "no_samples"
            results.append(result)
            continue

        peak_candidates = [
            s for s in samples
            if s["step"] <= push_step + peak_steps
        ]

        peak = max(peak_candidates, key=lambda s: s["tilt"])
        peak_step = peak["step"]

        result["peak_tilt_deg"] = round(peak["tilt"], 4)
        result["peak_time_after_push_s"] = round(
            (peak_step - push_step) * dt, 4
        )

        episode = episode_index.get(key)
        fell = False

        if episode and int(episode["terminated"]) == 1:
            push_episode_time = float(event["episode_time_s"])
            episode_duration = float(episode["duration_s"])
            fell = (
                push_episode_time <= episode_duration
                <= push_episode_time + window_s + dt
            )

        if fell:
            result["status"] = "terminated"
            results.append(result)
            continue

        # No significant excursion in the peak observation window.
        if peak["tilt"] <= threshold:
            if (
                samples[-1]["step"] >= push_step + peak_steps
                and (
                    next_push is None
                    or next_push > push_step + peak_steps
                )
            ):
                result["status"] = "within_threshold"
            else:
                result["status"] = "insufficient_data"

            results.append(result)
            continue

        # Find a continuous stable interval following the peak.
        stable_start = None
        last_step = None
        stable_count = 0

        for sample in samples:
            if sample["step"] < peak_step:
                continue

            consecutive = (
                last_step is not None
                and sample["step"] == last_step + 1
            )
            last_step = sample["step"]

            if sample["tilt"] <= threshold:
                if stable_count == 0 or not consecutive:
                    stable_start = sample["step"]
                    stable_count = 1
                else:
                    stable_count += 1
            else:
                stable_start = None
                stable_count = 0

            if stable_count >= hold_steps:
                result["status"] = "recovered"
                result["recovery_time_after_push_s"] = round(
                    (stable_start - push_step) * dt, 4
                )
                result["recovery_time_after_peak_s"] = round(
                    (stable_start - peak_step) * dt, 4
                )
                break

        if not result["status"]:
            if samples[-1]["step"] >= push_step + window_steps:
                result["status"] = "not_recovered"
            else:
                result["status"] = "insufficient_data"

        results.append(result)

    output = data_dir / "push_analysis.csv"
    fields = [
        "env_id",
        "episode_id",
        "push_step",
        "push_time_s",
        "push_vel_x",
        "push_vel_y",
        "peak_tilt_deg",
        "peak_time_after_push_s",
        "recovery_time_after_push_s",
        "recovery_time_after_peak_s",
        "status",
    ]

    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    counts = defaultdict(int)
    for result in results:
        counts[result["status"]] += 1

    print(f"Push events: {len(results)}")
    for name in [
        "within_threshold",
        "recovered",
        "terminated",
        "not_recovered",
        "insufficient_data",
        "no_samples",
    ]:
        print(f"  {name}: {counts[name]}")

    print(f"Saved: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--threshold-deg", type=float, default=5.0)
    parser.add_argument("--hold-s", type=float, default=0.5)
    parser.add_argument("--peak-s", type=float, default=2.0)
    parser.add_argument("--window-s", type=float, default=5.0)
    args = parser.parse_args()

    analyze(
        args.data_dir,
        args.dt,
        args.threshold_deg,
        args.hold_s,
        args.peak_s,
        args.window_s,
    )

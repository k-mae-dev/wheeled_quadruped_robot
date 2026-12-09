#!/usr/bin/env python3
"""Headless, fixed-command evaluation for Wheeled-Quadruped-Velocity-Play.

Place next to the fork's scripts/rsl_rl/play.py. Run using the Isaac Lab venv.
The script uses the fork's own task registration and RSL-RL runner.
"""
import argparse
import csv
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

import cli_args

parser = argparse.ArgumentParser(description="Evaluate a Velocity checkpoint at one fixed command")
parser.add_argument("--task", default="Wheeled-Quadruped-Velocity-Play")
parser.add_argument("--checkpoint", required=True, help="Absolute or repository-relative checkpoint path")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--eval-vx", type=float, required=True)
parser.add_argument("--eval-yaw", type=float, default=0.0)
parser.add_argument("--duration", type=float, default=20.0, help="Evaluation duration in simulated seconds")
parser.add_argument("--warmup", type=float, default=2.0, help="Exclude initial acceleration from speed error")
parser.add_argument("--csv", default="velocity_evaluation.csv")
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import resolve_task_config
import isaaclab_tasks  # noqa: F401
import wheeled_quadruped.tasks  # noqa: F401


def main():
    env_cfg, agent_cfg = resolve_task_config(
        args_cli.task,
        "rsl_rl_cfg_entry_point",
        overrides=hydra_args,
    )
def main(env_cfg, agent_cfg):
    if args_cli.num_envs < 1:
        raise ValueError("--num_envs must be >= 1")
    if not (0 <= args_cli.warmup < args_cli.duration):
        raise ValueError("--warmup must be >= 0 and < --duration")

    # Same play task, but with a fixed command. Preserve the successful policy.
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    agent_cfg.seed = args_cli.seed
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.eval_vx, args_cli.eval_vx)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (args_cli.eval_yaw, args_cli.eval_yaw)
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.events.push_robot = None

    checkpoint = str(Path(args_cli.checkpoint).expanduser().resolve())
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(checkpoint)
    env_cfg.log_dir = os.path.dirname(checkpoint)
    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    robot = env.unwrapped.scene["robot"]
    dt = float(env.unwrapped.step_dt)
    steps = math.ceil(args_cli.duration / dt)
    warmup_steps = math.ceil(args_cli.warmup / dt)

    # Accumulate only first-episode, post-warmup samples of each env.
    # Never count auto-reset observations as if they belonged to the original episode.
    device = env.unwrapped.device
    n = args_cli.num_envs
    alive = torch.ones(n, device=device, dtype=torch.bool)
    completed_at = torch.full((n,), args_cli.duration, dtype=torch.float32, device=device)
    vx_sum = torch.zeros(n, device=device)
    error_sum = torch.zeros(n, device=device)
    yaw_error_sum = torch.zeros(n, device=device)
    sample_count = torch.zeros(n, device=device)
    obs = env.get_observations()
    for step in range(steps):
        if not bool(alive.any()):
            break
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            dones = dones.bool()
            newly_done = alive & dones
            completed_at[newly_done] = (step + 1) * dt
            alive &= ~dones
            if step >= warmup_steps:
                vx = robot.data.root_lin_vel_b.torch[:, 0]
                yaw = robot.data.root_ang_vel_b.torch[:, 2]
                idx = alive.float()
                vx_sum += vx * idx
                error_sum += (vx - args_cli.eval_vx).abs() * idx
                yaw_error_sum += (yaw - args_cli.eval_yaw).abs() * idx
                sample_count += idx

    valid = sample_count > 0
    per_env_vx = vx_sum[valid] / sample_count[valid]
    per_env_error = error_sum[valid] / sample_count[valid]
    per_env_yaw_error = yaw_error_sum[valid] / sample_count[valid]
    # Include any 20-second timeout as full-duration survival; shorter early stops fail.
    survived = completed_at >= args_cli.duration - dt * 0.5
    tracking_ok = valid & ((error_sum / sample_count.clamp_min(1)) < 0.2) & (
        (yaw_error_sum / sample_count.clamp_min(1)) < 0.2
    ) & survived
    result = {
        "checkpoint": checkpoint,
        "command_vx": args_cli.eval_vx,
        "command_yaw": args_cli.eval_yaw,
        "num_envs": n,
        "valid_envs": int(valid.sum().item()),
        "duration_s": args_cli.duration,
        "warmup_s": args_cli.warmup,
        "mean_actual_vx_mps": round(float(per_env_vx.mean().item()), 4) if bool(valid.any()) else float("nan"),
        "mean_abs_error_vx_mps": round(float(per_env_error.mean().item()), 4) if bool(valid.any()) else float("nan"),
        "mean_abs_error_yaw_radps": round(float(per_env_yaw_error.mean().item()), 4) if bool(valid.any()) else float("nan"),
        "survival_rate": round(float(survived.float().mean().item()), 4),
        "tracking_success_rate": round(float(tracking_ok.float().mean().item()), 4),
    }
    for k, v in result.items():
        print(f"{k}: {v}")
    out = Path(args_cli.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out.exists() or out.stat().st_size == 0
    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(result))
        if write_header:
            writer.writeheader()
        writer.writerow(result)
    print(f"Saved: {out.resolve()}")
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()

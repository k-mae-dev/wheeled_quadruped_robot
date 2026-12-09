
"""Evaluate a trained Balance policy and export simulation states to CSV.

Target: Isaac Lab 3.x / Isaac Sim 6.2 / RSL-RL
"""

# Match the official Isaac Lab RL playback entrypoint.
import warp as wp

wp.config.enable_backward = False

import csv
import math

import isaaclab.envs.mdp as mdp
from isaaclab.managers import SceneEntityCfg

import argparse
import contextlib
import sys
import time
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import launch_simulation
from isaaclab.utils import to_dict

# Register built-in and external tasks.
import isaaclab_tasks  # noqa: F401
import wheeled_quadruped.tasks  # noqa: F401

from isaaclab_tasks.utils import resolve_task_config

from isaaclab_rl.entrypoints.backends import (
    play_rsl_rl,
    cli_args_rsl_rl,
)
from isaaclab_rl.entrypoints.common import (
    apply_env_overrides,
    close_env,
    create_isaaclab_env,
    startup_screen,
)
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from push_eval_recorder import PushEvalRecorder, to_cpu


def attach_terminal_logger(env, recorder, output_dir, cleanup):
    """Log termination reasons and pre-reset robot state.

    Must be called after the environment and PushEvalRecorder
    are initialized, but before the evaluation loop begins.
    """
    raw_env = env.unwrapped
    robot = raw_env.scene["robot"]
    term_manager = raw_env.termination_manager
    record_manager = raw_env.recorder_manager

    path = Path(output_dir) / "terminal_states.csv"
    path.parent.mkdir(parents=True, exist_ok=True)

    file = path.open("w", newline="", encoding="utf-8")
    cleanup.callback(file.close)

    writer = csv.writer(file)
    writer.writerow([
        "global_step",
        "env_id",
        "episode_id",
        "episode_time_s",
        "terminal_tilt_deg",
        "terminal_height",
        "bad_orientation",
        "base_too_low",
        "time_out",
    ])

    # Preserve the original Isaac Lab recorder behavior.
    original_pre_reset = record_manager.record_pre_reset

    def logged_pre_reset(env_ids):
        if env_ids is None:
            ids = list(range(raw_env.num_envs))
        elif isinstance(env_ids, slice):
            ids = list(range(raw_env.num_envs))[env_ids]
        else:
            ids = [
                int(v)
                for v in to_cpu(env_ids).flatten().tolist()
            ]

        if ids:
            gravity = to_cpu(robot.data.projected_gravity_b)
            height = to_cpu(robot.data.root_pos_w)[:, 2]
            lengths = to_cpu(raw_env.episode_length_buf)

            bad_orientation = to_cpu(
                term_manager.get_term("bad_orientation")
            ).bool()

            base_too_low = to_cpu(
                term_manager.get_term("base_too_low")
            ).bool()

            time_out = to_cpu(
                term_manager.get_term("time_out")
            ).bool()

            dt = raw_env.step_dt
            global_step = int(raw_env.common_step_counter)

            for env_id in ids:
                cos_tilt = max(
                    -1.0,
                    min(1.0, -float(gravity[env_id, 2])),
                )
                tilt_deg = math.degrees(math.acos(cos_tilt))

                writer.writerow([
                    global_step,
                    env_id,
                    recorder.episode_ids[env_id],
                    round(float(lengths[env_id]) * dt, 4),
                    round(tilt_deg, 4),
                    round(float(height[env_id]), 4),
                    int(bad_orientation[env_id]),
                    int(base_too_low[env_id]),
                    int(time_out[env_id]),
                ])

            file.flush()

        # Preserve all existing RecorderManager functionality.
        return original_pre_reset(env_ids)

    record_manager.record_pre_reset = logged_pre_reset

    # Restore the method before the environment is closed.
    cleanup.callback(
        lambda: setattr(
            record_manager,
            "record_pre_reset",
            original_pre_reset,
        )
    )

    print(f"Terminal logger enabled: {path}")



def make_logged_push(writer, get_recorder, flush):
    """Wrap the original push event and record actual velocity changes."""

    def logged_push(
        env,
        env_ids,
        velocity_range,
        asset_cfg=SceneEntityCfg("robot"),
    ):
        robot = env.scene[asset_cfg.name]

        # Resolve environments affected by the event.
        if env_ids is None or isinstance(env_ids, slice):
            indices = torch.arange(
                env.num_envs,
                device=env.device,
                dtype=torch.long,
            )
            if isinstance(env_ids, slice):
                indices = indices[env_ids]
        else:
            indices = env_ids.to(
                device=env.device,
                dtype=torch.long,
            )

        # Capture velocity before the disturbance.
        before = robot.data.root_vel_w.torch[indices].clone()

        # Execute the original Isaac Lab event unchanged.
        mdp.push_by_setting_velocity(
            env,
            env_ids,
            velocity_range=velocity_range,
            asset_cfg=asset_cfg,
        )

        # Capture the resulting velocity change.
        after = robot.data.root_vel_w.torch[indices].clone()
        delta = to_cpu(after - before)

        recorder = get_recorder()
        ids = indices.detach().cpu().tolist()

        # The interval event runs after episode resets in env.step().
        terminated = to_cpu(env.reset_terminated).bool()
        truncated = to_cpu(env.reset_time_outs).bool()
        episode_lengths = to_cpu(env.episode_length_buf)

        dt = env.cfg.sim.dt * env.cfg.decimation
        global_step = int(env.common_step_counter)

        for row, env_id in enumerate(ids):
            episode_id = -1

            if recorder is not None:
                episode_id = recorder.episode_ids[env_id]

                # Recorder.after_step() has not been called yet.
                if bool(terminated[env_id] or truncated[env_id]):
                    episode_id += 1

            writer.writerow([
                global_step,
                env_id,
                episode_id,
                round(global_step * dt, 4),
                round(float(episode_lengths[env_id]) * dt, 4),
                round(float(delta[row, 0]), 6),
                round(float(delta[row, 1]), 6),
            ])

        flush()

    return logged_push


def parse_args():
    """Separate our evaluation arguments from Isaac Lab CLI arguments."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--steps",
        type=int,
        default=1500,
        help="Number of policy steps to evaluate.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./evaluation_logs/balance_push",
        help="CSV output directory.",
    )

    eval_args, remaining = parser.parse_known_args()

    # Reuse the installed Isaac Lab RSL-RL playback parser.
    isaac_args = play_rsl_rl._parse_args(remaining)

    return eval_args, isaac_args


def main():
    eval_args, args_cli = parse_args()

    if eval_args.steps <= 0:
        raise ValueError("--steps must be positive")

    if args_cli.task != "Wheeled-Quadruped-Balance-Push-Eval":
        raise ValueError(
            "This script expects "
            "--task Wheeled-Quadruped-Balance-Push-Eval"
        )

    if not args_cli.checkpoint:
        raise ValueError("--checkpoint is required")

    checkpoint_path = Path(args_cli.checkpoint).expanduser().resolve()

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    recorder = None

    with startup_screen(args_cli, num_stages=3) as screen:
        env_cfg, agent_cfg = resolve_task_config(
            args_cli.task,
            args_cli.agent,
            play_mode=True,
        )

        screen.stage("Launching simulation")

        with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
            # Apply standard play overrides.
            agent_cfg = cli_args_rsl_rl.update_rsl_rl_cfg(
                agent_cfg, args_cli
            )
            apply_env_overrides(args_cli, env_cfg)
            env_cfg.seed = agent_cfg.seed

            screen.stage("Creating environment")


            # Prepare CSV output for disturbance events.
            output_dir = Path(eval_args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            push_file = (output_dir / "push_events.csv").open(
                "w",
                newline="",
                encoding="utf-8",
            )
            cleanup.callback(push_file.close)

            push_writer = csv.writer(push_file)
            push_writer.writerow([
                "global_step",
                "env_id",
                "episode_id",
                "global_time_s",
                "episode_time_s",
                "push_vel_x",
                "push_vel_y",
            ])

            # Replace only the evaluation-time event callback.
            assert env_cfg.events.push_robot is not None

            env_cfg.events.push_robot.func = make_logged_push(
                writer=push_writer,
                get_recorder=lambda: recorder,
                flush=push_file.flush,
            )
            env = create_isaaclab_env(
                args_cli.task,
                env_cfg,
                args_cli,
                convert_marl_to_single_agent=False,
            )

            cleanup.callback(lambda: close_env(env))

            # RSL-RL wrapper initializes observations and environment state.
            env = RslRlVecEnvWrapper(
                env,
                clip_actions=agent_cfg.clip_actions,
            )

            screen.stage("Loading policy")

            if agent_cfg.class_name != "OnPolicyRunner":
                raise ValueError(
                    "Expected OnPolicyRunner, got "
                    f"{agent_cfg.class_name}"
                )

            runner = OnPolicyRunner(
                env,
                to_dict(agent_cfg),
                log_dir=None,
                device=agent_cfg.device,
            )

            runner.load(str(checkpoint_path))

            policy = runner.get_inference_policy(
                device=env.unwrapped.device
            )

            print(f"Checkpoint: {checkpoint_path}")
            print(f"Task: {args_cli.task}")
            print(f"Environments: {env.num_envs}")
            print(f"Evaluation steps: {eval_args.steps}")

            recorder = PushEvalRecorder(
                env=env,
                output_dir=eval_args.output_dir,
            )

            attach_terminal_logger(
                env=env,
                recorder=recorder,
                output_dir=eval_args.output_dir,
                cleanup=cleanup,
            )

            observations = env.get_observations()

            screen.close()

            try:
                for step_idx in range(eval_args.steps):
                    start_time = time.time()

                    with torch.inference_mode():
                        # Inference
                        actions = policy(observations)

                        # Capture state before stepping.
                        recorder.before_step()

                        # RSL-RL wrapper returns four values.
                        observations, rewards, dones, extras = env.step(
                            actions
                        )

                        # Obtain separate termination flags from
                        # the underlying Isaac Lab environment.
                        terminated = env.unwrapped.reset_terminated
                        truncated = env.unwrapped.reset_time_outs

                        recorder.after_step(
                            terminated=terminated,
                            truncated=truncated,
                        )

                        # Reset recurrent policy state when needed.
                        policy.reset(dones)

                    if (step_idx + 1) % 100 == 0:
                        print(
                            f"Progress: {step_idx + 1}/"
                            f"{eval_args.steps}"
                        )

                    if args_cli.real_time:
                        elapsed = time.time() - start_time
                        sleep_time = env.unwrapped.step_dt - elapsed
                        if sleep_time > 0:
                            time.sleep(sleep_time)

            except KeyboardInterrupt:
                print("\nEvaluation interrupted by user.")

            finally:
                if recorder is not None:
                    recorder.close()

                print(f"CSV output: {eval_args.output_dir}")


if __name__ == "__main__":
    main()

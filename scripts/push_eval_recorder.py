
import csv
import math
from pathlib import Path

import torch


def to_cpu(value):
    """Convert a simulation array to a CPU tensor."""
    if hasattr(value, "to_torch"):
        value = value.to_torch()
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    return value.detach().cpu()


class PushEvalRecorder:
    def __init__(self, env, output_dir):
        self.env = env.unwrapped
        self.robot = self.env.scene["robot"]
        self.num_envs = self.env.num_envs
        self.episode_ids = [0] * self.num_envs
        self.step_count = 0

        self.dt = self.env.cfg.sim.dt * self.env.cfg.decimation

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self.states_file = (output_dir / "states.csv").open(
            "w", newline="", encoding="utf-8"
        )
        self.episodes_file = (output_dir / "episodes.csv").open(
            "w", newline="", encoding="utf-8"
        )

        self.states = csv.writer(self.states_file)
        self.episodes = csv.writer(self.episodes_file)

        self.states.writerow([
            "global_step",
            "env_id",
            "episode_id",
            "time_s",
            "tilt_deg",
            "base_height",
            "ang_vel_x",
            "ang_vel_y",
            "ang_vel_z",
        ])

        self.episodes.writerow([
            "env_id",
            "episode_id",
            "duration_s",
            "terminated",
            "truncated",
        ])

        self._before_lengths = None

    def before_step(self):
        """Capture state before the environment advances."""
        gravity = to_cpu(self.robot.data.projected_gravity_b)
        height = to_cpu(self.robot.data.root_pos_w)[:, 2]
        angular_velocity = to_cpu(self.robot.data.root_ang_vel_b)
        lengths = to_cpu(self.env.episode_length_buf)

        # Upright: projected gravity approximately (0, 0, -1)
        cos_tilt = (-gravity[:, 2]).clamp(-1.0, 1.0)
        tilt_deg = torch.rad2deg(torch.acos(cos_tilt))

        self._before_lengths = lengths.tolist()

        for env_id in range(self.num_envs):
            self.states.writerow([
                self.step_count,
                env_id,
                self.episode_ids[env_id],
                round(float(lengths[env_id]) * self.dt, 4),
                round(float(tilt_deg[env_id]), 4),
                round(float(height[env_id]), 4),
                *[
                    round(float(v), 4)
                    for v in angular_velocity[env_id].tolist()
                ],
            ])

    def after_step(self, terminated, truncated):
        """Record episode completion after the environment step."""
        terminated = to_cpu(terminated).bool().flatten()
        truncated = to_cpu(truncated).bool().flatten()

        for env_id in range(self.num_envs):
            is_terminated = bool(terminated[env_id])
            is_truncated = bool(truncated[env_id])

            if is_terminated or is_truncated:
                duration_s = (
                    self._before_lengths[env_id] + 1
                ) * self.dt

                self.episodes.writerow([
                    env_id,
                    self.episode_ids[env_id],
                    round(duration_s, 4),
                    int(is_terminated),
                    int(is_truncated),
                ])

                self.episode_ids[env_id] += 1

        self.step_count += 1

        if self.step_count % 100 == 0:
            self.states_file.flush()
            self.episodes_file.flush()

    def close(self):
        self.states_file.close()
        self.episodes_file.close()

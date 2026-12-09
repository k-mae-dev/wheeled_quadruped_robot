
import argparse
import math
from types import SimpleNamespace

from isaaclab.app import (
    add_launcher_args,
    launch_simulation,
)


# ============================================
# 1. Command-line arguments
# ============================================

parser = argparse.ArgumentParser(
    description="Run parallel XGO-Rider simulation."
)

parser.add_argument(
    "--num_envs",
    type=int,
    default=8,
)

parser.add_argument(
    "--env_spacing",
    type=float,
    default=0.5,
)

parser.add_argument(
    "--reset_interval",
    type=float,
    default=8.0,
    help="Reset interval in simulation seconds.",
)

add_launcher_args(parser)

args_cli = parser.parse_args()


import torch

import isaaclab.sim as sim_utils

from isaaclab.assets import AssetBaseCfg

from isaaclab.scene import InteractiveSceneCfg

from isaaclab.sim import SimulationContext

from isaaclab.utils import (
    configclass,
    clone,
    instantiate,
)

from wheeled_quadruped.assets.xgo_rider import (
    XGO_RIDER_CFG,
    LEG_JOINT_NAMES,
    WHEEL_JOINT_NAMES,
)


# ============================================
# 2. Scene configuration
# ============================================

@configclass
class XGORiderSceneCfg(InteractiveSceneCfg):

    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    robot = clone(XGO_RIDER_CFG)

    robot.prim_path = (
        "{ENV_REGEX_NS}/XGO_RIDER"
    )

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            intensity=3000.0,
            color=(0.75, 0.75, 0.75),
        ),
    )


# ============================================
# 3. Reset all environments
# ============================================

def reset_scene(scene, robot):

    env_ids = torch.arange(
        robot.num_instances,
        device=robot.device,
        dtype=torch.long,
    )

    root_pose = (
        robot.data.default_root_pose
        .torch.clone()
    )

    root_pose[:, :3] += scene.env_origins

    root_vel = (
        robot.data.default_root_vel
        .torch.clone()
    )

    joint_pos = (
        robot.data.default_joint_pos
        .torch.clone()
    )

    joint_vel = (
        robot.data.default_joint_vel
        .torch.clone()
    )

    robot.write_root_pose_to_sim_index(
        root_pose=root_pose,
        env_ids=env_ids,
    )

    robot.write_joint_position_to_sim_index(
        position=joint_pos,
        env_ids=env_ids,
    )

    robot.write_root_velocity_to_sim_index(
        root_velocity=root_vel,
        env_ids=env_ids,
    )

    robot.write_joint_velocity_to_sim_index(
        velocity=joint_vel,
        env_ids=env_ids,
    )

    scene.reset()

    command = robot.actuators.target_command

    command.set_position_index(
        value=joint_pos,
        env_ids=env_ids,
    )

    command.set_velocity_index(
        value=joint_vel,
        env_ids=env_ids,
    )

    command.set_effort_index(
        value=torch.zeros_like(joint_pos),
        env_ids=env_ids,
    )

    scene.write_data_to_sim()


# ============================================
# 4. Set camera
# ============================================

def setup_camera(sim, scene):

    origins = scene.env_origins

    min_pos = origins.amin(dim=0)
    max_pos = origins.amax(dim=0)

    center = (min_pos + max_pos) * 0.5

    span = max(
        (max_pos - min_pos).abs().max().item(),
        0.5,
    )

    cx, cy, cz = center.tolist()

    distance = span * 1.4 + 0.5

    eye = [
        cx + distance,
        cy + distance,
        cz + distance * 1.2,
    ]

    target = [
        cx,
        cy,
        cz + 0.05,
    ]

    sim.set_camera_view(
        eye,
        target,
    )


# ============================================
# 5. Simulation loop
# ============================================

def run_simulator(sim, scene):

    robot = scene["robot"]

    dt = sim.get_physics_dt()

    n = robot.num_instances

    env_ids = torch.arange(
        n,
        device=robot.device,
        dtype=torch.long,
    )

    leg_ids = torch.tensor(
        [
            robot.joint_names.index(name)
            for name in LEG_JOINT_NAMES
        ],
        device=robot.device,
        dtype=torch.long,
    )

    wheel_ids = torch.tensor(
        [
            robot.joint_names.index(name)
            for name in WHEEL_JOINT_NAMES
        ],
        device=robot.device,
        dtype=torch.long,
    )

    phase = (
        2.0 * math.pi
        * env_ids.float()
        / n
    )

    reset_steps = max(
        1,
        round(args_cli.reset_interval / dt),
    )

    command = robot.actuators.target_command

    episode_step = 0
    total_steps = 0

    reset_scene(scene, robot)

    sim.forward()

    print("\n=== XGO-RIDER PARALLEL DEMO ===")

    print("Environments:", n)
    print("Bodies per robot:", robot.num_bodies)
    print("Joints per robot:", robot.num_joints)
    print("Physics dt:", dt)

    print(
        "Reset interval:",
        args_cli.reset_interval,
        "simulation seconds",
    )

    print("Simulation started.")

    while sim.is_running():

        # --------------------------------
        # Periodic reset
        # --------------------------------

        if episode_step >= reset_steps:

            reset_scene(scene, robot)

            sim.forward()

            episode_step = 0

            print(
                f"[RESET] Total steps: {total_steps}"
            )

        # --------------------------------
        # Generate demo commands
        # --------------------------------

        t = episode_step * dt

        # Gradually introduce commands
        # after the initial reset.
        ramp = min(t / 1.0, 1.0)

        leg_phase = (
            2.0 * math.pi * 0.25 * t
            + phase
        )

        wheel_phase = (
            2.0 * math.pi * 0.5 * t
            + phase
        )

        # Leg position: -20 to 0 deg
        left_leg_deg = (
            -10.0
            * (1.0 + torch.sin(leg_phase))
            * ramp
        )

        right_leg_deg = (
            -10.0
            * (
                1.0
                + torch.sin(leg_phase + 0.5)
            )
            * ramp
        )

        # Wheel velocity: +/-180 deg/s
        left_wheel_deg = (
            180.0
            * torch.sin(wheel_phase)
            * ramp
        )

        right_wheel_deg = (
            180.0
            * torch.sin(wheel_phase + 0.3)
            * ramp
        )

        leg_targets = torch.deg2rad(
            torch.stack(
                [
                    left_leg_deg,
                    right_leg_deg,
                ],
                dim=-1,
            )
        )

        wheel_targets = torch.deg2rad(
            torch.stack(
                [
                    left_wheel_deg,
                    right_wheel_deg,
                ],
                dim=-1,
            )
        )

        # --------------------------------
        # Set actuator commands
        # --------------------------------

        command.set_position_index(
            value=leg_targets,
            joint_ids=leg_ids,
            env_ids=env_ids,
        )

        command.set_velocity_index(
            value=wheel_targets,
            joint_ids=wheel_ids,
            env_ids=env_ids,
        )

        # --------------------------------
        # Physics step
        # --------------------------------

        scene.write_data_to_sim()

        sim.step()

        scene.update(dt)

        episode_step += 1
        total_steps += 1


# ============================================
# 6. Main
# ============================================

def main():

    if args_cli.num_envs < 1:
        raise ValueError("num_envs must be positive")

    if args_cli.env_spacing <= 0:
        raise ValueError("env_spacing must be positive")

    if args_cli.reset_interval <= 0:
        raise ValueError("reset_interval must be positive")

    sim_cfg = sim_utils.SimulationCfg(
        device=args_cli.device,
        dt=1.0 / 240.0,
        render_interval=8,
    )

    scene_cfg = XGORiderSceneCfg(
        num_envs=args_cli.num_envs,
        env_spacing=args_cli.env_spacing,
        replicate_physics=False,
        filter_collisions=True,
    )

    launch_cfg = SimpleNamespace(
        sim=sim_cfg,
        scene=scene_cfg,
    )

    with launch_simulation(
        launch_cfg,
        args_cli,
    ):

        sim = SimulationContext(sim_cfg)

        scene = instantiate(scene_cfg)

        sim.reset()

        setup_camera(sim, scene)

        run_simulator(sim, scene)


if __name__ == "__main__":
    main()

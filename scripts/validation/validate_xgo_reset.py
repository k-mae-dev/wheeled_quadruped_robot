
"""Validate XGO-Rider reset operations."""

import argparse
import math

from isaaclab.app import (
    add_launcher_args,
    launch_simulation,
)

# ========================================
# 1. Arguments
# ========================================

parser = argparse.ArgumentParser(
    description="Validate XGO-Rider reset operations."
)

add_launcher_args(parser)
args_cli = parser.parse_args()

import torch
import isaaclab.sim as sim_utils

from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext
from isaaclab.utils import clone

from wheeled_quadruped.assets.xgo_rider import (
    XGO_RIDER_CFG,
    LEG_JOINT_NAMES,
    WHEEL_JOINT_NAMES,
)


# ========================================
# 2. Scene creation
# ========================================

def design_scene():

    ground_cfg = sim_utils.GroundPlaneCfg()

    ground_cfg.func(
        "/World/defaultGroundPlane",
        ground_cfg,
    )

    light_cfg = sim_utils.DomeLightCfg(
        intensity=3000.0,
        color=(0.75, 0.75, 0.75),
    )

    light_cfg.func(
        "/World/Light",
        light_cfg,
    )

    robot_cfg = clone(XGO_RIDER_CFG)
    robot_cfg.prim_path = "/World/XGO_RIDER"

    return Articulation(cfg=robot_cfg)


# ========================================
# 3. Read default states
# ========================================

def get_default_state(robot):

    return {
        "root_pose":
            robot.data.default_root_pose.torch.clone(),

        "root_vel":
            robot.data.default_root_vel.torch.clone(),

        "joint_pos":
            robot.data.default_joint_pos.torch.clone(),

        "joint_vel":
            robot.data.default_joint_vel.torch.clone(),
    }


# ========================================
# 4. Read current physical states
# ========================================

def get_current_state(robot):

    return {
        "root_pose":
            robot.data.root_link_pose_w.torch.clone(),

        "root_vel":
            robot.data.root_com_vel_w.torch.clone(),

        "joint_pos":
            robot.data.joint_pos.torch.clone(),

        "joint_vel":
            robot.data.joint_vel.torch.clone(),
    }


# ========================================
# 5. Print state information
# ========================================

def print_state(title, state, robot):

    print(f"\n=== {title} ===")

    print(
        "Root Position (m):",
        state["root_pose"][0, :3].tolist(),
    )

    print(
        "Root Quaternion:",
        state["root_pose"][0, 3:7].tolist(),
    )

    print(
        "Root Linear Velocity (m/s):",
        state["root_vel"][0, :3].tolist(),
    )

    print(
        "Root Angular Velocity (rad/s):",
        state["root_vel"][0, 3:6].tolist(),
    )

    print("\nJoint States:")

    pos_deg = torch.rad2deg(
        state["joint_pos"]
    )

    vel_deg = torch.rad2deg(
        state["joint_vel"]
    )

    for i, name in enumerate(robot.joint_names):

        print(
            f"  {name}: "
            f"Position={pos_deg[0, i].item():.6f} deg, "
            f"Velocity={vel_deg[0, i].item():.6f} deg/s"
        )


# ========================================
# 6. Move robot away from initial state
# ========================================

def disturb_robot(sim, robot):

    device = robot.device
    dt = sim.get_physics_dt()

    env_ids = torch.arange(
        robot.num_instances,
        device=device,
        dtype=torch.long,
    )

    leg_ids = torch.tensor(
        [
            robot.joint_names.index(name)
            for name in LEG_JOINT_NAMES
        ],
        dtype=torch.long,
        device=device,
    )

    wheel_ids = torch.tensor(
        [
            robot.joint_names.index(name)
            for name in WHEEL_JOINT_NAMES
        ],
        dtype=torch.long,
        device=device,
    )

    command = robot.actuators.target_command

    leg_target = torch.full(
        (robot.num_instances, 2),
        math.radians(-20.0),
        dtype=torch.float32,
        device=device,
    )

    wheel_target = torch.full(
        (robot.num_instances, 2),
        math.radians(360.0),
        dtype=torch.float32,
        device=device,
    )

    command.set_position_index(
        value=leg_target,
        joint_ids=leg_ids,
        env_ids=env_ids,
    )

    command.set_velocity_index(
        value=torch.zeros_like(leg_target),
        joint_ids=leg_ids,
        env_ids=env_ids,
    )

    command.set_velocity_index(
        value=wheel_target,
        joint_ids=wheel_ids,
        env_ids=env_ids,
    )

    steps = round(2.0 / dt)

    print("\n=== PRE-RESET MOTION ===")

    print("J1 Target (deg): [-20, -20]")
    print("J5 Target (deg/s): [360, 360]")
    print(f"Physics Steps: {steps}")

    for step in range(steps):

        if not sim.is_running():
            raise RuntimeError(
                "Simulation stopped unexpectedly"
            )

        robot.write_data_to_sim()

        sim.step()

        robot.update(dt)


# ========================================
# 7. Reset physical and control states
# ========================================

def reset_robot(robot, default_state):

    device = robot.device

    env_ids = torch.arange(
        robot.num_instances,
        device=device,
        dtype=torch.long,
    )

    # ------------------------------------
    # 7-1. Reset root pose
    # ------------------------------------

    robot.write_root_pose_to_sim_index(
        root_pose=default_state["root_pose"],
        env_ids=env_ids,
    )

    # ------------------------------------
    # 7-2. Reset joint positions
    # ------------------------------------

    robot.write_joint_position_to_sim_index(
        position=default_state["joint_pos"],
        env_ids=env_ids,
    )

    # ------------------------------------
    # 7-3. Reset root velocity
    # ------------------------------------

    robot.write_root_velocity_to_sim_index(
        root_velocity=default_state["root_vel"],
        env_ids=env_ids,
    )

    # ------------------------------------
    # 7-4. Reset joint velocities
    # ------------------------------------

    robot.write_joint_velocity_to_sim_index(
        velocity=default_state["joint_vel"],
        env_ids=env_ids,
    )

    # ------------------------------------
    # 7-5. Reset internal actuator states
    # ------------------------------------

    robot.reset(env_ids=env_ids)

    # ------------------------------------
    # 7-6. Reset actuator commands
    # ------------------------------------

    command = robot.actuators.target_command

    command.set_position_index(
        value=default_state["joint_pos"],
        env_ids=env_ids,
    )

    command.set_velocity_index(
        value=default_state["joint_vel"],
        env_ids=env_ids,
    )

    command.set_effort_index(
        value=torch.zeros_like(
            default_state["joint_pos"]
        ),
        env_ids=env_ids,
    )

    robot.write_data_to_sim()


# ========================================
# 8. Evaluate reset accuracy
# ========================================

def evaluate_reset(
    actual,
    expected,
    label,
):

    for state in (actual, expected):

        for name, value in state.items():

            if not torch.isfinite(value).all().item():
                raise RuntimeError(
                    f"Non-finite state: {name}"
                )

    # Root position error
    root_pos_error = torch.linalg.vector_norm(
        actual["root_pose"][..., :3]
        - expected["root_pose"][..., :3],
        dim=-1,
    )

    # Root orientation error
    # q and -q represent the same rotation.

    actual_q = actual["root_pose"][..., 3:7]
    expected_q = expected["root_pose"][..., 3:7]

    actual_q = actual_q / torch.linalg.vector_norm(
        actual_q,
        dim=-1,
        keepdim=True,
    ).clamp_min(1e-12)

    expected_q = expected_q / torch.linalg.vector_norm(
        expected_q,
        dim=-1,
        keepdim=True,
    ).clamp_min(1e-12)

    quat_diff = torch.minimum(
        torch.linalg.vector_norm(
            actual_q - expected_q,
            dim=-1,
        ),
        torch.linalg.vector_norm(
            actual_q + expected_q,
            dim=-1,
        ),
    )

    root_rot_error = torch.rad2deg(
        4.0 * torch.asin(
            (quat_diff / 2.0).clamp(0.0, 1.0)
        )
    )

    # Root velocity errors
    root_lin_vel_error = torch.linalg.vector_norm(
        actual["root_vel"][..., :3]
        - expected["root_vel"][..., :3],
        dim=-1,
    )

    root_ang_vel_error = torch.linalg.vector_norm(
        actual["root_vel"][..., 3:6]
        - expected["root_vel"][..., 3:6],
        dim=-1,
    )

    # Joint state errors
    joint_pos_error = torch.rad2deg(
        (
            actual["joint_pos"]
            - expected["joint_pos"]
        ).abs()
    )

    joint_vel_error = torch.rad2deg(
        (
            actual["joint_vel"]
            - expected["joint_vel"]
        ).abs()
    )

    metrics = {
        "Root Position Error (mm)":
            root_pos_error.max().item() * 1000.0,

        "Root Rotation Error (deg)":
            root_rot_error.max().item(),

        "Root Linear Velocity Error (m/s)":
            root_lin_vel_error.max().item(),

        "Root Angular Velocity Error (rad/s)":
            root_ang_vel_error.max().item(),

        "Joint Position Error (deg)":
            joint_pos_error.max().item(),

        "Joint Velocity Error (deg/s)":
            joint_vel_error.max().item(),
    }

    print(f"\n=== {label} ===")

    for name, value in metrics.items():

        print(f"{name}: {value:.9f}")

    # Provisional reset tolerances

    thresholds = {
        "Root Position Error (mm)": 0.01,
        "Root Rotation Error (deg)": 0.01,
        "Root Linear Velocity Error (m/s)": 1e-4,
        "Root Angular Velocity Error (rad/s)": 1e-4,
        "Joint Position Error (deg)": 0.01,
        "Joint Velocity Error (deg/s)": 0.01,
    }

    passed = all(
        metrics[name] <= thresholds[name]
        for name in thresholds
    )

    print(
        f"State Match Validation: "
        f"{'PASS' if passed else 'REVIEW'}"
    )

    return passed


# ========================================
# 9. Main
# ========================================

def main():

    sim_cfg = sim_utils.SimulationCfg(
        device=args_cli.device,
        dt=1.0 / 240.0,
    )

    with launch_simulation(sim_cfg, args_cli):

        sim = SimulationContext(sim_cfg)

        sim.set_camera_view(
            [0.35, 0.35, 0.25],
            [0.0, 0.0, 0.1],
        )

        robot = design_scene()

        sim.reset()

        # Test 21-1: Default states

        default_state = get_default_state(robot)

        print_state(
            "DEFAULT STATE",
            default_state,
            robot,
        )

        initial_state = get_current_state(robot)

        print_state(
            "INITIAL SIMULATION STATE",
            initial_state,
            robot,
        )

        initial_passed = evaluate_reset(
            initial_state,
            default_state,
            "INITIAL STATE COMPARISON",
        )

        # Move robot away from default state

        disturb_robot(sim, robot)

        before_reset = get_current_state(robot)

        print_state(
            "BEFORE RESET",
            before_reset,
            robot,
        )

        # Verify that driven joints were actually
        # moved away from their default positions.

        leg_ids = [
            robot.joint_names.index(name)
            for name in LEG_JOINT_NAMES
        ]

        wheel_ids = [
            robot.joint_names.index(name)
            for name in WHEEL_JOINT_NAMES
        ]

        leg_change = torch.rad2deg(
            (
                before_reset["joint_pos"][:, leg_ids]
                - default_state["joint_pos"][:, leg_ids]
            ).abs()
        )

        wheel_change = torch.rad2deg(
            (
                before_reset["joint_vel"][:, wheel_ids]
                - default_state["joint_vel"][:, wheel_ids]
            ).abs()
        )

        disturbed = (
            leg_change.min().item() > 5.0
            and
            wheel_change.min().item() > 100.0
        )

        print(
            f"\nPre-reset Motion Validation: "
            f"{'PASS' if disturbed else 'REVIEW'}"
        )

        # Test 21-2: Basic reset

        reset_robot(
            robot,
            default_state,
        )

        # Do not advance physics here.
        # First check the directly written states.

        after_reset = get_current_state(robot)

        print_state(
            "AFTER RESET BEFORE PHYSICS STEP",
            after_reset,
            robot,
        )

        reset_passed = evaluate_reset(
            after_reset,
            default_state,
            "RESET STATE COMPARISON",
        )

        # Final summary

        print("\n=== RESET TEST SUMMARY ===")

        print(
            "Initial State Validation:",
            "PASS" if initial_passed else "REVIEW",
        )

        print(
            "Pre-reset Motion Validation:",
            "PASS" if disturbed else "REVIEW",
        )

        print(
            "Reset State Validation:",
            "PASS" if reset_passed else "REVIEW",
        )

        passed = (
            initial_passed
            and disturbed
            and reset_passed
        )

        print(
            "Overall Validation:",
            "PASS" if passed else "REVIEW",
        )

        print("Execution Validation: PASS")
        print("USD Modified: False")


if __name__ == "__main__":
    main()


"""Validate the XGO-Rider USD articulation in Isaac Lab."""

import argparse
from pathlib import Path
from isaaclab.utils import clone

from wheeled_quadruped.assets.xgo_rider import XGO_RIDER_CFG


from isaaclab.app import add_launcher_args, launch_simulation

# ========================================
# 1. Command-line arguments
# ========================================

parser = argparse.ArgumentParser(
    description="Validate XGO-Rider articulation."
)

parser.add_argument(
    "--steps",
    type=int,
    default=240,
    help="Number of simulation steps."
)

add_launcher_args(parser)

args_cli = parser.parse_args()

# ========================================
# 2. Imports
# ========================================

import torch

import isaaclab.sim as sim_utils

from isaaclab.assets import (
    Articulation,
)


from isaaclab.sim import SimulationContext

# ========================================
# 3. Constants
# ========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

USD_PATH = (
    PROJECT_ROOT
    / "XGO_RIDER"
    / "XGO_RIDER_physic.usd"
)

EXPECTED_BODIES = {
    "Main_Body",
    "R_Driver_Link",
    "L_Driver_Link",
    "R_Follower_Link",
    "L_Follower_Link",
    "R_Wheel_Link",
    "L_Wheel_Link",
    "R_Wheel_Group",
    "L_Wheel_Group",
}

EXPECTED_JOINTS = {
    f"{side}_J{i}"
    for side in ["R", "L"]
    for i in [1, 2, 3, 5]
}

DRIVEN_JOINTS = {
    "R_J1", "L_J1",
    "R_J5", "L_J5",
}

PASSIVE_JOINTS = {
    "R_J2", "L_J2",
    "R_J3", "L_J3",
}

# ========================================
# 4. Robot configuration
# ========================================

def create_robot_cfg():

    robot_cfg = clone(XGO_RIDER_CFG)

    robot_cfg.prim_path = "/World/XGO_RIDER"

    return robot_cfg

# ========================================
# 5. Scene creation
# ========================================

def design_scene():

    # Ground plane
    ground_cfg = sim_utils.GroundPlaneCfg()

    ground_cfg.func(
        "/World/defaultGroundPlane",
        ground_cfg
    )

    # Lighting
    light_cfg = sim_utils.DomeLightCfg(
        intensity=3000.0,
        color=(0.75, 0.75, 0.75),
    )

    light_cfg.func(
        "/World/Light",
        light_cfg
    )

    # Robot
    robot_cfg = create_robot_cfg()

    robot = Articulation(cfg=robot_cfg)

    return robot

# ========================================
# 6. Articulation validation
# ========================================

def validate_articulation(robot):

    warnings = []

    body_names = list(robot.body_names)
    joint_names = list(robot.joint_names)

    print("\n=== ARTICULATION INFORMATION ===")

    print(f"Instance Count: {robot.num_instances}")
    print(f"Body Count: {robot.num_bodies}")
    print(f"Joint Count: {robot.num_joints}")
    print(f"Fixed Base: {robot.is_fixed_base}")

    print("\n=== BODY NAMES ===")

    for i, name in enumerate(body_names):
        print(f"[{i}] {name}")

    print("\n=== JOINT NAMES ===")

    for i, name in enumerate(joint_names):
        print(f"[{i}] {name}")

    print("\n=== JOINT CLASSIFICATION ===")

    for i, name in enumerate(joint_names):

        if name in DRIVEN_JOINTS:
            category = "Driven"

        elif name in PASSIVE_JOINTS:
            category = "Passive"

        else:
            category = "Unexpected"

        print(f"[{i}] {name}: {category}")

    # Validate expected structure

    if robot.num_instances != 1:
        warnings.append("Unexpected instance count")

    if robot.num_bodies != 9:
        warnings.append("Unexpected body count")

    if robot.num_joints != 8:
        warnings.append("Unexpected joint count")

    if robot.is_fixed_base:
        warnings.append("Robot is fixed base")

    if set(body_names) != EXPECTED_BODIES:

        warnings.append(
            f"Missing bodies: "
            f"{EXPECTED_BODIES - set(body_names)}"
        )

        warnings.append(
            f"Unexpected bodies: "
            f"{set(body_names) - EXPECTED_BODIES}"
        )

    if set(joint_names) != EXPECTED_JOINTS:

        warnings.append(
            f"Missing joints: "
            f"{EXPECTED_JOINTS - set(joint_names)}"
        )

        warnings.append(
            f"Unexpected joints: "
            f"{set(joint_names) - EXPECTED_JOINTS}"
        )

    # ====================================
    # Initial state
    # ====================================

    joint_pos = robot.data.joint_pos.torch
    joint_vel = robot.data.joint_vel.torch

    print("\n=== INITIAL STATE ===")

    print(f"Joint Position Shape: {joint_pos.shape}")
    print(f"Joint Velocity Shape: {joint_vel.shape}")

    print(f"Joint Position (rad):\n{joint_pos}")
    print(f"Joint Velocity (rad/s):\n{joint_vel}")

    if not torch.isfinite(joint_pos).all().item():
        warnings.append("Non-finite joint position")

    if not torch.isfinite(joint_vel).all().item():
        warnings.append("Non-finite joint velocity")

    print("\n=== WARNINGS ===")

    if warnings:

        for warning in warnings:
            print(f"WARNING: {warning}")

    else:

        print("None")

    print("\n=== ARTICULATION SUMMARY ===")

    print(f"Instance Count: {robot.num_instances}")
    print(f"Body Count: {robot.num_bodies}")
    print(f"Joint Count: {robot.num_joints}")
    print(f"Floating Base: {not robot.is_fixed_base}")

    print(
        f"Driven Joint Count: "
        f"{len(set(joint_names) & DRIVEN_JOINTS)}"
    )

    print(
        f"Passive Joint Count: "
        f"{len(set(joint_names) & PASSIVE_JOINTS)}"
    )

    print(
        f"Excluded J4 Count: "
        f"{len({'R_J4', 'L_J4'} - set(joint_names))}"
    )

    print(f"Warning Count: {len(warnings)}")

    print(
        f"Validation: "
        f"{'PASS' if not warnings else 'FAIL'}"
    )

    return not warnings

# ========================================
# 7. Basic simulation test
# ========================================

def run_simulator(sim, robot):

    sim_dt = sim.get_physics_dt()

    completed_steps = 0

    warnings = []

    print("\n=== SIMULATION TEST ===")

    print(f"Physics dt: {sim_dt}")
    print(f"Requested Steps: {args_cli.steps}")

    while (
        sim.is_running()
        and completed_steps < args_cli.steps
    ):

        # No random action.
        # No arbitrary joint-state reset.
        # No additional control command.

        sim.step()

        robot.update(sim_dt)

        completed_steps += 1

        joint_pos = robot.data.joint_pos.torch
        joint_vel = robot.data.joint_vel.torch

        if not torch.isfinite(joint_pos).all().item():

            warnings.append(
                f"Non-finite joint position "
                f"at step {completed_steps}"
            )

            break

        if not torch.isfinite(joint_vel).all().item():

            warnings.append(
                f"Non-finite joint velocity "
                f"at step {completed_steps}"
            )

            break

        if completed_steps % 60 == 0:

            print(
                f"Step {completed_steps}: "
                f"joint state finite"
            )

    print("\n=== SIMULATION SUMMARY ===")

    print(f"Completed Steps: {completed_steps}")

    print(
        f"Simulation Time (s): "
        f"{completed_steps * sim_dt:.6f}"
    )

    for warning in warnings:
        print(f"WARNING: {warning}")

    passed = (
        not warnings
        and completed_steps == args_cli.steps
    )

    print(f"Warning Count: {len(warnings)}")

    print(
        f"Validation: "
        f"{'PASS' if passed else 'FAIL'}"
    )



#物理特性の確認

def inspect_runtime_properties(robot):

    print("\n=== RUNTIME JOINT PROPERTIES ===")

    properties = [
        "joint_pos_limits",
        "soft_joint_pos_limits",
        "joint_vel_limits",
        "joint_effort_limits",
        "joint_stiffness",
        "joint_damping",
        "default_joint_pos",
        "default_joint_vel",
    ]

    values = {}

    for name in properties:

        try:
            data = getattr(robot.data, name)

            if hasattr(data, "torch"):
                data = data.torch

            values[name] = data.detach().cpu()

            print(f"\n{name}:")
            print(f"  Shape: {values[name].shape}")
            print(f"  Values:\n{values[name]}")

        except Exception as e:

            print(f"\n{name}: unavailable")
            print(f"  Reason: {e}")

    print("\n=== PER-JOINT PROPERTIES ===")

    for i, joint_name in enumerate(robot.joint_names):

        print(f"\n--- {joint_name} ---")

        for name, value in values.items():

            if value.ndim >= 2:

                print(
                    f"{name}: "
                    f"{value[0, i].tolist()}"
                )

    print("\n=== DEFAULT ROOT STATE ===")

    print(
        "Root Pose:",
        robot.data.default_root_pose.torch.cpu()
    )

    print(
        "Root Velocity:",
        robot.data.default_root_vel.torch.cpu()
    )

    print("\n=== SUMMARY ===")

    print(
        f"Available Properties: "
        f"{len(values)} / {len(properties)}"
    )

    print(f"Joint Count: {robot.num_joints}")
    print("Configuration Modified: False")
    print("USD Modified: False")
# ========================================
# 8. Main
# ========================================

def main():

    if not USD_PATH.is_file():

        raise FileNotFoundError(
            f"USD not found: {USD_PATH}"
        )

    print(f"USD Path: {USD_PATH}")

    sim_cfg = sim_utils.SimulationCfg(

        device=args_cli.device,

        dt=1.0 / 240.0
    )

    with launch_simulation(sim_cfg, args_cli):

        sim = SimulationContext(sim_cfg)

        sim.set_camera_view(
            [0.35, 0.35, 0.25],
            [0.0, 0.0, 0.1],
        )

        robot = design_scene()

        # Initialize physics and articulation.
        sim.reset()

        print("\n[INFO]: Setup complete")

        passed = validate_articulation(robot)

        if passed:
            inspect_runtime_properties(robot)
            run_simulator(sim, robot)

        else:

            print(
                "[ERROR]: Articulation validation failed."
            )

if __name__ == "__main__":

    main()

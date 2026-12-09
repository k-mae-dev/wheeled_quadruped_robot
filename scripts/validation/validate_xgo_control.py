
"""Validate XGO-Rider joint control."""

import argparse
import math

from isaaclab.app import add_launcher_args, launch_simulation

# ========================================
# 1. Command-line arguments
# ========================================

parser = argparse.ArgumentParser(
    description="Validate XGO-Rider joint control."
)

add_launcher_args(parser)


parser.add_argument(
    "--test",
    choices=["leg", "wheel"],
    default="leg",
    help="Select joint control test.",
)

args_cli = parser.parse_args()

# ========================================
# 2. Imports
# ========================================

import torch

import isaaclab.sim as sim_utils

from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext
from isaaclab.utils import clone

from wheeled_quadruped.assets.xgo_rider import (
    XGO_RIDER_CFG,
    LEG_JOINT_NAMES,
    WHEEL_JOINT_NAMES,
    PASSIVE_JOINT_NAMES,
)


# ========================================
# 3. Scene creation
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

    light_cfg.func("/World/Light", light_cfg)

    robot_cfg = clone(XGO_RIDER_CFG)

    robot_cfg.prim_path = "/World/XGO_RIDER"

    robot = Articulation(cfg=robot_cfg)

    return robot


# ========================================
# 4. Joint ID resolution
# ========================================

def resolve_joint_ids(robot, joint_names):

    ids = [
        robot.joint_names.index(name)
        for name in joint_names
    ]

    return torch.tensor(
        ids,
        dtype=torch.long,
        device=robot.device,
    )


def inspect_joint_ids(robot):

    print("\n=== JOINT ID MAPPING ===")

    for i, name in enumerate(robot.joint_names):
        print(f"Joint ID {i}: {name}")

    leg_ids = resolve_joint_ids(
        robot, LEG_JOINT_NAMES
    )

    wheel_ids = resolve_joint_ids(
        robot, WHEEL_JOINT_NAMES
    )

    passive_ids = resolve_joint_ids(
        robot, PASSIVE_JOINT_NAMES
    )

    print("\n=== JOINT GROUPS ===")

    print(f"Leg Names: {LEG_JOINT_NAMES}")
    print(f"Leg IDs: {leg_ids.tolist()}")

    print(f"Wheel Names: {WHEEL_JOINT_NAMES}")
    print(f"Wheel IDs: {wheel_ids.tolist()}")

    print(f"Passive Names: {PASSIVE_JOINT_NAMES}")
    print(f"Passive IDs: {passive_ids.tolist()}")

    return leg_ids, wheel_ids


# ========================================
# 5. Leg position control test
# ========================================

def test_leg_position_control(
    sim,
    robot,
    leg_ids,
    wheel_ids,
):

    sim_dt = sim.get_physics_dt()

    # (Target position in degrees, duration)
    test_sequence = [
        (0.0, 1.0),
        (-5.0, 1.0),
        (-10.0, 1.0),
        (-20.0, 1.0),
        (-10.0, 1.0),
        (0.0, 1.0),
    ]

    command = robot.actuators.target_command

    env_ids = torch.arange(
        robot.num_instances,
        device=robot.device,
        dtype=torch.long,
    )

    warnings = []

    completed_phases = 0

    # Keep wheel target velocity at zero.
    wheel_target = torch.zeros(
        (robot.num_instances, len(wheel_ids)),
        dtype=torch.float32,
        device=robot.device,
    )

    command.set_velocity_index(
        value=wheel_target,
        joint_ids=wheel_ids,
        env_ids=env_ids,
    )

    print("\n=== LEG POSITION CONTROL TEST ===")

    for phase, (target_deg, duration) in enumerate(
        test_sequence,
        start=1,
    ):

        target_rad = math.radians(target_deg)

        target = torch.full(
            (robot.num_instances, len(leg_ids)),
            target_rad,
            dtype=torch.float32,
            device=robot.device,
        )

        # Set target joint position.
        command.set_position_index(
            value=target,
            joint_ids=leg_ids,
            env_ids=env_ids,
        )

        # Position control with zero target velocity.
        command.set_velocity_index(
            value=torch.zeros_like(target),
            joint_ids=leg_ids,
            env_ids=env_ids,
        )

        steps = round(duration / sim_dt)

        print(f"\n--- Phase {phase} ---")

        print(f"Target Position (deg): {target_deg}")
        print(f"Target Position (rad): {target_rad:.6f}")

        phase_completed = True

        peak_error = 0.0
        peak_velocity = 0.0

        for step in range(steps):

            if not sim.is_running():

                warnings.append(
                    "Simulation stopped unexpectedly"
                )

                phase_completed = False
                break

            # Apply actuator command.
            robot.write_data_to_sim()

            # Advance physics.
            sim.step()

            # Update robot data.
            robot.update(sim_dt)

            # Read all articulation joint states.
            joint_pos = robot.data.joint_pos.torch
            joint_vel = robot.data.joint_vel.torch

            if (
                not torch.isfinite(joint_pos).all().item()
                or
                not torch.isfinite(joint_vel).all().item()
            ):

                warnings.append(
                    f"Non-finite state at "
                    f"phase {phase}, step {step}"
                )

                phase_completed = False
                break

            # Extract leg joint states.
            actual_pos = joint_pos[:, leg_ids]
            actual_vel = joint_vel[:, leg_ids]

            actual_deg = torch.rad2deg(actual_pos)
            actual_vel_deg = torch.rad2deg(actual_vel)

            error_deg = actual_deg - target_deg

            peak_error = max(
                peak_error,
                error_deg.abs().max().item(),
            )

            peak_velocity = max(
                peak_velocity,
                actual_vel_deg.abs().max().item(),
            )

            # Log every 0.25 seconds.
            if (step + 1) % 60 == 0:

                print(
                    f"Time: {(step + 1) * sim_dt:.2f}s | "
                    f"Actual (deg): "
                    f"{actual_deg[0].tolist()} | "
                    f"Error (deg): "
                    f"{error_deg[0].tolist()}"
                )

        if not phase_completed:
            break

        completed_phases += 1

        print("\nPhase Summary:")

        print(
            "Final Position (deg):",
            actual_deg[0].tolist(),
        )

        print(
            "Final Error (deg):",
            error_deg[0].tolist(),
        )

        print(f"Peak Error (deg): {peak_error:.6f}")

        print(
            f"Peak Velocity (deg/s): "
            f"{peak_velocity:.6f}"
        )

    print("\n=== CONTROL TEST SUMMARY ===")

    print(
        f"Completed Phases: "
        f"{completed_phases}/{len(test_sequence)}"
    )

    print(f"Warning Count: {len(warnings)}")

    for warning in warnings:
        print(f"WARNING: {warning}")

    passed = (
        completed_phases == len(test_sequence)
        and not warnings
    )

    print(
        f"Execution Validation: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    print("USD Modified: False")



# ========================================
# Wheel velocity control test
# ========================================

def test_wheel_velocity_control(
    sim,
    robot,
    leg_ids,
    wheel_ids,
):

    sim_dt = sim.get_physics_dt()

    # (Left deg/s, Right deg/s, duration)
    test_sequence = [
        (0.0,    0.0,    2.0),
        (360.0,  0.0,    2.0),
        (0.0,    360.0,  2.0),
        (360.0,  360.0,  2.0),
        (-360.0, -360.0, 2.0),
        (360.0,  -360.0, 2.0),
        (0.0,    0.0,    2.0),
    ]

    command = robot.actuators.target_command

    env_ids = torch.arange(
        robot.num_instances,
        device=robot.device,
        dtype=torch.long,
    )

    warnings = []
    completed_phases = 0

    # ------------------------------------
    # Keep J1 target position at zero
    # ------------------------------------

    leg_target = torch.zeros(
        (robot.num_instances, len(leg_ids)),
        device=robot.device,
        dtype=torch.float32,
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

    print("\n=== WHEEL VELOCITY CONTROL TEST ===")

    print(f"Wheel Order: {WHEEL_JOINT_NAMES}")
    print(f"Wheel IDs: {wheel_ids.tolist()}")

    # ------------------------------------
    # Execute each test phase
    # ------------------------------------

    for phase, (left_deg, right_deg, duration) in enumerate(
        test_sequence,
        start=1,
    ):

        target = torch.tensor(
            [
                math.radians(left_deg),
                math.radians(right_deg),
            ],
            device=robot.device,
            dtype=torch.float32,
        )

        target = target.unsqueeze(0).repeat(
            robot.num_instances, 1
        )

        target_deg = torch.rad2deg(target)

        # Set wheel velocity targets
        command.set_velocity_index(
            value=target,
            joint_ids=wheel_ids,
            env_ids=env_ids,
        )

        steps = round(duration / sim_dt)

        print(f"\n--- Phase {phase} ---")

        print(
            f"Target Velocity (deg/s): "
            f"{target_deg[0].tolist()}"
        )

        print(
            f"Target Velocity (rad/s): "
            f"{target[0].tolist()}"
        )

        phase_completed = True

        peak_error = torch.zeros_like(target)
        peak_velocity = torch.zeros_like(target)

        # Samples from the last 0.5 seconds
        steady_velocities = []

        # --------------------------------
        # Physics simulation loop
        # --------------------------------

        for step in range(steps):

            if not sim.is_running():

                warnings.append(
                    "Simulation stopped unexpectedly"
                )

                phase_completed = False
                break

            robot.write_data_to_sim()

            sim.step()

            robot.update(sim_dt)

            joint_pos = robot.data.joint_pos.torch
            joint_vel = robot.data.joint_vel.torch

            if (
                not torch.isfinite(joint_pos).all().item()
                or
                not torch.isfinite(joint_vel).all().item()
            ):

                warnings.append(
                    f"Non-finite joint state at "
                    f"phase {phase}, step {step}"
                )

                phase_completed = False
                break

            # Wheel velocity measurement
            actual_vel = joint_vel[:, wheel_ids]

            actual_deg = torch.rad2deg(actual_vel)

            error_deg = actual_deg - target_deg

            peak_error = torch.maximum(
                peak_error,
                error_deg.abs(),
            )

            peak_velocity = torch.maximum(
                peak_velocity,
                actual_deg.abs(),
            )

            # Save last 0.5 seconds for evaluation
            if step >= steps - round(0.5 / sim_dt):

                steady_velocities.append(
                    actual_deg.clone()
                )

            # Log every 0.25 seconds
            if (step + 1) % 60 == 0:

                print(
                    f"Time: {(step + 1) * sim_dt:.2f}s | "
                    f"Actual (deg/s): "
                    f"{actual_deg[0].tolist()} | "
                    f"Error (deg/s): "
                    f"{error_deg[0].tolist()}"
                )

        if not phase_completed:
            break

        completed_phases += 1

        # --------------------------------
        # Steady-state evaluation
        # --------------------------------

        samples = torch.stack(
            steady_velocities,
            dim=0,
        )

        mean_velocity = samples.mean(dim=0)

        std_velocity = samples.std(
            dim=0,
            unbiased=False,
        )

        mean_error = mean_velocity - target_deg

        mean_absolute_error = (
            samples - target_deg
        ).abs().mean(dim=0)

        print("\nPhase Summary:")

        print(
            "Final Velocity (deg/s):",
            actual_deg[0].tolist(),
        )

        print(
            "Final Error (deg/s):",
            error_deg[0].tolist(),
        )

        print(
            "Peak Error (deg/s):",
            peak_error[0].tolist(),
        )

        print(
            "Peak Velocity (deg/s):",
            peak_velocity[0].tolist(),
        )

        print(
            "Steady Mean Velocity (deg/s):",
            mean_velocity[0].tolist(),
        )

        print(
            "Steady Mean Error (deg/s):",
            mean_error[0].tolist(),
        )

        print(
            "Steady MAE (deg/s):",
            mean_absolute_error[0].tolist(),
        )

        print(
            "Steady Velocity Std (deg/s):",
            std_velocity[0].tolist(),
        )

    # ------------------------------------
    # Final summary
    # ------------------------------------

    print("\n=== WHEEL CONTROL TEST SUMMARY ===")

    print(
        f"Completed Phases: "
        f"{completed_phases}/{len(test_sequence)}"
    )

    print(f"Warning Count: {len(warnings)}")

    for warning in warnings:
        print(f"WARNING: {warning}")

    passed = (
        completed_phases == len(test_sequence)
        and not warnings
    )

    print(
        f"Execution Validation: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    print("USD Modified: False")


# ========================================
# 6. Main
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

        leg_ids, wheel_ids = inspect_joint_ids(robot)

        if args_cli.test == "leg":

            test_leg_position_control(
                sim,
                robot,
                leg_ids,
                wheel_ids,
            )

        elif args_cli.test == "wheel":

            test_wheel_velocity_control(
                sim,
                robot,
                leg_ids,
                wheel_ids,
            )

if __name__ == "__main__":
    main()


"""Validate XGO-Rider runtime joint constraints."""

import argparse
import math

from isaaclab.app import add_launcher_args, launch_simulation

# ========================================
# 1. Arguments
# ========================================

parser = argparse.ArgumentParser(
    description="Validate XGO-Rider joint constraints."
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
    XGO_RIDER_USD_PATH,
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

    light_cfg.func("/World/Light", light_cfg)

    robot_cfg = clone(XGO_RIDER_CFG)

    robot_cfg.prim_path = "/World/XGO_RIDER"

    return Articulation(cfg=robot_cfg)


# ========================================
# 3. Quaternion rotation
# Quaternion order: XYZW
# ========================================

def quat_rotate(q, v):

    q = q / torch.linalg.vector_norm(
        q, dim=-1, keepdim=True
    ).clamp_min(1e-12)

    xyz = q[..., :3]
    w = q[..., 3:4]

    xyz, v = torch.broadcast_tensors(xyz, v)

    t = 2.0 * torch.cross(
        xyz, v, dim=-1
    )

    return (
        v
        + w * t
        + torch.cross(xyz, t, dim=-1)
    )


# ========================================
# 4. Read joint frames from USD
# ========================================

def load_joint_frames(robot):

    from pxr import Usd, UsdPhysics, UsdGeom

    stage = Usd.Stage.Open(
        str(XGO_RIDER_USD_PATH)
    )

    if stage is None:
        raise RuntimeError("Failed to open USD")

    meters_per_unit = UsdGeom.GetStageMetersPerUnit(
        stage
    )

    device = robot.device

    frames = []

    print("\n=== USD JOINT FRAMES ===")

    for prim in stage.Traverse():

        if not prim.IsA(
            UsdPhysics.RevoluteJoint
        ):
            continue

        joint = UsdPhysics.RevoluteJoint(prim)

        joint_name = prim.GetName()

        if not joint.GetJointEnabledAttr().Get():
            raise RuntimeError(
                f"Disabled joint: {joint_name}"
            )

        targets0 = joint.GetBody0Rel().GetTargets()
        targets1 = joint.GetBody1Rel().GetTargets()

        if len(targets0) != 1 or len(targets1) != 1:
            raise RuntimeError(
                f"Invalid body references: {joint_name}"
            )

        body0_name = targets0[0].name
        body1_name = targets1[0].name

        body0_id = robot.body_names.index(body0_name)
        body1_id = robot.body_names.index(body1_name)

        pos0 = torch.tensor(
            list(joint.GetLocalPos0Attr().Get()),
            dtype=torch.float32,
            device=device,
        ) * meters_per_unit

        pos1 = torch.tensor(
            list(joint.GetLocalPos1Attr().Get()),
            dtype=torch.float32,
            device=device,
        ) * meters_per_unit

        def usd_quat_to_tensor(q):

            imag = q.GetImaginary()

            return torch.tensor(
                [
                    imag[0],
                    imag[1],
                    imag[2],
                    q.GetReal(),
                ],
                dtype=torch.float32,
                device=device,
            )

        rot0 = usd_quat_to_tensor(
            joint.GetLocalRot0Attr().Get()
        )

        rot1 = usd_quat_to_tensor(
            joint.GetLocalRot1Attr().Get()
        )

        axis_name = str(
            joint.GetAxisAttr().Get()
        )

        axes = {
            "X": [1.0, 0.0, 0.0],
            "Y": [0.0, 1.0, 0.0],
            "Z": [0.0, 0.0, 1.0],
        }

        axis = torch.tensor(
            axes[axis_name],
            dtype=torch.float32,
            device=device,
        )

        # Joint rotation axis in each
        # rigid body's local frame.
        axis0 = quat_rotate(rot0, axis)
        axis1 = quat_rotate(rot1, axis)

        excluded = bool(
            joint.GetExcludeFromArticulationAttr().Get()
        )

        frames.append({
            "name": joint_name,
            "body0_id": body0_id,
            "body1_id": body1_id,
            "pos0": pos0,
            "pos1": pos1,
            "axis0": axis0,
            "axis1": axis1,
            "excluded": excluded,
        })

        print(
            f"{joint_name}: "
            f"{body0_name} -> {body1_name}, "
            f"Axis={axis_name}, "
            f"Excluded={excluded}"
        )

    frames.sort(key=lambda f: f["name"])

    expected_names = {
        f"{side}_J{i}"
        for side in ("L", "R")
        for i in range(1, 6)
    }

    if (
        len(frames) != 10
        or {f["name"] for f in frames} != expected_names
    ):
        raise RuntimeError(
            "Unexpected joint configuration"
        )

    excluded_names = {
        f["name"]
        for f in frames
        if f["excluded"]
    }

    if excluded_names != {"L_J4", "R_J4"}:
        raise RuntimeError(
            f"Unexpected excluded joints: {excluded_names}"
        )

    return frames


# ========================================
# 5. Runtime constraint measurement
# ========================================

def measure_constraints(robot, frames, quat_order):

    # Shape: (num_instances, num_bodies, 7)
    pose = robot.data.body_link_pose_w.torch

    if not torch.isfinite(pose).all().item():
        raise RuntimeError("Non-finite body pose")

    body_pos = pose[..., :3]
    body_quat = pose[..., 3:7]

    # Normalize quaternion convention to XYZW.
    if quat_order == "wxyz":
        body_quat = body_quat[..., [1, 2, 3, 0]]

    anchor_errors = []
    axis_errors = []

    for frame in frames:

        i0 = frame["body0_id"]
        i1 = frame["body1_id"]

        p0 = body_pos[:, i0]
        p1 = body_pos[:, i1]

        q0 = body_quat[:, i0]
        q1 = body_quat[:, i1]

        # Local anchor -> world anchor
        anchor0 = p0 + quat_rotate(
            q0, frame["pos0"]
        )

        anchor1 = p1 + quat_rotate(
            q1, frame["pos1"]
        )

        anchor_error = (
            torch.linalg.vector_norm(
                anchor0 - anchor1,
                dim=-1,
            ) * 1000.0
        )

        # Local axis -> world axis
        axis0 = quat_rotate(
            q0, frame["axis0"]
        )

        axis1 = quat_rotate(
            q1, frame["axis1"]
        )

        # atan2 is more accurate than acos
        # for small angular errors.
        cross_norm = torch.linalg.vector_norm(
            torch.cross(axis0, axis1, dim=-1),
            dim=-1,
        )

        dot = (axis0 * axis1).sum(dim=-1)

        axis_error = torch.rad2deg(
            torch.atan2(cross_norm, dot)
        )

        anchor_errors.append(anchor_error)
        axis_errors.append(axis_error)

    return (
        torch.stack(anchor_errors, dim=-1),
        torch.stack(axis_errors, dim=-1),
    )


# ========================================
# 6. Initial pose / quaternion check
# ========================================

def check_initial_pose(robot, frames):

    print("\n=== INITIAL CONSTRAINT CHECK ===")

    candidates = []

    # Check both conventions because Isaac Lab
    # versions differ in quaternion ordering.
    for order in ("xyzw", "wxyz"):

        anchor, axis = measure_constraints(
            robot, frames, order
        )

        max_anchor = anchor.max().item()
        max_axis = axis.max().item()

        print(
            f"Quaternion Order: {order}, "
            f"Anchor Max: {max_anchor:.9f} mm, "
            f"Axis Max: {max_axis:.9f} deg"
        )

        if max_anchor <= 0.01 and max_axis <= 0.1:
            candidates.append(order)

    if len(candidates) != 1:
        raise RuntimeError(
            "Quaternion convention or initial "
            "joint frames could not be validated"
        )

    order = candidates[0]

    print(f"Selected Quaternion Order: {order}")

    return order


# ========================================
# 7. Dynamic constraint test
# ========================================

def run_constraint_test(
    sim,
    robot,
    frames,
    quat_order,
):

    dt = sim.get_physics_dt()
    device = robot.device

    # ========================================
    # 1. Test configuration
    # ========================================

    # (L_J1, R_J1, L_J5, R_J5, duration)
    # Position: degree
    # Velocity: degree/s

    sequence = [
        (0.0,   0.0,    0.0,    0.0,    2.0),
        (-5.0,  -5.0,   360.0,  360.0,  2.0),
        (-10.0, -10.0,  360.0,  360.0,  2.0),
        (-20.0, -20.0, -360.0, -360.0,  2.0),
        (-20.0, -20.0,  360.0, -360.0,  2.0),
        (-10.0, -20.0,  360.0, -360.0,  2.0),
        (-20.0, -10.0, -360.0,  360.0,  2.0),
        (0.0,    0.0,    0.0,    0.0,   2.0),
    ]

    anchor_threshold = 0.5
    axis_threshold = 1.0

    # Provisional steady-state thresholds
    leg_mae_threshold = 1.0
    wheel_mae_threshold = 5.0
    steady_anchor_threshold = 0.1

    # ========================================
    # 2. Resolve target indices
    # ========================================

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
        device=device,
        dtype=torch.long,
    )

    wheel_ids = torch.tensor(
        [
            robot.joint_names.index(name)
            for name in WHEEL_JOINT_NAMES
        ],
        device=device,
        dtype=torch.long,
    )

    # J4 indices in constraint result tensors
    # These are NOT articulation joint IDs.

    j4_ids = [
        i
        for i, frame in enumerate(frames)
        if frame["name"] in ("L_J4", "R_J4")
    ]

    j4_names = [
        frames[i]["name"]
        for i in j4_ids
    ]

    if j4_names != ["L_J4", "R_J4"]:
        raise RuntimeError(
            f"Unexpected J4 order: {j4_names}"
        )

    command = robot.actuators.target_command

    # ========================================
    # 3. Prepare evaluation variables
    # ========================================

    completed_steps = 0
    completed_phases = 0

    max_leg_mae = 0.0
    max_wheel_mae = 0.0

    max_anchor = 0.0
    max_axis = 0.0

    max_j4_anchor = 0.0
    max_j4_axis = 0.0

    max_steady_j4_anchor = 0.0
    max_steady_anchor = 0.0

    total_j4_exceed_steps = torch.zeros(
        (robot.num_instances, 2),
        dtype=torch.long,
        device=device,
    )

    def fmt(tensor):
        return [
            round(x, 6)
            for x in tensor[0].tolist()
        ]

    print("\n=== COMBINED CONTROL TEST ===")
    print(f"Leg Order: {LEG_JOINT_NAMES}")
    print(f"Wheel Order: {WHEEL_JOINT_NAMES}")
    print(f"Constraint Order: {j4_names}")
    print(f"Physics dt: {dt}")

    # ========================================
    # 4. Execute test phases
    # ========================================

    for phase, (
        left_leg,
        right_leg,
        left_wheel,
        right_wheel,
        duration,
    ) in enumerate(sequence, start=1):

        # ------------------------------------
        # 4-1. Create target tensors
        # ------------------------------------

        leg_target_deg = torch.tensor(
            [left_leg, right_leg],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0).repeat(
            robot.num_instances, 1
        )

        wheel_target_deg = torch.tensor(
            [left_wheel, right_wheel],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0).repeat(
            robot.num_instances, 1
        )

        leg_target = torch.deg2rad(
            leg_target_deg
        )

        wheel_target = torch.deg2rad(
            wheel_target_deg
        )

        # ------------------------------------
        # 4-2. Set all drive commands
        # ------------------------------------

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

        # ------------------------------------
        # 4-3. Prepare measurement buffers
        # ------------------------------------

        leg_pos_history = []
        leg_vel_history = []
        wheel_vel_history = []

        anchor_history = []
        axis_history = []

        steps = round(duration / dt)

        print(f"\n--- Phase {phase} ---")
        print(
            f"J1 Target (deg): "
            f"{fmt(leg_target_deg)}"
        )
        print(
            f"J5 Target (deg/s): "
            f"{fmt(wheel_target_deg)}"
        )

        # ------------------------------------
        # 4-4. Physics simulation loop
        # ------------------------------------

        for step in range(steps):

            if not sim.is_running():
                raise RuntimeError(
                    "Simulation stopped unexpectedly"
                )

            robot.write_data_to_sim()

            sim.step()

            robot.update(dt)

            # Read articulation joint states
            joint_pos = robot.data.joint_pos.torch
            joint_vel = robot.data.joint_vel.torch

            if (
                not torch.isfinite(joint_pos).all().item()
                or
                not torch.isfinite(joint_vel).all().item()
            ):
                raise RuntimeError(
                    f"Non-finite joint state: "
                    f"phase={phase}, step={step}"
                )

            leg_pos = torch.rad2deg(
                joint_pos[:, leg_ids]
            )

            leg_vel = torch.rad2deg(
                joint_vel[:, leg_ids]
            )

            wheel_vel = torch.rad2deg(
                joint_vel[:, wheel_ids]
            )

            # Measure all 10 joint constraints
            anchor, axis = measure_constraints(
                robot,
                frames,
                quat_order,
            )

            if (
                not torch.isfinite(anchor).all().item()
                or
                not torch.isfinite(axis).all().item()
            ):
                raise RuntimeError(
                    "Non-finite constraint error"
                )

            # Save measurements from the same step
            leg_pos_history.append(leg_pos.clone())
            leg_vel_history.append(leg_vel.clone())
            wheel_vel_history.append(wheel_vel.clone())

            anchor_history.append(anchor.clone())
            axis_history.append(axis.clone())

            completed_steps += 1

        # ====================================
        # 5. Evaluate phase results
        # ====================================

        completed_phases += 1

        leg_pos_samples = torch.stack(
            leg_pos_history, dim=0
        )

        leg_vel_samples = torch.stack(
            leg_vel_history, dim=0
        )

        wheel_vel_samples = torch.stack(
            wheel_vel_history, dim=0
        )

        anchors = torch.stack(
            anchor_history, dim=0
        )

        axes = torch.stack(
            axis_history, dim=0
        )

        # Last 0.5 seconds
        steady_steps = min(
            steps,
            round(0.5 / dt),
        )

        steady_leg = leg_pos_samples[
            -steady_steps:
        ]

        steady_wheel = wheel_vel_samples[
            -steady_steps:
        ]

        # ------------------------------------
        # 5-1. Leg tracking performance
        # ------------------------------------

        leg_mae = (
            steady_leg - leg_target_deg
        ).abs().mean(dim=0)

        leg_std = steady_leg.std(
            dim=0,
            unbiased=False,
        )

        leg_peak_velocity = (
            leg_vel_samples.abs().amax(dim=0)
        )

        # ------------------------------------
        # 5-2. Wheel tracking performance
        # ------------------------------------

        wheel_mae = (
            steady_wheel - wheel_target_deg
        ).abs().mean(dim=0)

        wheel_std = steady_wheel.std(
            dim=0,
            unbiased=False,
        )

        wheel_peak_velocity = (
            wheel_vel_samples.abs().amax(dim=0)
        )

        # ------------------------------------
        # 5-3. J4 constraint accuracy
        # ------------------------------------

        j4_anchors = anchors[..., j4_ids]
        j4_axes = axes[..., j4_ids]

        j4_peak_anchor = j4_anchors.amax(
            dim=0
        )

        j4_steady_anchor = j4_anchors[
            -steady_steps:
        ].mean(dim=0)

        j4_steady_max = j4_anchors[
            -steady_steps:
        ].amax(dim=0)

        j4_peak_axis = j4_axes.amax(
            dim=0
        )

        # Count samples exceeding 0.5 mm
        exceed_mask = (
            j4_anchors > anchor_threshold
        )

        exceed_steps = exceed_mask.sum(
            dim=0
        )

        exceed_time_ms = (
            exceed_steps * dt * 1000.0
        )

        total_j4_exceed_steps += exceed_steps

        # Time of maximum J4 anchor error
        peak_step = j4_anchors.argmax(
            dim=0
        )

        peak_time_ms = (
            (peak_step + 1) * dt * 1000.0
        )

        # ------------------------------------
        # 5-4. Update overall statistics
        # ------------------------------------

        max_leg_mae = max(
            max_leg_mae,
            leg_mae.max().item(),
        )

        max_wheel_mae = max(
            max_wheel_mae,
            wheel_mae.max().item(),
        )

        max_anchor = max(
            max_anchor,
            anchors.max().item(),
        )

        max_axis = max(
            max_axis,
            axes.max().item(),
        )

        max_j4_anchor = max(
            max_j4_anchor,
            j4_peak_anchor.max().item(),
        )

        max_j4_axis = max(
            max_j4_axis,
            j4_peak_axis.max().item(),
        )

        max_steady_j4_anchor = max(
            max_steady_j4_anchor,
            j4_steady_anchor.max().item(),
        )

        max_steady_anchor = max(
            max_steady_anchor,
            anchors[-steady_steps:].max().item(),
        )

        # ------------------------------------
        # 5-5. Phase summary
        # ------------------------------------

        print("\n[Leg Control]")

        print(
            "Final Position (deg):",
            fmt(leg_pos_samples[-1]),
        )

        print(
            "Steady MAE (deg):",
            fmt(leg_mae),
        )

        print(
            "Steady Position Std (deg):",
            fmt(leg_std),
        )

        print(
            "Peak Velocity (deg/s):",
            fmt(leg_peak_velocity),
        )

        print("\n[Wheel Control]")

        print(
            "Final Velocity (deg/s):",
            fmt(wheel_vel_samples[-1]),
        )

        print(
            "Steady MAE (deg/s):",
            fmt(wheel_mae),
        )

        print(
            "Steady Velocity Std (deg/s):",
            fmt(wheel_std),
        )

        print(
            "Peak Velocity (deg/s):",
            fmt(wheel_peak_velocity),
        )

        print("\n[J4 Constraint]")

        print(
            "Peak Anchor (mm):",
            fmt(j4_peak_anchor),
        )

        print(
            "Steady Mean Anchor (mm):",
            fmt(j4_steady_anchor),
        )

        print(
            "Steady Max Anchor (mm):",
            fmt(j4_steady_max),
        )

        print(
            "Peak Axis (deg):",
            fmt(j4_peak_axis),
        )

        print(
            "Peak Anchor Time (ms):",
            fmt(peak_time_ms),
        )

        print(
            "Threshold Exceed Steps:",
            exceed_steps[0].tolist(),
        )

        print(
            "Threshold Exceed Time (ms):",
            fmt(exceed_time_ms),
        )

    # ========================================
    # 6. Overall validation
    # ========================================

    tracking_passed = (
        max_leg_mae <= leg_mae_threshold
        and
        max_wheel_mae <= wheel_mae_threshold
    )

    peak_constraint_passed = (
        max_anchor <= anchor_threshold
        and
        max_axis <= axis_threshold
    )

    steady_constraint_passed = (
        max_steady_j4_anchor <= steady_anchor_threshold
        and
        max_steady_anchor <= anchor_threshold
        and
        max_axis <= axis_threshold
    )

    expected_steps = sum(
        round(p[-1] / dt)
        for p in sequence
    )

    execution_passed = (
        completed_phases == len(sequence)
        and
        completed_steps == expected_steps
    )

    total_exceed_time_ms = (
        total_j4_exceed_steps * dt * 1000.0
    )

    print("\n=== COMBINED CONTROL SUMMARY ===")

    print(
        f"Completed Phases: "
        f"{completed_phases}/{len(sequence)}"
    )

    print(
        f"Completed Steps: "
        f"{completed_steps}/{expected_steps}"
    )

    print(
        f"Simulation Time (s): "
        f"{completed_steps * dt:.6f}"
    )

    print(
        f"Max Leg Steady MAE (deg): "
        f"{max_leg_mae:.6f}"
    )

    print(
        f"Max Wheel Steady MAE (deg/s): "
        f"{max_wheel_mae:.6f}"
    )

    print(
        f"Max Anchor Error (mm): "
        f"{max_anchor:.6f}"
    )

    print(
        f"Max Axis Error (deg): "
        f"{max_axis:.6f}"
    )

    print(
        f"J4 Max Anchor Error (mm): "
        f"{max_j4_anchor:.6f}"
    )

    print(
        f"J4 Max Axis Error (deg): "
        f"{max_j4_axis:.6f}"
    )

    print(
        f"J4 Max Steady Mean Anchor (mm): "
        f"{max_steady_j4_anchor:.6f}"
    )

    print(
        f"Max Steady Anchor Error (mm): "
        f"{max_steady_anchor:.6f}"
    )

    print(
        "J4 Total Threshold Exceed Steps:",
        total_j4_exceed_steps[0].tolist(),
    )

    print(
        "J4 Total Threshold Exceed Time (ms):",
        fmt(total_exceed_time_ms),
    )

    print(
        f"Tracking Validation: "
        f"{'PASS' if tracking_passed else 'REVIEW'}"
    )

    print(
        f"Peak Constraint Validation: "
        f"{'PASS' if peak_constraint_passed else 'REVIEW'}"
    )

    print(
        f"Steady Constraint Validation: "
        f"{'PASS' if steady_constraint_passed else 'REVIEW'}"
    )

    print(
        f"Execution Validation: "
        f"{'PASS' if execution_passed else 'FAIL'}"
    )

    print("USD Modified: False")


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

        frames = load_joint_frames(robot)

        quat_order = check_initial_pose(
            robot, frames
        )

        run_constraint_test(
            sim,
            robot,
            frames,
            quat_order,
        )


if __name__ == "__main__":
    main()

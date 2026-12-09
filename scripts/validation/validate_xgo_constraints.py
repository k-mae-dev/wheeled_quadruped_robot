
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

    command = robot.actuators.target_command

    # (J1 target deg, J5 L deg/s,
    #  J5 R deg/s, duration s)
    sequence = [
        (0.0,   0.0,    0.0,    2.0),
        (-5.0,  0.0,    0.0,    1.0),
        (-10.0, 0.0,    0.0,    1.0),
        (-20.0, 0.0,    0.0,    1.0),
        (-10.0, 0.0,    0.0,    1.0),
        (0.0,   0.0,    0.0,    1.0),
        (0.0,   360.0,  360.0,  2.0),
        (0.0,  -360.0, -360.0,  2.0),
        (0.0,   360.0, -360.0,  2.0),
        (0.0,   0.0,    0.0,    2.0),
    ]

    anchor_history = []
    axis_history = []

    print("\n=== DYNAMIC CONSTRAINT TEST ===")

    for phase, (
        leg_deg,
        left_vel,
        right_vel,
        duration,
    ) in enumerate(sequence, start=1):

        leg_target = torch.full(
            (robot.num_instances, 2),
            math.radians(leg_deg),
            device=device,
            dtype=torch.float32,
        )

        wheel_target = torch.tensor(
            [
                math.radians(left_vel),
                math.radians(right_vel),
            ],
            device=device,
            dtype=torch.float32,
        ).unsqueeze(0).repeat(
            robot.num_instances, 1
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

        phase_anchor = []
        phase_axis = []

        steps = round(duration / dt)

        for step in range(steps):

            if not sim.is_running():
                raise RuntimeError(
                    "Simulation stopped unexpectedly"
                )

            robot.write_data_to_sim()

            sim.step()

            robot.update(dt)

            anchor, axis = measure_constraints(
                robot, frames, quat_order
            )

            phase_anchor.append(anchor.clone())
            phase_axis.append(axis.clone())

        pa = torch.stack(phase_anchor, dim=0)
        aa = torch.stack(phase_axis, dim=0)

        anchor_history.append(pa)
        axis_history.append(aa)

        # Last 0.5 seconds
        steady_steps = min(
            steps, round(0.5 / dt)
        )

        print(f"\n--- Phase {phase} ---")

        print(
            f"J1 Target (deg): {leg_deg}"
        )

        print(
            f"J5 Target (deg/s): "
            f"[{left_vel}, {right_vel}]"
        )

        for i, frame in enumerate(frames):

            if frame["name"] not in (
                "L_J4", "R_J4"
            ):
                continue

            print(
                f"{frame['name']}: "
                f"Peak Anchor="
                f"{pa[..., i].max().item():.6f} mm, "
                f"Steady Anchor="
                f"{pa[-steady_steps:, ..., i].mean().item():.6f} mm, "
                f"Peak Axis="
                f"{aa[..., i].max().item():.6f} deg, "
                f"Steady Axis="
                f"{aa[-steady_steps:, ..., i].mean().item():.6f} deg"
            )

    # ====================================
    # 8. Overall evaluation
    # ====================================

    anchors = torch.cat(
        anchor_history, dim=0
    )

    axes = torch.cat(
        axis_history, dim=0
    )

    print("\n=== PER-JOINT CONSTRAINT SUMMARY ===")

    for i, frame in enumerate(frames):

        a = anchors[..., i]
        b = axes[..., i]

        print(
            f"{frame['name']}: "
            f"Anchor Max={a.max().item():.6f} mm, "
            f"Mean={a.mean().item():.6f} mm, "
            f"Axis Max={b.max().item():.6f} deg, "
            f"Mean={b.mean().item():.6f} deg, "
            f"Excluded={frame['excluded']}"
        )

    j4_ids = [
        i
        for i, frame in enumerate(frames)
        if frame["name"] in ("L_J4", "R_J4")
    ]

    j4_anchor = anchors[..., j4_ids]
    j4_axis = axes[..., j4_ids]

    max_anchor = anchors.max().item()
    max_axis = axes.max().item()

    max_j4_anchor = j4_anchor.max().item()
    max_j4_axis = j4_axis.max().item()

    print("\n=== CONSTRAINT TEST SUMMARY ===")

    print(f"Completed Phases: {len(sequence)}")
    print(f"Completed Steps: {anchors.shape[0]}")
    print(
        f"Simulation Time (s): "
        f"{anchors.shape[0] * dt:.6f}"
    )

    print(f"Joint Count: {len(frames)}")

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

    # Provisional dynamic review thresholds.
    anchor_threshold = 0.5
    axis_threshold = 1.0

    passed = (
        max_anchor <= anchor_threshold
        and max_axis <= axis_threshold
    )

    print(
        f"Constraint Validation: "
        f"{'PASS' if passed else 'REVIEW'}"
    )

    print("Execution Validation: PASS")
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

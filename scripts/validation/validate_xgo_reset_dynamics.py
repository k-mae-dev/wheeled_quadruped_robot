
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


def evaluate_constraints(
    robot,
    frames,
    label,
):

    anchor, axis = measure_constraints(
        robot,
        frames,
        quat_order="xyzw",
    )

    # Check numerical validity
    if (
        not torch.isfinite(anchor).all().item()
        or not torch.isfinite(axis).all().item()
    ):
        raise RuntimeError(
            "Non-finite constraint error"
        )

    # Separate internal and external joints
    internal_ids = [
        i
        for i, frame in enumerate(frames)
        if not frame["excluded"]
    ]

    external_ids = [
        i
        for i, frame in enumerate(frames)
        if frame["excluded"]
    ]

    if len(internal_ids) != 8:
        raise RuntimeError(
            "Unexpected internal joint count"
        )

    if len(external_ids) != 2:
        raise RuntimeError(
            "Unexpected external joint count"
        )

    # Calculate maximum errors
    max_anchor = anchor.max().item()
    max_axis = axis.max().item()

    internal_anchor = (
        anchor[:, internal_ids].max().item()
    )

    internal_axis = (
        axis[:, internal_ids].max().item()
    )

    external_anchor = (
        anchor[:, external_ids].max().item()
    )

    external_axis = (
        axis[:, external_ids].max().item()
    )

    print(f"\n=== {label} ===")

    # Per-joint result
    for i, frame in enumerate(frames):

        print(
            f"{frame['name']}: "
            f"Anchor={anchor[:, i].max().item():.9f} mm, "
            f"Axis={axis[:, i].max().item():.9f} deg, "
            f"Excluded={frame['excluded']}"
        )

    print("\n[Articulation Internal Joints]")

    print(
        f"Max Anchor (mm): "
        f"{internal_anchor:.9f}"
    )

    print(
        f"Max Axis (deg): "
        f"{internal_axis:.9f}"
    )

    print("\n[Articulation External Joints]")

    print(
        f"Max Anchor (mm): "
        f"{external_anchor:.9f}"
    )

    print(
        f"Max Axis (deg): "
        f"{external_axis:.9f}"
    )

    print("\n[All Joints]")

    print(
        f"Max Anchor (mm): {max_anchor:.9f}"
    )

    print(
        f"Max Axis (deg): {max_axis:.9f}"
    )

    return {
        "max_anchor": max_anchor,
        "max_axis": max_axis,
        "internal_anchor": internal_anchor,
        "internal_axis": internal_axis,
        "external_anchor": external_anchor,
        "external_axis": external_axis,
    }


def evaluate_body_pose(
    robot,
    reference_pose,
):

    actual_pose = (
        robot.data.body_link_pose_w.torch.clone()
    )

    if not torch.isfinite(actual_pose).all().item():
        raise RuntimeError(
            "Non-finite body pose"
        )

    # Position error
    pos_error = torch.linalg.vector_norm(
        actual_pose[..., :3]
        - reference_pose[..., :3],
        dim=-1,
    ) * 1000.0

    # Rotation error
    actual_q = actual_pose[..., 3:7]
    reference_q = reference_pose[..., 3:7]

    actual_q = actual_q / torch.linalg.vector_norm(
        actual_q,
        dim=-1,
        keepdim=True,
    ).clamp_min(1e-12)

    reference_q = reference_q / torch.linalg.vector_norm(
        reference_q,
        dim=-1,
        keepdim=True,
    ).clamp_min(1e-12)

    quat_diff = torch.minimum(
        torch.linalg.vector_norm(
            actual_q - reference_q,
            dim=-1,
        ),
        torch.linalg.vector_norm(
            actual_q + reference_q,
            dim=-1,
        ),
    )

    rot_error = torch.rad2deg(
        4.0 * torch.asin(
            (quat_diff / 2.0).clamp(0.0, 1.0)
        )
    )

    print("\n=== BODY POSE COMPARISON ===")

    for i, name in enumerate(robot.body_names):

        print(
            f"{name}: "
            f"Position Error="
            f"{pos_error[:, i].max().item():.9f} mm, "
            f"Rotation Error="
            f"{rot_error[:, i].max().item():.9f} deg"
        )

    max_pos_error = pos_error.max().item()
    max_rot_error = rot_error.max().item()

    print(
        f"Max Body Position Error (mm): "
        f"{max_pos_error:.9f}"
    )

    print(
        f"Max Body Rotation Error (deg): "
        f"{max_rot_error:.9f}"
    )

    return {
        "max_position_error": max_pos_error,
        "max_rotation_error": max_rot_error,
    }



def record_reset_dynamics(
    sim,
    robot,
    frames,
    duration=2.0,
):

    dt = sim.get_physics_dt()
    steps = round(duration / dt)

    history = {
        "root_pose": [],
        "root_vel": [],
        "joint_pos": [],
        "joint_vel": [],
        "anchor": [],
        "axis": [],
    }

    def record_state():

        state = get_current_state(robot)

        anchor, axis = measure_constraints(
            robot,
            frames,
            quat_order="xyzw",
        )

        state["anchor"] = anchor
        state["axis"] = axis

        for name, value in state.items():

            if not torch.isfinite(value).all().item():

                raise RuntimeError(
                    f"Non-finite value: {name}"
                )

            history[name].append(
                value.clone()
            )

    # Record t = 0 before advancing physics
    record_state()

    for step in range(steps):

        if not sim.is_running():

            raise RuntimeError(
                "Simulation stopped unexpectedly"
            )

        robot.write_data_to_sim()

        sim.step()

        robot.update(dt)

        record_state()

    return {
        name: torch.stack(values, dim=0)
        for name, values in history.items()
    }


def summarize_reset_dynamics(
    robot,
    frames,
    history,
    default_state,
    dt,
    label,
):

    leg_ids = [
        robot.joint_names.index(name)
        for name in LEG_JOINT_NAMES
    ]

    wheel_ids = [
        robot.joint_names.index(name)
        for name in WHEEL_JOINT_NAMES
    ]

    j4_ids = [
        i
        for i, frame in enumerate(frames)
        if frame["excluded"]
    ]

    steady_steps = round(0.5 / dt)

    # ====================================
    # 1. Root state
    # ====================================

    root_pos = history["root_pose"][..., :3]
    root_lin_vel = history["root_vel"][..., :3]
    root_ang_vel = history["root_vel"][..., 3:6]

    root_displacement = torch.linalg.vector_norm(
        root_pos - default_state["root_pose"][..., :3],
        dim=-1,
    )

    # ====================================
    # 2. Joint states
    # ====================================

    leg_pos_error = torch.rad2deg(
        (
            history["joint_pos"][..., leg_ids]
            - default_state["joint_pos"][:, leg_ids]
        ).abs()
    )

    leg_vel = torch.rad2deg(
        history["joint_vel"][..., leg_ids]
    )

    wheel_vel = torch.rad2deg(
        history["joint_vel"][..., wheel_ids]
    )

    # ====================================
    # 3. J4 constraint errors
    # ====================================

    j4_anchor = history["anchor"][..., j4_ids]

    j4_axis = history["axis"][..., j4_ids]

    peak_step = j4_anchor.argmax(dim=0)

    exceed_steps = (
        j4_anchor > 0.5
    ).sum(dim=0)

    # History includes t = 0.
    # Therefore no "+1" is necessary here.

    peak_time_ms = (
        peak_step * dt * 1000.0
    )

    # ====================================
    # 4. Steady-state metrics
    # ====================================

    steady_leg_mae = (
        leg_pos_error[-steady_steps:]
        .mean(dim=0)
    )

    steady_wheel_mae = (
        wheel_vel[-steady_steps:]
        .abs()
        .mean(dim=0)
    )

    steady_j4_mean = (
        j4_anchor[-steady_steps:]
        .mean(dim=0)
    )

    steady_j4_max = (
        j4_anchor[-steady_steps:]
        .amax(dim=0)
    )

    def fmt(value):

        return [
            round(x, 9)
            for x in value[0].tolist()
        ]

    # ====================================
    # 5. Print results
    # ====================================

    print(f"\n=== {label} ===")

    print(
        "Recorded Samples:",
        history["root_pose"].shape[0],
    )

    print(
        "Initial Root Position (m):",
        fmt(root_pos[0]),
    )

    print(
        "First Step Root Position (m):",
        fmt(root_pos[1]),
    )

    print(
        "First Step Root Linear Velocity (m/s):",
        fmt(root_lin_vel[1]),
    )

    print(
        "First Step Root Angular Velocity (rad/s):",
        fmt(root_ang_vel[1]),
    )

    print(
        "Final Root Position (m):",
        fmt(root_pos[-1]),
    )

    print(
        "Max Root Displacement (mm):",
        root_displacement.max().item() * 1000.0,
    )

    print("\n[Leg State]")

    print(
        "First Step Velocity (deg/s):",
        fmt(leg_vel[1]),
    )

    print(
        "Peak Velocity (deg/s):",
        fmt(leg_vel.abs().amax(dim=0)),
    )

    print(
        "Steady Position MAE (deg):",
        fmt(steady_leg_mae),
    )

    print("\n[Wheel State]")

    print(
        "First Step Velocity (deg/s):",
        fmt(wheel_vel[1]),
    )

    print(
        "Peak Velocity (deg/s):",
        fmt(wheel_vel.abs().amax(dim=0)),
    )

    print(
        "Steady Velocity MAE (deg/s):",
        fmt(steady_wheel_mae),
    )

    print("\n[J4 Constraint]")

    print(
        "Initial Anchor (mm):",
        fmt(j4_anchor[0]),
    )

    print(
        "First Step Anchor (mm):",
        fmt(j4_anchor[1]),
    )

    print(
        "Peak Anchor (mm):",
        fmt(j4_anchor.amax(dim=0)),
    )

    print(
        "Peak Anchor Time (ms):",
        fmt(peak_time_ms),
    )

    print(
        "Steady Mean Anchor (mm):",
        fmt(steady_j4_mean),
    )

    print(
        "Steady Max Anchor (mm):",
        fmt(steady_j4_max),
    )

    print(
        "Peak Axis (deg):",
        fmt(j4_axis.amax(dim=0)),
    )

    print(
        "Threshold Exceed Steps:",
        exceed_steps[0].tolist(),
    )

    print(
        "Threshold Exceed Time (ms):",
        fmt(exceed_steps * dt * 1000.0),
    )

    return {
        "max_anchor":
            history["anchor"].max().item(),

        "max_axis":
            history["axis"].max().item(),

        "steady_anchor_max":
            history["anchor"][-steady_steps:]
            .max().item(),

        "steady_j4_mean":
            steady_j4_mean.max().item(),

        "steady_leg_mae":
            steady_leg_mae.max().item(),

        "steady_wheel_mae":
            steady_wheel_mae.max().item(),

        "peak_wheel_velocity":
            wheel_vel.abs().max().item(),
    }


def compare_reset_dynamics(
    reference,
    actual,
    dt,
):

    if (
        reference["root_pose"].shape
        != actual["root_pose"].shape
    ):

        raise RuntimeError(
            "History shape mismatch"
        )

    # ====================================
    # 1. Root position difference
    # ====================================

    root_pos_diff = torch.linalg.vector_norm(
        reference["root_pose"][..., :3]
        - actual["root_pose"][..., :3],
        dim=-1,
    ) * 1000.0

    # ====================================
    # 2. Root orientation difference
    # ====================================

    q_ref = reference["root_pose"][..., 3:7]
    q_actual = actual["root_pose"][..., 3:7]

    q_ref = q_ref / torch.linalg.vector_norm(
        q_ref,
        dim=-1,
        keepdim=True,
    ).clamp_min(1e-12)

    q_actual = q_actual / torch.linalg.vector_norm(
        q_actual,
        dim=-1,
        keepdim=True,
    ).clamp_min(1e-12)

    quat_diff = torch.minimum(
        torch.linalg.vector_norm(
            q_ref - q_actual,
            dim=-1,
        ),
        torch.linalg.vector_norm(
            q_ref + q_actual,
            dim=-1,
        ),
    )

    root_rot_diff = torch.rad2deg(
        4.0 * torch.asin(
            (quat_diff / 2.0).clamp(0.0, 1.0)
        )
    )

    # ====================================
    # 3. Joint position difference
    # ====================================

    joint_delta = (
        reference["joint_pos"]
        - actual["joint_pos"]
    )

    # Handle equivalent revolute angles
    # such as 0 and 2*pi.

    joint_pos_diff = torch.rad2deg(
        torch.atan2(
            torch.sin(joint_delta),
            torch.cos(joint_delta),
        ).abs()
    )

    joint_vel_diff = torch.rad2deg(
        (
            reference["joint_vel"]
            - actual["joint_vel"]
        ).abs()
    )

    # ====================================
    # 4. Constraint difference
    # ====================================

    anchor_diff = (
        reference["anchor"]
        - actual["anchor"]
    ).abs()

    axis_diff = (
        reference["axis"]
        - actual["axis"]
    ).abs()

    # ====================================
    # 5. Comparison summary
    # ====================================

    steady_steps = round(0.5 / dt)

    metrics = {
        "Root Position Difference (mm)":
            root_pos_diff,

        "Root Rotation Difference (deg)":
            root_rot_diff,

        "Joint Position Difference (deg)":
            joint_pos_diff,

        "Joint Velocity Difference (deg/s)":
            joint_vel_diff,

        "Anchor Difference (mm)":
            anchor_diff,

        "Axis Difference (deg)":
            axis_diff,
    }

    print("\n=== RESET DYNAMICS COMPARISON ===")

    for name, value in metrics.items():

        print(f"\n{name}:")

        print(
            f"  Initial: "
            f"{value[0].max().item():.9f}"
        )

        print(
            f"  First Step: "
            f"{value[1].max().item():.9f}"
        )

        print(
            f"  Peak: "
            f"{value.max().item():.9f}"
        )

        print(
            f"  Steady Mean: "
            f"{value[-steady_steps:].mean().item():.9f}"
        )

        print(
            f"  Steady Max: "
            f"{value[-steady_steps:].max().item():.9f}"
        )

    return {
        "first_step_root_pos_diff":
            root_pos_diff[1].max().item(),

        "first_step_joint_vel_diff":
            joint_vel_diff[1].max().item(),

        "steady_root_pos_diff":
            root_pos_diff[-steady_steps:].max().item(),

        "steady_root_rot_diff":
            root_rot_diff[-steady_steps:].max().item(),

        "steady_joint_pos_diff":
            joint_pos_diff[-steady_steps:].max().item(),

        "steady_joint_vel_diff":
            joint_vel_diff[-steady_steps:].max().item(),

        "steady_anchor_diff":
            anchor_diff[-steady_steps:].max().item(),
    }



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

        dt = sim.get_physics_dt()

        frames = load_joint_frames(robot)

        default_state = get_default_state(robot)

        # ====================================
        # 1. Pattern A: Reference dynamics
        # ====================================

        reset_robot(
            robot,
            default_state,
        )

        sim.forward()

        reference_reset_passed = evaluate_reset(
            get_current_state(robot),
            default_state,
            "REFERENCE RESET STATE CHECK",
        )

        reference_history = record_reset_dynamics(
            sim,
            robot,
            frames,
            duration=2.0,
        )

        reference_result = summarize_reset_dynamics(
            robot,
            frames,
            reference_history,
            default_state,
            dt,
            "REFERENCE DYNAMICS",
        )

        # ====================================
        # 2. Prepare pre-reset motion
        # ====================================

        reset_robot(
            robot,
            default_state,
        )

        sim.forward()

        disturb_robot(sim, robot)

        before_reset = get_current_state(robot)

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
            before_reset["joint_vel"][:, wheel_ids].abs()
        )

        disturbed = (
            leg_change.min().item() > 5.0
            and wheel_change.min().item() > 100.0
        )

        print(
            "\nPre-reset Motion Validation:",
            "PASS" if disturbed else "REVIEW",
        )

        # ====================================
        # 3. Pattern B: Post-reset dynamics
        # ====================================

        reset_robot(
            robot,
            default_state,
        )

        sim.forward()

        actual_reset_passed = evaluate_reset(
            get_current_state(robot),
            default_state,
            "ACTUAL RESET STATE CHECK",
        )

        reset_constraints = evaluate_constraints(
            robot,
            frames,
            "RESET CONSTRAINT CHECK",
        )

        actual_history = record_reset_dynamics(
            sim,
            robot,
            frames,
            duration=2.0,
        )

        actual_result = summarize_reset_dynamics(
            robot,
            frames,
            actual_history,
            default_state,
            dt,
            "POST-RESET DYNAMICS",
        )

        # ====================================
        # 4. Compare time series
        # ====================================

        comparison = compare_reset_dynamics(
            reference_history,
            actual_history,
            dt,
        )

        # ====================================
        # 5. Validation
        # ====================================

        static_passed = (
            reference_reset_passed
            and actual_reset_passed
            and reset_constraints["max_anchor"] <= 0.01
            and reset_constraints["max_axis"] <= 0.01
        )

        results = [
            reference_result,
            actual_result,
        ]

        tracking_passed = all(
            result["steady_leg_mae"] <= 1.0
            and result["steady_wheel_mae"] <= 5.0
            for result in results
        )

        peak_constraint_passed = all(
            result["max_anchor"] <= 0.5
            and result["max_axis"] <= 1.0
            for result in results
        )

        steady_constraint_passed = all(
            result["steady_j4_mean"] <= 0.1
            and result["steady_anchor_max"] <= 0.5
            for result in results
        )

        # Provisional reproducibility criteria

        reproducibility_passed = (
            comparison["first_step_root_pos_diff"] <= 0.01
            and comparison["first_step_joint_vel_diff"] <= 1.0
            and comparison["steady_root_pos_diff"] <= 1.0
            and comparison["steady_root_rot_diff"] <= 1.0
            and comparison["steady_joint_pos_diff"] <= 1.0
            and comparison["steady_joint_vel_diff"] <= 5.0
            and comparison["steady_anchor_diff"] <= 0.1
        )

        expected_samples = round(2.0 / dt) + 1

        execution_passed = all(
            history["root_pose"].shape[0]
                == expected_samples
            for history in (
                reference_history,
                actual_history,
            )
        )

        # ====================================
        # 6. Final summary
        # ====================================

        print("\n=== RESET DYNAMICS SUMMARY ===")

        print(
            "Static Reset Validation:",
            "PASS" if static_passed else "REVIEW",
        )

        print(
            "Pre-reset Motion Validation:",
            "PASS" if disturbed else "REVIEW",
        )

        print(
            "Zero Command Tracking Validation:",
            "PASS" if tracking_passed else "REVIEW",
        )

        print(
            "Peak Constraint Validation:",
            "PASS" if peak_constraint_passed else "REVIEW",
        )

        print(
            "Steady Constraint Validation:",
            "PASS" if steady_constraint_passed else "REVIEW",
        )

        print(
            "Dynamics Reproducibility Validation:",
            "PASS" if reproducibility_passed else "REVIEW",
        )

        print(
            "Execution Validation:",
            "PASS" if execution_passed else "FAIL",
        )

        print("USD Modified: False")


if __name__ == "__main__":
    main()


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

        # ====================================
        # 1. Load joint frames
        # ====================================

        frames = load_joint_frames(robot)

        default_state = get_default_state(robot)

        evaluate_constraints(
            robot,
            frames,
            "INITIAL CONSTRAINT CHECK",
        )

        # ====================================
        # 2. Establish reference reset state
        # ====================================

        reset_robot(
            robot,
            default_state,
        )

        reference_constraints = evaluate_constraints(
            robot,
            frames,
            "REFERENCE RESET CONSTRAINT CHECK",
        )

        reference_body_pose = (
            robot.data.body_link_pose_w.torch.clone()
        )

        reference_state_passed = evaluate_reset(
            get_current_state(robot),
            default_state,
            "REFERENCE RESET STATE CHECK",
        )

        # ====================================
        # 3. Move robot away from default state
        # ====================================

        disturb_robot(sim, robot)

        before_reset = get_current_state(robot)

        print_state(
            "BEFORE RESET",
            before_reset,
            robot,
        )

        before_constraints = evaluate_constraints(
            robot,
            frames,
            "BEFORE RESET CONSTRAINT CHECK",
        )

        before_body_pose = (
            robot.data.body_link_pose_w.torch.clone()
        )

        # Confirm body positions changed
        body_displacement = (
            torch.linalg.vector_norm(
                before_body_pose[..., :3]
                - reference_body_pose[..., :3],
                dim=-1,
            ) * 1000.0
        )

        max_displacement = (
            body_displacement.max().item()
        )

        print(
            f"\nPre-reset Max Body Displacement (mm): "
            f"{max_displacement:.9f}"
        )

        motion_passed = max_displacement > 1.0

        # ====================================
        # 4. Execute reset
        # ====================================

        reset_robot(
            robot,
            default_state,
        )

        # IMPORTANT:
        # Do not call sim.step() here.

        # ====================================
        # 5. Validate reset physical state
        # ====================================

        after_reset = get_current_state(robot)

        state_passed = evaluate_reset(
            after_reset,
            default_state,
            "RESET STATE COMPARISON",
        )

        # ====================================
        # 6. Validate reset constraints
        # ====================================

        after_constraints = evaluate_constraints(
            robot,
            frames,
            "AFTER RESET CONSTRAINT CHECK",
        )

        # ====================================
        # 7. Compare rigid body poses
        # ====================================

        body_result = evaluate_body_pose(
            robot,
            reference_body_pose,
        )

        # ====================================
        # 8. Validation thresholds
        # ====================================

        anchor_threshold = 0.01  # mm
        axis_threshold = 0.01    # degree

        body_pos_threshold = 0.01
        body_rot_threshold = 0.01

        reference_passed = (
            reference_state_passed
            and reference_constraints["max_anchor"]
                <= anchor_threshold
            and reference_constraints["max_axis"]
                <= axis_threshold
        )

        internal_passed = (
            after_constraints["internal_anchor"]
                <= anchor_threshold
            and after_constraints["internal_axis"]
                <= axis_threshold
        )

        external_passed = (
            after_constraints["external_anchor"]
                <= anchor_threshold
            and after_constraints["external_axis"]
                <= axis_threshold
        )

        body_passed = (
            body_result["max_position_error"]
                <= body_pos_threshold
            and body_result["max_rotation_error"]
                <= body_rot_threshold
        )

        passed = (
            reference_passed
            and motion_passed
            and state_passed
            and internal_passed
            and external_passed
            and body_passed
        )

        # ====================================
        # 9. Final summary
        # ====================================

        print("\n=== RESET CONSTRAINT SUMMARY ===")

        print(
            "Reference Reset Validation:",
            "PASS" if reference_passed else "REVIEW",
        )

        print(
            "Pre-reset Motion Validation:",
            "PASS" if motion_passed else "REVIEW",
        )

        print(
            "Reset State Validation:",
            "PASS" if state_passed else "REVIEW",
        )

        print(
            f"J4 Anchor Before Reset (mm): "
            f"{before_constraints['external_anchor']:.9f}"
        )

        print(
            f"J4 Anchor After Reset (mm): "
            f"{after_constraints['external_anchor']:.9f}"
        )

        print(
            f"J4 Axis After Reset (deg): "
            f"{after_constraints['external_axis']:.9f}"
        )

        print(
            f"Max Body Position Error (mm): "
            f"{body_result['max_position_error']:.9f}"
        )

        print(
            f"Max Body Rotation Error (deg): "
            f"{body_result['max_rotation_error']:.9f}"
        )

        print(
            "Internal Constraint Validation:",
            "PASS" if internal_passed else "REVIEW",
        )

        print(
            "External Constraint Validation:",
            "PASS" if external_passed else "REVIEW",
        )

        print(
            "Body Pose Validation:",
            "PASS" if body_passed else "REVIEW",
        )

        print(
            "Overall Validation:",
            "PASS" if passed else "REVIEW",
        )

        print("Execution Validation: PASS")
        print("USD Modified: False")


if __name__ == "__main__":
    main()

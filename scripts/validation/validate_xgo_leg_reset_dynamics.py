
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
from wheeled_quadruped.utils.xgo_leg_kinematics import (
    FourBarLegKinematics,
)
from wheeled_quadruped.utils.xgo_collider_geometry import (
    load_collider_geometry,
    measure_collider_min_z,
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


def apply_random_motion(
    sim,
    robot,
    generator,
    duration=1.0,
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

    # Generate random targets on CPU
    # for reproducible test sequences.

    leg_target_deg = (
        -20.0
        + 20.0 * torch.rand(
            (robot.num_instances, 2),
            generator=generator,
        )
    ).to(device)

    wheel_target_deg = (
        -360.0
        + 720.0 * torch.rand(
            (robot.num_instances, 2),
            generator=generator,
        )
    ).to(device)

    leg_target = torch.deg2rad(
        leg_target_deg
    )

    wheel_target = torch.deg2rad(
        wheel_target_deg
    )

    command = robot.actuators.target_command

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

    steps = round(duration / dt)

    for step in range(steps):

        if not sim.is_running():
            raise RuntimeError(
                "Simulation stopped unexpectedly"
            )

        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)

        joint_pos = robot.data.joint_pos.torch
        joint_vel = robot.data.joint_vel.torch

        if (
            not torch.isfinite(joint_pos).all().item()
            or
            not torch.isfinite(joint_vel).all().item()
        ):
            raise RuntimeError(
                f"Non-finite state during motion: "
                f"step={step}"
            )

    return {
        "leg_target_deg": leg_target_deg,
        "wheel_target_deg": wheel_target_deg,
    }


def quaternion_error_deg(q1, q2):

    norm1 = torch.linalg.vector_norm(
        q1,
        dim=-1,
        keepdim=True,
    )

    norm2 = torch.linalg.vector_norm(
        q2,
        dim=-1,
        keepdim=True,
    )

    if (
        (norm1 < 1e-12).any().item()
        or
        (norm2 < 1e-12).any().item()
    ):
        raise RuntimeError(
            "Invalid zero-length quaternion"
        )

    q1 = q1 / norm1
    q2 = q2 / norm2

    distance = torch.minimum(
        torch.linalg.vector_norm(
            q1 - q2,
            dim=-1,
        ),
        torch.linalg.vector_norm(
            q1 + q2,
            dim=-1,
        ),
    )

    return torch.rad2deg(
        4.0 * torch.asin(
            (distance / 2.0).clamp(0.0, 1.0)
        )
    )


def measure_static_reset(
    robot,
    frames,
    default_state,
    reference_body_pose,
):

    state = get_current_state(robot)

    body_pose = (
        robot.data.body_link_pose_w.torch.clone()
    )

    anchor, axis = measure_constraints(
        robot,
        frames,
        quat_order="xyzw",
    )

    for value in (
        *state.values(),
        body_pose,
        anchor,
        axis,
    ):

        if not torch.isfinite(value).all().item():
            raise RuntimeError(
                "Non-finite reset state"
            )

    root_pos_error = torch.linalg.vector_norm(
        state["root_pose"][..., :3]
        - default_state["root_pose"][..., :3],
        dim=-1,
    )

    root_rot_error = quaternion_error_deg(
        state["root_pose"][..., 3:7],
        default_state["root_pose"][..., 3:7],
    )

    root_lin_vel_error = (
        torch.linalg.vector_norm(
            state["root_vel"][..., :3]
            - default_state["root_vel"][..., :3],
            dim=-1,
        )
    )

    root_ang_vel_error = (
        torch.linalg.vector_norm(
            state["root_vel"][..., 3:6]
            - default_state["root_vel"][..., 3:6],
            dim=-1,
        )
    )

    joint_pos_error = torch.rad2deg(
        (
            state["joint_pos"]
            - default_state["joint_pos"]
        ).abs()
    )

    joint_vel_error = torch.rad2deg(
        (
            state["joint_vel"]
            - default_state["joint_vel"]
        ).abs()
    )

    body_pos_error = torch.linalg.vector_norm(
        body_pose[..., :3]
        - reference_body_pose[..., :3],
        dim=-1,
    )

    body_rot_error = quaternion_error_deg(
        body_pose[..., 3:7],
        reference_body_pose[..., 3:7],
    )

    return {
        "root_pos_mm":
            root_pos_error.max().item() * 1000.0,

        "root_rot_deg":
            root_rot_error.max().item(),

        "root_lin_vel":
            root_lin_vel_error.max().item(),

        "root_ang_vel":
            root_ang_vel_error.max().item(),

        "joint_pos_deg":
            joint_pos_error.max().item(),

        "joint_vel_deg_s":
            joint_vel_error.max().item(),

        "body_pos_mm":
            body_pos_error.max().item() * 1000.0,

        "body_rot_deg":
            body_rot_error.max().item(),

        "anchor_mm":
            anchor.max().item(),

        "axis_deg":
            axis.max().item(),
    }


def measure_dynamic_reset(
    reference,
    actual,
):

    for name in reference:

        if reference[name].shape != actual[name].shape:

            raise RuntimeError(
                f"History shape mismatch: {name}"
            )

    root_pos_diff = torch.linalg.vector_norm(
        reference["root_pose"][..., :3]
        - actual["root_pose"][..., :3],
        dim=-1,
    )

    root_rot_diff = quaternion_error_deg(
        reference["root_pose"][..., 3:7],
        actual["root_pose"][..., 3:7],
    )

    root_lin_vel_diff = (
        torch.linalg.vector_norm(
            reference["root_vel"][..., :3]
            - actual["root_vel"][..., :3],
            dim=-1,
        )
    )

    root_ang_vel_diff = (
        torch.linalg.vector_norm(
            reference["root_vel"][..., 3:6]
            - actual["root_vel"][..., 3:6],
            dim=-1,
        )
    )

    joint_delta = (
        reference["joint_pos"]
        - actual["joint_pos"]
    )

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

    anchor_diff = (
        reference["anchor"]
        - actual["anchor"]
    ).abs()

    axis_diff = (
        reference["axis"]
        - actual["axis"]
    ).abs()

    return {
        "root_pos_mm":
            root_pos_diff.max().item() * 1000.0,

        "root_rot_deg":
            root_rot_diff.max().item(),

        "root_lin_vel":
            root_lin_vel_diff.max().item(),

        "root_ang_vel":
            root_ang_vel_diff.max().item(),

        "joint_pos_deg":
            joint_pos_diff.max().item(),

        "joint_vel_deg_s":
            joint_vel_diff.max().item(),

        "anchor_mm":
            anchor_diff.max().item(),

        "axis_deg":
            axis_diff.max().item(),
    }


def sample_uniform(
    shape,
    low,
    high,
    generator,
    device,
):

    values = torch.rand(
        shape,
        generator=generator,
        device="cpu",
    )

    values = low + (high - low) * values

    return values.to(device)


def euler_xyz_to_quat_xyzw(
    roll,
    pitch,
    yaw,
):

    cr = torch.cos(roll * 0.5)
    sr = torch.sin(roll * 0.5)

    cp = torch.cos(pitch * 0.5)
    sp = torch.sin(pitch * 0.5)

    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)

    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy

    quat = torch.stack(
        [qx, qy, qz, qw],
        dim=-1,
    )

    return quat / torch.linalg.vector_norm(
        quat,
        dim=-1,
        keepdim=True,
    ).clamp_min(1e-12)


def generate_randomized_state(
    robot,
    default_state,
    generator,
    pattern,
):

    device = robot.device
    n = robot.num_instances

    # Never modify the original default state.
    state = {
        name: value.clone()
        for name, value in default_state.items()
    }

    def uniform(shape, low, high):

        return sample_uniform(
            shape,
            low,
            high,
            generator,
            device,
        )

    # ====================================
    # 1. Set a safe initial height
    # ====================================

    state["root_pose"][:, 2] = 0.15

    # ====================================
    # 2. Root position
    # ====================================

    if pattern in ("A", "ALL"):

        state["root_pose"][:, :2] += uniform(
            (n, 2),
            -0.1,
            0.1,
        )

        state["root_pose"][:, 2] = uniform(
            (n,),
            0.15,
            0.17,
        )

    # ====================================
    # 3. Root orientation
    # ====================================

    if pattern in ("B", "ALL"):

        roll = torch.deg2rad(
            uniform((n,), -10.0, 10.0)
        )

        pitch = torch.deg2rad(
            uniform((n,), -15.0, 15.0)
        )

        yaw = torch.deg2rad(
            uniform((n,), -180.0, 180.0)
        )

        state["root_pose"][:, 3:7] = (
            euler_xyz_to_quat_xyzw(
                roll,
                pitch,
                yaw,
            )
        )

    # ====================================
    # 4. Root velocity
    # ====================================

    if pattern in ("C", "ALL"):

        state["root_vel"][:, :2] = uniform(
            (n, 2),
            -0.1,
            0.1,
        )

        state["root_vel"][:, 2] = uniform(
            (n,),
            -0.05,
            0.05,
        )

        state["root_vel"][:, 3:6] = uniform(
            (n, 3),
            -0.5,
            0.5,
        )

    # ====================================
    # 5. Wheel position and velocity
    # ====================================

    if pattern in ("D", "ALL"):

        wheel_ids = [
            robot.joint_names.index(name)
            for name in WHEEL_JOINT_NAMES
        ]

        state["joint_pos"][:, wheel_ids] = (
            torch.deg2rad(
                uniform(
                    (n, 2),
                    -180.0,
                    180.0,
                )
            )
        )

        state["joint_vel"][:, wheel_ids] = (
            torch.deg2rad(
                uniform(
                    (n, 2),
                    -180.0,
                    180.0,
                )
            )
        )

    return state


def reset_target_commands(
    robot,
    default_state,
):

    env_ids = torch.arange(
        robot.num_instances,
        device=robot.device,
        dtype=torch.long,
    )

    command = robot.actuators.target_command

    command.set_position_index(
        value=default_state["joint_pos"],
        env_ids=env_ids,
    )

    command.set_velocity_index(
        value=torch.zeros_like(
            default_state["joint_vel"]
        ),
        env_ids=env_ids,
    )

    command.set_effort_index(
        value=torch.zeros_like(
            default_state["joint_pos"]
        ),
        env_ids=env_ids,
    )

    robot.write_data_to_sim()


def build_leg_kinematics(
    robot,
    frames,
    side,
):

    pose = (
        robot.data.body_link_pose_w
        .torch.clone()
        .to(dtype=torch.float64)
    )

    frame_map = {
        frame["name"]: frame
        for frame in frames
    }

    anchors = []

    expected_axis = torch.tensor(
        [0.0, 1.0, 0.0],
        device=pose.device,
        dtype=pose.dtype,
    )

    print(f"\n=== {side} LEG GEOMETRY ===")

    for number in range(1, 5):

        name = f"{side}_J{number}"
        frame = frame_map[name]

        i0 = frame["body0_id"]
        i1 = frame["body1_id"]

        p0 = pose[0, i0, :3]
        p1 = pose[0, i1, :3]

        q0 = pose[0, i0, 3:7]
        q1 = pose[0, i1, 3:7]

        pos0 = frame["pos0"].to(pose)
        pos1 = frame["pos1"].to(pose)

        axis0 = frame["axis0"].to(pose)
        axis1 = frame["axis1"].to(pose)

        anchor0 = p0 + quat_rotate(
            q0, pos0
        )

        anchor1 = p1 + quat_rotate(
            q1, pos1
        )

        world_axis0 = quat_rotate(
            q0, axis0
        )

        world_axis1 = quat_rotate(
            q1, axis1
        )

        world_axis0 = (
            world_axis0
            / torch.linalg.vector_norm(world_axis0)
        )

        world_axis1 = (
            world_axis1
            / torch.linalg.vector_norm(world_axis1)
        )

        # Verify the reference geometry.
        anchor_error = (
            torch.linalg.vector_norm(
                anchor0 - anchor1
            ).item() * 1000.0
        )

        if anchor_error > 0.01:

            raise RuntimeError(
                f"{name}: Invalid reference anchor"
            )

        # Both joint axes must point along +Y.
        for world_axis in (
            world_axis0,
            world_axis1,
        ):

            if not torch.allclose(
                world_axis,
                expected_axis,
                atol=1e-5,
                rtol=0.0,
            ):

                raise RuntimeError(
                    f"{name}: Unexpected joint axis"
                )

        # Average the two coincident anchors
        # to reduce floating-point asymmetry.
        anchor = (anchor0 + anchor1) * 0.5

        anchors.append(anchor)

        print(
            f"{name} World Anchor (mm):",
            (anchor * 1000.0).tolist(),
        )

    anchors = torch.stack(
        anchors,
        dim=0,
    )

    # Project onto the XZ plane.
    anchors_xz = anchors[:, [0, 2]]

    solver = FourBarLegKinematics(
        anchors_xz
    )

    print(
        "Driver Length (mm):",
        solver.driver_length.item() * 1000.0,
    )

    print(
        "Follower Length (mm):",
        solver.follower_length.item() * 1000.0,
    )

    print(
        "Wheel Link Length (mm):",
        solver.wheel_link_length.item() * 1000.0,
    )

    print(
        "Assembly Branch:",
        solver.branch_sign.item(),
    )

    return solver


def validate_analytical_solution(
    solver,
    side,
):

    device = solver.a0.device

    # Sweep at 0.1 degree intervals.
    q1_deg = torch.linspace(
        -20.0,
        0.0,
        201,
        device=device,
        dtype=torch.float64,
    )

    q1 = torch.deg2rad(q1_deg)

    q2, q3, _, _ = solver.solve(q1)

    closure = solver.closure_error(
        q1,
        q2,
        q3,
    ) * 1000.0

    max_closure = closure.max().item()

    # Verify zero-angle configuration.
    zero = torch.zeros(
        1,
        device=device,
        dtype=torch.float64,
    )

    zero_q2, zero_q3, _, _ = (
        solver.solve(zero)
    )

    zero_angle_error = torch.rad2deg(
        torch.cat(
            [
                zero_q2.abs(),
                zero_q3.abs(),
            ]
        ).max()
    ).item()

    # Detect abrupt changes in solution branches.
    q2_step = torch.rad2deg(
        torch.diff(q2).abs()
    ).max().item()

    q3_step = torch.rad2deg(
        torch.diff(q3).abs()
    ).max().item()

    print(f"\n=== {side} ANALYTICAL SWEEP ===")

    print("Samples:", q1.numel())

    print(
        f"Max Closure Error (mm): "
        f"{max_closure:.12f}"
    )

    print(
        f"Zero Angle Error (deg): "
        f"{zero_angle_error:.12f}"
    )

    print(
        f"Max Adjacent J2 Change (deg): "
        f"{q2_step:.9f}"
    )

    print(
        f"Max Adjacent J3 Change (deg): "
        f"{q3_step:.9f}"
    )

    # Print representative solutions.
    sample_deg = torch.tensor(
        [0.0, -5.0, -10.0, -15.0, -20.0],
        device=device,
        dtype=torch.float64,
    )

    sample_q2, sample_q3, _, _ = solver.solve(
        torch.deg2rad(sample_deg)
    )

    for a, b, c in zip(
        sample_deg.tolist(),
        torch.rad2deg(sample_q2).tolist(),
        torch.rad2deg(sample_q3).tolist(),
    ):

        print(
            f"J1={a:.3f} deg, "
            f"J2={b:.6f} deg, "
            f"J3={c:.6f} deg"
        )

    passed = (
        max_closure <= 1e-6
        and zero_angle_error <= 1e-6
        and q2_step <= 5.0
        and q3_step <= 5.0
    )

    print(
        "Analytical Validation:",
        "PASS" if passed else "REVIEW",
    )

    return passed


def generate_leg_reset_state(
    robot,
    default_state,
    solvers,
    leg_targets_deg,
):

    state = {
        name: value.clone()
        for name, value in default_state.items()
    }

    # Keep sufficient ground clearance
    # during the static reset test.
    state["root_pose"][:, 2] = 0.15

    for index, side in enumerate(("L", "R")):

        solver = solvers[side]

        q1 = torch.deg2rad(
            leg_targets_deg[:, index]
        )

        q2, q3, _, _ = solver.solve(q1)

        closure_error = solver.closure_error(
            q1,
            q2,
            q3,
        )

        if closure_error.max().item() > 1e-9:

            raise RuntimeError(
                f"{side}: Analytical closure failure"
            )

        for number, angle in (
            (1, q1),
            (2, q2),
            (3, q3),
        ):

            joint_id = robot.joint_names.index(
                f"{side}_J{number}"
            )

            state["joint_pos"][:, joint_id] = (
                angle.to(state["joint_pos"])
            )

    # All initial velocities remain zero.
    return state



def validate_colliders(
    robot,
    colliders,
):

    print("\n=== COLLIDER GEOMETRY ===")

    for collider in colliders:

        print(
            f"{collider['body_name']}: "
            f"{collider['name']} "
            f"Type={collider['type']}"
        )

    expected_count = 7

    if len(colliders) != expected_count:

        raise RuntimeError(
            f"Expected {expected_count} colliders, "
            f"found {len(colliders)}"
        )

    cylinder_count = sum(
        collider["type"] == "cylinder"
        for collider in colliders
    )

    if cylinder_count != 2:

        raise RuntimeError(
            f"Expected 2 cylinder colliders, "
            f"found {cylinder_count}"
        )

    # Validate against known default geometry.

    body_pose = (
        robot.data.body_link_pose_w
        .torch.clone()
    )

    min_z, collider_z = (
        measure_collider_min_z(
            body_pose,
            colliders,
        )
    )

    print("\n[Default Collider Clearance]")

    for i, collider in enumerate(colliders):

        print(
            f"{collider['name']}: "
            f"{collider_z[0, i].item() * 1000:.6f} mm"
        )

    lowest_id = (
        collider_z[0].argmin().item()
    )

    clearance_mm = (
        min_z[0].item() * 1000.0
    )

    print(
        "Lowest Collider:",
        colliders[lowest_id]["name"],
    )

    print(
        f"Minimum Clearance (mm): "
        f"{clearance_mm:.9f}"
    )

    # Default Root Z was designed for
    # approximately 5 mm tire clearance.

    passed = (
        abs(clearance_mm - 5.0) <= 0.1
    )

    print(
        "Default Clearance Validation:",
        "PASS" if passed else "REVIEW",
    )

    return passed


def reset_with_ground_clearance(
    sim,
    robot,
    reset_state,
    colliders,
    clearance=0.005,
):

    # ================================
    # 1. Initial reset at elevated pose
    # ================================

    reset_robot(
        robot,
        reset_state,
    )

    sim.forward()

    body_pose = (
        robot.data.body_link_pose_w
        .torch.clone()
    )

    min_z_before, collider_z_before = (
        measure_collider_min_z(
            body_pose,
            colliders,
        )
    )

    # ================================
    # 2. Calculate height correction
    # ================================

    adjusted_state = {
        name: value.clone()
        for name, value in reset_state.items()
    }

    correction = (
        clearance - min_z_before
    )

    adjusted_state["root_pose"][:, 2] += (
        correction.to(
            adjusted_state["root_pose"]
        )
    )

    # ================================
    # 3. Apply corrected pose
    # ================================

    reset_robot(
        robot,
        adjusted_state,
    )

    sim.forward()

    # ================================
    # 4. Recalculate actual clearance
    # ================================

    adjusted_body_pose = (
        robot.data.body_link_pose_w
        .torch.clone()
    )

    min_z_after, collider_z_after = (
        measure_collider_min_z(
            adjusted_body_pose,
            colliders,
        )
    )

    clearance_error_mm = (
        (min_z_after - clearance)
        .abs()
        .max()
        .item() * 1000.0
    )

    lowest_id = (
        collider_z_after[0]
        .argmin()
        .item()
    )

    print("\n[Ground Clearance]")

    print(
        f"Initial Root Z (mm): "
        f"{reset_state['root_pose'][0, 2].item() * 1000:.9f}"
    )

    print(
        f"Clearance Before (mm): "
        f"{min_z_before[0].item() * 1000:.9f}"
    )

    print(
        f"Root Z Correction (mm): "
        f"{correction[0].item() * 1000:.9f}"
    )

    print(
        f"Adjusted Root Z (mm): "
        f"{adjusted_state['root_pose'][0, 2].item() * 1000:.9f}"
    )

    print(
        f"Clearance After (mm): "
        f"{min_z_after[0].item() * 1000:.9f}"
    )

    print(
        f"Clearance Error (mm): "
        f"{clearance_error_mm:.9f}"
    )

    print(
        "Lowest Collider:",
        colliders[lowest_id]["name"],
    )

    return adjusted_state, clearance_error_mm



def evaluate_leg_reset_dynamics(
    robot,
    frames,
    history,
    reset_state,
    dt,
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

    late_steps = round(0.25 / dt)

    # ================================
    # 1. Joint states
    # ================================

    leg_error = torch.rad2deg(
        (
            history["joint_pos"][..., leg_ids]
            - reset_state["joint_pos"][:, leg_ids]
        ).abs()
    )

    wheel_velocity = torch.rad2deg(
        history["joint_vel"][..., wheel_ids]
    )

    late_leg_mae = (
        leg_error[-late_steps:]
        .mean(dim=0)
        .max()
        .item()
    )

    late_wheel_mae = (
        wheel_velocity[-late_steps:]
        .abs()
        .mean(dim=0)
        .max()
        .item()
    )

    # ================================
    # 2. Constraint errors
    # ================================

    anchor = history["anchor"]

    axis = history["axis"]

    j4_anchor = anchor[..., j4_ids]

    peak_anchor = anchor.max().item()

    peak_axis = axis.max().item()

    late_anchor = (
        anchor[-late_steps:]
        .max()
        .item()
    )

    late_j4_mean = (
        j4_anchor[-late_steps:]
        .mean(dim=0)
        .max()
        .item()
    )

    peak_steps = j4_anchor.argmax(
        dim=0
    )

    # Exclude t = 0 from exceed-step counts.

    exceed_steps = (
        j4_anchor[1:] > 0.5
    ).sum(dim=0)

    print("\n[Post-reset Dynamics]")

    print(
        f"Peak Anchor (mm): "
        f"{peak_anchor:.9f}"
    )

    print(
        f"Peak Axis (deg): "
        f"{peak_axis:.9f}"
    )

    print(
        f"Late Max Anchor (mm): "
        f"{late_anchor:.9f}"
    )

    print(
        f"Late J4 Mean Anchor (mm): "
        f"{late_j4_mean:.9f}"
    )

    print(
        "J4 Peak Time (ms):",
        (
            peak_steps[0] * dt * 1000.0
        ).tolist(),
    )

    print(
        "J4 Threshold Exceed Steps:",
        exceed_steps[0].tolist(),
    )

    print(
        f"Late Leg Position MAE (deg): "
        f"{late_leg_mae:.9f}"
    )

    print(
        f"Late Wheel Velocity MAE (deg/s): "
        f"{late_wheel_mae:.9f}"
    )

    # ================================
    # 3. Validation
    # ================================

    peak_passed = (
        peak_anchor <= 0.5
        and peak_axis <= 1.0
    )

    late_passed = (
        late_anchor <= 0.5
        and late_j4_mean <= 0.1
    )

    print(
        "Peak Constraint Validation:",
        "PASS" if peak_passed else "REVIEW",
    )

    print(
        "Late Constraint Validation:",
        "PASS" if late_passed else "REVIEW",
    )

    return {
        "peak_anchor": peak_anchor,
        "peak_axis": peak_axis,
        "late_anchor": late_anchor,
        "late_j4_mean": late_j4_mean,
        "late_leg_mae": late_leg_mae,
        "late_wheel_mae": late_wheel_mae,
        "peak_passed": peak_passed,
        "late_passed": late_passed,
    }

# ========================================
# 9. Main
# ========================================

def main():

    random_seed = 42
    num_random_trials = 10

    evaluation_duration = 1.0

    ground_clearance = 0.005

    generator = torch.Generator(device="cpu")
    generator.manual_seed(random_seed)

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

        original_default = {
            name: value.clone()
            for name, value in default_state.items()
        }

        # ====================================
        # 1. Establish reference geometry
        # ====================================

        reset_robot(
            robot,
            default_state,
        )

        sim.forward()

        solvers = {
            side: build_leg_kinematics(
                robot,
                frames,
                side,
            )
            for side in ("L", "R")
        }

        colliders = load_collider_geometry(
            usd_path=XGO_RIDER_USD_PATH,
            body_names=robot.body_names,
            device=robot.device,
        )

        collider_passed = validate_colliders(
            robot,
            colliders,
        )

        if not collider_passed:

            raise RuntimeError(
                "Default collider clearance mismatch"
            )

        # ====================================
        # 2. Generate leg targets
        # ====================================

        fixed_targets = torch.tensor(
            [
                [0.0, 0.0],
                [-5.0, -5.0],
                [-10.0, -10.0],
                [-15.0, -15.0],
                [-20.0, -20.0],
                [-10.0, -20.0],
                [-20.0, -10.0],
                [0.0, -20.0],
                [-20.0, 0.0],
            ],
            device=robot.device,
        )

        random_targets = sample_uniform(
            shape=(num_random_trials, 2),
            low=-20.0,
            high=0.0,
            generator=generator,
            device=robot.device,
        )

        targets = torch.cat(
            [
                fixed_targets,
                random_targets,
            ],
            dim=0,
        )

        # ====================================
        # 3. Prepare statistics
        # ====================================

        static_failures = []
        clearance_failures = []
        peak_failures = []
        late_failures = []

        completed_trials = 0

        max_clearance_error = 0.0

        min_root_z = float("inf")
        max_root_z = -float("inf")

        max_static_anchor = 0.0
        max_static_axis = 0.0

        max_dynamic_anchor = 0.0
        max_dynamic_axis = 0.0

        max_late_anchor = 0.0
        max_late_j4_mean = 0.0

        max_late_leg_mae = 0.0
        max_late_wheel_mae = 0.0

        expected_samples = (
            round(evaluation_duration / dt) + 1
        )

        # ====================================
        # 4. Test loop
        # ====================================

        for trial, target in enumerate(
            targets,
            start=1,
        ):

            print(f"\n=== TRIAL {trial} ===")

            print(
                "J1 Target L/R (deg):",
                target.tolist(),
            )

            # --------------------------------
            # 4-1. Generate leg reset state
            # --------------------------------

            reset_state = generate_leg_reset_state(
                robot,
                default_state,
                solvers,
                target.unsqueeze(0),
            )

            # --------------------------------
            # 4-2. Adjust root height
            # --------------------------------

            adjusted_state, clearance_error = (
                reset_with_ground_clearance(
                    sim,
                    robot,
                    reset_state,
                    colliders,
                    clearance=ground_clearance,
                )
            )

            clearance_passed = (
                clearance_error <= 0.01
            )

            if not clearance_passed:
                clearance_failures.append(trial)

            max_clearance_error = max(
                max_clearance_error,
                clearance_error,
            )

            root_z = (
                adjusted_state["root_pose"]
                [0, 2].item()
            )

            min_root_z = min(
                min_root_z,
                root_z,
            )

            max_root_z = max(
                max_root_z,
                root_z,
            )

            print(
                "Ground Clearance Validation:",
                "PASS"
                if clearance_passed else "REVIEW",
            )

            # --------------------------------
            # 4-3. Validate static reset
            # --------------------------------

            actual_state = get_current_state(
                robot
            )

            state_passed = evaluate_reset(
                actual_state,
                adjusted_state,
                "LEG RESET STATE COMPARISON",
            )

            anchor, axis = measure_constraints(
                robot,
                frames,
                quat_order="xyzw",
            )

            if (
                not torch.isfinite(anchor).all().item()
                or
                not torch.isfinite(axis).all().item()
            ):

                raise RuntimeError(
                    "Non-finite static constraints"
                )

            static_anchor = anchor.max().item()
            static_axis = axis.max().item()

            max_static_anchor = max(
                max_static_anchor,
                static_anchor,
            )

            max_static_axis = max(
                max_static_axis,
                static_axis,
            )

            static_passed = (
                state_passed
                and static_anchor <= 0.01
                and static_axis <= 0.01
            )

            if not static_passed:
                static_failures.append(trial)

            print(
                f"Static Anchor (mm): "
                f"{static_anchor:.9f}"
            )

            print(
                "Static Validation:",
                "PASS"
                if static_passed else "REVIEW",
            )

            # Do not advance physics if
            # the initial state is invalid.

            if not static_passed or not clearance_passed:

                raise RuntimeError(
                    f"Invalid initial state: trial={trial}"
                )

            # --------------------------------
            # 4-4. Advance physics
            # --------------------------------

            # reset_robot already sets:
            # J1 target = initial J1 angle
            # J5 velocity target = zero

            history = record_reset_dynamics(
                sim,
                robot,
                frames,
                duration=evaluation_duration,
            )

            if (
                history["root_pose"].shape[0]
                != expected_samples
            ):

                raise RuntimeError(
                    "Incomplete dynamics history"
                )

            result = evaluate_leg_reset_dynamics(
                robot,
                frames,
                history,
                adjusted_state,
                dt,
            )

            # --------------------------------
            # 4-5. Aggregate results
            # --------------------------------

            max_dynamic_anchor = max(
                max_dynamic_anchor,
                result["peak_anchor"],
            )

            max_dynamic_axis = max(
                max_dynamic_axis,
                result["peak_axis"],
            )

            max_late_anchor = max(
                max_late_anchor,
                result["late_anchor"],
            )

            max_late_j4_mean = max(
                max_late_j4_mean,
                result["late_j4_mean"],
            )

            max_late_leg_mae = max(
                max_late_leg_mae,
                result["late_leg_mae"],
            )

            max_late_wheel_mae = max(
                max_late_wheel_mae,
                result["late_wheel_mae"],
            )

            if not result["peak_passed"]:
                peak_failures.append(trial)

            if not result["late_passed"]:
                late_failures.append(trial)

            completed_trials += 1

        # ====================================
        # 5. Verify default state preservation
        # ====================================

        current_default = get_default_state(
            robot
        )

        default_preserved = all(
            torch.equal(
                original_default[name],
                default_state[name],
            )
            and torch.equal(
                original_default[name],
                current_default[name],
            )
            for name in original_default
        )

        # ====================================
        # 6. Final summary
        # ====================================

        expected_trials = targets.shape[0]

        execution_passed = (
            completed_trials == expected_trials
        )

        overall_passed = (
            execution_passed
            and default_preserved
            and collider_passed
            and not static_failures
            and not clearance_failures
            and not peak_failures
            and not late_failures
        )

        print("\n=== LEG RESET DYNAMICS SUMMARY ===")

        print(
            f"Completed Trials: "
            f"{completed_trials}/{expected_trials}"
        )

        print(
            f"Physics Steps: "
            f"{completed_trials * (expected_samples - 1)}"
        )

        print("\n[Ground Clearance]")

        print(
            f"Target Clearance (mm): "
            f"{ground_clearance * 1000:.6f}"
        )

        print(
            f"Max Clearance Error (mm): "
            f"{max_clearance_error:.9f}"
        )

        print(
            f"Min Adjusted Root Z (mm): "
            f"{min_root_z * 1000:.9f}"
        )

        print(
            f"Max Adjusted Root Z (mm): "
            f"{max_root_z * 1000:.9f}"
        )

        print("\n[Static Constraints]")

        print(
            f"Max Static Anchor (mm): "
            f"{max_static_anchor:.9f}"
        )

        print(
            f"Max Static Axis (deg): "
            f"{max_static_axis:.9f}"
        )

        print("\n[Dynamic Constraints]")

        print(
            f"Max Peak Anchor (mm): "
            f"{max_dynamic_anchor:.9f}"
        )

        print(
            f"Max Peak Axis (deg): "
            f"{max_dynamic_axis:.9f}"
        )

        print(
            f"Max Late Anchor (mm): "
            f"{max_late_anchor:.9f}"
        )

        print(
            f"Max Late J4 Mean (mm): "
            f"{max_late_j4_mean:.9f}"
        )

        print("\n[Tracking Reference]")

        print(
            f"Max Late Leg MAE (deg): "
            f"{max_late_leg_mae:.9f}"
        )

        print(
            f"Max Late Wheel MAE (deg/s): "
            f"{max_late_wheel_mae:.9f}"
        )

        print("\n[Failure Counts]")

        print(
            "Static Failures:",
            len(static_failures),
            static_failures,
        )

        print(
            "Clearance Failures:",
            len(clearance_failures),
            clearance_failures,
        )

        print(
            "Peak Constraint Failures:",
            len(peak_failures),
            peak_failures,
        )

        print(
            "Late Constraint Failures:",
            len(late_failures),
            late_failures,
        )

        print(
            "Default State Preservation:",
            "PASS"
            if default_preserved else "FAIL",
        )

        print(
            "Overall Validation:",
            "PASS"
            if overall_passed else "REVIEW",
        )

        print(
            "Execution Validation:",
            "PASS"
            if execution_passed else "FAIL",
        )

        print("USD Modified: False")


if __name__ == "__main__":
    main()

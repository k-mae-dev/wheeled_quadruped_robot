
"""
Test 23-3-6
XGO-Rider Observation Physical Validation

Tests:
    A: Body coordinate system
    B: Projected gravity
    C: Base angular velocity
    D: Base linear velocity
    E: Leg joint position
    F: Leg joint velocity
    G: Wheel joint velocity
    H: Physical wheel rotation direction
    I: Full observation vector

Isaac Lab 3.x:
    - Quaternion: XYZW
    - ProxyArray -> PyTorch
    - Right -> Left joint order

Numerical tests do not advance physics while
inconsistent closed-loop joint states are present.

Physical wheel tests use the default closed-loop
configuration and lift the robot above the ground.
"""

import argparse
import importlib
import math

from isaaclab.app import AppLauncher


# ============================================================
# 1. Arguments
# ============================================================

parser = argparse.ArgumentParser(
    description="XGO-Rider Observation Physical Validation"
)

parser.add_argument(
    "--robot_cfg",
    type=str,
    required=True,
    help="Robot configuration: module:variable",
)

parser.add_argument(
    "--num_envs",
    type=int,
    default=1,
)

parser.add_argument(
    "--wheel_steps",
    type=int,
    default=100,
    help="Control steps for each physical wheel test.",
)

parser.add_argument(
    "--wheel_speed",
    type=float,
    default=5.0,
    help="Temporary wheel target velocity [rad/s].",
)

parser.add_argument(
    "--hold_steps",
    type=int,
    default=0,
    help="Render-only frames after each physical test.",
)

parser.add_argument(
    "--skip_wheel_motion",
    action="store_true",
    help="Skip physical wheel rotation tests.",
)

AppLauncher.add_app_launcher_args(parser)

args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


# ============================================================
# 2. Imports
# ============================================================

import torch

import isaaclab.sim as sim_utils

from isaaclab.assets import AssetBaseCfg

from isaaclab.envs import (
    ManagerBasedRLEnv,
    ManagerBasedRLEnvCfg,
    mdp,
)

from isaaclab.managers import (
    RewardTermCfg as RewTerm,
    TerminationTermCfg as DoneTerm,
    EventTermCfg as EventTerm,
)

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from wheeled_quadruped.tasks.xgo_balance.observations_cfg import (
    ObservationsCfg,
    LEG_JOINT_NAMES,
    WHEEL_JOINT_NAMES,
    ACTOR_OBS_DIM,
    CRITIC_OBS_DIM,
    ACTION_DIM,
)


# ============================================================
# 3. Load existing robot configuration
# ============================================================

def load_robot_cfg(cfg_path):

    module_name, variable_name = cfg_path.rsplit(":", 1)

    module = importlib.import_module(module_name)

    return getattr(module, variable_name)


ROBOT_CFG = load_robot_cfg(args_cli.robot_cfg)


# ============================================================
# 4. Test scene configuration
# ============================================================

@configclass
class TestSceneCfg(InteractiveSceneCfg):

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=2500.0,
            color=(0.75, 0.75, 0.75),
        ),
    )

    robot = ROBOT_CFG.replace(
        prim_path="{ENV_REGEX_NS}/XGO_RIDER",
    )


# ============================================================
# 5. Temporary manager configurations
# ============================================================

@configclass
class TestActionsCfg:

    wheel_vel = mdp.JointVelocityActionCfg(
        asset_name="robot",
        joint_names=WHEEL_JOINT_NAMES,
        preserve_order=True,
        scale=1.0,
        use_default_offset=False,
    )


@configclass
class TestRewardsCfg:

    alive = RewTerm(
        func=mdp.is_alive,
        weight=1.0,
    )


@configclass
class TestTerminationsCfg:

    time_out = DoneTerm(
        func=mdp.time_out,
        time_out=True,
    )


@configclass
class TestEventsCfg:

    reset_scene = EventTerm(
        func=mdp.reset_scene_to_default,
        mode="reset",
    )


# ============================================================
# 6. Environment configuration
# ============================================================

@configclass
class PhysicalValidationEnvCfg(ManagerBasedRLEnvCfg):

    scene: TestSceneCfg = TestSceneCfg(
        num_envs=1,
        env_spacing=1.0,
    )

    observations: ObservationsCfg = ObservationsCfg()

    actions: TestActionsCfg = TestActionsCfg()

    rewards: TestRewardsCfg = TestRewardsCfg()

    terminations: TestTerminationsCfg = (
        TestTerminationsCfg()
    )

    events: TestEventsCfg = TestEventsCfg()

    def __post_init__(self):

        self.decimation = 4

        self.episode_length_s = 20.0

        self.sim.dt = 0.005

        self.sim.render_interval = self.decimation


# ============================================================
# 7. Utilities
# ============================================================

def as_torch(value):

    if isinstance(value, torch.Tensor):
        return value

    if hasattr(value, "torch"):
        return value.torch

    raise TypeError(
        f"Unsupported data type: {type(value)}"
    )


def to_list(value):

    return as_torch(value).detach().cpu().tolist()


def print_section(title):

    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def make_tensor(env, value):

    return torch.tensor(
        value,
        dtype=torch.float32,
        device=env.device,
    )


def batch_vector(env, value):

    value = make_tensor(env, value)

    return value.unsqueeze(0).repeat(
        env.num_envs,
        1,
    )


# ============================================================
# 8. Independent rotation calculations
# ============================================================

def axis_quaternion_xyzw(env, axis, angle_deg):

    """
    Construct quaternion without Isaac Lab math utilities.
    """

    half_angle = math.radians(angle_deg) / 2.0

    q = [0.0, 0.0, 0.0, math.cos(half_angle)]

    q[axis] = math.sin(half_angle)

    return batch_vector(env, q)


def axis_rotation_matrix(env, axis, angle_deg):

    """
    Active body-to-world rotation matrix.
    """

    angle = math.radians(angle_deg)

    c = math.cos(angle)
    s = math.sin(angle)

    if axis == 0:

        matrix = [
            [1.0, 0.0, 0.0],
            [0.0, c, -s],
            [0.0, s, c],
        ]

    elif axis == 1:

        matrix = [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ]

    elif axis == 2:

        matrix = [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ]

    else:

        raise ValueError(f"Invalid axis: {axis}")

    return make_tensor(env, matrix)


def quaternion_to_matrix_xyzw(q):

    """
    Independent quaternion-to-matrix conversion.

    q: (..., 4), XYZW
    return: (..., 3, 3)
    """

    q = q / torch.linalg.vector_norm(
        q,
        dim=-1,
        keepdim=True,
    ).clamp_min(1.0e-8)

    x, y, z, w = q.unbind(dim=-1)

    return torch.stack(
        [
            1 - 2 * (y*y + z*z),
            2 * (x*y - z*w),
            2 * (x*z + y*w),

            2 * (x*y + z*w),
            1 - 2 * (x*x + z*z),
            2 * (y*z - x*w),

            2 * (x*z - y*w),
            2 * (y*z + x*w),
            1 - 2 * (x*x + y*y),
        ],
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def world_to_body(rotation_matrix, vector_w):

    return torch.matmul(
        rotation_matrix.transpose(-1, -2),
        vector_w.unsqueeze(-1),
    ).squeeze(-1)


# ============================================================
# 9. Result management
# ============================================================

class TestResults:

    def __init__(self):

        self.results = []

    def check(self, name, condition):

        condition = bool(condition)

        status = "PASS" if condition else "FAIL"

        self.results.append(
            (name, status)
        )

        print(f"[{status}] {name}")

        return condition

    def compare(
        self,
        name,
        actual,
        expected,
        atol=1.0e-4,
        rtol=1.0e-5,
    ):

        actual = as_torch(actual)
        expected = as_torch(expected)

        if actual.shape != expected.shape:

            self.check(name, False)

            print(f"  actual shape  : {actual.shape}")
            print(f"  expected shape: {expected.shape}")

            return False

        success = torch.allclose(
            actual,
            expected,
            atol=atol,
            rtol=rtol,
        )

        self.check(name, success)

        print(f"  actual[0]  : {to_list(actual[0])}")
        print(f"  expected[0]: {to_list(expected[0])}")

        error = torch.abs(actual - expected)

        print(
            f"  max error  : {error.max().item():.8e}"
        )

        return success

    def review(self, name, message):

        self.results.append((name, "REVIEW"))

        print(f"[REVIEW] {name}")
        print(f"  {message}")

    def skip(self, name, message):

        self.results.append((name, "SKIP"))

        print(f"[SKIP] {name}")
        print(f"  {message}")

    def summary(self):

        print_section("10. VALIDATION SUMMARY")

        counts = {
            "PASS": 0,
            "FAIL": 0,
            "REVIEW": 0,
            "SKIP": 0,
        }

        for name, status in self.results:

            counts[status] += 1

            print(f"[{status}] {name}")

        print("\n--- TOTAL ---")

        for status, count in counts.items():

            print(f"{status:7s}: {count}")

        print(f"TOTAL  : {len(self.results)}")

        if counts["FAIL"] > 0:

            print("\nAUTOMATED RESULT: FAIL")

        elif (
            counts["REVIEW"] > 0
            or counts["SKIP"] > 0
        ):

            print(
                "\nAUTOMATED RESULT: PASS "
                "(MANUAL REVIEW / SKIPPED ITEMS REMAIN)"
            )

        else:

            print("\nAUTOMATED RESULT: PASS")

        return counts["FAIL"] == 0


# ============================================================
# 10. State writing helpers
# ============================================================

def refresh_data(env):

    """
    Refresh asset data without advancing physics.
    """

    env.scene.update(
        env.sim.get_physics_dt()
    )


def get_observations(env):

    obs = env.observation_manager.compute()

    return (
        as_torch(obs["policy"]).clone(),
        as_torch(obs["critic"]).clone(),
    )


def write_root_state(
    env,
    robot,
    axis=2,
    angle_deg=0.0,
    linear_velocity_w=(0.0, 0.0, 0.0),
    angular_velocity_w=(0.0, 0.0, 0.0),
    height=None,
):

    root_pose = torch.cat(
        [
            as_torch(
                robot.data.root_pos_w
            ).clone(),

            axis_quaternion_xyzw(
                env,
                axis,
                angle_deg,
            ),
        ],
        dim=-1,
    )

    if height is not None:

        root_pose[:, 2] = (
            as_torch(env.scene.env_origins)[:, 2]
            + height
        )

    root_velocity = batch_vector(
        env,
        [
            *linear_velocity_w,
            *angular_velocity_w,
        ],
    )

    # Use the API family already exercised in the
    # previous inspection script.

    robot.write_root_pose_to_sim(root_pose)

    robot.write_root_velocity_to_sim(
        root_velocity
    )

    refresh_data(env)

    return root_pose, root_velocity


def write_joint_state(
    env,
    robot,
    position_offsets=None,
    velocity_offsets=None,
):

    position = as_torch(
        robot.data.default_joint_pos
    ).clone()

    velocity = as_torch(
        robot.data.default_joint_vel
    ).clone()

    if position_offsets:

        for name, offset in position_offsets.items():

            joint_id = robot.joint_names.index(name)

            position[:, joint_id] += offset

    if velocity_offsets:

        for name, offset in velocity_offsets.items():

            joint_id = robot.joint_names.index(name)

            velocity[:, joint_id] += offset

    robot.write_joint_state_to_sim(
        position,
        velocity,
    )

    refresh_data(env)

    # IMPORTANT:
    # No physics step is executed here.
    # Independent joint writes may temporarily violate
    # closed-loop linkage constraints.

    return position, velocity


# ============================================================
# 11. Test A: Body coordinate system
# ============================================================
def inspect_wheel_geometry(env, robot):

    from pxr import Usd, UsdGeom, UsdPhysics, Gf

    import omni.usd

    print_section(
        "ADDITIONAL TEST - WHEEL GEOMETRY"
    )

    env.reset()

    data = robot.data

    root_pos = as_torch(
        data.root_pos_w
    )

    root_quat = as_torch(
        data.root_quat_w
    )

    rotation = quaternion_to_matrix_xyzw(
        root_quat
    )

    body_link_pos = as_torch(
        data.body_link_pos_w
    )

    body_com_pos = as_torch(
        data.body_com_pos_w
    )

    # --------------------------------------------------------
    # 1. Compare body origins and centers of mass
    # --------------------------------------------------------

    print("\n--- BODY ORIGINS / COM ---")

    for name in [
        "Main_Body",
        "R_Wheel_Link",
        "L_Wheel_Link",
        "R_Wheel_Group",
        "L_Wheel_Group",
    ]:

        body_id = robot.body_names.index(name)

        link_pos_b = world_to_body(
            rotation,
            body_link_pos[:, body_id, :] - root_pos,
        )

        com_pos_b = world_to_body(
            rotation,
            body_com_pos[:, body_id, :] - root_pos,
        )

        print(f"\n{name}")

        print(
            "  Link origin [Body]:",
            to_list(link_pos_b[0]),
        )

        print(
            "  COM position [Body]:",
            to_list(com_pos_b[0]),
        )

    # --------------------------------------------------------
    # 2. Access USD stage
    # --------------------------------------------------------

    stage = (
        omni.usd.get_context().get_stage()
    )

    meters_per_unit = (
        UsdGeom.GetStageMetersPerUnit(stage)
    )

    print("\n--- STAGE INFORMATION ---")

    print(
        "Meters per unit:",
        meters_per_unit,
    )

    xform_cache = UsdGeom.XformCache(
        Usd.TimeCode.Default()
    )

    # --------------------------------------------------------
    # 3. Convert local joint anchor to World position
    # --------------------------------------------------------

    def get_anchor_world(
        body_path,
        local_position,
    ):

        if local_position is None:

            raise RuntimeError(
                "Joint local position is missing."
            )

        local = Gf.Vec3d(
            float(local_position[0]),
            float(local_position[1]),
            float(local_position[2]),
        )

        # Joint connected to World.
        if body_path is None:

            point = local

        else:

            body_prim = stage.GetPrimAtPath(
                body_path
            )

            if not body_prim.IsValid():

                raise RuntimeError(
                    f"Invalid body path: {body_path}"
                )

            transform = (
                xform_cache.GetLocalToWorldTransform(
                    body_prim
                )
            )

            point = transform.Transform(local)

        return [
            float(point[i]) * meters_per_unit
            for i in range(3)
        ]

    # --------------------------------------------------------
    # 4. Inspect wheel revolute joints
    # --------------------------------------------------------

    print("\n--- WHEEL JOINT ANCHORS ---")

    anchors = {}

    for prim in stage.Traverse():

        if not prim.IsA(
            UsdPhysics.RevoluteJoint
        ):
            continue

        if prim.GetName() not in [
            "R_J5",
            "L_J5",
        ]:
            continue

        # Only inspect the first environment.
        if "/env_0/" not in str(
            prim.GetPath()
        ):
            continue

        joint = UsdPhysics.RevoluteJoint(
            prim
        )

        body0_targets = (
            joint.GetBody0Rel().GetTargets()
        )

        body1_targets = (
            joint.GetBody1Rel().GetTargets()
        )

        body0 = (
            body0_targets[0]
            if body0_targets
            else None
        )

        body1 = (
            body1_targets[0]
            if body1_targets
            else None
        )

        local_pos0 = (
            joint.GetLocalPos0Attr().Get()
        )

        local_pos1 = (
            joint.GetLocalPos1Attr().Get()
        )

        local_rot0 = (
            joint.GetLocalRot0Attr().Get()
        )

        local_rot1 = (
            joint.GetLocalRot1Attr().Get()
        )

        axis = (
            joint.GetAxisAttr().Get()
        )

        anchor0 = get_anchor_world(
            body0,
            local_pos0,
        )

        anchor1 = get_anchor_world(
            body1,
            local_pos1,
        )

        anchor_error = math.dist(
            anchor0,
            anchor1,
        )

        anchor_center = [
            (a + b) / 2.0
            for a, b in zip(
                anchor0,
                anchor1,
            )
        ]

        anchors.setdefault(
            prim.GetName(),
            [],
        ).append(anchor_center)

        print(f"\nJoint: {prim.GetName()}")
        print("  Prim path    :", prim.GetPath())
        print("  Body0        :", body0)
        print("  Body1        :", body1)
        print("  Axis         :", axis)

        print("  Local Pos0   :", local_pos0)
        print("  Local Pos1   :", local_pos1)
        print("  Local Rot0   :", local_rot0)
        print("  Local Rot1   :", local_rot1)

        print("  Anchor0 [m]  :", anchor0)
        print("  Anchor1 [m]  :", anchor1)
        print("  Center [m]   :", anchor_center)

        print(
            "  Anchor error :",
            anchor_error,
            "m",
        )

    # --------------------------------------------------------
    # 5. Calculate geometric wheel separation
    # --------------------------------------------------------

    print("\n--- WHEEL SEPARATION ---")

    for name in ["R_J5", "L_J5"]:

        count = len(
            anchors.get(name, [])
        )

        if count != 1:

            print(
                f"[REVIEW] {name}: "
                f"expected one joint, found {count}"
            )

            return

    right_w = make_tensor(
        env,
        anchors["R_J5"][0],
    ).unsqueeze(0)

    left_w = make_tensor(
        env,
        anchors["L_J5"][0],
    ).unsqueeze(0)

    lateral_w = left_w - right_w

    lateral_b = world_to_body(
        rotation[0:1],
        lateral_w,
    )

    separation = torch.linalg.vector_norm(
        lateral_b,
        dim=-1,
    )

    print(
        "Right-to-left vector [Body]:",
        to_list(lateral_b[0]),
    )

    print(
        "Wheel separation [m]:",
        separation[0].item(),
    )

    if separation[0].item() <= 1.0e-4:

        print(
            "[FAIL] Wheel anchors overlap."
        )

        return

    lateral_unit = (
        lateral_b / separation.unsqueeze(-1)
    )

    gravity_b = as_torch(
        data.projected_gravity_b
    )[0:1]

    up_b = -gravity_b

    forward_b = torch.cross(
        lateral_unit,
        up_b,
        dim=-1,
    )

    forward_norm = torch.linalg.vector_norm(
        forward_b,
        dim=-1,
        keepdim=True,
    )

    if forward_norm[0].item() <= 1.0e-6:

        print(
            "[FAIL] Cannot infer forward direction."
        )

        return

    forward_b = (
        forward_b / forward_norm
    )

    print(
        "Left direction [Body]:",
        to_list(lateral_unit[0]),
    )

    print(
        "Inferred forward [Body]:",
        to_list(forward_b[0]),
    )

    print(
        "[PASS] Wheel anchor separation obtained."
    )

    print(
        "[REVIEW] Confirm USD anchor positions "
        "and visual forward direction."
    )
    
    return {
        "separation": separation.clone(),
        "lateral_b": lateral_unit.clone(),
        "forward_b": forward_b.clone(),
        "anchors": anchors,
    }


def test_body_axes(env, robot, results):

    """
    Test A: Body coordinate system.

    XGO-Rider uses CAD-derived rigid bodies.
    Wheel_Group body origins do not necessarily
    coincide with physical wheel centers.

    Use wheel joint anchors instead of body origins.

    This test is intended for one environment.
    """

    print_section(
        "1. TEST A - BODY COORDINATE SYSTEM"
    )

    env.reset()

    if not results.check(
        "A/single_environment",
        env.num_envs == 1,
    ):

        print(
            "Test A requires one environment."
        )

        return None

    # --------------------------------------------------------
    # 1. Confirm required bodies
    # --------------------------------------------------------

    required_bodies = [
        "Main_Body",
        "R_Wheel_Link",
        "L_Wheel_Link",
        "R_Wheel_Group",
        "L_Wheel_Group",
    ]

    all_bodies_exist = True

    for name in required_bodies:

        exists = results.check(
            f"A/body_exists/{name}",
            name in robot.body_names,
        )

        all_bodies_exist = (
            all_bodies_exist and exists
        )

    if not all_bodies_exist:
        return None

    # --------------------------------------------------------
    # 2. Confirm wheel joint names
    # --------------------------------------------------------

    all_joints_exist = True

    for name in [
        "R_J5",
        "L_J5",
    ]:

        exists = results.check(
            f"A/joint_exists/{name}",
            name in robot.joint_names,
        )

        all_joints_exist = (
            all_joints_exist and exists
        )

    if not all_joints_exist:
        return None

    # --------------------------------------------------------
    # 3. Obtain geometric information from joint anchors
    # --------------------------------------------------------

    geometry = inspect_wheel_geometry(
        env,
        robot,
    )

    if not results.check(
        "A/wheel_geometry_available",
        geometry is not None,
    ):
        return None

    lateral_b = geometry["lateral_b"]
    forward_b = geometry["forward_b"]
    separation = geometry["separation"]

    print("\n--- BODY AXIS VALIDATION ---")

    print(
        "Wheel joint anchor separation [m]:",
        to_list(separation),
    )

    print(
        "Left direction [Body]:",
        to_list(lateral_b[0]),
    )

    print(
        "Forward direction [Body]:",
        to_list(forward_b[0]),
    )

    # --------------------------------------------------------
    # 4. Validate joint anchor separation
    # --------------------------------------------------------

    separation_ok = results.check(
        "A/wheel_anchor_separation_nonzero",
        (
            torch.isfinite(separation).all()
            and torch.all(separation > 1.0e-4)
        ).item(),
    )

    if not separation_ok:
        return None

    # Compare with the measured XGO-Rider geometry.
    #
    # This value is the distance between joint anchors,
    # not the effective tire track width.

    measured_reference = 0.069418

    expected_separation = torch.full_like(
        separation,
        measured_reference,
    )

    results.compare(
        "A/wheel_anchor_separation_reference",
        separation,
        expected_separation,
        atol=1.0e-4,
        rtol=0.0,
    )

    # --------------------------------------------------------
    # 5. Validate left direction
    # --------------------------------------------------------

    expected_left = batch_vector(
        env,
        [0.0, 1.0, 0.0],
    )

    lateral_ok = results.compare(
        "A/positive_y_points_left",
        lateral_b,
        expected_left,
        atol=1.0e-3,
        rtol=0.0,
    )

    # --------------------------------------------------------
    # 6. Validate inferred forward direction
    # --------------------------------------------------------

    expected_forward = batch_vector(
        env,
        [1.0, 0.0, 0.0],
    )

    forward_ok = results.compare(
        "A/inferred_positive_x_forward",
        forward_b,
        expected_forward,
        atol=1.0e-3,
        rtol=0.0,
    )

    # --------------------------------------------------------
    # 7. Validate upward direction
    # --------------------------------------------------------

    _, critic = get_observations(env)

    gravity_b = critic[:, 3:6]

    expected_gravity = batch_vector(
        env,
        [0.0, 0.0, -1.0],
    )

    gravity_ok = results.compare(
        "A/default_projected_gravity",
        gravity_b,
        expected_gravity,
        atol=1.0e-3,
        rtol=0.0,
    )

    # --------------------------------------------------------
    # 8. Validate orthogonality
    # --------------------------------------------------------

    up_b = -gravity_b

    forward_dot_left = (
        forward_b * lateral_b
    ).sum(dim=-1)

    forward_dot_up = (
        forward_b * up_b
    ).sum(dim=-1)

    left_dot_up = (
        lateral_b * up_b
    ).sum(dim=-1)

    orthogonal = (
        torch.all(
            torch.abs(forward_dot_left) < 1.0e-3
        )
        and torch.all(
            torch.abs(forward_dot_up) < 1.0e-3
        )
        and torch.all(
            torch.abs(left_dot_up) < 1.0e-3
        )
    )

    orthogonal_ok = results.check(
        "A/body_axes_orthogonal",
        orthogonal.item(),
    )

    # --------------------------------------------------------
    # 9. Validate right-handed coordinate convention
    # --------------------------------------------------------

    inferred_up = torch.cross(
        forward_b,
        lateral_b,
        dim=-1,
    )

    handedness_ok = results.compare(
        "A/right_handed_coordinate_system",
        inferred_up,
        up_b,
        atol=1.0e-3,
        rtol=0.0,
    )

    # --------------------------------------------------------
    # 10. Manual review
    # --------------------------------------------------------

    results.review(
        "A/visual_forward_confirmation",
        "Confirm that Body +X matches the actual "
        "front of XGO-Rider.",
    )

    if not all([
        lateral_ok,
        forward_ok,
        gravity_ok,
        orthogonal_ok,
        handedness_ok,
    ]):

        print(
            "Body coordinate validation failed. "
            "Physical wheel test will be skipped."
        )

        return None

    return forward_b.clone()


# ============================================================
# 12. Test B: Projected gravity
# ============================================================

def test_projected_gravity(env, robot, results):

    print_section("2. TEST B - PROJECTED GRAVITY")

    cases = [
        ("upright", 2, 0.0),
        ("roll_positive", 0, 30.0),
        ("roll_negative", 0, -30.0),
        ("pitch_positive", 1, 30.0),
        ("pitch_negative", 1, -30.0),
        ("yaw_positive", 2, 90.0),
        ("yaw_negative", 2, -90.0),
    ]

    gravity_w = batch_vector(
        env,
        [0.0, 0.0, -1.0],
    )

    for name, axis, angle in cases:

        env.reset()

        write_root_state(
            env,
            robot,
            axis=axis,
            angle_deg=angle,
        )

        rotation = axis_rotation_matrix(
            env,
            axis,
            angle,
        )

        expected = world_to_body(
            rotation,
            gravity_w,
        )

        policy, critic = get_observations(env)

        print(f"\nCase: {name}")
        print(f"  angle: {angle} deg")

        results.compare(
            f"B/{name}/policy",
            policy[:, 3:6],
            expected,
        )

        results.compare(
            f"B/{name}/critic",
            critic[:, 3:6],
            expected,
        )

    env.reset()


# ============================================================
# 13. Test C: Base angular velocity
# ============================================================

def test_angular_velocity(env, robot, results):

    print_section("3. TEST C - BASE ANGULAR VELOCITY")

    cases = [
        (
            "roll_positive",
            2, 0.0,
            [1.0, 0.0, 0.0],
        ),
        (
            "roll_negative",
            2, 0.0,
            [-1.0, 0.0, 0.0],
        ),
        (
            "pitch_positive",
            2, 0.0,
            [0.0, 2.0, 0.0],
        ),
        (
            "pitch_negative",
            2, 0.0,
            [0.0, -2.0, 0.0],
        ),
        (
            "yaw_positive",
            2, 0.0,
            [0.0, 0.0, 3.0],
        ),
        (
            "yaw_negative",
            2, 0.0,
            [0.0, 0.0, -3.0],
        ),
        (
            "rotated_body",
            2, 90.0,
            [1.0, 0.0, 0.0],
        ),
    ]

    for name, axis, angle, omega_w in cases:

        env.reset()

        write_root_state(
            env,
            robot,
            axis=axis,
            angle_deg=angle,
            angular_velocity_w=omega_w,
        )

        rotation = axis_rotation_matrix(
            env,
            axis,
            angle,
        )

        expected = world_to_body(
            rotation,
            batch_vector(env, omega_w),
        )

        policy, critic = get_observations(env)

        print(f"\nCase: {name}")
        print(f"  world angular velocity: {omega_w}")

        results.compare(
            f"C/{name}/policy",
            policy[:, 0:3],
            expected,
        )

        results.compare(
            f"C/{name}/critic",
            critic[:, 0:3],
            expected,
        )

    env.reset()


# ============================================================
# 14. Test D: Base linear velocity
# ============================================================

def test_linear_velocity(env, robot, results):

    print_section("4. TEST D - BASE LINEAR VELOCITY")

    cases = [
        (
            "world_x",
            2, 0.0,
            [0.5, 0.0, 0.0],
        ),
        (
            "world_y",
            2, 0.0,
            [0.0, -0.3, 0.0],
        ),
        (
            "world_z",
            2, 0.0,
            [0.0, 0.0, 0.2],
        ),
        (
            "yaw_90",
            2, 90.0,
            [0.5, 0.0, 0.0],
        ),
        (
            "yaw_minus_90",
            2, -90.0,
            [0.5, 0.0, 0.0],
        ),
        (
            "pitch_30",
            1, 30.0,
            [0.5, 0.0, 0.0],
        ),
    ]

    for name, axis, angle, velocity_w in cases:

        env.reset()

        write_root_state(
            env,
            robot,
            axis=axis,
            angle_deg=angle,
            linear_velocity_w=velocity_w,
        )

        rotation = axis_rotation_matrix(
            env,
            axis,
            angle,
        )

        expected = world_to_body(
            rotation,
            batch_vector(env, velocity_w),
        )

        _, critic = get_observations(env)

        print(f"\nCase: {name}")
        print(f"  world linear velocity: {velocity_w}")

        results.compare(
            f"D/{name}/critic",
            critic[:, 14:17],
            expected,
        )

    env.reset()


# ============================================================
# 15. Test E: Leg joint positions
# ============================================================

def test_leg_position(env, robot, results):

    print_section("5. TEST E - LEG JOINT POSITION")

    cases = [
        (
            "right_only",
            0.10,
            0.00,
        ),
        (
            "left_only",
            0.00,
            -0.15,
        ),
        (
            "asymmetric",
            0.10,
            -0.15,
        ),
    ]

    for name, right, left in cases:

        env.reset()

        write_joint_state(
            env,
            robot,
            position_offsets={
                "R_J1": right,
                "L_J1": left,
            },
        )

        expected = batch_vector(
            env,
            [right, left],
        )

        policy, critic = get_observations(env)

        results.compare(
            f"E/{name}/policy",
            policy[:, 6:8],
            expected,
        )

        results.compare(
            f"E/{name}/critic",
            critic[:, 6:8],
            expected,
        )

        # Restore a consistent default configuration
        # before any subsequent physics operation.

        write_joint_state(env, robot)

    env.reset()

    results.review(
        "E/physical_leg_direction",
        "Numerical joint order and units are tested. "
        "Physical leg movement and closed-loop IK "
        "consistency will be checked in Step 23-3-7.",
    )


# ============================================================
# 16. Test F: Leg joint velocities
# ============================================================

def test_leg_velocity(env, robot, results):

    print_section("6. TEST F - LEG JOINT VELOCITY")

    env.reset()

    write_joint_state(
        env,
        robot,
        velocity_offsets={
            "R_J1": 0.50,
            "L_J1": -0.75,
        },
    )

    expected = batch_vector(
        env,
        [0.50, -0.75],
    )

    policy, critic = get_observations(env)

    results.compare(
        "F/asymmetric/policy",
        policy[:, 8:10],
        expected,
    )

    results.compare(
        "F/asymmetric/critic",
        critic[:, 8:10],
        expected,
    )

    write_joint_state(env, robot)

    env.reset()


# ============================================================
# 17. Test G: Wheel joint velocities
# ============================================================

def test_wheel_velocity(env, robot, results):

    print_section("7. TEST G - WHEEL JOINT VELOCITY")

    cases = [
        (
            "right_only",
            5.0,
            0.0,
        ),
        (
            "left_only",
            0.0,
            -7.0,
        ),
        (
            "asymmetric",
            5.0,
            -7.0,
        ),
    ]

    for name, right, left in cases:

        env.reset()

        write_joint_state(
            env,
            robot,
            velocity_offsets={
                "R_J5": right,
                "L_J5": left,
            },
        )

        expected = batch_vector(
            env,
            [right, left],
        )

        policy, critic = get_observations(env)

        results.compare(
            f"G/{name}/policy",
            policy[:, 10:12],
            expected,
        )

        results.compare(
            f"G/{name}/critic",
            critic[:, 10:12],
            expected,
        )

        write_joint_state(env, robot)

    env.reset()


# ============================================================
# 18. Test H: Physical wheel rotation
# ============================================================

def run_wheel_motion_case(
    env,
    robot,
    results,
    case_name,
    action_values,
    forward_b,
):

    env.reset()

    # Lift the robot high enough to prevent ground contact
    # during the finite-duration free-fall test.

    duration = args_cli.wheel_steps * env.step_dt

    lift_height = max(
        0.5,
        0.5 * 9.81 * duration**2 + 0.5,
    )

    write_root_state(
        env,
        robot,
        height=lift_height,
    )

    print(f"\nCase: {case_name}")
    print(f"  action       : {action_values}")
    print(f"  lift height  : {lift_height:.4f} m")
    print(f"  duration     : {duration:.4f} s")

    action = batch_vector(
        env,
        action_values,
    )

    wheel_ids = [
        robot.joint_names.index(name)
        for name in WHEEL_JOINT_NAMES
    ]

    initial_pos = as_torch(
        robot.data.joint_pos
    )[:, wheel_ids].clone()

    velocity_history = []
    direction_history = []

    last_obs = None
    interrupted = False

    # Update the camera around the initial lifted robot.
    # Physics is free-floating; no world constraint is added.

    env.sim.set_camera_view(
        eye=[
            0.5,
            0.5,
            lift_height + 0.3,
        ],
        target=[
            0.0,
            0.0,
            lift_height,
        ],
    )

    for step in range(args_cli.wheel_steps):

        if not simulation_app.is_running():

            interrupted = True
            break

        obs, _, terminated, truncated, _ = (
            env.step(action)
        )

        if torch.logical_or(
            as_torch(terminated),
            as_torch(truncated),
        ).any().item():

            interrupted = True

            print(
                "Environment reset occurred during "
                "wheel-motion test."
            )

            break

        last_obs = obs

        wheel_vel = as_torch(
            robot.data.joint_vel
        )[:, wheel_ids].clone()

        velocity_history.append(wheel_vel)

        # Determine relative physical wheel rotation
        # using wheel and supporting-link angular velocities.

        body_ang_vel_w = as_torch(
            robot.data.body_link_ang_vel_w
        )

        root_quat = as_torch(
            robot.data.root_quat_w
        )

        rotation = quaternion_to_matrix_xyzw(
            root_quat
        )

        gravity_b = as_torch(
            robot.data.projected_gravity_b
        )

        forward_w = torch.matmul(
            rotation,
            forward_b.unsqueeze(-1),
        ).squeeze(-1)

        # World upward direction is the opposite
        # of the world gravity direction.

        up_w = batch_vector(
            env,
            [0.0, 0.0, 1.0],
        )

        rolling_components = []

        for prefix in ["R", "L"]:

            wheel_body_id = robot.body_names.index(
                f"{prefix}_Wheel_Group"
            )

            support_body_id = robot.body_names.index(
                f"{prefix}_Wheel_Link"
            )

            relative_omega_w = (
                body_ang_vel_w[:, wheel_body_id, :]
                - body_ang_vel_w[:, support_body_id, :]
            )

            # No-slip axle translation direction:
            # v = radius * (omega cross up).
            #
            # Radius is omitted because only the
            # sign of the rolling direction is needed.

            rolling_direction_w = torch.cross(
                relative_omega_w,
                up_w,
                dim=-1,
            )

            forward_component = (
                rolling_direction_w * forward_w
            ).sum(dim=-1)

            rolling_components.append(
                forward_component
            )

        direction_history.append(
            torch.stack(
                rolling_components,
                dim=-1,
            ).clone()
        )

    if interrupted or not velocity_history:

        results.skip(
            f"H/{case_name}",
            "Physical test was interrupted.",
        )

        return

    velocity_history = torch.stack(
        velocity_history,
        dim=0,
    )

    direction_history = torch.stack(
        direction_history,
        dim=0,
    )

    # Use the last quarter of samples.

    sample_count = max(
        1,
        len(velocity_history) // 4,
    )

    mean_velocity = velocity_history[
        -sample_count:
    ].mean(dim=0)

    mean_rolling = direction_history[
        -sample_count:
    ].mean(dim=0)

    final_pos = as_torch(
        robot.data.joint_pos
    )[:, wheel_ids]

    delta_pos = final_pos - initial_pos

    print("\nPhysical wheel results:")

    print(
        "  target velocity [R,L] :",
        action_values,
    )

    print(
        "  mean joint velocity   :",
        to_list(mean_velocity[0]),
    )

    print(
        "  final joint delta [rad]:",
        to_list(delta_pos[0]),
    )

    print(
        "  rolling sign metric    :",
        to_list(mean_rolling[0]),
    )

    results.check(
        f"H/{case_name}/finite",
        torch.isfinite(
            velocity_history
        ).all().item()
        and torch.isfinite(
            direction_history
        ).all().item(),
    )

    final_policy = as_torch(
        last_obs["policy"]
    )

    results.compare(
        f"H/{case_name}/last_action",
        final_policy[:, 12:14],
        action,
    )

    default_vel = as_torch(
        robot.data.default_joint_vel
    )[:, wheel_ids]

    current_vel = as_torch(
        robot.data.joint_vel
    )[:, wheel_ids]

    results.compare(
        f"H/{case_name}/wheel_observation",
        final_policy[:, 10:12],
        current_vel - default_vel,
    )

    for index, name in enumerate(["R", "L"]):

        target = action_values[index]

        if abs(target) < 1.0e-6:
            continue

        measured = mean_velocity[:, index]

        moving_correctly = torch.all(
            measured * target > 0.0
        ).item()

        results.check(
            f"H/{case_name}/{name}_joint_velocity_sign",
            moving_correctly,
        )

        rolling_metric = mean_rolling[:, index]

        metric_valid = torch.all(
            torch.abs(rolling_metric) > 1.0e-3
        ).item()

        if not metric_valid:

            results.review(
                f"H/{case_name}/{name}_rolling_direction",
                "Physical forward component is too small "
                "to determine its sign reliably.",
            )

            continue

        # Mapping from a positive joint velocity to
        # forward rolling along the inferred body axis.

        mapping = rolling_metric / measured

        mapping_sign = torch.sign(mapping)

        print(
            f"  {name} positive-joint-to-forward sign:",
            to_list(mapping_sign),
        )

        if torch.all(mapping_sign > 0).item():

            print(
                f"  {name}: positive joint velocity "
                "corresponds to forward rolling."
            )

        elif torch.all(mapping_sign < 0).item():

            print(
                f"  {name}: positive joint velocity "
                "corresponds to backward rolling."
            )

        else:

            results.review(
                f"H/{case_name}/{name}_mapping_consistency",
                "Wheel direction differs across environments.",
            )

        results.review(
            f"H/{case_name}/{name}_physical_direction",
            "Confirm the measured rolling direction "
            "against the robot's visual front.",
        )

    # Optional render-only hold.
    # Physics must not advance during this hold.

    for _ in range(args_cli.hold_steps):

        if not simulation_app.is_running():
            break

        env.sim.render()


def test_physical_wheel_direction(
    env,
    robot,
    results,
    forward_b,
):

    print_section("8. TEST H - PHYSICAL WHEEL DIRECTION")

    if args_cli.skip_wheel_motion:

        results.skip(
            "H/physical_wheel_motion",
            "Disabled by --skip_wheel_motion.",
        )

        return

    if forward_b is None:

        results.skip(
            "H/physical_wheel_motion",
            "Forward direction could not be determined.",
        )

        return

    required_bodies = [
        "R_Wheel_Group",
        "L_Wheel_Group",
        "R_Wheel_Link",
        "L_Wheel_Link",
    ]

    if not all(
        name in robot.body_names
        for name in required_bodies
    ):

        results.skip(
            "H/physical_wheel_motion",
            "Required wheel or support bodies are missing.",
        )

        return

    speed = args_cli.wheel_speed

    cases = [
        (
            "right_positive",
            [speed, 0.0],
        ),
        (
            "right_negative",
            [-speed, 0.0],
        ),
        (
            "left_positive",
            [0.0, speed],
        ),
        (
            "left_negative",
            [0.0, -speed],
        ),
    ]

    for name, action in cases:

        run_wheel_motion_case(
            env,
            robot,
            results,
            name,
            action,
            forward_b,
        )

        if not simulation_app.is_running():
            break

    env.reset()


# ============================================================
# 19. Test I: Complete nonzero observation
# ============================================================

def test_full_observation(env, robot, results):

    print_section("9. TEST I - FULL OBSERVATION VECTOR")

    env.reset()

    axis = 1
    angle_deg = 20.0

    linear_w = [0.4, -0.2, 0.1]

    # Nonzero angular velocity.
    angular_w = [0.3, -0.5, 0.7]

    # First write a known root state.

    root_pose, _ = write_root_state(
        env,
        robot,
        axis=axis,
        angle_deg=angle_deg,
        linear_velocity_w=linear_w,
        angular_velocity_w=angular_w,
        height=0.15,
    )

    write_joint_state(
        env,
        robot,
        position_offsets={
            "R_J1": 0.08,
            "L_J1": -0.12,
        },
        velocity_offsets={
            "R_J1": 0.35,
            "L_J1": -0.45,
            "R_J5": 4.0,
            "L_J5": -6.0,
        },
    )

    action = batch_vector(
        env,
        [0.25, -0.50],
    )

    env.action_manager.process_action(action)

    policy, critic = get_observations(env)

    rotation = axis_rotation_matrix(
        env,
        axis,
        angle_deg,
    )

    expected_ang = world_to_body(
        rotation,
        batch_vector(env, angular_w),
    )

    expected_gravity = world_to_body(
        rotation,
        batch_vector(
            env,
            [0.0, 0.0, -1.0],
        ),
    )

    expected_policy = torch.cat(
        [
            expected_ang,
            expected_gravity,
            batch_vector(env, [0.08, -0.12]),
            batch_vector(env, [0.35, -0.45]),
            batch_vector(env, [4.0, -6.0]),
            action,
        ],
        dim=-1,
    )

    expected_linear = world_to_body(
        rotation,
        batch_vector(env, linear_w),
    )

    expected_height = root_pose[:, 2:3]

    expected_critic = torch.cat(
        [
            expected_policy,
            expected_linear,
            expected_height,
        ],
        dim=-1,
    )

    results.check(
        "I/policy_shape",
        policy.shape == (
            env.num_envs,
            ACTOR_OBS_DIM,
        ),
    )

    results.check(
        "I/critic_shape",
        critic.shape == (
            env.num_envs,
            CRITIC_OBS_DIM,
        ),
    )

    results.check(
        "I/policy_dtype",
        policy.dtype == torch.float32,
    )

    results.check(
        "I/critic_dtype",
        critic.dtype == torch.float32,
    )

    results.check(
        "I/policy_finite",
        torch.isfinite(policy).all().item(),
    )

    results.check(
        "I/critic_finite",
        torch.isfinite(critic).all().item(),
    )

    results.compare(
        "I/full_policy_values",
        policy,
        expected_policy,
    )

    results.compare(
        "I/full_critic_values",
        critic,
        expected_critic,
    )

    results.compare(
        "I/actor_critic_common",
        policy,
        critic[:, :ACTOR_OBS_DIM],
    )

    print("\n--- POLICY COMPONENTS ---")

    for name, start, end in [
        ("base_ang_vel", 0, 3),
        ("projected_gravity", 3, 6),
        ("leg_pos", 6, 8),
        ("leg_vel", 8, 10),
        ("wheel_vel", 10, 12),
        ("last_action", 12, 14),
    ]:

        print(
            f"{name:20s}: "
            f"{to_list(policy[0, start:end])}"
        )

    print("\n--- CRITIC ADDITIONAL COMPONENTS ---")

    print(
        "base_lin_vel:",
        to_list(critic[0, 14:17]),
    )

    print(
        "base_height:",
        to_list(critic[0, 17:18]),
    )

    # Restore consistent default joint state before
    # resetting or advancing simulation.

    write_joint_state(env, robot)

    env.reset()


# ============================================================
# 20. Main
# ============================================================

def main():

    if args_cli.num_envs < 1:

        raise ValueError(
            "--num_envs must be >= 1"
        )

    if not 1 <= args_cli.wheel_steps <= 1000:

        raise ValueError(
            "--wheel_steps must be between 1 and 1000"
        )

    if not 0.0 < args_cli.wheel_speed <= 10.0:

        raise ValueError(
            "--wheel_speed must be > 0 and <= 10 rad/s"
        )

    if args_cli.hold_steps < 0:

        raise ValueError(
            "--hold_steps must be >= 0"
        )

    print_section("TEST 23-3-6")

    print("XGO-Rider Observation Physical Validation")

    print(f"Robot config : {args_cli.robot_cfg}")
    print(f"Environments : {args_cli.num_envs}")

    env_cfg = PhysicalValidationEnvCfg()

    env_cfg.scene.num_envs = args_cli.num_envs

    env_cfg.sim.device = args_cli.device

    env = ManagerBasedRLEnv(
        cfg=env_cfg,
    )

    results = TestResults()

    try:

        env.reset()

        robot = env.scene["robot"]

        forward_b = test_body_axes(
            env,
            robot,
            results,
        )

        test_projected_gravity(
            env,
            robot,
            results,
        )

        test_angular_velocity(
            env,
            robot,
            results,
        )

        test_linear_velocity(
            env,
            robot,
            results,
        )

        test_leg_position(
            env,
            robot,
            results,
        )

        test_leg_velocity(
            env,
            robot,
            results,
        )

        test_wheel_velocity(
            env,
            robot,
            results,
        )

        test_physical_wheel_direction(
            env,
            robot,
            results,
            forward_b,
        )

        test_full_observation(
            env,
            robot,
            results,
        )

        success = results.summary()

    finally:

        env.close()

    return success


# ============================================================
# 21. Entry point
# ============================================================

if __name__ == "__main__":

    try:

        success = main()

    finally:

        simulation_app.close()

    raise SystemExit(
        0 if success else 1
    )

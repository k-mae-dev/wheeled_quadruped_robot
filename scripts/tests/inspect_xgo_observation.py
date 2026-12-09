
"""
Test 23-3-2-A
XGO-Rider Observation Source Inspection

Purpose:
    Inspect articulation data required for Balance Task.

Checks:
    - Body names
    - Joint names and indices
    - Actuator configuration
    - Joint position and velocity
    - Root state
    - Projected gravity
    - Tensor shapes
    - NaN / Inf

No reinforcement learning is performed.
"""

import argparse
import importlib

from isaaclab.app import AppLauncher


# ============================================================
# 1. Command-line arguments
# ============================================================

parser = argparse.ArgumentParser(
    description="Inspect XGO-Rider observation sources."
)

parser.add_argument(
    "--num_envs",
    type=int,
    default=1,
    help="Number of environments.",
)

parser.add_argument(
    "--robot_cfg",
    type=str,
    required=True,
    help="Robot configuration as module:variable.",
)

parser.add_argument(
    "--settle_steps",
    type=int,
    default=0,
    help="Number of physics steps before inspection.",
)

AppLauncher.add_app_launcher_args(parser)

args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


# ============================================================
# 2. Imports after Simulation App initialization
# ============================================================

import torch

import isaaclab.sim as sim_utils

from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import (
    InteractiveScene,
    InteractiveSceneCfg,
)
from isaaclab.utils import configclass


# ============================================================
# 3. Load existing Robot Configuration
# ============================================================

def load_robot_cfg(cfg_path):
    """
    Load existing ArticulationCfg.

    Format:
        module_name:configuration_variable
    """

    module_name, variable_name = cfg_path.rsplit(":", 1)

    module = importlib.import_module(module_name)

    robot_cfg = getattr(module, variable_name)

    return robot_cfg


ROBOT_CFG = load_robot_cfg(args_cli.robot_cfg)


# ============================================================
# 4. Scene Configuration
# ============================================================

@configclass
class XGOInspectionSceneCfg(InteractiveSceneCfg):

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
        prim_path="{ENV_REGEX_NS}/XGO_RIDER"
    )


# ============================================================
# 5. Output utility functions
# ============================================================

def print_section(title):

    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def to_list(tensor):

    return tensor.detach().cpu().tolist()

def print_tensor(name, tensor, expected_shape=None):

    # Isaac Lab 3.x:
    # Convert ProxyArray to PyTorch Tensor.
    if not isinstance(tensor, torch.Tensor):
        if hasattr(tensor, "torch"):
            tensor = tensor.torch
        else:
            raise TypeError(
                f"Unsupported data type: {type(tensor)}"
            )

    print(f"\n{name}")
    print(f"  shape    : {tuple(tensor.shape)}")
    print(f"  dtype    : {tensor.dtype}")
    print(f"  device   : {tensor.device}")
    print(f"  env[0]   : {to_list(tensor[0])}")

    finite = torch.isfinite(tensor).all().item()

    print(f"  finite   : {'PASS' if finite else 'FAIL'}")

    shape_ok = True

    if expected_shape is not None:

        shape_ok = tuple(tensor.shape) == expected_shape

        print(f"  expected : {expected_shape}")
        print(
            f"  shape    : "
            f"{'PASS' if shape_ok else 'FAIL'}"
        )

    return finite and shape_ok

# ============================================================
# 6. Articulation inspection
# ============================================================

def inspect_articulation(robot):

    print_section("1. ARTICULATION INFORMATION")

    print(f"Number of instances : {robot.num_instances}")
    print(f"Number of bodies    : {len(robot.body_names)}")
    print(f"Number of joints    : {len(robot.joint_names)}")

    print("\n--- BODY NAMES ---")

    for body_id, body_name in enumerate(robot.body_names):

        print(f"[{body_id:02d}] {body_name}")

    print("\n--- JOINT NAMES ---")

    for joint_id, joint_name in enumerate(robot.joint_names):

        print(f"[{joint_id:02d}] {joint_name}")


# ============================================================
# 7. Actuator inspection
# ============================================================

def inspect_actuators(robot):

    print_section("2. ACTUATOR INFORMATION")

    print(f"Number of actuators : {len(robot.actuators)}")

    for actuator_name, actuator in robot.actuators.items():

        print(f"\nActuator name : {actuator_name}")
        print(f"Actuator type : {type(actuator).__name__}")

        print(f"Joint names   : {actuator.joint_names}")
        print(f"Joint indices : {actuator.joint_indices}")

        # Print parameters only if available.
        for parameter_name in [
            "stiffness",
            "damping",
            "effort_limit",
            "velocity_limit",
        ]:

            value = getattr(
                actuator,
                parameter_name,
                None,
            )

            if value is None:
                continue

            if isinstance(value, torch.Tensor):

                value = value.detach().cpu()

                # Print one environment if batched.
                if value.ndim >= 2:
                    value = value[0]

                value = value.tolist()

            print(f"{parameter_name:15s}: {value}")


# ============================================================
# 8. Joint state inspection
# ============================================================

def inspect_joint_states(robot):

    print_section("3. JOINT STATE INFORMATION")

    joint_pos = robot.data.joint_pos
    joint_vel = robot.data.joint_vel

    default_joint_pos = robot.data.default_joint_pos
    default_joint_vel = robot.data.default_joint_vel

    joint_pos_rel = joint_pos - default_joint_pos
    joint_vel_rel = joint_vel - default_joint_vel

    print("Position unit : rad")
    print("Velocity unit : rad/s")
    print("Target        : Revolute joints")
    print("Environment   : 0")

    for joint_id, joint_name in enumerate(robot.joint_names):

        print(f"\n[{joint_id:02d}] {joint_name}")

        print(
            f"  position         : "
            f"{joint_pos[0, joint_id].item():+.6f}"
        )

        print(
            f"  default_position : "
            f"{default_joint_pos[0, joint_id].item():+.6f}"
        )

        print(
            f"  relative_position: "
            f"{joint_pos_rel[0, joint_id].item():+.6f}"
        )

        print(
            f"  velocity         : "
            f"{joint_vel[0, joint_id].item():+.6f}"
        )

        print(
            f"  default_velocity : "
            f"{default_joint_vel[0, joint_id].item():+.6f}"
        )

        print(
            f"  relative_velocity: "
            f"{joint_vel_rel[0, joint_id].item():+.6f}"
        )


# ============================================================
# 9. Root state inspection
# ============================================================

def inspect_root_state(robot):

    print_section("4. ROOT STATE INFORMATION")

    data = robot.data

    print("\nRoot position [World, m]")
    print(to_list(data.root_pos_w[0]))

    print("\nRoot quaternion [World, xyzw]")
    print(to_list(data.root_quat_w[0]))

    print("\nRoot angular velocity [Body, rad/s]")
    print(to_list(data.root_ang_vel_b[0]))

    print("\nRoot linear velocity [Body, m/s]")
    print(to_list(data.root_lin_vel_b[0]))

    print("\nProjected gravity [Body, dimensionless]")
    print(to_list(data.projected_gravity_b[0]))

    gravity_norm = torch.linalg.vector_norm(
        data.projected_gravity_b,
        dim=-1,
    )

    print("\nProjected gravity norm")
    print(f"  env[0] : {gravity_norm[0].item():.6f}")

    # Angle between body +Z and world +Z,
    # assuming gravity points toward world -Z.

    upright_cos = (
        -data.projected_gravity_b[:, 2]
        / gravity_norm.clamp_min(1.0e-8)
    )

    upright_cos = torch.clamp(
        upright_cos,
        min=-1.0,
        max=1.0,
    )

    tilt_angle = torch.rad2deg(
        torch.acos(upright_cos)
    )

    print("\nBody Z-axis tilt from vertical")
    print(f"  env[0] : {tilt_angle[0].item():.6f} deg")


# ============================================================
# 10. Tensor validation
# ============================================================

def validate_tensors(robot):

    print_section("5. TENSOR VALIDATION")

    n = robot.num_instances
    j = len(robot.joint_names)

    data = robot.data

    tensor_specs = [
        ("root_pos_w", data.root_pos_w, (n, 3)),
        ("root_quat_w", data.root_quat_w, (n, 4)),
        ("root_ang_vel_b", data.root_ang_vel_b, (n, 3)),
        ("root_lin_vel_b", data.root_lin_vel_b, (n, 3)),
        (
            "projected_gravity_b",
            data.projected_gravity_b,
            (n, 3),
        ),
        ("joint_pos", data.joint_pos, (n, j)),
        ("joint_vel", data.joint_vel, (n, j)),
        (
            "default_joint_pos",
            data.default_joint_pos,
            (n, j),
        ),
        (
            "default_joint_vel",
            data.default_joint_vel,
            (n, j),
        ),
        (
            "joint_pos_rel",
            data.joint_pos - data.default_joint_pos,
            (n, j),
        ),
        (
            "joint_vel_rel",
            data.joint_vel - data.default_joint_vel,
            (n, j),
        ),
        (
            "base_height",
            data.root_pos_w[:, 2:3],
            (n, 1),
        ),
    ]

    results = []

    for name, tensor, expected_shape in tensor_specs:

        result = print_tensor(
            name,
            tensor,
            expected_shape,
        )

        results.append((name, result))

    return results


# ============================================================
# 11. Observation candidate inspection
# ============================================================

def inspect_observation_candidates(robot):

    print_section("6. OBSERVATION CANDIDATES")

    data = robot.data
    n = robot.num_instances

    base_ang_vel = data.root_ang_vel_b
    projected_gravity = data.projected_gravity_b

    joint_pos_rel = (
        data.joint_pos - data.default_joint_pos
    )

    joint_vel_rel = (
        data.joint_vel - data.default_joint_vel
    )

    base_lin_vel = data.root_lin_vel_b
    base_height = data.root_pos_w[:, 2:3]

    # Joint selection will be defined after inspection.
    # These tensors currently contain all joints.

    print("\n--- ACTOR CANDIDATES ---")

    print_tensor(
        "OBS-01: base_ang_vel",
        base_ang_vel,
        (n, 3),
    )

    print_tensor(
        "OBS-02: projected_gravity",
        projected_gravity,
        (n, 3),
    )

    print_tensor(
        "OBS-03: joint_pos_rel (all joints)",
        joint_pos_rel,
    )

    print_tensor(
        "OBS-04/05: joint_vel_rel (all joints)",
        joint_vel_rel,
    )

    print("\nOBS-06: last_action")
    print("  status : NOT AVAILABLE")
    print("  reason : Action Manager is not initialized.")
    print("  check  : Deferred until MDP integration.")

    print("\n--- CRITIC ADDITIONAL CANDIDATES ---")

    print_tensor(
        "OBS-10: base_lin_vel",
        base_lin_vel,
        (n, 3),
    )

    print_tensor(
        "OBS-11: base_height",
        base_height,
        (n, 1),
    )


# ============================================================
# 12. Additional numerical checks
# ============================================================

def validate_root_state(robot):

    print_section("7. ROOT STATE VALIDATION")

    data = robot.data

    gravity_norm = torch.linalg.vector_norm(
        data.projected_gravity_b,
        dim=-1,
    )

    quat_norm = torch.linalg.vector_norm(
        data.root_quat_w,
        dim=-1,
    )

    gravity_error = torch.abs(gravity_norm - 1.0)
    quat_error = torch.abs(quat_norm - 1.0)

    gravity_ok = torch.all(
        gravity_error < 1.0e-4
    ).item()

    quat_ok = torch.all(
        quat_error < 1.0e-4
    ).item()

    print("Projected gravity normalization")
    print(f"  max error : {gravity_error.max().item():.8f}")
    print(f"  result    : {'PASS' if gravity_ok else 'FAIL'}")

    print("\nRoot quaternion normalization")
    print(f"  max error : {quat_error.max().item():.8f}")
    print(f"  result    : {'PASS' if quat_ok else 'FAIL'}")

    angular_speed = torch.linalg.vector_norm(
        data.root_ang_vel_b,
        dim=-1,
    )

    linear_speed = torch.linalg.vector_norm(
        data.root_lin_vel_b,
        dim=-1,
    )

    print("\nRoot angular speed [rad/s]")
    print(f"  env[0] : {angular_speed[0].item():.6f}")
    print(f"  max    : {angular_speed.max().item():.6f}")

    print("\nRoot linear speed [m/s]")
    print(f"  env[0] : {linear_speed[0].item():.6f}")
    print(f"  max    : {linear_speed.max().item():.6f}")

    # Speed is reported only.
    # A self-balancing robot may move or fall
    # without a balancing controller.

    return [
        ("gravity_normalization", gravity_ok),
        ("quaternion_normalization", quat_ok),
    ]


# ============================================================
# 13. Validation summary
# ============================================================

def print_summary(results):

    print_section("8. VALIDATION SUMMARY")

    passed = 0
    failed = 0

    for name, result in results:

        status = "PASS" if result else "FAIL"

        print(f"[{status}] {name}")

        if result:
            passed += 1
        else:
            failed += 1

    print("\n--- TOTAL ---")
    print(f"PASS : {passed}")
    print(f"FAIL : {failed}")
    print(f"TOTAL: {len(results)}")

    if failed == 0:

        print("\nDATA VALIDATION RESULT: PASS")

    else:

        print("\nDATA VALIDATION RESULT: FAIL")

    print("\nManual review required:")
    print("  - Identify left/right wheel joints")
    print("  - Identify driven leg joints")
    print("  - Identify passive leg joints")
    print("  - Confirm default joint positions")
    print("  - Confirm root coordinate convention")
    print("  - Confirm gravity direction")

    print("\nDeferred:")
    print("  - Last action observation")
    print("  - Final Actor/Critic dimensions")
    print("  - Custom IK reset integration")
    print("  - Wheel odometry")

    print("=" * 72)


# ============================================================
# 14. Main
# ============================================================

def main():

    print_section("TEST 23-3-2-A")

    print("XGO-Rider Observation Source Inspection")
    print(f"Requested environments: {args_cli.num_envs}")
    print(f"Robot config: {args_cli.robot_cfg}")
    print(f"Settle steps: {args_cli.settle_steps}")

    if args_cli.num_envs < 1:
        raise ValueError("--num_envs must be >= 1")

    if args_cli.settle_steps < 0:
        raise ValueError("--settle_steps must be >= 0")

    # --------------------------------------------------------
    # Simulation
    # --------------------------------------------------------

    sim_cfg = sim_utils.SimulationCfg(
        dt=0.005,
        device=args_cli.device,
    )

    sim = sim_utils.SimulationContext(sim_cfg)

    sim.set_camera_view(
        eye=[0.6, 0.6, 0.4],
        target=[0.0, 0.0, 0.15],
    )

    # --------------------------------------------------------
    # Scene
    # --------------------------------------------------------

    scene_cfg = XGOInspectionSceneCfg(
        num_envs=args_cli.num_envs,
        env_spacing=1.0,
    )

    scene = InteractiveScene(scene_cfg)

    sim.reset()

    robot = scene["robot"]

    sim_dt = sim.get_physics_dt()

    # --------------------------------------------------------
    # Reset to configured default state
    # --------------------------------------------------------

    root_state = robot.data.default_root_state.clone()

    root_state[:, :3] += scene.env_origins

    robot.write_root_pose_to_sim(
        root_state[:, :7]
    )

    robot.write_root_velocity_to_sim(
        root_state[:, 7:13]
    )

    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()

    robot.write_joint_state_to_sim(
        joint_pos,
        joint_vel,
    )

    scene.reset()

    # Set actuator targets to default values.

    robot.set_joint_position_target(joint_pos)
    robot.set_joint_velocity_target(joint_vel)

    scene.write_data_to_sim()

    # Refresh scene data.
    scene.update(sim_dt)

    # Optional physics steps.
    for _ in range(args_cli.settle_steps):

        scene.write_data_to_sim()

        sim.step()

        scene.update(sim_dt)

    # --------------------------------------------------------
    # Inspection
    # --------------------------------------------------------

    inspect_articulation(robot)

    inspect_actuators(robot)

    inspect_joint_states(robot)

    inspect_root_state(robot)

    results = validate_tensors(robot)

    inspect_observation_candidates(robot)

    results.extend(
        validate_root_state(robot)
    )

    print_summary(results)


# ============================================================
# 15. Entry point
# ============================================================

if __name__ == "__main__":

    try:
        main()

    finally:
        simulation_app.close()

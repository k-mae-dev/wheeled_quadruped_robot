
"""
Test 23-3-5-A
XGO-Rider Observation Manager Integration Test

Checks:
    - Observation Manager initialization
    - Policy / Critic observation dimensions
    - Observation term order
    - Joint selection
    - Observation values
    - Last action
    - NaN / Inf
    - Observation dtype

This is not a balance performance test.
"""

import argparse
import importlib

from isaaclab.app import AppLauncher

# ============================================================
# 1. Command-line arguments
# ============================================================

parser = argparse.ArgumentParser(
    description="Test XGO-Rider Observation Manager."
)

parser.add_argument(
    "--num_envs",
    type=int,
    default=1,
)

parser.add_argument(
    "--robot_cfg",
    type=str,
    required=True,
    help="Robot configuration: module:variable",
)

AppLauncher.add_app_launcher_args(parser)

args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ============================================================
# 2. Imports after application startup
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
# 4. Scene configuration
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
# 5. Temporary action configuration
# ============================================================

@configclass
class TestActionsCfg:
    """
    Temporary actions for observation testing.

    Final action scale and actuator parameters
    will be defined in Step 23-4.
    """

    wheel_vel = mdp.JointVelocityActionCfg(
        asset_name="robot",
        joint_names=WHEEL_JOINT_NAMES,
        preserve_order=True,
        scale=1.0,
        use_default_offset=False,
    )

# ============================================================
# 6. Temporary reward configuration
# ============================================================

@configclass
class TestRewardsCfg:

    alive = RewTerm(
        func=mdp.is_alive,
        weight=1.0,
    )

# ============================================================
# 7. Temporary termination configuration
# ============================================================

@configclass
class TestTerminationsCfg:

    time_out = DoneTerm(
        func=mdp.time_out,
        time_out=True,
    )

# ============================================================
# 8. Temporary reset configuration
# ============================================================

@configclass
class TestEventsCfg:

    reset_scene = EventTerm(
        func=mdp.reset_scene_to_default,
        mode="reset",
    )

# ============================================================
# 9. Environment configuration
# ============================================================

@configclass
class ObservationTestEnvCfg(ManagerBasedRLEnvCfg):

    scene: TestSceneCfg = TestSceneCfg(
        num_envs=1,
        env_spacing=1.0,
    )

    observations: ObservationsCfg = ObservationsCfg()

    actions: TestActionsCfg = TestActionsCfg()

    rewards: TestRewardsCfg = TestRewardsCfg()

    terminations: TestTerminationsCfg = TestTerminationsCfg()

    events: TestEventsCfg = TestEventsCfg()

    def __post_init__(self):

        self.decimation = 4

        self.episode_length_s = 20.0

        self.sim.dt = 0.005

        self.sim.render_interval = self.decimation

# ============================================================
# 10. Utility functions
# ============================================================

def as_torch(value):
    """
    Convert Isaac Lab 3.x ProxyArray to PyTorch.
    """

    if isinstance(value, torch.Tensor):
        return value

    if hasattr(value, "torch"):
        return value.torch

    raise TypeError(
        f"Unsupported data type: {type(value)}"
    )

def print_section(title):

    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)

def to_list(value):

    return as_torch(value).detach().cpu().tolist()

# ============================================================
# 11. Test result manager
# ============================================================

class TestResults:

    def __init__(self):

        self.results = []

    def check(self, name, condition):

        condition = bool(condition)

        status = "PASS" if condition else "FAIL"

        self.results.append((name, condition))

        print(f"[{status}] {name}")

        return condition

    def compare(
        self,
        name,
        actual,
        expected,
        atol=1.0e-6,
        rtol=1.0e-5,
    ):

        actual = as_torch(actual)
        expected = as_torch(expected)

        if actual.shape != expected.shape:

            self.check(name, False)

            print(f"  actual shape  : {actual.shape}")
            print(f"  expected shape: {expected.shape}")

            return False

        result = torch.allclose(
            actual,
            expected,
            atol=atol,
            rtol=rtol,
        )

        self.check(name, result)

        if actual.numel() > 0:

            max_error = torch.max(
                torch.abs(actual - expected)
            ).item()

            print(f"  max error: {max_error:.8e}")

        return result

    def summary(self):

        print_section("8. VALIDATION SUMMARY")

        for name, result in self.results:

            status = "PASS" if result else "FAIL"

            print(f"[{status}] {name}")

        passed = sum(
            result for _, result in self.results
        )

        failed = len(self.results) - passed

        print("\n--- TOTAL ---")
        print(f"PASS : {passed}")
        print(f"FAIL : {failed}")
        print(f"TOTAL: {len(self.results)}")

        print(
            "\nOBSERVATION TEST RESULT: "
            + ("PASS" if failed == 0 else "FAIL")
        )

        return failed == 0

# ============================================================
# 12. Joint ID resolution
# ============================================================

def resolve_joint_ids(robot, results):

    print_section("2. JOINT SELECTION")

    leg_ids = [
        robot.joint_names.index(name)
        for name in LEG_JOINT_NAMES
    ]

    wheel_ids = [
        robot.joint_names.index(name)
        for name in WHEEL_JOINT_NAMES
    ]

    print(f"Leg joint names   : {LEG_JOINT_NAMES}")
    print(f"Leg joint indices : {leg_ids}")

    print(f"Wheel joint names   : {WHEEL_JOINT_NAMES}")
    print(f"Wheel joint indices : {wheel_ids}")

    results.check(
        "leg_joint_count",
        len(leg_ids) == 2,
    )

    results.check(
        "wheel_joint_count",
        len(wheel_ids) == 2,
    )

    return leg_ids, wheel_ids

# ============================================================
# 13. Observation Manager configuration validation
# ============================================================

def validate_manager(env, results):

    print_section("3. OBSERVATION MANAGER")

    manager = env.observation_manager

    print(manager)

    expected_policy_terms = [
        "base_ang_vel",
        "projected_gravity",
        "leg_pos",
        "leg_vel",
        "wheel_vel",
        "last_action",
    ]

    expected_critic_terms = [
        *expected_policy_terms,
        "base_lin_vel",
        "base_height",
    ]

    actual_terms = manager.active_terms

    print("\nPolicy terms:")
    print(actual_terms["policy"])

    print("\nCritic terms:")
    print(actual_terms["critic"])

    results.check(
        "policy_term_order",
        list(actual_terms["policy"]) == expected_policy_terms,
    )

    results.check(
        "critic_term_order",
        list(actual_terms["critic"]) == expected_critic_terms,
    )

    results.check(
        "action_dimension",
        env.action_manager.total_action_dim == ACTION_DIM,
    )

# ============================================================
# 14. Build expected observations directly
# ============================================================

def build_expected_observations(
    env,
    robot,
    leg_ids,
    wheel_ids,
    expected_action,
):

    data = robot.data

    joint_pos = as_torch(data.joint_pos)
    joint_vel = as_torch(data.joint_vel)

    default_pos = as_torch(data.default_joint_pos)
    default_vel = as_torch(data.default_joint_vel)

    # OBS-01
    base_ang_vel = as_torch(
        data.root_ang_vel_b
    )

    # OBS-02
    projected_gravity = as_torch(
        data.projected_gravity_b
    )

    # OBS-03
    leg_pos = (
        joint_pos[:, leg_ids]
        - default_pos[:, leg_ids]
    )

    # OBS-04
    leg_vel = (
        joint_vel[:, leg_ids]
        - default_vel[:, leg_ids]
    )

    # OBS-05
    wheel_vel = (
        joint_vel[:, wheel_ids]
        - default_vel[:, wheel_ids]
    )

    # OBS-06
    last_action = expected_action

    expected_policy = torch.cat(
        [
            base_ang_vel,
            projected_gravity,
            leg_pos,
            leg_vel,
            wheel_vel,
            last_action,
        ],
        dim=-1,
    )

    # OBS-10
    base_lin_vel = as_torch(
        data.root_lin_vel_b
    )

    # OBS-11
    base_height = as_torch(
        data.root_pos_w
    )[:, 2:3]

    expected_critic = torch.cat(
        [
            expected_policy,
            base_lin_vel,
            base_height,
        ],
        dim=-1,
    )

    return expected_policy, expected_critic

# ============================================================
# 15. Validate observation shape and values
# ============================================================

def validate_observations(
    env,
    obs,
    expected_policy,
    expected_critic,
    results,
    prefix,
):

    policy = as_torch(obs["policy"])
    critic = as_torch(obs["critic"])

    n = env.num_envs

    print(f"\nPolicy shape : {tuple(policy.shape)}")
    print(f"Critic shape : {tuple(critic.shape)}")

    print(f"\nPolicy env[0] : {to_list(policy[0])}")
    print(f"Critic env[0] : {to_list(critic[0])}")

    results.check(
        f"{prefix}/policy_shape",
        tuple(policy.shape) == (n, ACTOR_OBS_DIM),
    )

    results.check(
        f"{prefix}/critic_shape",
        tuple(critic.shape) == (n, CRITIC_OBS_DIM),
    )

    results.check(
        f"{prefix}/policy_dtype",
        policy.dtype == torch.float32,
    )

    results.check(
        f"{prefix}/critic_dtype",
        critic.dtype == torch.float32,
    )

    results.check(
        f"{prefix}/policy_finite",
        torch.isfinite(policy).all().item(),
    )

    results.check(
        f"{prefix}/critic_finite",
        torch.isfinite(critic).all().item(),
    )

    results.compare(
        f"{prefix}/policy_values",
        policy,
        expected_policy,
    )

    results.compare(
        f"{prefix}/critic_values",
        critic,
        expected_critic,
    )

    results.compare(
        f"{prefix}/actor_critic_common",
        policy,
        critic[:, :ACTOR_OBS_DIM],
    )

# ============================================================
# 16. Observation after reset
# ============================================================

def test_reset_observation(
    env,
    robot,
    leg_ids,
    wheel_ids,
    results,
):

    print_section("4. OBSERVATION AFTER RESET")

    obs, _ = env.reset()

    expected_action = torch.zeros(
        (env.num_envs, ACTION_DIM),
        device=env.device,
        dtype=torch.float32,
    )

    expected_policy, expected_critic = (
        build_expected_observations(
            env,
            robot,
            leg_ids,
            wheel_ids,
            expected_action,
        )
    )

    validate_observations(
        env,
        obs,
        expected_policy,
        expected_critic,
        results,
        prefix="reset",
    )

    results.compare(
        "reset/last_action_zero",
        obs["policy"][:, 12:14],
        expected_action,
    )

# ============================================================
# 17. Observation after processing a test action
# ============================================================

def test_action_observation(
    env,
    robot,
    leg_ids,
    wheel_ids,
    results,
):

    print_section("5. LAST ACTION OBSERVATION")

    # Intentionally different values to detect
    # incorrect right / left action order.

    test_action = torch.tensor(
        [[0.25, -0.50]],
        dtype=torch.float32,
        device=env.device,
    ).repeat(env.num_envs, 1)

    print("Input action:")
    print(to_list(test_action[0]))

    # Process action without advancing physics.
    # This isolates Action Manager -> Observation Manager.

    env.action_manager.process_action(test_action)

    obs = env.observation_manager.compute()

    expected_policy, expected_critic = (
        build_expected_observations(
            env,
            robot,
            leg_ids,
            wheel_ids,
            test_action,
        )
    )

    validate_observations(
        env,
        obs,
        expected_policy,
        expected_critic,
        results,
        prefix="action",
    )

    results.compare(
        "action/last_action_values",
        obs["policy"][:, 12:14],
        test_action,
    )

    results.compare(
        "action/critic_last_action_values",
        obs["critic"][:, 12:14],
        test_action,
    )

# ============================================================
# 18. Observation after one physics control step
# ============================================================

def test_step_observation(
    env,
    robot,
    leg_ids,
    wheel_ids,
    results,
):

    print_section("6. OBSERVATION AFTER ENV STEP")

    env.reset()

    test_action = torch.tensor(
        [[0.10, -0.20]],
        dtype=torch.float32,
        device=env.device,
    ).repeat(env.num_envs, 1)

    obs, reward, terminated, truncated, extras = (
        env.step(test_action)
    )

    done = torch.logical_or(
        terminated,
        truncated,
    )

    no_done = not done.any().item()

    results.check(
        "step/no_early_reset",
        no_done,
    )

    if not no_done:

        print(
            "An environment terminated or timed out."
            " Step comparison skipped."
        )

        return

    expected_policy, expected_critic = (
        build_expected_observations(
            env,
            robot,
            leg_ids,
            wheel_ids,
            test_action,
        )
    )

    validate_observations(
        env,
        obs,
        expected_policy,
        expected_critic,
        results,
        prefix="step",
    )

    results.compare(
        "step/last_action_values",
        obs["policy"][:, 12:14],
        test_action,
    )

    print("\nReward:")
    print(to_list(reward))

    print("\nTerminated:")
    print(to_list(terminated))

    print("\nTruncated:")
    print(to_list(truncated))

# ============================================================
# 19. Print observation components
# ============================================================

def print_observation_components(env):

    print_section("7. OBSERVATION COMPONENTS")

    obs, _ = env.reset()

    policy = as_torch(obs["policy"])
    critic = as_torch(obs["critic"])

    print("\n--- POLICY / ACTOR ---")

    components = [
        ("base_ang_vel", 0, 3),
        ("projected_gravity", 3, 6),
        ("leg_pos", 6, 8),
        ("leg_vel", 8, 10),
        ("wheel_vel", 10, 12),
        ("last_action", 12, 14),
    ]

    for name, start, end in components:

        print(
            f"{name:20s} "
            f"[{start:02d}:{end:02d}] "
            f"{to_list(policy[0, start:end])}"
        )

    print("\n--- CRITIC ADDITIONAL OBSERVATIONS ---")

    print(
        "base_lin_vel         [14:17] "
        f"{to_list(critic[0, 14:17])}"
    )

    print(
        "base_height          [17:18] "
        f"{to_list(critic[0, 17:18])}"
    )

# ============================================================
# 20. Main
# ============================================================

def main():

    print_section("1. TEST 23-3-5-A")

    print("XGO-Rider Observation Manager Integration Test")

    print(f"Number of environments: {args_cli.num_envs}")
    print(f"Robot configuration   : {args_cli.robot_cfg}")

    if args_cli.num_envs < 1:

        raise ValueError("--num_envs must be >= 1")

    env_cfg = ObservationTestEnvCfg()

    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device

    env = ManagerBasedRLEnv(cfg=env_cfg)

    results = TestResults()

    try:

        env.reset()

        robot = env.scene["robot"]

        leg_ids, wheel_ids = resolve_joint_ids(
            robot,
            results,
        )

        validate_manager(
            env,
            results,
        )

        test_reset_observation(
            env,
            robot,
            leg_ids,
            wheel_ids,
            results,
        )

        test_action_observation(
            env,
            robot,
            leg_ids,
            wheel_ids,
            results,
        )

        test_step_observation(
            env,
            robot,
            leg_ids,
            wheel_ids,
            results,
        )

        print_observation_components(env)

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

    raise SystemExit(0 if success else 1)

"""
XGO-Rider Balance Task - Observation Configuration

Actor:  14 dimensions
Critic: 18 dimensions

Joint order:
    Right -> Left

Initial training:
    - No observation noise
    - No observation history
    - No observation scaling
    - No position or heading observations
"""

from isaaclab.envs import mdp

from isaaclab.managers import (
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    SceneEntityCfg,
)

from isaaclab.utils import configclass

# ============================================================
# 1. Joint definitions
# ============================================================

LEG_JOINT_NAMES = [
    "R_J1",
    "L_J1",
]

WHEEL_JOINT_NAMES = [
    "R_J5",
    "L_J5",
]

ACTOR_OBS_DIM = 14
CRITIC_OBS_DIM = 18
ACTION_DIM = 2

# ============================================================
# 2. Common observation terms
# ============================================================

@configclass
class CommonObservationsCfg(ObsGroup):
    """
    Observations shared by actor and critic.

    Total: 14 dimensions.
    """

    # --------------------------------------------------------
    # OBS-01: Base angular velocity
    # Shape: (N, 3)
    # Unit: rad/s
    # Frame: Body
    # --------------------------------------------------------

    base_ang_vel = ObsTerm(
        func=mdp.base_ang_vel,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # --------------------------------------------------------
    # OBS-02: Projected gravity
    # Shape: (N, 3)
    # Unit: dimensionless
    # Frame: Body
    # --------------------------------------------------------

    projected_gravity = ObsTerm(
        func=mdp.projected_gravity,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # --------------------------------------------------------
    # OBS-03: Driven leg joint relative position
    # Shape: (N, 2)
    # Unit: rad
    # Order: R_J1, L_J1
    # --------------------------------------------------------

    leg_pos = ObsTerm(
        func=mdp.joint_pos_rel,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=LEG_JOINT_NAMES,
                preserve_order=True,
            ),
        },
    )

    # --------------------------------------------------------
    # OBS-04: Driven leg joint relative velocity
    # Shape: (N, 2)
    # Unit: rad/s
    # Order: R_J1, L_J1
    # --------------------------------------------------------

    leg_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=LEG_JOINT_NAMES,
                preserve_order=True,
            ),
        },
    )

    # --------------------------------------------------------
    # OBS-05: Wheel joint relative velocity
    # Shape: (N, 2)
    # Unit: rad/s
    # Order: R_J5, L_J5
    # --------------------------------------------------------

    wheel_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=WHEEL_JOINT_NAMES,
                preserve_order=True,
            ),
        },
    )

    # --------------------------------------------------------
    # OBS-06: Last action
    # Shape: (N, 2)
    # Unit: dimensionless
    # Order: Right wheel, Left wheel
    # --------------------------------------------------------

    last_action = ObsTerm(
        func=mdp.last_action,
    )

    def __post_init__(self):

        self.concatenate_terms = True
        self.enable_corruption = False

# ============================================================
# 3. Actor observation group
# ============================================================

@configclass
class PolicyCfg(CommonObservationsCfg):
    """
    Policy observations.

    Only onboard-obtainable information is used.
    """

    def __post_init__(self):

        super().__post_init__()

        # Disabled during initial training.
        self.enable_corruption = False

# ============================================================
# 4. Critic observation group
# ============================================================

@configclass
class CriticCfg(CommonObservationsCfg):
    """
    Privileged critic observations.

    Common observations: 14 dimensions
    Additional observations: 4 dimensions
    Total: 18 dimensions
    """

    # --------------------------------------------------------
    # OBS-10: Base linear velocity
    # Shape: (N, 3)
    # Unit: m/s
    # Frame: Body
    # --------------------------------------------------------

    base_lin_vel = ObsTerm(
        func=mdp.base_lin_vel,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # --------------------------------------------------------
    # OBS-11: Base height
    # Shape: (N, 1)
    # Unit: m
    # Frame: World
    # --------------------------------------------------------

    base_height = ObsTerm(
        func=mdp.base_pos_z,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    def __post_init__(self):

        super().__post_init__()

        self.enable_corruption = False

# ============================================================
# 5. Observation configuration
# ============================================================

@configclass
class ObservationsCfg:
    """
    Observation groups for asymmetric actor-critic.
    """

    policy: PolicyCfg = PolicyCfg()

    critic: CriticCfg = CriticCfg()
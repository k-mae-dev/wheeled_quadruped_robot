
"""Robot configuration for XGO-Rider."""

from pathlib import Path

import isaaclab.sim as sim_utils

from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg


# ========================================
# 1. USD asset path
# ========================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

XGO_RIDER_USD_PATH = (
    PROJECT_ROOT
    / "XGO_RIDER"
    / "XGO_RIDER_physic.usd"
)

if not XGO_RIDER_USD_PATH.is_file():
    raise FileNotFoundError(
        f"XGO-Rider USD not found: {XGO_RIDER_USD_PATH}"
    )


# ========================================
# 2. Joint definitions
# ========================================

LEG_JOINT_NAMES = [
    "L_J1",
    "R_J1",
]

WHEEL_JOINT_NAMES = [
    "L_J5",
    "R_J5",
]

PASSIVE_JOINT_NAMES = [
    "L_J2",
    "R_J2",
    "L_J3",
    "R_J3",
]


# ========================================
# 3. Robot configuration
# ========================================

XGO_RIDER_CFG = ArticulationCfg(

    prim_path="/World/XGO_RIDER",

    # USD asset
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(XGO_RIDER_USD_PATH),
    ),

    # Initial state
    init_state=ArticulationCfg.InitialStateCfg(

        pos=(0.0, 0.0, 0.077723),
        rot=(0.0, 0.0, 0.0, 1.0),
        joint_pos={
            ".*": 0.0,
        },
        joint_vel={
            ".*": 0.0,
        },
    ),

    # Actuator configuration
    actuators={

        "legs": ImplicitActuatorCfg(
            joint_names_expr=LEG_JOINT_NAMES,
            stiffness=None,
            damping=None,
        ),

        "wheels": ImplicitActuatorCfg(
            joint_names_expr=WHEEL_JOINT_NAMES,
            stiffness=None,
            damping=None,
        ),

        "passive": ImplicitActuatorCfg(
            joint_names_expr=PASSIVE_JOINT_NAMES,
            stiffness=0.0,
            damping=0.0,
        ),
    },
)

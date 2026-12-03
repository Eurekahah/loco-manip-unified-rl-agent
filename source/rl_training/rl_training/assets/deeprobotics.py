# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, DelayedPDActuatorCfg ,ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from rl_training.assets import ISAACLAB_ASSETS_DATA_DIR

DEEPROBOTICS_LITE3_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_ASSETS_DATA_DIR}/Lite3/Lite3_usd/Lite3.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=1
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.35),
        joint_pos={
            ".*HipX_joint": 0.0,
            ".*HipY_joint": -0.8,
            ".*Knee_joint": 1.6,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.99,
    actuators={
        "Hip": DelayedPDActuatorCfg(
            joint_names_expr=[".*_Hip[X,Y]_joint"],
            effort_limit=24.0,
            velocity_limit=26.2,
            stiffness=30.0,
            damping=1.0,
            friction=0.0,
            armature=0.0,
            min_delay=0,
            max_delay=5,
        ),
        "Knee": DelayedPDActuatorCfg(
            joint_names_expr=[".*_Knee_joint"],
            effort_limit=36.0,
            velocity_limit=17.3,
            stiffness=30.0,
            damping=1.0,
            friction=0.0,
            armature=0.0,
            min_delay=0,
            max_delay=5,
        ),
    },
)

DEEPROBOTICS_M20_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_ASSETS_DATA_DIR}/M20/M20_usd/M20.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=1
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.52),
        joint_pos={
            ".*hipx_joint": 0.0,
            "f[l,r]_hipy_joint": -0.6,
            "h[l,r]_hipy_joint": 0.6,
            "f[l,r]_knee_joint": 1.0,
            "h[l,r]_knee_joint": -1.0,
            ".*wheel_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "joint": DelayedPDActuatorCfg(
            joint_names_expr=[".*hipx_joint", ".*hipy_joint", ".*knee_joint"],
            effort_limit=76.4,
            velocity_limit=22.4,
            stiffness=80.0,
            damping=2.0,
            friction=0.0,
            armature=0.0,
            min_delay=0,
            max_delay=5,
        ),
        "wheel": DelayedPDActuatorCfg(
            joint_names_expr=[".*_wheel_joint"],
            effort_limit=21.6,
            velocity_limit=79.3,
            stiffness=0.0,
            damping=0.6,
            friction=0.0,
            armature=0.00243216,
            min_delay=0,
            max_delay=5,
        ),
    },
)


DEEPROBOTICS_M20_PIPER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        # usd_path=f"{ISAACLAB_ASSETS_DATA_DIR}/M20/usd/M20_assemble.usd",
        # usd_path=f"{ISAACLAB_ASSETS_DATA_DIR}/M20/usd/M20_adjusted.usd",
        usd_path=f"{ISAACLAB_ASSETS_DATA_DIR}/M20_Piper_own/usd/M20_Piper_own.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=1
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.55),
        joint_pos={
            ".*hipx_joint": 0.0,
            "f[l,r]_hipy_joint": -0.6,
            "h[l,r]_hipy_joint": 0.6,
            "f[l,r]_knee_joint": 1.0,
            "h[l,r]_knee_joint": -1.0,
            ".*wheel_joint": 0.0,
            # 机械臂旋转关节
            "arm_joint1": 0.0,       # limit: [-2.618, 2.618]  ✓ 安全
            "arm_joint2": 0.5,       # limit: [0, 3.14]        ⚠️ 边界改为0.1
            "arm_joint3": -0.5,      # limit: [-2.697, 0]      ⚠️ 边界改为-0.1
            "arm_joint4": 0.0,       # limit: [-1.832, 1.832]  ✓ 安全
            "arm_joint5": 0.0,       # limit: [-1.22, 1.22]    ✓ 安全
            "arm_joint6": 0.0,       # limit: [-3.14, 3.14]    ✓ 安全
            # 夹爪prismatic关节
            "gripper_joint1": 0.0,       # limit: [0, 0.05]        ✓ 夹爪闭合
            "gripper_joint2": 0.0,       # limit: [-0.05, 0]       ✓ 夹爪闭合
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "joint": DelayedPDActuatorCfg(
            joint_names_expr=[".*hipx_joint", ".*hipy_joint", ".*knee_joint"],
            effort_limit=76.4,
            velocity_limit=22.4,
            stiffness=80.0,
            damping=2.0,
            friction=0.0,
            armature=0.0,
            min_delay=0,
            max_delay=5,
        ),
        "wheel": DelayedPDActuatorCfg(
            joint_names_expr=[".*_wheel_joint"],
            effort_limit=21.6,
            velocity_limit=79.3,
            stiffness=0.0,
            damping=0.6,
            friction=0.0,
            armature=0.00243216,
            min_delay=0,
            max_delay=5,
        ),
        "piper_arm": DelayedPDActuatorCfg(
            joint_names_expr=["arm_joint[1-6]"],
            effort_limit=100.0,       # 根据 Piper 实际力矩限制填写
            velocity_limit=3.0,     # rad/s
            # ⚠️ 2026-10-08（B2-⑤ / DEF-064）：stiffness 保持 300，**damping 20 → 8**。
            # 开环定目标探针（`probe_arm_pd.py`，同一串已知可达的 EE 目标 + 训练好的站立策略）
            # 实测（有效增益 ≈ 配置值的 1.07~1.13 倍）：
            #   300/20（现状，有效 322/22.5）→ 逐档 |tau| 均 53.4 N·m、**饱和 23.5%**、
            #        静止档 47.6 N·m / |qd| p99 5.0、4 档平均位置误差 4.14 cm
            #   300/12 → 34.3 N·m、饱和 0%、2.71 cm
            #   300/8  → **22.5 N·m、饱和 0%、2.19 cm**（本次采用）
            #   150/8  → 21.0 N·m、饱和 0%、**2.89 cm**（再降刚度只会让跟踪变差）
            # 另：`max_delay` 0~5 → 0~0 几乎无变化 ⇒ 颤振**不是**延迟造成的，是阻尼项太大
            # （|qd| 到 5 rad/s 时 20×5 = 100 N·m = 满限幅）。
            # 注意：臂仍会贴 `joint_vel_limits`（joint1~5 是 5.0 rad/s，cfg 里写 3.0）
            # ⇒ 速度那条要另想办法（B2-⑤ 的 IK 限速/力矩层），不是 PD 能解决的。
            stiffness=300.0,
            damping=8,
            friction=0.01,
            armature=0.01,
            min_delay=0,
            max_delay=5,
        ),
        "piper_gripper": DelayedPDActuatorCfg(
            joint_names_expr=["gripper_joint[1-2]"],
            effort_limit=10.0,       # 根据 Piper 实际力矩限制填写
            velocity_limit=1.0,     # rad/s
            # ⚠️ 2026-10-08（B2-④ / DEF-058）：原值 4000 / 200 实测**长期顶满 10 N·m**
            # （饱和 88%/84%）。扫描结论（64 envs × 900 步，`logs/smoke/cloud_batch2.log`）：
            #   k4000 c200 → 饱和 88/84%、|tau|均 9.2 N·m（现状）
            #   k4000 c40  → 饱和 47/44%、|tau|均 6.0
            #   k4000 c12.6（临界阻尼）→ 饱和 6/3%、|tau|均 2.1
            #   k1000 c20  → 饱和 12/12%、|tau|均 2.8
            #   k286  c5   → 饱和 **0/0%**、|tau|均 **0.5**、|qd| p99 0.5 rad/s（限幅 1.0）
            # 取"行程匹配"刚度：夹爪行程 0.035 rad，满行程误差刚好给到限幅 10 N·m
            # ⇒ 夹持力上限不变（仍能顶到 10 N·m），但**不再长期饱和**、速度也在限幅内。
            # 阻尼取 ζ≈1.5（armature=0.01 下 c_crit≈3.4，取 5）。
            # 保守替代（只想改阻尼）：k=4000 / c=12.6，饱和也能从 88% 降到 6%。
            stiffness=286.0,
            damping=5.0,
            friction=0.01,
            armature=0.01,
            min_delay=0,
            max_delay=5,
        ),
        # "piper_arm": ImplicitActuatorCfg(
        #     joint_names_expr=["arm_joint[1-6]"],
        #     effort_limit_sim=100.0,       # 力矩限制（仿真）
        #     velocity_limit_sim=3.0,     # rad/s
        #     stiffness=40.0, # 20  # 在ImplicitActuatorCfg不生效，用DelayedPDActuatorCfg在60-100
        #     damping=8.0, # 0.1  # 用DelayedPDActuatorCfg在0-20
        #     friction=0.01,
        #     armature=0.01,
        #     # min_delay=0,
        #     # max_delay=4,
        # ),


        # # 新增：夹爪（如果是位置控制）
        # "piper_gripper": ImplicitActuatorCfg(
        #     joint_names_expr=["gripper_joint[1-2]"],
        #     effort_limit_sim=100.0,
        #     velocity_limit_sim=1.0,
        #     stiffness=4000.0,
        #     damping=200.0,
        #     friction=0.0,
        #     armature=0.0,
        #     # min_delay=0,
        #     # max_delay=5,
        # ),
    },
)

PIPER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_ASSETS_DATA_DIR}/M20/M20_usd/Piper.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=1
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={
            # 机械臂旋转关节
            "arm_joint1": 0.0,       # limit: [-2.618, 2.618]  ✓ 安全
            "arm_joint2": 0.0,       # limit: [0, 3.14]        ⚠️ 边界改为0.1
            "arm_joint3": 0.0,      # limit: [-2.697, 0]      ⚠️ 边界改为-0.1
            "arm_joint4": 0.0,       # limit: [-1.832, 1.832]  ✓ 安全
            "arm_joint5": 0.0,       # limit: [-1.22, 1.22]    ✓ 安全
            "arm_joint6": 0.0,       # limit: [-3.14, 3.14]    ✓ 安全
            # 夹爪prismatic关节
            "gripper_joint1": 0.0,       # limit: [0, 0.05]        ✓ 夹爪闭合
            "gripper_joint2": 0.0,       # limit: [-0.05, 0]       ✓ 夹爪闭合
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=1.0,
    actuators={
        "piper_arm": ImplicitActuatorCfg(
            joint_names_expr=["arm_joint[1-6]"],
            effort_limit=100.0,       # 根据 Piper 实际力矩限制填写
            velocity_limit=3.0,     # rad/s
            stiffness=400.0, # 20
            damping=80.0, # 0.1
            friction=0.01,
            armature=0.01,
            # min_delay=0,
            # max_delay=0,
        ),


        # 新增：夹爪（如果是位置控制）
        "piper_gripper": ImplicitActuatorCfg(
            joint_names_expr=["gripper_joint[1-2]"],
            effort_limit=100.0,
            velocity_limit=1.0,
            stiffness=4000.0,
            damping=200.0,
            friction=0.0,
            armature=0.0,
            # min_delay=0,
            # max_delay=5,
        ),
    },
)


##
# AS2-W X + Piper X（由单一 URDF 直接导入）
##

# URDF 由 scripts/tools/build_as2w_piperx_urdf.py 生成：AS2-W X 本体 + Piper X 臂，
# 安装位/网格自检见 docs/as2w_piperx_assembly_zh.md。
AS2W_PIPERX_URDF_PATH = f"{ISAACLAB_ASSETS_DATA_DIR}/AS2W_PiperX/urdf/AS2W_PiperX.urdf"
"""Path to the assembled AS2-W X + Piper X URDF."""

# 静止站立姿态（零点由 FK + 网格接触面核算，见 docs/as2w_piperx_assembly_zh.md）：
#   - 髋 ±0.10 rad：轻微外八，轮心 y≈±0.20 m（髋=0 时轮心 y=±0.165 m 是机构固有偏移）；
#   - 大腿 0.44 / 小腿 -0.88 ⇒ 轮心 x=±0.212 m（正好在髋轴正下方），支撑多边形前后对称；
#     （小腿关节 URDF 上限是 -0.8133，必须比它更弯，故不能取 -0.80）
#   - 轮心相对 base_link z≈-0.379 m ⇒ base_link 离地 ≈0.449 m（init_state 给 0.45 m）。
AS2W_PIPERX_STAND_JOINT_POS = {
    "FL_hip": 0.10,
    "RL_hip": 0.10,
    "FR_hip": -0.10,
    "RR_hip": -0.10,
    "FL_thigh": 0.44,
    "FR_thigh": 0.44,
    "RL_thigh": 0.44,
    "RR_thigh": 0.44,
    "FL_calf": -0.88,
    "FR_calf": -0.88,
    "RL_calf": -0.88,
    "RR_calf": -0.88,
    "FL_foot": 0.0,
    "FR_foot": 0.0,
    "RL_foot": 0.0,
    "RR_foot": 0.0,
    # 肘抬起、末端朝前上方：末端在 base 系约 (0.15, 0.0, 0.43) m，离机身与雷达罩最近 >30 mm
    "arm_joint1": 0.0,
    "arm_joint2": 0.5,
    "arm_joint3": -0.5,
    "arm_joint4": 0.0,
    "arm_joint5": 0.0,
    "arm_joint6": 0.0,
    "gripper_joint1": 0.0,
    "gripper_joint2": 0.0,
}
"""Default joint positions (rad / m) of the AS2-W X + Piper X standing pose."""


AS2W_PIPERX_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=AS2W_PIPERX_URDF_PATH,
        # 转换结果缓存到资产目录：只在 URDF/转换参数变化时重新生成
        usd_dir=f"{ISAACLAB_ASSETS_DATA_DIR}/AS2W_PiperX/usd",
        force_usd_conversion=False,
        make_instanceable=True,
        fix_base=False,
        # 不合并 fixed joint，保留 base_to_arm / JT128 / joint6_to_gripper_base 的真实装配层级
        merge_fixed_joints=False,
        self_collision=False,
        collider_type="convex_hull",
        # 关节驱动完全交给下面的 actuator（URDF 里没有可靠的 PD 增益）
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            target_type="none",
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=2
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.45),
        joint_pos=AS2W_PIPERX_STAND_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        # 髋/大腿：URDF 60 N·m / 25 rad/s
        "hip_thigh": DelayedPDActuatorCfg(
            joint_names_expr=[".*_hip", ".*_thigh"],
            effort_limit=60.0,
            velocity_limit=25.0,
            stiffness=250.0,
            damping=6.0,
            friction=0.0,
            armature=0.01,
            min_delay=0,
            max_delay=0,
        ),
        # 小腿：URDF 90 N·m / 16.67 rad/s
        "calf": DelayedPDActuatorCfg(
            joint_names_expr=[".*_calf"],
            effort_limit=90.0,
            velocity_limit=16.67,
            stiffness=250.0,
            damping=6.0,
            friction=0.0,
            armature=0.01,
            min_delay=0,
            max_delay=0,
        ),
        # 轮：纯阻尼（Kp=0），零速指令下相当于被动滚动 + 轻微刹车
        "wheel": DelayedPDActuatorCfg(
            joint_names_expr=[".*_foot"],
            effort_limit=15.0,
            velocity_limit=98.47,
            stiffness=0.0,
            damping=0.6,
            friction=0.0,
            armature=0.00243216,
            min_delay=0,
            max_delay=0,
        ),
        # Piper X 臂：用隐式驱动（PhysX 自带隐式 PD）。
        # 显式 DelayedPDActuator 在 5 ms 步长下对 Piper X 这种小惯量关节（I≈3e-4 kg·m²）
        # 会自激：关节在 ±10 rad/s 抖动、力矩顶满 100 N·m（实测过 300/8、无延迟也不行）。
        # 隐式驱动实测 300/8 时关节静止误差 <1e-3 rad、机身角速度 4e-3 rad/s。
        "piper_arm": ImplicitActuatorCfg(
            joint_names_expr=["arm_joint[1-6]"],
            effort_limit_sim=100.0,
            velocity_limit_sim=3.0,
            stiffness=300.0,
            damping=8.0,
            friction=0.01,
            armature=0.01,
        ),
        # Piper X 夹爪：286/5（行程匹配刚度，实测不长期饱和）
        "piper_gripper": ImplicitActuatorCfg(
            joint_names_expr=["gripper_joint[1-2]"],
            effort_limit_sim=10.0,
            velocity_limit_sim=1.0,
            stiffness=286.0,
            damping=5.0,
            friction=0.01,
            armature=0.01,
        ),
    },
)
"""AS2-W X + Piper X articulation: 24 DOF (16 leg + 4 wheel + 6 arm + 2 gripper)."""


##
# AS2-W X + Piper X, head-mount variant（狗头安装版；原版 AS2W_PiperX 保持不变）
##

# 与 AS2W_PiperX 的唯一几何差异：base_to_arm 从车身中部 (0, 0, 0.0798) 前移到
# 前传感器罩（“狗头”）上方 (0.20, 0, 0.145)。安装板足迹 x ∈ [0.1415, 0.24]，
# y ∈ [-0.04, 0.04]；头顶最高点 z = 0.1326 m，安装面留 12.4 mm 间隙。
# 铝支架尚未建模，当前等价于刚性支架；后续如要模拟支架柔性，可在此 fixed joint
# 位置替换为带刚度/阻尼的被动自由度。
AS2W_PIPERX_HEADMOUNT_URDF_PATH = (
    f"{ISAACLAB_ASSETS_DATA_DIR}/AS2W_PiperX_HeadMount/urdf/AS2W_PiperX_HeadMount.urdf"
)
"""Path to the assembled AS2-W X + Piper X head-mount URDF."""

AS2W_PIPERX_HEADMOUNT_STAND_JOINT_POS = dict(AS2W_PIPERX_STAND_JOINT_POS)
"""Default joint positions of the head-mount variant (same standing pose as the original)."""


AS2W_PIPERX_HEADMOUNT_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=AS2W_PIPERX_HEADMOUNT_URDF_PATH,
        usd_dir=f"{ISAACLAB_ASSETS_DATA_DIR}/AS2W_PiperX_HeadMount/usd",
        force_usd_conversion=False,
        make_instanceable=True,
        fix_base=False,
        merge_fixed_joints=False,
        self_collision=False,
        collider_type="convex_hull",
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            target_type="none",
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=2
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.45),
        joint_pos=AS2W_PIPERX_HEADMOUNT_STAND_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "hip_thigh": DelayedPDActuatorCfg(
            joint_names_expr=[".*_hip", ".*_thigh"],
            effort_limit=60.0,
            velocity_limit=25.0,
            stiffness=250.0,
            damping=6.0,
            friction=0.0,
            armature=0.01,
            min_delay=0,
            max_delay=0,
        ),
        "calf": DelayedPDActuatorCfg(
            joint_names_expr=[".*_calf"],
            effort_limit=90.0,
            velocity_limit=16.67,
            stiffness=250.0,
            damping=6.0,
            friction=0.0,
            armature=0.01,
            min_delay=0,
            max_delay=0,
        ),
        "wheel": DelayedPDActuatorCfg(
            joint_names_expr=[".*_foot"],
            effort_limit=15.0,
            velocity_limit=98.47,
            stiffness=0.0,
            damping=0.6,
            friction=0.0,
            armature=0.00243216,
            min_delay=0,
            max_delay=0,
        ),
        # Piper X 小惯量关节必须用隐式驱动；参数与原版一致。
        "piper_arm": ImplicitActuatorCfg(
            joint_names_expr=["arm_joint[1-6]"],
            effort_limit_sim=100.0,
            velocity_limit_sim=3.0,
            stiffness=300.0,
            damping=8.0,
            friction=0.01,
            armature=0.01,
        ),
        "piper_gripper": ImplicitActuatorCfg(
            joint_names_expr=["gripper_joint[1-2]"],
            effort_limit_sim=10.0,
            velocity_limit_sim=1.0,
            stiffness=286.0,
            damping=5.0,
            friction=0.01,
            armature=0.01,
        ),
    },
)
"""AS2-W X + Piper X head-mount articulation: 24 DOF, same control layout as AS2W_PIPERX_CFG."""


# --------------------------------------------------------------------------- #
# AS2W-PiperX-HeadMount-D435: head mount + milled D435 camera bracket
# --------------------------------------------------------------------------- #
AS2W_PIPERX_HEADMOUNT_D435_URDF_PATH = (
    f"{ISAACLAB_ASSETS_DATA_DIR}/AS2W_PiperX_HeadMount_D435/urdf/AS2W_PiperX_HeadMount_D435.urdf"
)
"""Path to the head-mount + front D435 bracket URDF."""

# Same 24 actuated joints as HeadMount.  Only the fixed base_to_arm pose changed
# (0.20/0.145 -> 0.215/0.1475) and three fixed accessory links were appended.
# Observation / action / actuator layout is therefore bit-identical to
# AS2W_PIPERX_HEADMOUNT_CFG, so HeadMount checkpoints load unchanged.
AS2W_PIPERX_HEADMOUNT_D435_CFG = AS2W_PIPERX_HEADMOUNT_CFG.replace(
    spawn=AS2W_PIPERX_HEADMOUNT_CFG.spawn.replace(
        asset_path=AS2W_PIPERX_HEADMOUNT_D435_URDF_PATH,
        usd_dir=f"{ISAACLAB_ASSETS_DATA_DIR}/AS2W_PiperX_HeadMount_D435/usd",
    ),
)
"""AS2-W X + Piper X head-mount + D435 bracket; 24 DOF, HeadMount-compatible."""


# --------------------------------------------------------------------------- #
# AS2W-PiperX-HeadMount-H85D435: full AS2_H85_D435 platform + D435 camera
# --------------------------------------------------------------------------- #
AS2W_PIPERX_HEADMOUNT_H85D435_URDF_PATH = (
    f"{ISAACLAB_ASSETS_DATA_DIR}/AS2W_PiperX_HeadMount_H85D435/urdf/AS2W_PiperX_HeadMount_H85D435.urdf"
)
"""Path to the full low-profile H85 platform + D435 URDF."""

# Same 24 actuated joints.  The fixed chain is now
# base_link -> h85_platform_link -> arm_base_link; the arm seat is at the CAD
# position (148, 0, 89) mm on the platform, so the 39 mm arm/bracket relation is
# exact.  Observation / action / actuator layout is unchanged, so HeadMount
# checkpoints still load.
AS2W_PIPERX_HEADMOUNT_H85D435_CFG = AS2W_PIPERX_HEADMOUNT_CFG.replace(
    spawn=AS2W_PIPERX_HEADMOUNT_CFG.spawn.replace(
        asset_path=AS2W_PIPERX_HEADMOUNT_H85D435_URDF_PATH,
        usd_dir=f"{ISAACLAB_ASSETS_DATA_DIR}/AS2W_PiperX_HeadMount_H85D435/usd",
    ),
)
"""AS2-W X + Piper X with the full AS2_H85_D435 platform; 24 DOF."""


# --------------------------------------------------------------------------- #
# AS2W-PiperX-HeadMount-Flex: rigid bracket + 6-DOF passive root compliance
# --------------------------------------------------------------------------- #
AS2W_PIPERX_HEADMOUNT_FLEX_URDF_PATH = (
    f"{ISAACLAB_ASSETS_DATA_DIR}/AS2W_PiperX_HeadMount_Flex/urdf/AS2W_PiperX_HeadMount_Flex.urdf"
)
"""Path to the head-mount flex URDF."""

AS2W_PIPERX_HEADMOUNT_FLEX_PASSIVE_JOINT_NAMES = (
    "bracket_joint_x",
    "bracket_joint_y",
    "bracket_joint_z",
    "bracket_joint_roll",
    "bracket_joint_pitch",
    "bracket_joint_yaw",
)
"""Six passive bracket DOFs: 3 prismatic + 3 revolute, serialized in URDF."""

AS2W_PIPERX_HEADMOUNT_FLEX_ACTIVE_JOINT_NAMES = tuple(AS2W_PIPERX_STAND_JOINT_POS.keys())
"""The original 24 actuated joints, in the same order as the rigid task."""

# Uncalibrated first-pass values. They are deliberately exposed as constants so
# they can be replaced by measured bracket stiffness/damping after bench tests.
AS2W_PIPERX_HEADMOUNT_FLEX_PASSIVE_STIFFNESS = {
    "bracket_joint_x": 150000.0,
    "bracket_joint_y": 150000.0,
    "bracket_joint_z": 200000.0,
    "bracket_joint_roll": 1800.0,
    "bracket_joint_pitch": 1800.0,
    "bracket_joint_yaw": 900.0,
}
AS2W_PIPERX_HEADMOUNT_FLEX_PASSIVE_DAMPING = {
    "bracket_joint_x": 200.0,
    "bracket_joint_y": 200.0,
    "bracket_joint_z": 300.0,
    "bracket_joint_roll": 25.0,
    "bracket_joint_pitch": 25.0,
    "bracket_joint_yaw": 12.0,
}
AS2W_PIPERX_HEADMOUNT_FLEX_PASSIVE_EFFORT_LIMIT = {
    "bracket_joint_x": 2000.0,
    "bracket_joint_y": 2000.0,
    "bracket_joint_z": 2000.0,
    "bracket_joint_roll": 300.0,
    "bracket_joint_pitch": 300.0,
    "bracket_joint_yaw": 300.0,
}
AS2W_PIPERX_HEADMOUNT_FLEX_PASSIVE_VELOCITY_LIMIT = {
    "bracket_joint_x": 2.0,
    "bracket_joint_y": 2.0,
    "bracket_joint_z": 2.0,
    "bracket_joint_roll": 10.0,
    "bracket_joint_pitch": 10.0,
    "bracket_joint_yaw": 10.0,
}

AS2W_PIPERX_HEADMOUNT_FLEX_STAND_JOINT_POS = dict(AS2W_PIPERX_STAND_JOINT_POS)
AS2W_PIPERX_HEADMOUNT_FLEX_STAND_JOINT_POS.update(
    {name: 0.0 for name in AS2W_PIPERX_HEADMOUNT_FLEX_PASSIVE_JOINT_NAMES}
)
"""Standing pose; passive DOFs start at their zero equilibrium."""


AS2W_PIPERX_HEADMOUNT_FLEX_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=AS2W_PIPERX_HEADMOUNT_FLEX_URDF_PATH,
        usd_dir=f"{ISAACLAB_ASSETS_DATA_DIR}/AS2W_PiperX_HeadMount_Flex/usd",
        force_usd_conversion=False,
        make_instanceable=True,
        fix_base=False,
        merge_fixed_joints=False,
        self_collision=False,
        collider_type="convex_hull",
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            target_type={".*": "none", "bracket_joint_.*": "position"},
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness={".*": 0.0, **AS2W_PIPERX_HEADMOUNT_FLEX_PASSIVE_STIFFNESS},
                damping={".*": 0.0, **AS2W_PIPERX_HEADMOUNT_FLEX_PASSIVE_DAMPING},
            ),
        ),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=2
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.45),
        joint_pos=AS2W_PIPERX_HEADMOUNT_FLEX_STAND_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "hip_thigh": DelayedPDActuatorCfg(
            joint_names_expr=[".*_hip", ".*_thigh"],
            effort_limit=60.0,
            velocity_limit=25.0,
            stiffness=250.0,
            damping=6.0,
            friction=0.0,
            armature=0.01,
            min_delay=0,
            max_delay=0,
        ),
        "calf": DelayedPDActuatorCfg(
            joint_names_expr=[".*_calf"],
            effort_limit=90.0,
            velocity_limit=16.67,
            stiffness=250.0,
            damping=6.0,
            friction=0.0,
            armature=0.01,
            min_delay=0,
            max_delay=0,
        ),
        "wheel": DelayedPDActuatorCfg(
            joint_names_expr=[".*_foot"],
            effort_limit=15.0,
            velocity_limit=98.47,
            stiffness=0.0,
            damping=0.6,
            friction=0.0,
            armature=0.00243216,
            min_delay=0,
            max_delay=0,
        ),
        "piper_arm": ImplicitActuatorCfg(
            joint_names_expr=["arm_joint[1-6]"],
            effort_limit_sim=100.0,
            velocity_limit_sim=3.0,
            stiffness=300.0,
            damping=8.0,
            friction=0.01,
            armature=0.01,
        ),
        "piper_gripper": ImplicitActuatorCfg(
            joint_names_expr=["gripper_joint[1-2]"],
            effort_limit_sim=10.0,
            velocity_limit_sim=1.0,
            stiffness=286.0,
            damping=5.0,
            friction=0.01,
            armature=0.01,
        ),
        "bracket_compliance": ImplicitActuatorCfg(
            joint_names_expr=[".*bracket_joint_.*"],
            effort_limit_sim=AS2W_PIPERX_HEADMOUNT_FLEX_PASSIVE_EFFORT_LIMIT,
            velocity_limit_sim=AS2W_PIPERX_HEADMOUNT_FLEX_PASSIVE_VELOCITY_LIMIT,
            stiffness=AS2W_PIPERX_HEADMOUNT_FLEX_PASSIVE_STIFFNESS,
            damping=AS2W_PIPERX_HEADMOUNT_FLEX_PASSIVE_DAMPING,
            friction=0.0,
            armature=0.0,
        ),
    },
)
"""AS2-W X + Piper X flex articulation: 24 active + 6 passive DOF."""

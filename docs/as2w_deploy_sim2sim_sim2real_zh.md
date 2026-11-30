# AS2-W 部署调研与 sim2sim / sim2real 移植手册

**日期**：2026-11-27  
**对象**：Unitree AS2-W（X / EDU）+ 本仓库 `AS2W-PiperX` 低层策略（24 DOF，`policy_obs 83 + history 700 → action 16`）  
**用途**：把当前 Isaac Lab 训练的策略移植到 MuJoCo（sim2sim）和 AS2-W 真机（sim2real）时的对照手册。  
**原则**：本文把“官方已确认”“社区实测”“我们仓库实测”“仍需现场确认”分开写。**不要把 M20 的数值直接套到 AS2-W 上。**

---

## 0. 一页速查

| 项 | 值 | 来源 / 备注 |
|---|---|---|
| 策略频率 | **50 Hz**（`sim.dt=0.005` × `decimation=4`） | 本仓库 `as2w_piperx/low_level/env_cfg.py` |
| 策略输入 | `policy_obs (1,83)` + `history_flat (1,700)` | `exported_deploy/policy_layout.json` |
| 策略输出 | `action (1,16)` | 12 腿位置 + 4 轮速度，**不含机械臂** |
| 腿目标 | `q_des = q_default + scale * a` | hip 0.125；thigh / calf 0.25 |
| 轮目标 | `ω_des = 5.0 * a`（rad/s） | 训练执行器 `kp=0, kd=0.6` |
| 默认站姿 | hip ±0.10、thigh +0.44、calf -0.88、wheel 0 | 本仓库实测 |
| 站高 / 轮半径 | base 0.4466 m / 等效轮半径 0.0774 m | Phase 0 实测 |
| 关节数 | 24（12 腿 + 4 轮 + 6 臂 + 2 夹爪） | 策略观测含全部 24 |
| 动作关节数 | 16（12 腿 + 4 轮） | 臂由 IK 命令驱动，不占动作维 |
| 机械臂 | Piper X，DLS IK，`ee=gripper_base`，root 系 | 频率 50 Hz，绝对位姿 |
| 终止阈值 | 倾角 > 0.8 rad；root 高 < 0.28 m | 真机应更保守 |
| 真机官方上限 | 约 25 kg、16 电机、最高 3.7 m/s、关节约 95 N·m | 官方 AS2-W 页面 |
| 真机低层 | `unitree_hg` IDL，`rt/lowstate` / `rt/lowcmd`，35 槽 | 官方底层接口 |
| 真机 16 轴 | FR/FL/RR/RL × (hip,thigh,calf) + 4 轮 | 社区单机实测，需复验 |
| 最大风险 | 臂不在 Unitree 16 轴总线内；轮速单位/符号；观测关节序；`mode_machine` | 见 §7、§8 |

> **一句话结论**：这套策略的“感知输入”其实很干净——不需要机体线速度、不需要足底力、不需要全局定位，只需要 IMU、24 个关节编码器和用户命令。真正难的是 **关节序映射、16 轴 DDS 槽位/符号/零位、轮速语义、以及 Piper X 臂的独立控制链**。

---

## 1. 上机前必须先做的三个决定

### 决定 1：真机到底有没有 Piper X 臂？

本仓库策略是 **AS2W-PiperX**，观测里的 `joint_pos/joint_vel` 是 **24 维**，还包含 `ee_goal(7)`；动作只有 16 维，但策略**默认机械臂存在且由 IK 跟随**。

- **有 Piper X**：可以按本文部署；臂走 AgileX `piper_sdk`（CAN），底盘走 Unitree `unitree_sdk2`（DDS），两套控制链在 50 Hz 策略层汇合。
- **只有 AS2-W 本体（16 轴）**：**不能直接部署这套 24 维策略**。需要：
  1. 重新训练一个 16 关节、无臂、无 `ee_goal` 的底盘策略；或
  2. 在真机上补装 Piper X，并让观测里的 8 个臂/夹爪维度有真实来源。

> 这是第一优先级。没有这个前提，后面所有映射都无意义。

### 决定 2：这台 AS2-W 固件的 16 轴 DDS 槽位/方向/零位是否已实测？

社区在一台 AS2-W 上实测出 16 轴映射（§4），但**不能外推到其他个体/固件**。至少要在你的机器人上做：

- 只读订阅 `rt/lowstate`，确认 0–15 槽有数据、16–34 为零；
- 逐轴轻动，确认“槽位 → 物理关节”和 sign；
- 用限位对比法确认零位（hip/thigh 已有人测到 ≈ URDF 零位；calf 仍有约 +0.011 rad 的旁证；轮不需要零位）；
- **不要**用静态读数相减去猜零位。

### 决定 3：低层控制权、运控释放、急停语义是否已获得现场确认？

官方明确：使用 `rt/lowcmd` 前必须关闭内置运动控制服务（`ai_sports` / 本机实测 `ai_sport`，名称有单复数差异）。必须确认：

- `MotionSwitcherClient` 的 `ReleaseMode` / `SelectMode` 在本机固件上的行为；
- 低层接管后原厂遥控器/急停是否仍有效；
- 主板错误字 bit12（软急停）、bit17（关节超限位）如何读、如何触发保护；
- 失联/超时后的默认行为（阻尼、保持、还是断电）。

没有这些，**只能做只读/影子推理，不能发 LowCmd**。

---

## 2. 代码地图：官方有什么、社区有什么、能复用什么

### 2.1 官方仓库

| 仓库 | 能提供什么 | 对 AS2-W 的局限 |
|---|---|---|
| [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2) | C++ SDK2、CycloneDDS、`unitree_hg` IDL、`ChannelFactory` | `example/as2/` 只有 **sport / audio**，**没有 AS2 低层 PD 示例**；`go2_low_level.cpp` 只能当结构模板 |
| [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python) | Python SDK、AS2 sport 示例 | 只有 `example/as2/sport`；低层 `unitree_hg` 消息需要自己组 |
| [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) | 官方 MuJoCo 仿真；`-r as2 -t 1` 自动用 `unitree_hg` | **AS2 模型是 12 关节，不是 AS2-W 16 轴**；不能当 AS2-W 真机映射 |
| [unitree_ros](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/as2w_description) | 官方 `as2w_description/as2w.urdf`：12 腿轴 + 4 个连续轮轴 | 只有 URDF，没有 MJCF；URDF 顺序 ≠ DDS 槽位 |
| [unitree_ros2](https://github.com/unitreerobotics/unitree_ros2) | ROS2 消息/示例 | 未找到 AS2-W 低层示例，需自行确认 |
| [Unitree 官方文档](https://support.unitree.com/home/zh/AS2_SDK_Development_Guide) | AS2/AS2-W 页面、底层接口、运控切换、轮足运动服务 | 低层关节表只给 **AS2 12 轴**；**不给 AS2-W 四轮槽位/轮速语义** |

### 2.2 社区参考（按可用性排序）

| 仓库 | 内容 | 怎么用 |
|---|---|---|
| [bgzou/log_tmp](https://github.com/bgzou/log_tmp) | AS2-W CPRO 部署工程、`cpp_deploy-as2w`、16 轴实测、硬件合同、影子推理、R214 启动序列 | **最值得读**。可复用 DDS/LowCmd/CRC/映射/现场流程；**不要复用它的 58 维 obs 和 0.35/16 动作 scale** |
| [YuTaoV5/as2w-unitreestyle](https://github.com/YuTaoV5/as2w-unitreestyle) | AS2-W 训练/研究仓库（Isaac/MuJoCo、奖励、DR、session 记录） | 训练侧参考；不是现成部署二进制 |
| [Rob2Nav as2w-deploy](https://github.com/YuTaoV5/Rob2Nav/tree/e61aaf79445fb2e2fdc996910cf0bd2e2f53b200/deliveries/as2w-deploy) | 6 个 58→16 权重（3 恢复 + 3 盲爬楼）、`policy.cpp/.hpp` | 学习 16 轴动作/观测的最简实现；爬楼权重仿真 0/16，不能当验收 |
| [Appendix41/as2-supermimic](https://github.com/Appendix41/as2-supermimic) | AS2（非 W）运动模仿、sim2real | 只参考 sim2real 流程；不是轮足 |
| [legion1581/unitree-mujoco-web](https://github.com/legion1581/unitree-mujoco-web) | 浏览器 MuJoCo + ONNX（Go2/G1/R1/As2） | 可视化/回放参考；不覆盖 AS2-W 16 轴 |
| [Unitree-Turkiye/unitree-urdf-mjcf-usd](https://github.com/Unitree-Turkiye/unitree-urdf-mjcf-usd) | 各机型 URDF/MJCF/USD 索引 | 明确提示“**没有 AS2-W/A2-W 的 MJCF**”；AS2-W 必须从 URDF 转 |
| [agilexrobotics/piper_sdk](https://github.com/agilexrobotics/piper_sdk) | Piper/Piper X 的 CAN SDK（Python，Ubuntu 18/20/22.04） | 真机臂的独立控制链；不是 Unitree DDS |

### 2.3 社区 `cpp_deploy-as2w` 的策略合同（不要照抄到我们策略）

它的 `Policy` 是 **58 维 obs → 16 维 action** 的 MLP：

```
obs[0..2]   body_velocity（仅恢复策略；爬楼策略置 0）
obs[3..5]   gyro
obs[6..8]   gravity
obs[9]      progress / phase
obs[10..25] q (16)
obs[26..41] dq (16)
obs[42..57] previous_action (16)
```

动作：腿 `q = default + 0.35*a`，轮 `dq = 16*a`；腿 `kp=55, kd=2`，轮 `kp=0, kd=2`。  
**这些数值与我们的策略完全不同**（我们：83+700、腿 0.125/0.25、轮 5.0、腿 250/6、轮 0.6、含臂 IK）。它能复用的是 **DDS 读写、CRC、16 轴映射、现场安全流程**，不是策略接口。

---

## 3. 官方 AS2-W 硬事实（先记住这些）

### 3.1 本体

| 项 | 官方值 |
|---|---|
| 型号 | AS2-W X / AS2-W EDU |
| 带电池重量 | 约 **25 kg** |
| 总自由度 | **16 个电机**（4 腿 × 3 + 4 轮） |
| 关节最大扭矩 | 约 **95 N·m** |
| 轮胎 | 7 寸，直径 **178 mm**，宽 50 mm |
| 运动速度 | 0–3.7 m/s（极限约 6 m/s） |
| 斜坡/楼梯 | 约 45° / 30 cm |
| 网口 | 千兆以太网 ×1；SBUS ×1 |
| 算力 | 8 核 CPU；EDU 可选 Orin NX 拓展坞 |

> 注意：社区旧文档里“AS2 约 11 kg”是 **12 轴 AS2**，不是 25 kg 的 AS2-W。不要把 AS2 的质量/惯量/PD 结论直接套到 AS2-W。

### 3.2 低层接口

官方《底层服务接口》（2026-07-01 版）明确：

- 订阅 `rt/lowstate`，类型 `unitree_hg::msg::dds_::LowState_`；
- 发布 `rt/lowcmd`，类型 `unitree_hg::msg::dds_::LowCmd_`；
- 使用前必须关闭内置运动控制服务（页面写 `ai_sports`；本机 `ServiceList` 实测 `ai_sport`）；
- `LowCmd_`：

```text
mode_pr         : 0 = 宇树算法处理特殊关节；1 = 原始数据
mode_machine    : 必须与 LowState 的 mode_machine 对齐，否则不响应
motor_cmd[35]   : 电机命令；AS2-W 只活跃 0–15
reserve[4]      : 保留
crc             : CRC32
```

- `MotorCmd_`：`mode`（0x00 STOP / 0x01 FOC）、`q`、`dq`、`tau`、`kp`、`kd`；PD 律在**输出侧**：

```text
tau_out = tau + kp * (q_des - q) + kd * (dq_des - dq)
```

- IMU 四元数顺序 **wxyz**；
- 主板错误字：**bit12 = 软急停**，**bit17 = 关节超限位**；
- 官方关节表只列 **AS2 12 轴**（FR/FL/RR/RL × BODY/THIGH/CALF），**不列 AS2-W 四轮槽位**，也不给轮速模式。

### 3.3 社区在一台 AS2-W 上实测到的补充事实

| 项 | 实测/结论 | 可信度 |
|---|---|---|
| `LowState` 频率 | 约 **1 kHz** | 单机实测 |
| `mode_machine` | 该机为 **2**；必须每帧回显 LowState 的值 | 单机实测 |
| `mode_pr` | 状态恒 0，发 0 对齐 | 单机实测 |
| CRC32 | 多项式 `0x04c11db7`、初值 `0xFFFFFFFF`、无反转，覆盖 `(sizeof>>2)-1` 个 32 位字（不含 crc 自身）；LowState 侧 5259/5259 包匹配 | 单机实测 |
| LowCmd 发送周期 | 参考 B2-W/G1 用 **500 Hz**；AS2-W 文档未指定 | 工程经验 |
| 轮命令结构 | 假设 `mode=0x01, q=0, kp=0, dq=目标速度, kd>0, tau=0`（B2-W 同族结构） | **待 AS2-W 单轮实测** |
| 轮 dq 单位 | rad/s（与行程相符） | 单机实测 |
| 状态 16 轴 | FR/FL/RR/RL × (hip,thigh,calf) + 轮 FR/FL/RR/RL；17–34 为空 | 单机实测 |
| 状态符号 | hip = −1；thigh/calf/wheel = +1 | 单机实测 |
| 零位 | hip/thigh ≈ URDF 零位（|zero| ≤ 0.23°/0.17°）；calf 旁证 ≈ +0.011 rad；轮无零位 | 部分实测 |
| 命令方向 | **未验证**；不能把状态符号直接当命令符号 | **待现场** |

---

## 4. AS2-W 16 轴 DDS 映射（社区单机实测，上机必须复验）

### 4.1 DDS 槽位

| DDS 槽 | 物理轴 | 状态 sign | DDS 槽 | 物理轴 | 状态 sign |
|---:|---|---:|---:|---|---:|
| 0 | FR_hip | −1 | 8 | RR_calf | +1 |
| 1 | FR_thigh | +1 | 9 | RL_hip | −1 |
| 2 | FR_calf | +1 | 10 | RL_thigh | +1 |
| 3 | FL_hip | −1 | 11 | RL_calf | +1 |
| 4 | FL_thigh | +1 | 12 | FR_foot（右前轮） | +1 |
| 5 | FL_calf | +1 | 13 | FL_foot（左前轮） | +1 |
| 6 | RR_hip | −1 | 14 | RR_foot（右后轮） | +1 |
| 7 | RR_thigh | +1 | 15 | RL_foot（左后轮） | +1 |

- 腿序：**FR=(0,1,2)、FL=(3,4,5)、RR=(6,7,8)、RL=(9,10,11)**；
- 轮序：**FR=12、FL=13、RR=14、RL=15**；
- 16–34 为零，IDL 容量 35 ≠ 35 个电机。

### 4.2 状态解码

```text
q_model  = sign * (q_DDS  - zero_DDS)
dq_model = sign * dq_DDS
```

- hip 的 −1 来自“模型正方向使左腿外展、右腿内收”的几何；
- thigh/calf/轮为 +1；
- `zero_DDS` 不要用静态读数猜；按限位对比法逐轴测。

### 4.3 三套关节序（最容易出错的地方）

| 序 | 用途 | 前 8 个 | 后 8 个 |
|---|---|---|---|
| **URDF 序** | 资产/网格/URDF | FL_hip, FL_thigh, FL_calf, FL_foot, FR_hip, FR_thigh, FR_calf, FR_foot, ... | RL/RR + 臂 |
| **我们的动作序（L）** | policy 输出 0–15 | FL_hip, FL_thigh, FL_calf, FR_hip, FR_thigh, FR_calf, RL_hip, RL_thigh | RL_calf, RR_hip, RR_thigh, RR_calf, FL_foot, FR_foot, RL_foot, RR_foot |
| **我们的观测原生序（J + 臂插入）** | `joint_pos/joint_vel` 24 维 | FL_hip, FR_hip, RL_hip, RR_hip, FL_thigh, FR_thigh, RL_thigh, RR_thigh | arm_j1, FL_calf, FR_calf, RL_calf, RR_calf, arm_j2, 4 轮, arm_j3–6, 2 夹爪 |
| **DDS 序** | `LowState/LowCmd` 0–15 | FR_hip, FR_thigh, FR_calf, FL_hip, FL_thigh, FL_calf, RR_hip, RR_thigh | RR_calf, RL_hip, RL_thigh, RL_calf, FR_foot, FL_foot, RR_foot, RL_foot |

**我们的观测原生序（24 维）完整表**（来自 `logs/smoke/as2w/probe_deploy_layout.log`）：

```text
 0 FL_hip      1 FR_hip      2 RL_hip      3 RR_hip
 4 FL_thigh    5 FR_thigh    6 RL_thigh    7 RR_thigh
 8 arm_joint1  9 FL_calf    10 FR_calf    11 RL_calf    12 RR_calf
13 arm_joint2 14 FL_foot    15 FR_foot    16 RL_foot    17 RR_foot
18 arm_joint3 19 arm_joint4 20 arm_joint5 21 arm_joint6
22 gripper_joint1  23 gripper_joint2
```

### 4.4 两个可直接照抄的映射（但用途不同）

**A. 动作 L 序 → DDS 槽**（写 LowCmd 用）：

```text
action:  0   1    2    3   4    5    6   7    8    9   10   11   12   13   14   15
         FLh FLt  FLc  FRh FRt  FRc  RLh RLt  RLc  RRh RRt  RRc  FLw  FRw  RLw  RRw
DDS:      3   4    5    0   1    2    9  10   11    6   7    8   13   12   15   14
```

即 `[3,4,5,0,1,2,9,10,11,6,7,8,13,12,15,14]`。

**B. 观测原生序的 16 个底盘关节 → DDS 槽**（读 LowState 用）：

把 24 维里的臂/夹爪去掉，剩下 16 个的顺序是 hip×4、thigh×4、calf×4、wheel×4（J 序），映射为：

```text
[3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8, 13, 12, 15, 14]
```

> ⚠️ 社区文档里的 `[3,0,9,6,4,1,10,7,5,2,11,8,13,12,15,14]` 是 **J 序** 的映射；它可以直接用于我们的 **观测底盘 16 维**，**不能**直接用于我们的 **动作 L 序**。两者差一个位置就会把腿命令发到别的关节。

### 4.5 真机站立姿态参考（不是训练默认值）

社区在另一台 AS2-W 上读到的原厂站立 DDS q 均值：

```text
FR: hip +0.121, thigh +0.588, calf -1.240
FL: hip -0.130, thigh +0.607, calf -1.224
RR: hip +0.131, thigh +0.599, calf -1.227
RL: hip -0.122, thigh +0.601, calf -1.227
```

按 `q_model = sign*(q_DDS - zero)` 换算后：hip ≈ ∓0.12、thigh ≈ +0.60、calf ≈ −1.23。  
**这不是我们的默认站姿**（我们：hip ±0.10、thigh +0.44、calf −0.88）。原厂站立更低/更蹲。上机时不要拿原厂站立值当策略默认值，但要知道两者差多少，并做平滑过渡。

---

## 5. 我们当前策略的完整部署合同

### 5.1 导出产物

推荐使用：

```text
logs/rsl_rl/history_anchor_as2w_piperx/2026-11-26_21-45-28_remote4096_20k/exported_deploy/
  policy.onnx
  policy.pt
  policy_layout.json
```

`policy_layout.json` 已写死：

```json
{
  "kind": "history",
  "policy_obs_dim": 83,
  "history_single_step_dim": 70,
  "history_length": 10,
  "latent_dim": 32,
  "action_dim": 16,
  "history_order": "oldest -> newest"
}
```

ONNX 输入名/顺序：先 `policy_obs`，后 `history_flat`；输出 `action`；batch 动态。**部署脚本应读这个 JSON 做断言，不要把维度写死。**

> ⚠️ 同 run 下的 `exported/policy.pt` 是 `play.py` 导出的 **actor-only** 版本：输入是 `83 + 32 latent`，那 32 维 latent 在部署侧没有来源。**sim2sim / sim2real 一律用 `exported_deploy/policy.onnx` 或 `exported_deploy/policy.pt`**，不要用 `exported/`。

### 5.2 `policy_obs` 83 维

| 切片 | 项 | 维度 | 公式 / 处理 | clip | scale |
|---|---|---|---:|---|---:|
| 0..2 | `base_ang_vel` | 3 | IMU 陀螺，**base 系**，rad/s | ±100 | **0.25** |
| 3..5 | `projected_gravity` | 3 | `R_b^T · [0,0,-1]` | ±100 | 1.0 |
| 6..8 | `velocity_commands` | 3 | `[vx, vy, wz]`，base 系 | ±100 | 1.0 |
| 9..32 | `joint_pos` | 24 | `q − q_default`，**原生序**，**轮列置零** | ±100 | 1.0 |
| 33..56 | `joint_vel` | 24 | `dq`，**原生序**，**不置零** | ±100 | **0.05** |
| 57..72 | `actions` | 16 | 上一步策略原始输出（限幅后） | ±100 | 1.0 |
| 73..79 | `ee_goal` | 7 | `[ee_pos_b(3), ee_quat_b(4) wxyz]`，root 系 | **±3** | 1.0 |
| 80..82 | `body_pose_cmd` | 3 | `[height, pitch, roll]` | 无 | 1.0 |

处理顺序：**compute → 加噪声 → clip → 乘 scale**。部署时**不加噪声**，但 clip/scale 必须照做，顺序不能反。

### 5.3 `history_flat` 700 维

每步 70 维：

```text
[base_ang_vel(3), projected_gravity(3), joint_pos(24), joint_vel(24), last_action(16)]
```

- **原始值**：`base_ang_vel` 不乘 0.25、`joint_vel` 不乘 0.05；
- `joint_pos` 是 **原始 `q − q_default`，包括轮子**（不置零）；
- 展平顺序：**最旧 → 最新**；
- 推窗节奏：**每 20 ms 推一帧**（策略周期），不是每个物理步；
- **复位后第一帧**：用同一帧填满整窗；不要用 0 填。

### 5.4 动作 16 维

| 槽 | 关节 | 目标 | 增益 |
|---|---|---|---|
| 0..2 | FL_hip / FL_thigh / FL_calf | `q_default + gain*a` | 0.125 / 0.25 / 0.25 |
| 3..5 | FR_hip / FR_thigh / FR_calf | 同上 | 0.125 / 0.25 / 0.25 |
| 6..8 | RL_hip / RL_thigh / RL_calf | 同上 | 0.125 / 0.25 / 0.25 |
| 9..11 | RR_hip / RR_thigh / RR_calf | 同上 | 0.125 / 0.25 / 0.25 |
| 12..15 | FL_foot / FR_foot / RL_foot / RR_foot | `ω = 5.0*a` rad/s | 5.0 |

- 动作项顺序是 **L 序**（按腿 FL/FR/RL/RR）；
- `clip_actions=100`；策略输出**不是**归一化到 [-1,1]，不要假设；
- **AS2W 没有 M20 的低速滤波**（`actions.py` 直接用 `JointPositionActionCfg` / `JointVelocityActionCfg`）。**不要**把 M20 的 `--standstill-hard-zero-scope wheel` 直接搬过来；需要的话先在仿真里验证。

### 5.5 默认角（`a=0` 时的目标）

```text
FL_hip +0.100   FR_hip -0.100   RL_hip +0.100   RR_hip -0.100
thigh  +0.440（四条）
calf   -0.880（四条）
wheel   0.000（四条）
arm_joint1 0.0  arm_joint2 +0.5  arm_joint3 -0.5  arm_joint4/5/6 0.0
gripper_joint1/2 0.0
```

### 5.6 命令范围（训练终值）

| 命令 | 范围 | 备注 |
|---|---|---|
| `base_velocity.vx` | 课程到 **±5.0 m/s** | **真机官方上限约 3.7 m/s，不要放到 5** |
| `base_velocity.vy` | ±1.0 m/s | |
| `base_velocity.wz` | ±1.0 rad/s | |
| `body_pose.height` | **0.33–0.45 m** | 不是 M20 的 0.33–0.55 |
| `body_pose.pitch` | ±0.35 rad | 课程终值 |
| `body_pose.roll` | ±0.25 rad | 课程终值 |
| `ee_pose` 球坐标 | `p_l 0.30–0.52 m`、`p_pitch −45°~+36°`、`p_yaw ±72°` | 姿态 `o_roll/o_pitch ±22.5°`、`o_yaw ±180°` |
| EE 低位锚点 | `p_l=0.436, p_pitch=−0.122, p_yaw=0` | 起步建议用这个，不要用“举臂”姿态 |

### 5.7 执行器 / 限幅（训练合同）

| 组 | kp | kd | effort | velocity | 备注 |
|---|---:|---:|---:|---:|---|
| 腿 hip/thigh | 250 | 6 | 60 N·m | 25 rad/s | 显式 `DelayedPDActuator`，delay 0 |
| calf | 250 | 6 | 90 N·m | 16.67 rad/s | 同上 |
| 轮 `*_foot` | **0** | **0.6** | 15 N·m | 98.47 rad/s | 速度伺服；armature 0.00243216 |
| Piper 臂 | 300 | 8 | 100 N·m | **3 rad/s** | 隐式 PD；URDF 写 10，训练限 3 |
| 夹爪 | 286 | 5 | 10 N·m | 1 rad/s | 行程 0..0.05 / −0.05..0 m |

> 真机电机最大约 95 N·m，但**部署仍应按训练的 60/90 限幅**，不要因为电机更大就放开。轮/臂的限幅也不要放宽。

### 5.8 机械臂 IK

| 项 | 值 |
|---|---|
| 控制器 | 微分 IK，`ik_method="dls"`，`lambda_val=0.01` |
| 模式 | 绝对位姿（`use_relative_mode=False`） |
| 关节 | `arm_joint1..6`（夹爪不在 IK 内） |
| 末端 body | `gripper_base` |
| body offset | 位置 0、姿态单位四元数 |
| 命令坐标系 | **root 系**（`pose_command_b`） |
| 频率 | 50 Hz（每个策略周期一次） |
| 保护 | IK 输出 **clamp 到关节限位**（`protect_joint_pos=True`） |

默认姿态下 `gripper_base` 在 root 系的参考位姿（用于自检）：

```text
pos  = [0.3492, 0.0, 0.4327]   # M20 文档值；AS2W 以 probe 输出为准
quat = [-0.7373, 0.0, -0.6756, 0.0]  # wxyz
```

> AS2W-PiperX 的实际默认 EE 位姿请看 `probe_deploy_layout.py` 的 `[4b]` 输出，不要抄 M20 的数。

### 5.9 几何 / 质量

| 项 | 值 |
|---|---|
| 默认站高（base_link） | **0.4466 m** |
| 等效轮半径 | **0.0774 m**（轮心世界 z） |
| base 到轮心垂直距离 | 0.3692 m |
| `arm_base_link` 世界 z | 0.5264 m |
| URDF 总质量 | **27.561 kg**（AS2-W 26.000 + Piper X 1.561） |
| 真机带电池 | 约 25 kg + 臂 1.56 kg ≈ 26.6 kg |
| 自碰撞 | 训练关闭（开启会抬站高 2.2 cm、力矩峰值 5.6→60 N·m） |

> 官方轮胎直径 178 mm（半径 89 mm），仿真“等效轮半径”是 77.4 mm（含接触/模型等效）。**做高度度量时用 0.0774；做轮速→线速度换算时要意识到真机负载半径可能接近 0.085–0.089 m**（见 §7.6）。

### 5.10 终止/保护

```text
bad_orientation_2: 倾角 > 0.8 rad（约 45.8°）
root_height_below_minimum: root_z < 0.28 m
```

真机建议更保守：倾角 > 0.5–0.6 rad、高度 < 0.32 m、电流/温度/通信超时。

---

## 6. sim2sim 怎么做

### 6.1 模型：不要用官方 AS2 12 轴 MJCF

- 官方 `unitree_mujoco` 的 `as2.xml` 是 **12 关节 AS2**，不是 AS2-W 16 轴；不能直接加载。
- 官方 `unitree_ros` 有 `as2w.urdf`（12 腿 + 4 连续轮）；本仓库有 `AS2W_PiperX.urdf`（再加 Piper X + 夹爪）。
- **没有官方 AS2-W MJCF**。需要从 URDF 生成 MJCF（`urdf2mjcf` / MuJoCo 自带 URDF 导入 / 手写），并逐项核对：
  - 轮关节必须是 `continuous`，有 `armature=0.00243216`；
  - 腿/臂关节 `armature=0.01`，`frictionloss=0`；
  - 保留 `gripper_base` body（IK 用）；
  - `JT128`、`base_to_arm`、`joint6_to_gripper_base` 可以是 fixed/weld；
  - mesh 单位是米，不要缩放错；
  - 自碰撞先关（训练是 `self_collision=False`）；只保留轮/地面接触。

### 6.2 执行器

| 组 | MuJoCo 建议 | 参数 |
|---|---|---|
| 腿 | `position` 或 `general` PD | kp=250, kv=6；forcerange ±60/±90；velocity 25/16.67 |
| 轮 | `velocity` | kv=0.6；forcerange ±15；velocity 98.47；armature 0.00243216 |
| 臂 | `position` | kp=300, kv=8；forcerange ±100；velocity 3 |
| 夹爪 | `position` | kp=286, kv=5；forcerange ±10；velocity 1 |

- 训练 delay=0；sim2sim 先 0，再补 1–2 个物理步看退化；
- `timestep` 用 **0.005**、每 4 步一次策略（50 Hz）；或 0.002、每 10 步；**不要改变策略周期**；
- 接触：摩擦取训练中值（约 0.8），restitution 0.0–0.2；求解器迭代 4/1（位置/速度）可先照训练；
- 自碰撞关闭；轮子承重 85–115 N 是正常量级。

### 6.3 观测构造（伪代码）

```python
# 关节按“名字”建映射，不要按位置硬编
q24 = [q[name] for name in NATIVE_ORDER_24]      # 原生序，含臂/夹爪
dq24 = [dq[name] for name in NATIVE_ORDER_24]
q24_rel = q24 - DEFAULT_24
q24_rel[wheel_native_idx] = 0.0                  # policy obs 的 joint_pos 轮列置零

base_ang_vel = gyro_b                                 # base 系, rad/s
g_b = R_b.T @ [0, 0, -1]                              # projected gravity
policy_obs = concat([
    clip(base_ang_vel, -100, 100) * 0.25,
    clip(g_b, -100, 100),
    clip(cmd_v, -100, 100),
    clip(q24_rel, -100, 100),
    clip(dq24, -100, 100) * 0.05,
    clip(last_action, -100, 100),
    clip(ee_goal_b, -3, 3),                           # pos(3)+quat wxyz(4)
    body_pose_cmd,                                    # [height,pitch,roll]
], axis=-1)                                           # 83

hist_step = concat([
    base_ang_vel, g_b, q24 - DEFAULT_24, dq24, last_action
])                                                    # 70, 原始值
history_flat = concat(history_buffer_oldest_to_newest)  # 700
```

- `history` 的 `joint_pos` **不要置零轮子**；
- `history` 不乘 scale；
- 复位时用同一帧填满 10 步；
- `actions` 用**实际下发**的 16 维（如果做了 clip/滤波，写滤波后的）。

### 6.4 命令构造

```text
base_velocity = [0,0,0]                  # 起步
body_pose     = [当前实测 height, 0, 0]   # 或默认 0.4466
ee_goal       = 当前 EE 位姿(root 系)     # 复位第一帧必须是当前位姿，不能是 0
```

- `body_pose.height` 的度量：

```text
height = root_z - mean(四个 wheel body 的 z) + wheel_radius(0.0774)
```

- 不要发 `ee_goal=0`；复位第一帧必须是当前 EE 位姿；
- 不要用“举臂”姿态当默认目标；低位锚点 `p_l=0.436, p_pitch=-0.122` 更稳。

### 6.5 IK

- 用 MuJoCo Jacobian 实现 DLS，或调用与 Isaac 同样的 DLS；
- 目标 = `gripper_base` 的 root 系位姿；
- 每 50 Hz 更新一次；输出 clamp 到关节限位；
- 先“冻结”：`ee_goal = 当前 EE 位姿`，确认臂不动、底盘不摔；再给小步进。

### 6.6 sim2sim 上线顺序（每步都能单独判定）

| 步 | 做什么 | 通过标准 |
|---|---|---|
| 1 | 裸模型站立：q=默认角，PD 发力 | 站高 ≈0.4466 m，倾角 <0.01 rad，不漂 |
| 2 | 策略输出全 0（`a=0`） | 关节目标=默认角，轮速 0，保持站立 |
| 3 | 接 ONNX，命令全零：`base_velocity=0`、`body_pose=当前`、`ee_goal=当前` | 接近站立；history 整窗填满 |
| 4 | 打开 IK（目标=当前 EE） | 臂不动；底盘角速度/高度无明显扰动 |
| 5 | EE 小步进 ±2 cm、±5° | 臂能动；底盘不摔；EE 跟踪误差可解释 |
| 6 | `vx=0.3 m/s` | 能走、方向对；轮速符号正确 |
| 7 | 放开到训练区间（先 vx ±1，再 ±3.7） | 速度/高度/姿态跟踪在训练分布内 |

### 6.7 数值验收

- 同一组 `(policy_obs, history_flat)` 分别喂 `policy.onnx` 和 `policy.pt`：
  - 相对误差应 ~1e-6；绝对误差判据不适用（输出未归一化，`|a|max` 可能很大）。
- 打印部署侧 `obs` 的前 83 维和训练侧同一帧逐项对比；
- 打印 24 关节的“名字 → 原生 idx → DDS 槽”，人工核对；
- 记录 `action`、`q_des`、`dq_des`，与 Isaac 的 `processed_actions` 对比。

### 6.8 MuJoCo 常见坑

| 坑 | 处理 |
|---|---|
| 四元数顺序 | MuJoCo `qpos[3:7]` 是 **wxyz**，和 Unitree/Isaac 一致 |
| 连续轮关节 | 用 `continuous`；不要给位置限位；注意 q 是累计还是 wrap（见 §7.5） |
| 自碰撞 | 训练关闭；MuJoCo 里用 `contype/conaffinity` 或 `<exclude>` 关掉 |
| mesh 单位 | STL 是米；如果模型看起来小 1000 倍，先查单位 |
| 执行器力限 | `forcerange` 要设；否则 MuJoCo 会给无限力矩 |
| 接触参数 | 先用训练中值；摩擦太大/太小都会让轮子行为差很多 |
| `timestep` | 0.005/4 或 0.002/10；不要顺带改 50 Hz |
| 传感器 body 顺序 | MuJoCo 的 body 顺序 ≠ Isaac 的 body 顺序；按名字取 |

---

## 7. sim2real 怎么做

### 7.1 总体架构

```text
PC / CPRO / Orin
  ├─ Unitree SDK2 (C++/Python)  ── DDS domain 0 ── eth0 192.168.123.x
  │     ├─ subscribe rt/lowstate  (unitree_hg::LowState_)  ~1 kHz
  │     └─ publish   rt/lowcmd    (unitree_hg::LowCmd_)    500 Hz
  ├─ Piper SDK (CAN)            ── 臂 6 关节 + 夹爪
  └─ ONNX Runtime (CPU)         ── 50 Hz 策略
```

- 策略 50 Hz；低层 500 Hz；每 10 个低层周期跑一次策略，中间保持上一帧目标；
- 臂/夹爪走 Piper 的 CAN 链，**不要**试图把 Piper 关节塞进 Unitree 的 16 轴 LowCmd；
- CPRO 的 Orin 拓展坞只提供网络接入，不跑策略；策略跑在 CPRO 的 Ubuntu rootfs（或你的 PC/Orin，按实际拓扑）。

### 7.2 安全启动顺序（建议）

1. **官方高层**：先确认 `sport-state`、`motion-mode`、`StandUp`、`Damp`、`StopMove` 可用；原厂遥控器可控。
2. **只读低层**：`ReleaseMode` 后订阅 `rt/lowstate`，确认 0–15 槽有数据、16–34 为零、`mode_machine` 值、IMU wxyz。
3. **无电机写入的影子推理**：用实测映射解码 q/dq，构造 obs，跑 ONNX，只打印目标，不发 LowCmd。
4. **Passive-only 低层启动**（社区两次实机通过，可参考）：
   ```
   ReleaseMode
   → 活跃 16 轴反馈 mode=0
   → 连续 500 ms 只读观察
   → 对 16 轴发 mode=1, q=当前原始反馈, kp=kd=dq=tau=0
   → 等 16 轴反馈 mode=1 连续 200 ms
   → 1 s 内把 kd 从 0 升到 3
   → 保持 3 s 后停发
   ```
   观察：机器人不动、无报警、主板 state0 无新增保护位、退出后 mode 回 0。
5. **单关节低增益**：只给一个腿关节小角度/小 kp，确认方向、零位、限位；再逐轴。
6. **FixStand**：从原厂站立/趴下姿态平滑过渡到策略默认角（hip ±0.10、thigh 0.44、calf −0.88），kp/kd 从低到 250/6 渐变；臂先到 `j2=0.5, j3=-0.5`，夹爪闭合。
7. **策略零命令**：`base_velocity=0`、`body_pose=当前`、`ee_goal=当前 EE`、history 整窗填满；确认站立。
8. **小速度**：`vx=0.2–0.3 m/s`；确认方向、轮速、不打滑。
9. **小 EE 步进**：±2 cm / ±5°；确认臂动、底盘稳。
10. **放开到训练区间**：先 vx ±1，再逐步到 ±3.7（真机上限），不要直接 ±5。

### 7.3 LowCmd 填充

```text
mode_pr      = 0
mode_machine = 当前 LowState.mode_machine（每帧回显）
motor_cmd[i] for i in 0..15:
    mode = 0x01 (FOC)
    q    = 关节目标（输出侧，rad）
    dq   = 速度目标（rad/s；轮用）
    tau  = 0
    kp   = 腿 250 / 轮 0 / 臂不走这里
    kd   = 腿 6 / 轮 0.6
motor_cmd[16..34] = 全 0（mode=0）
reserve[4] = 0
crc = CRC32(...)
```

- CRC32：多项式 `0x04c11db7`、初值 `0xFFFFFFFF`、无反转，覆盖 `(sizeof>>2)-1` 个 32 位字；**直接复用社区已实测的实现**，不要凭记忆重写。
- 发送 500 Hz；如果 50 Hz 策略线程和 500 Hz 发送线程分开，注意线程安全（双缓冲/原子交换）。
- 主板 bit0 是上层命令超时；失联时要有明确的阻尼/停止策略。

### 7.4 状态解码

```text
for each of 16 DDS slots:
    q_model  = sign[slot] * (q_DDS[slot] - zero[slot])
    dq_model = sign[slot] * dq_DDS[slot]
# 再按名字放入 24 维原生序；臂/夹爪从 Piper SDK 读
```

- 不要按 DDS 槽位直接填 24 维；先按名字映射；
- 轮 q 不需要零位，但要注意累计/wrap；
- 臂的 6 个关节和 2 个夹爪从 Piper SDK 读，填入原生序 8、13、18–23；
- 如果臂不在，24 维无法构造——回到决定 1。

### 7.5 IMU

```text
base_ang_vel = imu.gyro            # rad/s, base 系；若 IMU 安装有旋转，先转到 base_link
q_wb         = imu.quat            # wxyz, body-to-world（需验证方向）
g_b          = R(q_wb)^T @ [0,0,-1]
```

- Unitree IMU 四元数是 **wxyz**；如果实际是 world-to-body，取逆；
- 用“左倾/右倾/前倾”手工验证 `g_b` 的符号；
- 陀螺单位是 rad/s（不是 deg/s）；如果 SDK 给 deg/s，先换算；
- 策略只对 `gyro` 和 `gravity` 做 0.25 / 1.0 缩放；噪声不要加。

### 7.6 轮速

- 训练：`ω_des = 5.0*a` rad/s，轮执行器 `kp=0, kd=0.6`，力矩 `0.6*(ω_des−ω)`；
- 真机建议：`mode=0x01, q=0, dq=ω_des, kp=0, kd=0.6, tau=0`；**先单轮低速验证**；
- 轮 dq 单位确认是 rad/s；如果是 rpm，换算；
- 符号：四轮“前滚”应使 DDS q 增大（社区实测 sign=+1）；逐个轮子验证；
- **轮胎半径差异**：仿真等效 0.0774 m，真机 7 寸胎半径约 0.089 m（负载下略小）。同样的 `ω_des`，真机线速度会高约 10–15%。策略不观测机体线速度，无法自行修正；起步用较小 `vx`，实测后可在命令层做比例修正（`vx_cmd *= r_sim/r_real`），或下一轮用真机半径重训；
- **轮 q 的 wrap**：训练 history 里的轮 `joint_pos` 是累计还是 wrap，要在 Isaac 里确认；真机编码器可能是累计/多圈。社区代码把轮 q wrap 到 `[-2π, 2π]`。**先确认再决定**，不要一边 wrap 一边不 wrap。

### 7.7 机械臂（Piper X）

- 独立 CAN 链，`piper_sdk`；Ubuntu 22.04 / Python 3.10 可用；
- 读 `arm_joint1..6` 的 q/dq，填入 24 维原生序的 8、13、18、19、20、21；夹爪填 22、23；
- **关节序/符号/零位**：Piper SDK 的 joint 1..6 与 URDF 的 `arm_joint1..6` 不一定同序同号；逐轴低速验证；
- **安装变换**：`base_to_arm xyz=(0,0,0.0798), rpy=0`；真机安装板/朝向要与此一致，否则 FK/IK 和 `ee_goal` 全错；
- **PD**：训练 300/8、effort 100、velocity 3；如果 Piper SDK 只能给位置目标，用它内部控制器，实测跟踪；如果可设 kp/kd，按 300/8 起，别用 URDF 的 10 rad/s；
- **IK**：DLS、绝对位姿、目标 `gripper_base`、root 系、50 Hz；输出 clamp 关节限位；
- **夹爪**：训练不控制夹爪，默认 0（闭合）；真机按 Piper 的行程/单位映射，先保持闭合；如果任务要抓取，由高层/遥操另发；
- **先冻结臂**：`ee_goal=当前 EE`，确认臂不动、底盘不摔；再 ±2 cm 步进；再放开。

### 7.8 高度 / EE 位姿

- `body_pose.height` 是**命令**，不是测量；策略不需要测高。公式：

```text
height = root_z - mean(wheel_z) + 0.0774
```

- 真机若没有 root_z/wheel_z，可用“腿 FK + 轮着地”估；但**策略输入不需要它**，只用于安全监控和命令生成；
- `ee_goal` 是 root 系命令；不需要世界系定位；
- 复位第一帧 `ee_goal = 当前 EE 位姿(root 系)`，`body_pose = 当前实测 height/pitch/roll`；
- 四元数 wxyz；不要和 xyzw 混。

### 7.9 安全

| 项 | 建议 |
|---|---|
| 倾角 | 真机 >0.5–0.6 rad 接管（训练终止 0.8） |
| 高度 | 真机 <0.32 m 接管（训练终止 0.28） |
| 关节 | clamp 到软限位；力矩/速度限幅按 §5.7 |
| 轮 | 速度/力矩限幅；零命令漂移单独测试 |
| 通信 | 500 Hz 看门狗；超时→阻尼/保持；不要静默继续 |
| 急停 | 原厂急停 + 软件急停（主板 bit12）；低层接管后确认原厂急停仍有效 |
| 软启动 | kp/kd 渐变；FixStand 从低增益到 250/6 |
| 动作平滑 | 先不加滤波；要加就把滤波后的动作写回 `actions` obs |
| history | 复位/接管后整窗重填；不要带“摔之前”的历史 |
| 场地 | 平地、清空、两人、护具/吊带；不要上坡/楼梯（策略只训平地） |

### 7.10 已知短板 / 风险

1. **臂不在 Unitree 16 轴总线**：必须独立 Piper SDK；没有臂就不能跑 24 维策略。
2. **AS2-W 低层文档不完整**：官方只给 12 轴表；轮槽位/轮速模式/命令方向需实测。
3. **16 轴映射是单机实测**：换个体/固件必须重测。
4. **`mode_machine` 必须回显**：填错静默无效。
5. **轮速半径差异**：真机轮胎更大，同样 dq 线速度更高；策略不观测机体线速度，无法自纠。
6. **轮 q wrap 约定**：训练 history 与真机编码器可能不一致。
7. **质量/惯量**：仿真 27.56 kg（含臂）vs 真机约 26.6 kg；差 3–4%，一般可接受，但高动态动作要留意。
8. **执行器延迟**：训练 delay=0；真机有通信/驱动延迟；先在 sim2sim 加 1–2 步看退化。
9. **臂跟踪误差**：策略看到的是 `ee_goal` 命令和臂关节 q/dq，不是实际 EE 位姿；臂跟踪差会通过关节 obs 和底盘扰动体现。
10. **地形**：只训平地；官方 45°/30 cm 能力不代表策略会用。
11. **速度上限**：训练 vx ±5，真机官方 3.7；命令层必须限幅。
12. **不要照抄 M20**：站高 0.55、轮半径 0.09、夹爪 ±0.035、低速滤波，都是 M20 的数；AS2W 以本文 / `probe_deploy_layout.py` 为准。

---

## 8. 症状 → 先查什么

| 症状 | 先查 |
|---|---|
| 一上电就抖/趴下 | 关节映射（动作 L 序 vs 观测 J 序 vs DDS 序）；默认角；PD 符号 |
| 站得住，一走就歪/反向 | 轮速符号；`vx/vy/wz` 是 base 系还是世界系；轮 dq 单位 |
| 臂纹丝不动 | 没接 Piper SDK / 没实现 IK / `ee_goal` 没更新 |
| 臂一动底盘就摔 | EE 目标太高/太远；IK 输出没 clamp；臂跟踪太慢 |
| 策略输出长期饱和/乱抖 | 观测 scale 漏乘（ang_vel 0.25、joint_vel 0.05）；clip/scale 顺序反了 |
| 一段时间后发散 | history 顺序反了（应最旧→最新）；推窗节奏不是 20 ms |
| 复位第一步就崩 | 第一帧 `ee_goal=0` / `body_pose=0`；history 没整窗填满 |
| 高度命令没反应 | 高度度量忘了 `+0.0774` 或没用四轮 z 均值；命令超范围 |
| ONNX 与 TorchScript 差很多 | 输入名/顺序（先 `policy_obs` 后 `history_flat`）；700 维没展平 |
| LowCmd 发了但不动 | `mode_machine` 没回显；`mode_pr` 错；内置运控没释放；CRC 错；槽位映射错 |
| 轮子转但方向反 | 轮 sign；DDS 槽 12–15 的 FR/FL/RR/RL 顺序 |
| 走一段后轮子越走越怪 | 轮 q wrap/累计约定；轮速积分/编码器多圈 |
| 臂的 EE 跟踪越来越差 | Piper 关节序/零位/符号；安装变换；PD/速度限制 |
| 低层接管后遥控器/急停失效 | 运控释放语义；必须现场确认，不能假设 |

---

## 9. 验收清单

### 9.1 部署前（离线）

- [ ] 确认真机有 Piper X；否则改训 16 维底盘策略。
- [ ] 用 `probe_deploy_layout.py --task History-Adaptation-AS2W-PiperX-play-v0` 打印 24 关节原生序、动作槽位、增益、观测 scale。
- [ ] 用 `policy_layout.json` 断言 83/700/16；ONNX vs TorchScript 相对误差 <1e-5。
- [ ] 打印 24 关节“名字→原生 idx→DDS 槽”映射，人工核对。
- [ ] 打印默认角、站高、轮半径、EE 默认位姿。
- [ ] 确认 `clip_actions`、`action scale`、`joint_vel scale`、`history` 原始值语义。

### 9.2 sim2sim

- [ ] 裸模型站立（q=默认角）稳定。
- [ ] `a=0` 保持站立。
- [ ] ONNX + 零命令 + history 整窗填满，接近站立。
- [ ] IK 冻结（ee_goal=当前）底盘不摔。
- [ ] EE ±2 cm / ±5° 步进稳定。
- [ ] vx=0.3 m/s 方向正确。
- [ ] 放开到 vx ±1 / ±3.7，高度/姿态命令可跟踪。
- [ ] 加 1–2 步执行器延迟后仍可接受。

### 9.3 sim2real

- [ ] DDS/网络/`rt/lowstate` 1 kHz；0–15 槽有数据；16–34 为零。
- [ ] 逐轴确认槽位、sign、零位；hip/thigh/calf/轮。
- [ ] `mode_machine` 回显；`mode_pr=0`；CRC 正确。
- [ ] 官方高层 StandUp/Damp/StopMove/遥控器可用。
- [ ] ReleaseMode 后原厂遥控器/急停行为已确认。
- [ ] Passive-only 序列通过（不动、无报警）。
- [ ] 单关节低增益方向正确。
- [ ] FixStand 到策略默认角，臂到默认，夹爪闭合。
- [ ] 策略零命令站立 30–60 s。
- [ ] vx=0.2–0.3 m/s 直线；轮速/方向正确。
- [ ] EE ±2 cm 步进；底盘稳定。
- [ ] 逐步放开到 vx ±1 / ±3.7；全程两人 + 急停 + 护具。
- [ ] 记录 obs/action/q/dq/IMU/LowCmd/时序，供复盘。

---

## 10. 参考链接

**官方**

- Unitree SDK2：https://github.com/unitreerobotics/unitree_sdk2
- Unitree SDK2 Python：https://github.com/unitreerobotics/unitree_sdk2_python
- Unitree MuJoCo：https://github.com/unitreerobotics/unitree_mujoco
- AS2-W URDF：https://github.com/unitreerobotics/unitree_ros/tree/master/robots/as2w_description
- AS2 SDK 开发指南：https://support.unitree.com/home/zh/AS2_SDK_Development_Guide
- Unitree ROS2：https://github.com/unitreerobotics/unitree_ros2

**社区**

- AS2-W CPRO 部署工程 / 16 轴实测 / 硬件合同：https://github.com/bgzou/log_tmp
- AS2-W 训练研究：https://github.com/YuTaoV5/as2w-unitreestyle
- Rob2Nav AS2-W 交付：https://github.com/YuTaoV5/Rob2Nav/tree/e61aaf79445fb2e2fdc996910cf0bd2e2f53b200/deliveries/as2w-deploy
- AS2 运动模仿 sim2real：https://github.com/Appendix41/as2-supermimic
- Unitree MuJoCo Web：https://github.com/legion1581/unitree-mujoco-web
- 机型 URDF/MJCF/USD 索引：https://github.com/Unitree-Turkiye/unitree-urdf-mjcf-usd
- AgileX Piper SDK：https://github.com/agilexrobotics/piper_sdk

**本仓库**

- `docs/as2w_piperx_low_level_rl_handoff_zh.md`（交接单 / 默认值 / 阶段记录）
- `docs/as2w_piperx_assembly_zh.md`（AS2-W + Piper X 装配 / 质量 / 安装变换）
- `docs/deploy_sim2sim_sim2real_zh.md`（M20 的部署手册，可参考流程，但数值不要照抄）
- `source/.../as2w_piperx/profile.py`（唯一机器人常量）
- `source/.../as2w_piperx/low_level/{env_cfg,actions,observations,commands,terminations,curriculum}.py`
- `scripts/reinforcement_learning/rsl_rl/probe_deploy_layout.py`
- `scripts/reinforcement_learning/rsl_rl/export_deploy_policy.py`
- `logs/smoke/as2w/probe_deploy_layout.log`（本机实测布局）

---

## 11. 最后三句话

1. **先确认臂**：没有 Piper X，就不要用这套 24 维策略；先改训 16 维底盘策略。
2. **先确认 16 轴**：槽位/符号/零位/轮速语义必须在你的机器人上复验；不要拿别人的表直接发 LowCmd。
3. **先 sim2sim 再上机**：裸站 → 零动作 → ONNX 零命令 → IK → EE 小步 → vx 小步 → 放开；每一步都能单独判定成败。

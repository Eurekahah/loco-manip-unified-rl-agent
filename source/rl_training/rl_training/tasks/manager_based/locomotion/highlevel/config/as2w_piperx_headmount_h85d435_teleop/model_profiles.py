"""Deployment profiles for the AS2W-PiperX H85D435 teleoperation models.

This module intentionally uses only the Python standard library so the
teleoperation launcher can read the same registry before Isaac Sim starts.
"""

from __future__ import annotations

from dataclasses import dataclass


POLICY_ENV_PREFIX = "RL_TRAINING_LOW_LEVEL_POLICY"
LEGACY_POLICY_ENV_KEY = "as2w_h85d435_teleop_history"


@dataclass(frozen=True)
class TeleopModelProfile:
    """One trained low-level policy and its matching teleoperation envelope."""

    key: str
    task_id: str
    env_cfg_class: str
    policy_env_key: str
    default_policy: str
    terrain: str
    command_envelope: str

    @property
    def policy_env_name(self) -> str:
        return f"{POLICY_ENV_PREFIX}_{self.policy_env_key.upper()}"


MODEL_PROFILES: dict[str, TeleopModelProfile] = {
    "attitude": TeleopModelProfile(
        key="attitude",
        task_id="AS2W-PiperX-HeadMount-H85D435-Attitude-Teleop-History-v0",
        env_cfg_class="AS2WPiperXH85D435AttitudeTeleopEnvCfg",
        policy_env_key="as2w_h85d435_attitude_teleop_history",
        default_policy=(
            "logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435/"
            "2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/"
            "exported_deploy/policy.pt"
        ),
        terrain="flat",
        command_envelope="vx/vy/wz +/-1, height 0.33-0.45 m, pitch +/-0.35 rad, roll 0",
    ),
    "stairs": TeleopModelProfile(
        key="stairs",
        task_id="AS2W-PiperX-HeadMount-H85D435-Stairs-Teleop-History-v0",
        env_cfg_class="AS2WPiperXH85D435StairsTeleopEnvCfg",
        policy_env_key="as2w_h85d435_stairs_teleop_history",
        default_policy=(
            "logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs/"
            "2026-12-08_23-47-30_local_h85d435_stairs_long_mix_10500/"
            "exported_deploy/policy.pt"
        ),
        terrain="mixed flat/up/down stairs at maximum difficulty",
        command_envelope="vx 0-1 m/s, vy/wz 0, fixed default height/pitch/roll",
    ),
    "rough": TeleopModelProfile(
        key="rough",
        task_id="AS2W-PiperX-HeadMount-H85D435-Rough-Teleop-History-v0",
        env_cfg_class="AS2WPiperXH85D435RoughTeleopEnvCfg",
        policy_env_key="as2w_h85d435_rough_teleop_history",
        default_policy=(
            "logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/"
            "2026-12-11_20-28-38_local_h85d435_rough_main_resume3_10000/"
            "exported_deploy/policy.pt"
        ),
        terrain="rough/slope terrain at difficulty 0.4-0.6",
        command_envelope="vx -0.6-1.0, vy +/-0.45, wz +/-0.75, height/pitch 5-D, roll 0",
    ),
    "rough-hard": TeleopModelProfile(
        key="rough-hard",
        task_id="AS2W-PiperX-HeadMount-H85D435-Rough-Hard-Teleop-History-v0",
        env_cfg_class="AS2WPiperXH85D435RoughHardTeleopEnvCfg",
        policy_env_key="as2w_h85d435_rough_hard_teleop_history",
        default_policy=(
            "logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/"
            "2026-12-12_04-45-00_local_h85d435_rough_hard_resume2_4000/"
            "exported_deploy/policy.pt"
        ),
        terrain="rough/slope/box terrain at maximum difficulty",
        command_envelope="vx -0.6-1.0, vy +/-0.45, wz +/-0.75, height/pitch 5-D, roll 0",
    ),
}


LEGACY_TASK_ID = "AS2W-PiperX-HeadMount-H85D435-Teleop-History-v0"
LEGACY_ENV_CFG_CLASS = "AS2WPiperXH85D435TeleopEnvCfg"

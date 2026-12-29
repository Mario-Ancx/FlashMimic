"""UniLab 1.7.0 Manager-Based Architecture (MBA) reference implementation for FlashMimic."""

from .actions import (
    ReferenceResidualJointPositionAction,
    ReferenceResidualJointPositionActionCfg,
)
from .command import (
    FlashMimicMotionCommand,
    FlashMimicMotionCommandCfg,
    all_contact_sensor_name,
    ground_contact_sensor_name,
)
from .env import (
    MBA_G1_TASK_NAME,
    MBA_T800_TASK_NAME,
    FlashMimicMBAEnv,
    FlashMimicMBAEnvCfg,
    MBAWorldAdapter,
    __unilab_registry_modules__,
    build_mba_env_cfg,
    make_mba_env,
    register_mba_tasks,
)
from .rewards import REWARD_CHANNEL_INDEX

__all__ = [
    "MBA_G1_TASK_NAME",
    "MBA_T800_TASK_NAME",
    "REWARD_CHANNEL_INDEX",
    "FlashMimicMBAEnv",
    "FlashMimicMBAEnvCfg",
    "FlashMimicMotionCommand",
    "FlashMimicMotionCommandCfg",
    "MBAWorldAdapter",
    "ReferenceResidualJointPositionAction",
    "ReferenceResidualJointPositionActionCfg",
    "__unilab_registry_modules__",
    "all_contact_sensor_name",
    "build_mba_env_cfg",
    "ground_contact_sensor_name",
    "make_mba_env",
    "register_mba_tasks",
]

"""Motion dataset preparation, FK kinematics, prototype indexing, LAFAN1, T800 EMR & terrain utilities."""

from .core_index import build_core_index, select_prototypes
from .kinematics import (
    compute_fk_motion_fields,
    load_kinematics_model,
    resample_joint_trajectory,
    resolve_robot_spec,
)
from .lafan1 import convert_lafan1_csvs
from .retarget_t800_emr import (
    T800_REQUIRED_LOCAL_OFFSET_LINKS,
    bone_arm_rotations_glitch_free,
    default_t800_emr_config_path,
    load_t800_emr_config,
    parse_local_offset,
    patch_locomotion_config_from_dict,
    sanitize_config_dict_for_upstream_emr,
    sanitize_smpl_local_rotations,
)
from .terrain_demo import TERRAIN_DEMO_FAMILIES, generate_terrain_demo_pack

__all__ = [
    "TERRAIN_DEMO_FAMILIES",
    "T800_REQUIRED_LOCAL_OFFSET_LINKS",
    "bone_arm_rotations_glitch_free",
    "build_core_index",
    "compute_fk_motion_fields",
    "convert_lafan1_csvs",
    "default_t800_emr_config_path",
    "generate_terrain_demo_pack",
    "load_kinematics_model",
    "load_t800_emr_config",
    "parse_local_offset",
    "patch_locomotion_config_from_dict",
    "resample_joint_trajectory",
    "resolve_robot_spec",
    "sanitize_config_dict_for_upstream_emr",
    "sanitize_smpl_local_rotations",
    "select_prototypes",
]

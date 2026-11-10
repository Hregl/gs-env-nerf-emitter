"""Gaussian (3DGS) environment radiance query, PTIR-Mitsuba compatible."""

from .gaussians import GaussianEnv, quat_to_matrix, normalize_quat, transform_env
from .emitter import GSEmitter, TargetRegion
from .query import QueryConfig, QueryAux, query, query_indexed
from .reference import reference_query
from .sh import sh_basis, sh_color_from_basis, srgb_to_linear

__all__ = [
    "GaussianEnv",
    "quat_to_matrix",
    "normalize_quat",
    "transform_env",
    "GSEmitter",
    "TargetRegion",
    "QueryConfig",
    "QueryAux",
    "query",
    "query_indexed",
    "reference_query",
    "sh_basis",
    "sh_color_from_basis",
    "srgb_to_linear",
]

"""P3: controlled near-field scenes (lightweight versions for CI).

The full study is ``experiments/p3_nearfield.py``; these tests pin the
behaviour that must not regress.
"""
import pytest
import torch

from experiments.p3_nearfield import (run_scene_a, run_scene_b, run_scene_c)
from gs_env import QueryConfig

CFG = QueryConfig(max_depth=64, support="sigma3")


def test_scene_a_near_field_falloff():
    rows = run_scene_a(CFG)
    # Spatial variation is real: centre brighter than the edge.
    assert rows[len(rows) // 2]["E_gs"] > rows[0]["E_gs"] * 1.4
    # And it agrees with the area-light integral.
    assert max(r["rel_err"] for r in rows) < 0.02


def test_scene_b_shadow():
    rows = run_scene_b(CFG, blocker_scale=0.004)
    # The centre probe sits behind the blocker and must be darker.
    centre = rows[len(rows) // 2]
    edge = rows[0]
    assert centre["E_gs"] < edge["E_gs"]
    # Volumetric blocker: edge softness dominates the residual.  This is a
    # representation-error bound, not a query-error bound.
    assert max(r["rel_err"] for r in rows) < 0.35


def test_scene_c_hdr_ratio_preserved():
    rows = run_scene_c(CFG)
    centre = rows[0]
    assert centre["L_bright"] > 90.0          # ~100, not clipped
    assert centre["ratio"] > 1e3
    # Away from the source only the dark surround is visible.
    assert rows[1]["L_bright"] < 0.1

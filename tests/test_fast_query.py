"""§5.2.8 correctness acceptance for the fast isotropic query.

Strict-equivalence tests compare V1/V2/V3 against the Q2 entry and the brute
force reference on the saved Head ray sets.  The mixed-precision path is an
approximation and is not asserted to be exact; only its labels are checked
here (see experiments/precision_52.py for the reported errors).
"""
import importlib
import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "experiments"))
sys.path.insert(0, os.path.join(REPO, "tools"))

LIGHT = os.path.join(REPO, "results/head_build_180/lp/head_redistributed.pt")
RAYS_OBJ = os.path.join(REPO, "results/head_support_51/rays_obj_gs.npz")
RAYS_CAM = os.path.join(REPO, "results/head_support_51/rays_cam_gs.npz")

pytestmark = pytest.mark.skipif(
    not (os.path.exists(LIGHT) and os.path.exists(RAYS_OBJ)),
    reason="Head light / ray artefacts not present")


@pytest.fixture(scope="module")
def ctx():
    from bench_52 import build, load_sets, take
    light, gs, ix, fe, cfg, q2mod = build()
    sets = load_sets()
    return {"gs": gs, "ix": ix, "fe": fe, "cfg": cfg, "q2mod": q2mod,
            "sets": sets, "take": take}


def _rays(ctx, name, n):
    O, D = ctx["sets"][name]
    return ctx["take"](O, D, n)


def test_structure(ctx):
    gs = ctx["gs"]
    sc = gs.scales
    assert torch.allclose(sc[:, 0], sc[:, 1]) and torch.allclose(sc[:, 0], sc[:, 2])
    assert torch.allclose(gs.quats, torch.tensor([0., 0., 0., 1.],
                                                 dtype=gs.quats.dtype,
                                                 device=gs.quats.device), atol=1e-6)
    assert gs.sh.shape[1] == 1


def test_v1_v2_v3_match_q2(ctx):
    gs, ix, fe, cfg = ctx["gs"], ctx["ix"], ctx["fe"], ctx["cfg"]
    for name in ("cam", "obj"):
        oc, dc = _rays(ctx, name, 8192)
        q2 = ctx["q2mod"].bounded(gs, oc, dc, ix, cfg).detach()
        for mode in ("v1", "v2", "v3"):
            L, _ = fe.forward(oc, dc, cfg, mode=mode)
            d = (L.float() - q2).abs()
            assert float(d.max()) < 1e-5, (name, mode, float(d.max()))
            assert float(d.sum() / q2.abs().sum()) < 1e-6, (name, mode)


def test_v3_matches_bruteforce_ids(ctx):
    sys.path.insert(0, os.path.join(REPO, "experiments"))
    from head_comp50_audit import Deployed
    from gs_env.nearfield_50 import load_light
    gs, fe, cfg = ctx["gs"], ctx["fe"], ctx["cfg"]
    dep = Deployed(load_light(LIGHT))
    oc, dc = _rays(ctx, "obj", 4096)
    _, parts = dep.q1(oc, dc, K=2, return_parts=True)
    id1 = torch.cat([p["first"] for p in parts])
    id2 = torch.cat([p["second"] for p in parts])
    _, aux = fe.forward(oc, dc, cfg, mode="v3")
    assert float((aux["ids"][:, 0] == id1).float().mean()) == 1.0
    assert float((aux["ids"][:, 1] == id2).float().mean()) == 1.0


def test_gradients_match_q2(ctx):
    gs, ix, fe, cfg = ctx["gs"], ctx["ix"], ctx["fe"], ctx["cfg"]
    oc, dc = _rays(ctx, "obj", 2048)
    G = torch.randn(2048, 3, dtype=torch.float64, device="cuda")

    def gr(fn):
        o = oc.clone().requires_grad_(True)
        d = dc.clone().requires_grad_(True)
        return torch.autograd.grad(fn(o, d), (o, d), G)

    g0 = gr(lambda o, d: ctx["q2mod"].bounded(gs, o, d, ix, cfg))
    g3 = gr(lambda o, d: fe.forward(o, d, cfg, mode="v3")[0])
    for a, b in zip(g0, g3):
        rel = float((a - b).abs().sum() / max(float(b.abs().sum()), 1e-30))
        assert rel < 1e-5


def test_sparse_backward(ctx):
    fe, cfg = ctx["fe"], ctx["cfg"]
    oc, dc = _rays(ctx, "obj", 2048)
    G = torch.randn(2048, 3, dtype=torch.float64, device="cuda")
    _, aux = fe.forward(oc, dc, cfg, mode="v3")
    go, gd = fe.backward_hits(oc, dc, G, aux, cfg)
    o = oc.clone().requires_grad_(True)
    d = dc.clone().requires_grad_(True)
    L = fe.forward(o, d, cfg, mode="v3")[0]
    g2 = torch.autograd.grad(L, (o, d), G)
    assert float((go - g2[0]).abs().max()) < 1e-9
    assert float((gd - g2[1]).abs().max()) < 1e-9


def test_chunk_consistency(ctx):
    fe, cfg = ctx["fe"], ctx["cfg"]
    oc, dc = _rays(ctx, "obj", 4096)
    L, _ = fe.forward(oc, dc, cfg, mode="v3")
    L1, _ = fe.forward(oc[:1024], dc[:1024], cfg, mode="v3")
    assert float((L[:1024] - L1).abs().max()) < 1e-9


def test_empty_and_no_hit(ctx):
    fe, cfg = ctx["fe"], ctx["cfg"]
    o = torch.zeros(0, 3, dtype=torch.float64, device="cuda")
    d = torch.zeros(0, 3, dtype=torch.float64, device="cuda")
    L, aux = fe.forward(o, d, cfg, mode="v3")
    assert L.shape == (0, 3)
    o = torch.tensor([[0., 0., 0.]], dtype=torch.float64, device="cuda")
    d = torch.tensor([[0., 0., 1.]], dtype=torch.float64, device="cuda")
    L, _ = fe.forward(o, d, cfg, mode="v3")
    assert torch.isfinite(L).all()


def test_repeat_forward_backward(ctx):
    fe, cfg = ctx["fe"], ctx["cfg"]
    oc, dc = _rays(ctx, "obj", 1024)
    G = torch.randn(1024, 3, dtype=torch.float64, device="cuda")
    L0, aux0 = fe.forward(oc, dc, cfg, mode="v3")
    for _ in range(3):
        L, aux = fe.forward(oc, dc, cfg, mode="v3")
        assert float((L - L0).abs().max()) == 0.0
        go, gd = fe.backward_hits(oc, dc, G, aux, cfg)
    assert torch.isfinite(go).all() and torch.isfinite(gd).all()

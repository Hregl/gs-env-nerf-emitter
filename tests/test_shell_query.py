"""§5.3 acceptance tests for the ShellExitIndex and the fused shell kernel.

Strict-equivalence checks against the V3 operator and brute force, the
float32-input interface (native Dr.Jit path), and the sparse backward.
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

pytestmark = pytest.mark.skipif(not (os.path.exists(LIGHT) and os.path.exists(RAYS_OBJ)),
                                reason="Head light / ray artefacts not present")


@pytest.fixture(scope="module")
def ctx():
    from bench_52 import build, boundary_tensors, load_sets, take
    from gs_env.shell_cuda import ShellCuda
    light, gs, ix, fe, cfg, q2mod = build()
    B = {k: v.double() for k, v in boundary_tensors(light["meta"]).items()}
    sc = ShellCuda(gs, B, 1.5, 0.6, 128, 64, mode="exit")
    return {"gs": gs, "fe": fe, "cfg": cfg, "sc": sc, "take": take,
            "sets": load_sets()}


def _rays(ctx, n=8192):
    O, D = ctx["sets"]["obj"]
    return ctx["take"](O, D, n)


def test_index_conservative(ctx):
    gs, sc, fe, cfg = ctx["gs"], ctx["sc"], ctx["fe"], ctx["cfg"]
    ix = sc.ix
    O, D = _rays(ctx, 16384)
    with torch.no_grad():
        v = O.cuda().double()[:, None, :] - gs.centers[None]
        a = (D.cuda().double() * D.cuda().double()).sum(-1)[:, None]
        b = (v * D.cuda().double()[:, None, :]).sum(-1)
        sig = gs.scales.detach().max(dim=1).values * 3
        c = (v * v).sum(-1) - (sig ** 2)[None]
        disc = b * b - a * c
        t = (-b - torch.sqrt(torch.clamp(disc, min=0))) / torch.clamp(a, min=1e-30)
        hits = (disc > 0) & (a > 0) & (c > 0) & (t > 0) & (gs.centers.norm(dim=1) >= 1.0)[None]
        ids, cnt, fb = ix.select(O.cuda().double(), D.cuda().double(), return_fallback=True)
        gmap = ix.shell_global[ids.clamp_min(0)]
        allids = torch.arange(len(gs.centers), device="cuda")
        cov = torch.zeros_like(hits)
        for col in range(ids.shape[1]):
            msk = ids[:, col] >= 0
            cov |= msk[:, None] & (gmap[:, col:col + 1] == allids[None])
        missed = (hits & ~cov)[~fb]
    assert int(missed.sum()) == 0


def test_kernel_matches_v3(ctx):
    sc, fe, cfg = ctx["sc"], ctx["fe"], ctx["cfg"]
    O, D = _rays(ctx, 16384)
    L3, aux3 = fe.forward(O, D, cfg, mode="v3")
    Lc, auxc = sc.forward(O, D, cfg)
    assert float((Lc - L3).abs().max()) < 1e-9
    assert float((Lc - L3).abs().sum() / L3.abs().sum()) < 1e-12
    assert float((auxc["ids"] == aux3["ids"]).double().mean()) == 1.0


def test_float32_interface(ctx):
    """Native path: float32 rays in, float64 compute, float32 output."""
    sc, fe, cfg = ctx["sc"], ctx["fe"], ctx["cfg"]
    O, D = _rays(ctx, 4096)
    L64, aux64 = sc.forward(O, D, cfg)
    L32, aux32 = sc.forward(O.float(), D.float(), cfg)
    rel = float((L32 - L64).abs().sum() / L64.abs().sum())
    assert rel < 1e-6
    assert float((aux32["ids"] == aux64["ids"]).double().mean()) >= 0.999
    # gradients through the float32-sourced rays
    G = torch.randn(len(O), 3, dtype=torch.float64, device="cuda")
    go64, gd64 = sc.bf.backward_hits(O.cuda(), D.cuda(), G, aux64, cfg)
    go32, gd32 = sc.bf.backward_hits(O.float().double().cuda(), D.float().double().cuda(),
                                     G, aux32, cfg)
    for x, y in ((go32, go64), (gd32, gd64)):
        rel = float((x - y).abs().sum() / max(float(y.abs().sum()), 1e-30))
        assert rel < 1e-5


def test_sparse_backward_matches_autograd(ctx):
    sc, cfg = ctx["sc"], ctx["cfg"]
    O, D = _rays(ctx, 4096)
    G = torch.randn(len(O), 3, dtype=torch.float64, device="cuda")
    L, aux = sc.forward(O, D, cfg)
    go, gd = sc.bf.backward_hits(O.cuda(), D.cuda(), G, aux, cfg)
    o = O.cuda().clone().requires_grad_(True)
    d = D.cuda().clone().requires_grad_(True)
    L2 = sc.bf._compose(o, d, aux["ids"], aux["valid"], aux["keep"], aux["local"], cfg)
    g2 = torch.autograd.grad(L2, (o, d), G)
    assert float((go - g2[0]).abs().max()) < 1e-9
    assert float((gd - g2[1]).abs().max()) < 1e-9


def test_fallback_exact(ctx):
    """Far-origin rays (|o| > B) must fall back and match brute force."""
    gs, sc, cfg = ctx["gs"], ctx["sc"], ctx["cfg"]
    O, D = _rays(ctx, 2048)
    rng = np.random.default_rng(0)
    o = rng.normal(size=(2048, 3))
    o = o / np.linalg.norm(o, axis=1, keepdims=True) * 1.2
    d = -o / np.linalg.norm(o, axis=1, keepdims=True)
    d += rng.normal(scale=0.3, size=d.shape)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    Lc, auxc = sc.forward(torch.tensor(o), torch.tensor(d), cfg)
    assert int(auxc["fb"].sum()) == len(o)
    from head_comp50_audit import Deployed
    from gs_env.nearfield_50 import load_light
    dep = Deployed(load_light(LIGHT))
    q1, _ = dep.q1(torch.tensor(o), torch.tensor(d), K=2, return_parts=True)
    rel = float((Lc - q1).abs().sum() / max(float(q1.abs().sum()), 1e-12))
    assert rel < 1e-6

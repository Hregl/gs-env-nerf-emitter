"""CPU synthetic tests for §5.16R Hotdog adapters (no GPU kernels, no dataset pixels).

Covers locked paths/schedules, canonical camera ray conventions, film pixel
mapping, 4608 split/partition conventions, bedroom516 response algebra and
synthetic direction/shell recovery, guard whitelist path sets, and the
§5.14/§5.15 export/credential/lock schemas used by revision516.
"""
from __future__ import annotations
import json, math, sys, tempfile, unittest
from pathlib import Path
import numpy as np
from scipy import sparse as sp

ROOT = Path(__file__).resolve().parent.parent
for p in [str(ROOT / "experiments"), str(ROOT / "Head_5_12"),
          str(ROOT / "Head_5_14"), str(ROOT / "Head_5_15"),
          str(ROOT / "Hotdog_5_16"), str(ROOT / "Hotdog_5_16R")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import hotdog_common516r as C
import hotdog_guard516r as G
import hotdog_light516r as L
import hotdog_geom516r as GEOM
import bedroom516 as B16
import revision516 as RV
import score514 as S14
import score515 as S15


class PathsAndPlan(unittest.TestCase):
    def test_plan_locked_and_old_absent(self):
        p = C.R / "plan516r.json"
        self.assertTrue(p.is_file())
        plan = C.read(p)
        self.assertEqual(plan["protocol"], "5.16R")
        self.assertEqual(plan["baseline"], RV.BASE)
        self.assertEqual(plan["config_sha256"], RV.CFG)
        self.assertEqual(len(plan["train_stems"]), 180)
        self.assertEqual(len(plan["calib"]), 32)
        self.assertEqual(len(plan["test"]), 20)
        self.assertFalse((C.ROOT / "results/hotdog_transfer_516/plan516.json").exists())
        self.assertEqual(C.CALIB, RV.CALIB)
        self.assertEqual(C.TEST, RV.TEST)
        self.assertEqual(C.TRAIN, RV.TRAIN)
        self.assertFalse(set(C.TEST) & set(C.TRAIN))
        self.assertTrue(set(C.CALIB) <= set(C.TRAIN))
        # formal seeds and fit seed are distinct
        self.assertEqual(tuple(C.SEEDS), (123, 2027, 3407))
        self.assertEqual(C.FIT_SEED, 42)

    def test_paths_end_suffixes(self):
        self.assertTrue(str(C.DATA).replace("\\", "/").endswith(
            "/hotdog-diffuse_in_bedroom_v2_rotated"))
        for e in C.ENVS:
            self.assertTrue(str(C.REL_ROOT / f"hotdog-diffuse_in_{e}").replace("\\", "/")
                            .endswith(f"/hotdog-diffuse_in_{e}"))

    def test_direction_key_distinct_and_deterministic(self):
        Cdir = np.arange(4 * 4 * 3, dtype=np.float64).reshape(4, 4, 3) / 100.0
        f1 = np.array([1.0, 0.0, 0.0]); f2 = np.array([0.0, 1.0, 0.0])
        k1 = C.direction_key(Cdir, f1, f2, 0.15)
        k2 = C.direction_key(Cdir.copy(), f1.copy(), f2.copy(), 0.15)
        self.assertEqual(k1, k2)
        self.assertRegex(k1, r"^[0-9a-f]{64}$")
        self.assertNotEqual(k1, S15.DKEY)
        self.assertNotEqual(k1, L.HEAD_DKEY)
        C2 = Cdir.copy(); C2[0, 0, 0] += 1e-9
        self.assertNotEqual(k1, C.direction_key(C2, f1, f2, 0.15))

    def test_light_constants_frozen(self):
        self.assertEqual((L.N, L.NB, L.SPP_BATCH, L.A0_FISTA, L.A0_RNG,
                          L.A0_BLOCK, L.A0_STRIDE),
                         (4608, 4, 64, 20000, 516, 64, 16))
        self.assertEqual(C.WIDTH, 0.15)
        self.assertEqual(float(B16.WIDTH), 0.15)
        self.assertEqual(int(B16.N), 4608)
        self.assertEqual(L.CHUNK, 131072)


class CanonicalAndFilm(unittest.TestCase):
    def test_gl_bundle_matches_vmf_definition(self):
        rng = np.random.default_rng(516)
        # arbitrary rigid rotation + translation as an environment transform
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        t = np.array([0.11, -0.07, 0.23])
        W = np.eye(4); W[:3, :3] = Q; W[:3, 3] = t
        s = 0.3333
        Pw = rng.uniform(0, 1, size=(128, 3))
        Wi = rng.normal(size=(128, 3))
        Wi /= np.linalg.norm(Wi, axis=1, keepdims=True)
        P, D = L.gl_bundle(Pw, Wi, W, s)
        inv = np.linalg.inv(W)
        for i in range(len(Pw)):
            pc = inv[:3, :3] @ Pw[i] + inv[:3, 3]
            Pexp = np.array([(pc[2] * 2 - 1) * s, (pc[0] * 2 - 1) * s,
                             (pc[1] * 2 - 1) * s])
            dc = inv[:3, :3] @ (-Wi[i])
            Dexp = np.array([dc[2], dc[0], dc[1]])
            np.testing.assert_allclose(P[i], Pexp, atol=1e-13)
            np.testing.assert_allclose(D[i], Dexp, atol=1e-13)
        # pure rotation preserves ray direction norms (canonical input convention)
        Dn = D / np.linalg.norm(D, axis=1, keepdims=True)
        self.assertTrue(np.allclose(np.linalg.norm(D, axis=1), 1.0, atol=1e-12))

    def test_ray_projection_roundtrip_and_pixel_order(self):
        # x_fov=90 => f=256, cx=cy=256; our ray convention and Hotdog proj match
        rng = np.random.default_rng(7)
        u = rng.uniform(0, 512, 500); v = rng.uniform(0, 512, 500)
        cam = np.stack([(u - 256.0) / 256.0, -(v - 256.0) / 256.0,
                        -np.ones_like(u)], 1)
        # rotate camera frame by random rotation and translate
        M = np.eye(4); M[:3, :3] = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        M[:3, 3] = rng.normal(size=3)
        d = cam @ M[:3, :3].T
        X = M[:3, 3] + d  # at depth 1 along cam -z
        pc = (X - M[:3, 3]) @ M[:3, :3]
        u2 = 256.0 * pc[:, 0] / (-pc[:, 2]) + 256.0
        v2 = -256.0 * pc[:, 1] / (-pc[:, 2]) + 256.0
        np.testing.assert_allclose(u2, u, atol=1e-9)
        np.testing.assert_allclose(v2, v, atol=1e-9)
        # sample position -> contiguous pixel index row-major, compatible with
        # Head build59 and the capture mapping floor(x) + floor(y)*512
        uu = np.array([0.1, 12.9, 511.9]); vv = np.array([0.2, 3.1, 510.5])
        pix = np.floor(uu).astype(int) + np.floor(vv).astype(int) * 512
        self.assertEqual(pix.tolist(), [0, 12 + 3 * 512, 511 + 510 * 512])
        # 4x box deposit per pixel in a synthetic 8x8 film block with 4 spp
        idx = np.arange(8 * 8)
        xs = np.repeat(idx % 8, 4); ys = np.repeat(idx // 8, 4)
        uv = np.stack([xs + 0.25, ys + 0.75], 1)
        pix2 = np.floor(uv[:, 0]).astype(int) + np.floor(uv[:, 1]).astype(int) * 8
        cnt = np.bincount(pix2, minlength=64)
        self.assertTrue(np.all(cnt == 4))


class Partition(unittest.TestCase):
    def test_bedroom_geometry_layout_and_order(self):
        # synthetic strict lamp positions at two depths; hits >=3 become local
        P = np.array([[0.0, 0.1, 0.72], [0.05, -0.1, 1.2]], np.float64)
        hit = np.zeros(B16.N, np.int64)
        idx = np.arange(0, B16.N, 97)[:8]
        hit[idx] = 4
        g = B16.geometry(P, hit)
        ns = int(g["n_shell"]); nl = int(g["n_local"])
        self.assertEqual(ns + nl, 4608)
        self.assertGreater(nl, 0)
        self.assertLess(ns, 4608)
        order = np.asarray(g["global_to_grid"], np.int64)
        inv = np.asarray(g["grid_to_global"], np.int64)
        np.testing.assert_array_equal(inv[order], np.arange(4608))
        # far first, strict local rows reordered after them
        np.testing.assert_array_equal(order[:ns], np.flatnonzero(hit < 3))
        np.testing.assert_array_equal(order[ns:], np.flatnonzero(hit >= 3))
        cen = np.asarray(g["centers"], np.float64)
        np.testing.assert_allclose(np.linalg.norm(cen[:ns], axis=1), 1.5, atol=2e-7)
        axes = np.asarray(g["axes"], np.float64)
        np.testing.assert_allclose(axes @ axes.T, np.eye(2), atol=1e-12)
        self.assertTrue(np.asarray(g["shell_mask"])[:ns].all())
        self.assertFalse(np.asarray(g["shell_mask"])[ns:].any())

    def test_geometry_failure_rules(self):
        with self.assertRaises(Exception):
            B16.geometry([], np.zeros(4608, int))
        # all far -> degenerate split rejected
        with self.assertRaises(Exception):
            B16.geometry([[0, 0, 1]], np.zeros(4608, int))
        # all local -> degenerate split rejected
        with self.assertRaises(Exception):
            B16.geometry([[0, 0, 1]], np.ones(4608, int) * 5)

    def test_hotdog_boundary_and_mask_helpers(self):
        B = C.boundary_hotdog()
        self.assertTrue(B["keep_all"])
        self.assertEqual(B["a"], 1e30); self.assertEqual(B["b"], 1e30)
        self.assertEqual((B["radius"], B["origin_bound"]), (1.5, 0.6))
        import torch
        gt = {"n_shell": torch.tensor(4604), "centers": torch.zeros(4608, 3)}
        m = C.geom_mask_tensor(gt, torch.device("cpu"))
        self.assertEqual(int(m.sum()), 4604)
        self.assertTrue(bool(m[:4604].all()))

    def test_geometry_source_constants(self):
        self.assertEqual((GEOM.TOL_PX, GEOM.MIN_SUPPORT, GEOM.MIN_FRAC, GEOM.BRIGHT,
                          GEOM.STRICT_SUPPORT, GEOM.STRICT_ERR, GEOM.MIN_HITS),
                         (15.0, 4, 0.30, 20.0, 8, 8.0, 3))
        self.assertEqual((GEOM.BLOCK, GEOM.STRIDE, GEOM.N), (64, 16, 4608))


class ResponseAlgebra(unittest.TestCase):
    def _synth(self, seed=516):
        rng = np.random.default_rng(seed)
        ns = 4604; nl = 4
        self.assertGreater(ns, 0)
        self.assertEqual(ns + nl, 4608)
        n = 2048
        px = rng.integers(0, 37, size=n)
        ids = np.c_[rng.integers(0, ns, n), ns + rng.integers(0, nl, n)]
        ids[::7] = ids[::7, ::-1]
        valid = np.ones((n, 2), bool)
        valid[::11, 1] = False
        alpha = rng.uniform(0, 0.8, size=(n, 2))
        T = rng.uniform(0.05, 1.5, size=(n, 3))
        d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
        axes = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        counts = np.bincount(px, minlength=37).astype(np.float64)
        cutoff = 0.01; nb = 4
        return ns, nl, n, px, ids, valid, alpha, T, d, axes, counts, cutoff, nb

    def test_response_direct_closure_near_and_shell(self):
        ns, nl, n, px, ids, valid, alpha, T, d, axes, counts, cutoff, nb = self._synth()
        rng = np.random.default_rng(99)
        Es = rng.uniform(0.1, 2.0, size=(ns, 3))
        Ccoef = rng.uniform(0.0, 1.5, size=(nl, 4, 3))
        w = B16.weights(ids, valid, alpha.copy(), cutoff)
        # direct formula
        target = np.zeros((37, 3), np.float64)
        ang = B16.angular(d, axes)
        for i in range(n):
            beta = 1.0
            for k in range(2):
                if not valid[i, k]:
                    continue
                if beta <= cutoff:
                    break
                j = ids[i, k]
                if j >= ns:
                    e = ang[i] @ Ccoef[j - ns]
                else:
                    e = Es[j]
                target[px[i]] += T[i] * beta * alpha[i, k] * e / (nb * counts[px[i]])
                beta *= (1.0 - alpha[i, k])
        zs = counts[px]
        Mn = B16.response(37, px, ids, valid, alpha, cutoff, T, zs, ns, "near",
                          d=d, axes=axes, nb=nb)
        Ms = B16.response(37, px, ids, valid, alpha, cutoff, T, zs, ns, "shell",
                          nb=nb)
        pred = np.stack([Mn[c] @ Ccoef[:, :, c].reshape(-1) + Ms[c] @ Es[:, c]
                         for c in range(3)], 1)
        np.testing.assert_allclose(pred, target, atol=1e-12, rtol=0)
        # dimensions: near has 4*nl cols; shell has ns cols
        self.assertEqual(Mn[0].shape, (37, 4 * nl))
        self.assertEqual(Ms[0].shape, (37, ns))
        # nonzero-per-sample denominator filter respected
        z0 = zs.copy(); z0[0] = 0.0
        with self.assertRaises(Exception):
            B16.response(37, px, ids, valid, alpha, cutoff, T, z0, ns, "shell", nb=nb)

    def test_fit_near_synthetic_recovery_and_combine(self):
        # structural/nested-solver test on synthetic blocks (same pattern as
        # Hotdog_5_16/test516 nested-solver test): fg blocks present, core/ring
        # absent (None) for every frame/seed.
        ns = 4604; nl = 4; rng = np.random.default_rng(516)
        axes = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        e_near = rng.uniform(0.2, 1.0, size=(nl, 3))
        # m = 4*nl = 16 design columns; use identity X so residual/response
        # constraints are non-degenerate and independent of geometry.
        m = 4 * nl
        X = [sp.eye(m, format="csr")] * 3
        base = e_near.repeat(4, 0)
        obs = base + rng.normal(scale=0.01, size=base.shape)
        blk = B16.block(base, obs, X, e_near, "fg")
        self.assertEqual(blk[0].shape, (3, m + 1, m + 1))
        self.assertEqual(blk[1].shape, (3, m))
        blocks = {}
        for f in C.CALIB:
            for sd in (2001, 3001):
                blocks[(f, sd, "fg")] = blk
                blocks[(f, sd, "core")] = None
                blocks[(f, sd, "ring15")] = None
        M, Q = B16.combine(blocks)
        self.assertEqual(M.shape, (3, m + 1, m + 1))
        self.assertEqual(Q.shape, (3, m))
        coeff, diag = B16.fit_near(M, Q, e_near)
        self.assertEqual(coeff.shape, (nl, 4, 3))
        self.assertTrue(np.isfinite(coeff).all() and coeff.min() >= 0)
        self.assertEqual(len(diag), 3)
        for d in diag:
            self.assertLessEqual(d["normalized_cost"], d["base_cost"] + 1e-9)
        # inconsistent core presence is rejected
        bad = dict(blocks)
        bad[(C.CALIB[0], 2001, "core")] = blk
        with self.assertRaises(Exception):
            B16.combine(bad)
        # missing foreground is rejected
        bad = dict(blocks)
        bad[(C.CALIB[0], 2001, "fg")] = None
        with self.assertRaises(Exception):
            B16.combine(bad)

    def test_angular_basis_matches_kernel_normalization(self):
        rng = np.random.default_rng(516)
        axes = np.array([[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
        d = rng.normal(size=(100, 3))
        for scale in (1.0, 1.7):
            w = B16.angular(d * scale, axes)
            self.assertTrue(np.all(w >= 0))
            np.testing.assert_allclose(w.sum(1), 1.0, atol=1e-13)
            u = d / np.linalg.norm(d, axis=1, keepdims=True)
            s = np.tanh(-(u @ axes.T) / B16.WIDTH)
            ref = 0.25 * np.stack([(1 - s[:, 0]) * (1 - s[:, 1]),
                                   (1 - s[:, 0]) * (1 + s[:, 1]),
                                   (1 + s[:, 0]) * (1 - s[:, 1]),
                                   (1 + s[:, 0]) * (1 + s[:, 1])], 1)
            np.testing.assert_allclose(w, ref, atol=1e-13)
            np.testing.assert_allclose(B16.angular(d * scale, axes), B16.angular(d, axes), atol=1e-13)


class GuardsAndSchedule(unittest.TestCase):
    def test_guard_path_sets(self):
        tr = G._paths_for("train")
        self.assertEqual(len(tr), 360)
        kinds = set(v[0] for v in tr.values())
        self.assertEqual(kinds, {"image", "mask"})
        self.assertFalse(any(k.split("/hotdog-diffuse_in_bedroom_v2_rotated/")[-1].endswith(".exr")
                             and Path(k).stem in G.TEST for k in tr))
        for stem in G.TEST:
            with self.assertRaises(Exception):
                G._check(str(G.DATA_ROOT / "images" / f"{stem}.exr"), "test")
        nov = G._paths_for("novel")
        self.assertEqual(len(nov), 40)
        self.assertFalse(any(Path(k).stem in G.TRAIN for k in nov))
        for e in G.ENVS:
            r = G._paths_for("relight", e)
            self.assertEqual(len(r), 40)
            pref = str((G.REL_ROOT / f"hotdog-diffuse_in_{e}").resolve()).lower()
            self.assertTrue(all(str(k).lower().startswith(pref) for k in r))
            with self.assertRaises(Exception):
                G._paths_for("relight", "wrong_env")
        with self.assertRaises(Exception):
            G._paths_for("bad_mode")

    def test_schedule_pairing_and_steps(self):
        for s in (123, 2027, 3407):
            a = S15.schedule(s); b = S15.schedule(s)
            self.assertEqual(a, b)
            self.assertEqual(len(a), 320)
            self.assertTrue(all(len(r) == 6 and all(0 <= x < 180 for x in r) for r in a))
            self.assertEqual(S15.schedule_hash(s),
                             S15.schedule_hash(s))
        self.assertNotEqual(S15.schedule(123), S15.schedule(2027))
        # mapped camera stems are all training frames
        sched = S15.schedule(123)
        used = [C.TRAIN[i] for row in sched for i in row]
        self.assertFalse(set(used) & set(C.TEST))
        self.assertTrue(set(used) <= set(C.TRAIN))


class ExportConventions(unittest.TestCase):
    def _novel_export(self, arm):
        rows = []
        i = 0
        for f in S14.TEST:
            for seed in (0, 1000):
                rows.append({
                    "frame": f, "seed": seed,
                    "psnr": 30.0 + i * 0.01, "ssim": 0.95, "lpips": 0.05,
                    "fg_srgb_mae": 0.02, "fg_pixels": 1000 + i,
                    "nerf_queries": 4 if arm in S14.NEURAL else 0,
                    "gs_query_rays": 0 if arm in S14.NEURAL else 1234,
                    "sensor_index": i // 2, "group": 90 * (i // 10),
                    "rotation_ok": True,
                    "seed_sequence": list(range(seed, seed + 4)),
                    "dir_calls": 7 if arm in ("J", "SU") else 0,
                    "raw_psnr": 29.0,
                    "gt_exr_sha256": "a" * 64, "gt_mask_sha256": "b" * 64})
                i += 1
        return {
            "arm": arm, "step": 2319, "mode": "novel",
            "checkpoint_sha256": "1" * 64,
            "source_config_sha256": "2" * 64,
            "reloaded": True, "training_updates": 0, "eval_use_mask": True,
            "spp": 256, "spp_per_batch": 64, "filter": "box",
            "power_of_two": False, "primal_spp_mult": 1,
            "denoise": "optix_plain_no_gbuffer",
            "width": 512, "height": 512,
            "light_sha256": "3" * 64 if arm not in S14.NEURAL else None,
            "dir_key": "4" * 64 if arm in ("J", "SU") else None,
            "rows": rows,
            "timing": [{"frame": f, "seed": 0, "hot_total_s": 1.0 + k}
                       for k, f in enumerate(S14.TEST)],
        }

    def _ref(self, arm):
        return {"locks": {arm: {"checkpoint": "1" * 64, "config": "2" * 64,
                                "light": "3" * 64 if arm != "N" else None,
                                "direction": "4" * 64 if arm in ("J", "SU") else None}}}

    def test_score514_novel_schema_accepts_and_rejects(self):
        for arm in ("SU", "J", "N"):
            e = self._novel_export(arm)
            a, masks = S14.validate(e, arm, self._ref(arm), "novel")
            self.assertEqual(a.shape, (20, 2, 4))
            self.assertEqual(len(masks), 40)
            # tamper query count
            e2 = json.loads(json.dumps(e))
            e2["rows"][0]["nerf_queries"] = 3
            with self.assertRaises(Exception):
                S14.validate(e2, arm, self._ref(arm), "novel")
            # tamper group
            e2 = json.loads(json.dumps(e))
            e2["rows"][0]["group"] += 90
            with self.assertRaises(Exception):
                S14.validate(e2, arm, self._ref(arm), "novel")
            # missing row
            e2 = json.loads(json.dumps(e))
            e2["rows"].pop()
            with self.assertRaises(Exception):
                S14.validate(e2, arm, self._ref(arm), "novel")

    def test_score514_relight_schema(self):
        for arm in ("SU", "J", "N"):
            rows = []
            for i, f in enumerate(S14.REL):
                rows.append({
                    "frame": f, "seed": 0, "psnr": 31.0 + i * 0.01,
                    "ssim": 0.9, "lpips": 0.08, "fg_srgb_mae": 0.03,
                    "fg_pixels": 500 + i, "nerf_queries": 0,
                    "gs_query_rays": 0,
                    "gt_exr_sha256": "c" * 64, "gt_mask_sha256": "d" * 64})
            e = {"arm": arm, "step": 2319, "mode": "lythwood",
                 "checkpoint_sha256": "1" * 64,
                 "source_config_sha256": "2" * 64,
                 "reloaded": True, "training_updates": 0, "eval_use_mask": True,
                 "emitter": "lythwood", "effective_spp": 512,
                 "mock_zero_rotation": True, "pre_mult_mask": False,
                 "eval_mode": "all", "rows": rows}
            a, m = S14.validate(e, arm, self._ref(arm), "lythwood")
            self.assertEqual(a.shape, (20, 4))
            e2 = json.loads(json.dumps(e))
            e2["rows"][3]["gs_query_rays"] = 1
            with self.assertRaises(Exception):
                S14.validate(e2, arm, self._ref(arm), "lythwood")
            e2 = json.loads(json.dumps(e))
            e2["effective_spp"] = 256
            with self.assertRaises(Exception):
                S14.validate(e2, arm, self._ref(arm), "lythwood")

    def test_score515_credential_and_gt_rule(self):
        exp = self._novel_export("SU")
        row = exp
        cam = {"width": 512, "height": 512, "fx": 256.0, "fy": 256.0,
               "cx": 256.0, "cy": 256.0, "transforms_sha256": "e" * 64}
        cred = {
            "arm": "SU", "step": 2319, "mode": "novel",
            "source_config_sha256": exp["source_config_sha256"],
            "checkpoint_sha256": exp["checkpoint_sha256"],
            "guard": {"installed": True, "train_cache_disabled": True, "blocked": []},
            "torch_param_digest_before_eval": "same",
            "torch_param_digest_after_eval": "same",
            "process": {"rows": 40, "completed": True},
            "eval_dataset": dict(cam, cached_train_len=0,
                                 data_root=str(C.DATA),
                                 camera_pose_checks=[{"frame": f, "pose_max_abs_diff": 0.0}
                                                     for f in sorted({r["frame"] for r in row["rows"]})]),
        }
        data = {"transforms_sha256": "e" * 64,
                "relight": {"lythwood": {"transforms_sha256": "f" * 64,
                                         "xml_sha256": "1" * 64,
                                         "texture_sha256": "2" * 64}}}
        tup = S15.credential(cred, "novel", "SU", row, data)
        self.assertEqual(tup[6], "e" * 64)
        c2 = json.loads(json.dumps(cred)); c2["guard"]["blocked"] = [{"path": "x"}]
        with self.assertRaises(Exception):
            S15.credential(c2, "novel", "SU", row, data)
        c3 = json.loads(json.dumps(cred)); c3["eval_dataset"]["cached_train_len"] = 1
        with self.assertRaises(Exception):
            S15.credential(c3, "novel", "SU", row, data)
        # XML rows must carry actual gt hashes in revision516.exports
        e = self._novel_export("SU")
        self.assertTrue(all("gt_exr_sha256" in r and "gt_mask_sha256" in r
                            for r in e["rows"]))

    def test_revision516_validate_gs_schema(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            ph = "a" * 64
            light = {"plan_sha256": ph, "fit_seed": 42, "n_shell": 4604, "n_local": 4,
                     "J": "1" * 64, "SU": "2" * 64, "direction": "3" * 64,
                     "geometry": "4" * 64, "near_tensor": "5" * 64}
            C.dump(light, run / "lights516.json")
            lsha = C.sha256_file(run / "lights516.json")
            seeds = {}
            import hashlib
            def hh(tag):
                return hashlib.sha256(tag.encode()).hexdigest()
            for s in RV.SEEDS:
                locks = {}
                for a in ("J", "SU"):
                    locks[a] = {"checkpoint": hh(f"ckpt-{s}-{a}"),
                                "config": hh(f"cfg-{s}-{a}"),
                                "light": light[a], "direction": light["direction"]}
                seeds[str(s)] = {
                    "u0": hh(f"u0-{s}"),
                    "schedule_sha256": S15.schedule_hash(s),
                    "paired_steps_verified": True,
                    "updates": {"J": 320, "SU": 320}, "locks": locks}
            eps = {"plan_sha256": ph, "lights_sha256": lsha, "seeds": seeds}
            C.dump(eps, run / "endpoints516.json")
            gs, seen = RV.validate_gs(run, ph, S15)
            self.assertEqual(len(gs["seeds"]), 3)
            # duplicate checkpoint rejected
            bad = json.loads(json.dumps(eps))
            bad["seeds"]["2027"]["locks"]["J"]["checkpoint"] = \
                bad["seeds"]["123"]["locks"]["J"]["checkpoint"]
            C.dump(bad, run / "endpoints516.json")
            with self.assertRaises(Exception):
                RV.validate_gs(run, ph, S15)
            # Head direction key rejected in light locks
            badl = json.loads(json.dumps(light)); badl["direction"] = S15.DKEY
            C.dump(badl, run / "lights516.json")
            C.dump(eps, run / "endpoints516.json")
            eps["lights_sha256"] = C.sha256_file(run / "lights516.json")
            C.dump(eps, run / "endpoints516.json")
            with self.assertRaises(Exception):
                RV.validate_gs(run, ph, S15)

    def test_manifest_jsonify(self):
        o = {"a": np.float32(1.5), "b": np.int64(3), "c": np.array([1, 2])}
        j = C.jsonify(o)
        s = json.dumps(j, allow_nan=False)
        self.assertIn("1.5", s)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""§5.12 native sparse linear response on fixed J light (Head, host gs).

Builds 32 training frames x seeds (2001,3001), each four consecutive 64-spp
batches = 256 spp, raw linear un-denoised film output. Captures the materialised
pre-light transmittance T_pre before evaluate_light, the actual float64 query
coordinates entering ShellCuda.forward, post-fallback ids/valid/keep/fb, and
the film pixel counts per batch. Deposits shell linear response into sparse
float64 CSR matrices with Head_5_12.response512 (pick/hit_alpha/weights/assemble).

Only training frames, GS object, J light and frozen geometry are read. No NeRF
light, no internal-frame score, no sealed view is used.
"""
import argparse, contextlib, gc, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = r"D:/projPaperNew"
for _p in (ROOT, ROOT + "/Head_5_12", ROOT + "/experiments",
           ROOT + "/Head_5_9/Head_5_9", ROOT + "/tools"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")

from audit512 import TRAIN, need, dump  # noqa: E402
import response512 as R512  # noqa: E402

NS = R512.NS
N = R512.N
NB = 4
SPP_BATCH = 64
HW = 512 * 512
JKEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"
OUT = ROOT + "/results/head_shared_512"
LIGHT = ROOT + "/results/head_capacity_55/lights/A.pt"
J_PATH = ROOT + "/results/head_direction_59/lights/J.npz"
BLOCKS = OUT + "/blocks"


def sha_arr(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()


def mig(x, dtype=np.float32):
    import drjit as dr
    return np.asarray(dr.migrate(dr.detach(x), dr.AllocType.Host), dtype=dtype).reshape(-1).copy()


def mig2(v, dtype=np.float32):
    return np.stack([mig(v.x, dtype), mig(v.y, dtype)], 1)


def col3(c, dtype=np.float32):
    return np.stack([mig(c.x, dtype), mig(c.y, dtype), mig(c.z, dtype)], 1)


class Capture:
    """Hooks for response capture; batches driven by start_batch/finish_batch."""
    def __init__(self, env, qc, pipeline, scene, cfg, mode="build",
                 delta_variants=None, capture_valid=False):
        import mitsuba as mi
        import drjit as dr
        from integrators.reparam_split_light import ReparamSplitLightIntegrator
        self.mi, self.dr = mi, dr
        self.env, self.qc = env, qc
        self.pipeline, self.scene = pipeline, scene
        self.cfg = cfg
        self.orig_el = ReparamSplitLightIntegrator.evaluate_light
        self.orig_es = ReparamSplitLightIntegrator.eval_sample_two
        self.orig_fwd = qc.forward
        self.mode = mode
        self.delta_variants = delta_variants or {}
        self.capture_valid = bool(capture_valid)
        self.active = False
        self.S = {}
        self._install()

    def _install(self):
        cap = self
        cls = __import__("integrators.reparam_split_light",
                         fromlist=["ReparamSplitLightIntegrator"]).ReparamSplitLightIntegrator

        def eval_light(self, scene, var_dict):
            if cap.active:
                cap._on_eval_light(self, scene, var_dict)
            return cap.orig_el(self, scene, var_dict)

        def eval_two(self, sensor, block, _aovs, rgb, valid_ray, det, aovs_,
                     aperture_sample, ray, active=None):
            if active is None:
                active = cap.mi.Bool(True)
            it = cap.dr.zeros(cap.mi.Interaction3f)
            it.p = ray.o + ray.d
            ds, ray_weight = sensor.sample_direction(it, aperture_sample)
            ray_weight = cap.dr.select(ray_weight > 0.0,
                                       ray_weight / cap.dr.detach(ray_weight), 1.0)
            ray_weight = cap.dr.replace_grad(type(ray_weight)(1.0), ray_weight)
            position_sample = ds.uv
            rgb = ray_weight * rgb
            if cap.active:
                uv_a = mig2(ds.uv, np.float32)
                cap._on_eval_two(uv_a, ray_weight, rgb, valid_ray, det, aovs_,
                                 active, aperture_sample, ray)
            has_alpha = block.channel_count() == 5 + len(aovs_)
            aovs = [None] * 3
            aovs[0] = rgb.x
            aovs[1] = rgb.y
            aovs[2] = rgb.z
            if has_alpha:
                aovs.append(valid_ray)
            aovs.append(cap.dr.replace_grad(cap.mi.Float(1.0), det * ray_weight[0]))
            aovs = aovs + aovs_
            block.put(position_sample, aovs, active)
            return None

        def fwd(o, d, cfg):
            out, aux = cap.orig_fwd(o, d, cfg)
            if cap.active:
                cap._on_forward(o, d, out, aux, cfg)
            return out, aux

        cls.evaluate_light = eval_light
        cls.eval_sample_two = eval_two
        self.qc.forward = fwd

    def restore(self):
        cls = __import__("integrators.reparam_split_light",
                         fromlist=["ReparamSplitLightIntegrator"]).ReparamSplitLightIntegrator
        cls.evaluate_light = self.orig_el
        cls.eval_sample_two = self.orig_es
        try:
            del self.qc.forward
        except Exception:
            self.qc.forward = self.orig_fwd

    def start_batch(self, frame, seed, batch, selected_pix=None):
        self.S = {
            "frame": frame, "seed": int(seed), "batch": int(batch),
            "row0": 0, "n_forward_rows": 0, "selected_pix": selected_pix,
        }
        self.active = True

    def _on_eval_light(self, self_int, scene, var_dict):
        mi, dr = self.mi, self.dr
        t0 = time.perf_counter()
        S = self.S
        sensor = var_dict["sensor"]
        ray = var_dict["ray"]
        ap = var_dict["aperture_sample"]
        it = dr.zeros(mi.Interaction3f)
        it.p = ray.o + ray.d
        ds, rw = sensor.sample_direction(it, ap)
        uv = mig2(ds.uv, np.float32)
        n_all = int(dr.width(var_dict["p"]))
        # materialised pre-light T copy BEFORE orig evaluate_light mutates rgb
        T_pre = col3(var_dict["rgb"], np.float32)
        need(len(uv) == n_all and len(T_pre) == n_all,
             ("evaluate_light shapes", uv.shape, T_pre.shape, n_all))
        act = var_dict["active_s"]
        try:
            wn = int(dr.width(act))
        except Exception:
            wn = -1
        if wn == n_all:
            act_np = mig(act, np.bool_)
        elif wn in (-1, 0, 1):
            act_np = np.ones(n_all, np.bool_)
        else:
            raise RuntimeError(("active_s width", wn, n_all))
        if act_np.all():
            idx_full = None
            n_active = n_all
        elif act_np.any():
            idx_full = np.flatnonzero(act_np).astype(np.int64)
            n_active = len(idx_full)
        else:
            idx_full = np.empty(0, np.int64)
            n_active = 0
        us = np.floor(uv[:, 0]).astype(np.int64)
        vs = np.floor(uv[:, 1]).astype(np.int64)
        inr = (us >= 0) & (us < 512) & (vs >= 0) & (vs < 512)
        pix = np.clip(us, 0, 511) + np.clip(vs, 0, 511) * 512
        counts = np.bincount(pix[inr], minlength=HW).astype(np.int64)
        selected_pix = S.get("selected_pix")
        if selected_pix is not None:
            local_map = np.full(HW, -1, np.int32)
            local_map[selected_pix] = np.arange(len(selected_pix), dtype=np.int32)
            loc_full = np.full(n_all, -1, np.int32)
            loc_full[inr] = local_map[pix[inr]]
        else:
            loc_full = None
        valid_full = mig(var_dict["valid_ray"], np.bool_) if self.capture_valid else None
        if valid_full is not None:
            need(len(valid_full) == n_all, "valid_ray shape")
        S.update({
            "n_all": n_all, "n_active": n_active, "idx_full": idx_full,
            "uv": uv, "uv_sha16": sha_arr(uv)[:16], "counts": counts,
            "pix": pix, "inrange": inr, "T_pre": T_pre,
            "loc_full": loc_full, "valid_full": valid_full,
            "sel_o": [], "sel_d": [], "sel_ids": [], "sel_valid": [],
            "sel_local": [], "sel_T": [], "sel_full_rows": [],
            "aux_cks": {},
            "closure_delta": {k: np.zeros((HW, 3), np.float64)
                              for k in self.delta_variants},
        })
        S["t_eval_light"] = {"uv_T": time.perf_counter() - t0}

    def _on_eval_two(self, uv_a, ray_weight, rgb, valid_ray, det, aovs_, active,
                     aperture_sample, ray):
        S = self.S
        sha = sha_arr(uv_a)
        if not S.get("uv_checked"):
            S["uv_checked"] = True
            S["uv_match_first"] = bool(sha[:16] == S["uv_sha16"])
            S["uv_equal"] = bool(np.array_equal(uv_a, S["uv"])) if S["uv_match_first"] else False
        if self.capture_valid:
            S["valid_full_actual"] = mig(valid_ray, np.bool_)

    def _on_forward(self, o, d, out, aux, cfg):
        S = self.S
        row0 = S["row0"]
        n = int(o.shape[0])
        r1 = row0 + n
        idx_full = S["idx_full"]
        if idx_full is None:
            full_rows = np.arange(row0, r1, dtype=np.int64)
        else:
            full_rows = idx_full[row0:r1]
        if self.mode == "build":
            loc = S["loc_full"][full_rows]
            sel = np.flatnonzero(loc >= 0)
            if len(sel):
                sel_t = torch.from_numpy(sel.astype(np.int64)).to(o.device)
                oo = o[sel_t] if o.dtype == torch.float64 else o[sel_t].double()
                dd = d[sel_t] if d.dtype == torch.float64 else d[sel_t].double()
                ids = aux["ids"].detach()[sel_t].to(torch.int32)
                valid = aux["valid"].detach().bool()[sel_t]
                S["sel_o"].append(oo.detach())
                S["sel_d"].append(dd.detach())
                S["sel_ids"].append(ids)
                S["sel_valid"].append(valid)
                S["sel_local"].append(loc[sel].astype(np.int64))
                S["sel_T"].append(S["T_pre"][full_rows[sel]].astype(np.float64))
                S["sel_full_rows"].append(full_rows[sel])
        elif self.mode == "closure":
            self._closure_chunk(o, d, aux, full_rows, cfg)
        else:
            # hash-only path fingerprint (native light variants)
            valid = aux["valid"].detach().bool()
            keep = aux["keep"].detach().bool().reshape(-1)
            fb = aux["fb"].detach().bool().reshape(-1)
            ids = aux["ids"].detach()
            ck = S["aux_cks"]
            ck["n"] = ck.get("n", 0) + n
            for k, v in (("valid0", valid[:, 0]), ("valid1", valid[:, 1]),
                         ("keep", keep), ("fb", fb)):
                ck[k] = ck.get(k, 0) + int(v.sum().item())
            rw = torch.arange(1, n + 1, dtype=torch.int64, device=o.device)
            ck["ids_hash"] = (ck.get("ids_hash", 0) + int(
                ((ids.long() + 1) * rw[:, None]).sum().item())) & ((1 << 62) - 1)
            ck["od_hash"] = ck.get("od_hash", 0) + float(
                (o.double().abs().sum() + d.double().abs().sum()).item())
        S["row0"] = r1
        S["n_forward_rows"] += n

    def shell_weights_gpu(self, o, d, ids, valid, clamp, cutoff):
        """Shell-only weights matching response512.weights/kernel (float64)."""
        dev = o.device
        n = o.shape[0]
        a2 = (d * d).sum(1).clamp_min(1e-300)
        beta = torch.ones(n, dtype=torch.float64, device=dev)
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        outs = []
        bf = self.qc.bf
        for slot in (0, 1):
            gid = ids[:, slot].long()
            ok = valid[:, slot].bool() & (gid >= 0) & (gid < N) & alive
            safe = torch.where(ok, gid, torch.zeros_like(gid))
            cen = bf.centers[safe]
            sig = bf.sigma2[safe]
            op = bf.opac[safe]
            v = o - cen
            b = (v * d).sum(1)
            tp = -b / a2
            p = v + tp[:, None] * d
            dens = torch.exp(-0.5 * (p * p).sum(1) / sig)
            alpha = torch.minimum(op * dens,
                                  torch.as_tensor(float(clamp), dtype=torch.float64, device=dev))
            alpha = torch.where(ok, alpha, torch.zeros_like(alpha))
            w = beta * alpha
            ws = torch.where(ok & (gid < NS), w, torch.zeros_like(w))
            outs.append(ws)
            beta = beta * torch.where(ok, 1.0 - alpha, torch.ones_like(alpha))
            alive = alive & ~(ok & (beta <= cutoff))
        return outs[0], outs[1]

    def _closure_chunk(self, o, d, aux, full_rows, cfg):
        S = self.S
        qc = self.qc
        clamp = float(cfg.alpha_clamp)
        cutoff = float(cfg.transmittance_cutoff)
        o64 = o if o.dtype == torch.float64 else o.double()
        d64 = d if d.dtype == torch.float64 else d.double()
        ids = aux["ids"].detach()
        valid = aux["valid"].detach().bool()
        keep = aux["keep"].detach().bool().reshape(-1)
        fb = aux["fb"].detach().bool().reshape(-1)
        w0, w1 = self.shell_weights_gpu(o64, d64, ids, valid, clamp, cutoff)
        ck = S["aux_cks"]
        n = int(o.shape[0])
        ck["n"] = ck.get("n", 0) + n
        for k, v in (("valid0", valid[:, 0]), ("valid1", valid[:, 1]),
                     ("keep", keep), ("fb", fb)):
            ck[k] = ck.get(k, 0) + int(v.sum().item())
        rw = torch.arange(1, n + 1, dtype=torch.int64, device=o.device)
        ck["ids_hash"] = (ck.get("ids_hash", 0) + int(
            ((ids.long() + 1) * rw[:, None]).sum().item())) & ((1 << 62) - 1)
        ck["od_hash"] = ck.get("od_hash", 0) + float(
            (o64.abs().sum() + d64.abs().sum()).item())
        inr = S["inrange"][full_rows]
        sel = np.flatnonzero(inr)
        if len(sel) == 0:
            return
        pix_sel = S["pix"][full_rows[sel]].astype(np.int64)
        cnt = S["counts"][pix_sel].astype(np.float64)
        good = cnt > 0
        if not good.all():
            sel = sel[good]
            pix_sel = pix_sel[good]
            cnt = cnt[good]
        if len(sel) == 0:
            return
        sel_t = torch.from_numpy(sel.astype(np.int64)).to(o.device)
        rows_good = full_rows[sel]
        T = torch.from_numpy(S["T_pre"][rows_good].astype(np.float64)).to(o.device)
        ids_sel = ids[sel_t]
        w0s = w0[sel_t]
        w1s = w1[sel_t]
        id0 = ids_sel[:, 0].long()
        id1 = ids_sel[:, 1].long()
        v0 = valid[sel_t, 0]
        v1 = valid[sel_t, 1]
        pix_t = torch.from_numpy(pix_sel).to(o.device)
        factor = 1.0 / (torch.from_numpy(cnt).to(o.device) * NB)
        for name, de in self.delta_variants.items():
            de = de.to(o.device) if torch.is_tensor(de) else torch.as_tensor(de, dtype=torch.float64, device=o.device)
            z0 = torch.where(v0[:, None] & (id0 < NS)[:, None],
                             de[id0.clamp(0, N - 1)],
                             torch.zeros((len(id0), 3), dtype=torch.float64, device=o.device))
            z1 = torch.where(v1[:, None] & (id1 < NS)[:, None],
                             de[id1.clamp(0, N - 1)],
                             torch.zeros((len(id1), 3), dtype=torch.float64, device=o.device))
            dL = T * (w0s[:, None] * z0 + w1s[:, None] * z1)
            wfac = (dL * factor[:, None]).float()
            acc = torch.zeros((HW, 3), dtype=torch.float32, device=o.device)
            for c in range(3):
                acc[:, c].scatter_add_(0, pix_t, wfac[:, c])
            S["closure_delta"][name] += acc.cpu().numpy().astype(np.float64)

    def finish_batch(self):
        S = self.S
        self.active = False
        need(S["row0"] == S["n_active"],
             ("forward rows", S["row0"], S["n_active"]))
        if self.mode == "build":
            out = {"row0": S["row0"], "n_all": S["n_all"], "n_active": S["n_active"],
                   "uv_match_first": S.get("uv_match_first"),
                   "uv_equal": S.get("uv_equal"),
                   "counts": S["counts"],
                   "n_sel_samples": sum(len(x) for x in S["sel_local"]),
                   "t": S.get("t_eval_light")}
            if out["n_sel_samples"]:
                from scipy import sparse as sp
                o = torch.cat(S["sel_o"], 0)
                d = torch.cat(S["sel_d"], 0)
                ids = torch.cat(S["sel_ids"], 0)
                valid = torch.cat(S["sel_valid"], 0)
                ids_np, valid_np, alpha = R512.hit_alpha(
                    self.qc, o, d, {"ids": ids, "valid": valid}, self.cfg)
                w = R512.weights(ids_np, valid_np, alpha,
                                 float(self.cfg.transmittance_cutoff))
                local = np.concatenate(S["sel_local"], 0)
                T = np.concatenate(S["sel_T"], 0)
                selected_pix = S["selected_pix"]
                nrow = len(selected_pix)
                counts = S["counts"]
                M = [sp.csr_matrix((nrow, NS), dtype=float) for _ in range(3)]
                CH = 131072
                for st in range(0, len(local), CH):
                    en = min(st + CH, len(local))
                    lc = local[st:en]
                    z = counts[selected_pix[lc]]
                    piece = R512.assemble(nrow, lc, ids_np[st:en], w[st:en],
                                          T[st:en], z, nb=NB)
                    for c in range(3):
                        M[c] = M[c] + piece[c]
                out.update({
                    "M": M, "ids": ids_np, "valid": valid_np, "w": w,
                    "alpha": alpha, "local": local,
                    "sel_full_rows": np.concatenate(S["sel_full_rows"], 0),
                })
            else:
                out["M"] = None
            return out
        if self.mode == "hash":
            return {"n_all": S["n_all"], "n_active": S["n_active"],
                    "uv_match_first": S.get("uv_match_first"),
                    "uv_equal": S.get("uv_equal"),
                    "aux_cks": S["aux_cks"], "counts": S["counts"]}
        out = {"n_all": S["n_all"], "n_active": S["n_active"],
               "uv_match_first": S.get("uv_match_first"),
               "uv_equal": S.get("uv_equal"),
               "counts": S["counts"], "aux_cks": S["aux_cks"],
               "delta": S["closure_delta"], "inrange": S["inrange"],
               "pix": S["pix"], "valid_full": S.get("valid_full")}
        if self.capture_valid and S.get("valid_full_actual") is not None:
            out["valid_full"] = S["valid_full_actual"]
            vf = S["valid_full_actual"]
            inr = S["inrange"]
            pix = S["pix"]
            obj = vf & inr
            cam = (~vf) & inr
            out["cnt_obj_batch"] = np.bincount(pix[obj], minlength=HW).astype(np.int64)
            out["cnt_cam_batch"] = np.bincount(pix[cam], minlength=HW).astype(np.int64)
        return out


def read_exr_gt(HL, frame):
    import cv2
    exr = os.path.join(HL.DATA, "images", frame + ".exr")
    a = cv2.imread(exr, cv2.IMREAD_UNCHANGED)
    need(a is not None and a.shape[:2] == (512, 512),
         ("EXR", exr, None if a is None else a.shape))
    return a[..., :3][..., ::-1].astype(np.float64)


def read_mask(HL, frame):
    import cv2
    p = os.path.join(HL.DATA, "masks", frame + ".png")
    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    need(m is not None, ("mask", p))
    if m.shape != (512, 512):
        m = cv2.resize(m, (512, 512), interpolation=cv2.INTER_AREA)
    return m > 127


def setup_gs():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import head_light59 as HL
    import head_dir59 as D59
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq
    d = HL.setup_host("gs", LIGHT, attach_nerf=False)
    env = d["env"]
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    info = D59.install_dir(env, J_PATH)
    need(info["key"] == JKEY and info["kind"] == "J", ("J direction", info))
    shell_g = qc.shell_global.detach().cpu().numpy().astype(np.int64)
    near_g = qc.near_global.detach().cpu().numpy().astype(np.int64)
    need(np.array_equal(shell_g, np.arange(NS)), "shell_global order")
    need(np.array_equal(near_g, np.arange(NS, N)), "near_global order")
    e_all, _ = HL.light_e0(LIGHT)
    e_all = np.asarray(e_all, np.float64)
    e0 = e_all[:NS].astype(np.float64)
    e_s = qc.e_s.detach().cpu().numpy().astype(np.float64)
    bf = qc.bf
    bfe = bf.e.detach().cpu().numpy().astype(np.float64)
    need(e_s.shape == (NS, 3) and np.abs(e_s - e0[shell_g]).max() <= 1e-12,
         ("qc.e_s vs e0", float(np.abs(e_s - e0).max())))
    need(bfe.shape[0] == N and np.abs(bfe[:NS] - e0).max() <= 1e-12,
         ("bf.e vs e0", float(np.abs(bfe[:NS] - e0).max())))
    return d, HL, qc, e0, info, {
        "shell_global_identity": True, "near_global_identity": True,
        "e_s_maxabs": float(np.abs(e_s - e0).max()),
        "bfe_shell_maxabs": float(np.abs(bfe[:NS] - e0).max()),
        "dir_key": info["key"], "dir_file_sha": info["file_sha256"],
    }


def matrix_hash(a):
    a = a.tocsr()
    a.sum_duplicates(); a.eliminate_zeros(); a.sort_indices()
    return ({"indptr": sha_arr(a.indptr.astype(np.int64)),
             "indices": sha_arr(a.indices.astype(np.int64)),
             "data": sha_arr(a.data.astype(np.float64)),
             "nnz": int(a.nnz)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="")
    ap.add_argument("--seeds", default="2001,3001")
    ap.add_argument("--outdir", default=BLOCKS)
    ap.add_argument("--meta-out", default=OUT + "/blocks512.json")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    frames = [s.strip() for s in args.frames.split(",") if s.strip()] or list(TRAIN)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for f in frames:
        need(f in TRAIN, ("not a training frame", f))
    for s in seeds:
        need(s in (2001, 3001), ("response seed", s))
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    d, HL, qc, e0, info, layout = setup_gs()
    pipeline, scene, dm, rot, env = (d["pipeline"], d["scene"], d["dm"],
                                     d["rot"], d["env"])
    need(int(d["step"]) == 2319, "host step")
    np.save(outdir / "e0.npy", e0, allow_pickle=False)
    import mitsuba as mi
    import drjit as dr
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    sensor_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device),
        dm.train_dataparser_outputs.dataparser_scale,
        dm.train_camera_optimizer, filter_type="box")
    stem2j, files = HL.frame_index_map(dm)
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))])
            for j in range(len(files))]
    qcfg = env.gs_cfg
    meta = {"host": "gs", "step": int(d["step"]), "light_sha256": HL.LIGHT_SHA,
            "j_key": JKEY, "e0_sha256": sha_arr(e0), "layout": layout,
            "frames": {}, "seeds": seeds, "nb": NB, "spp_batch": SPP_BATCH,
            "cols": NS, "float64_csr": True,
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    cap = Capture(env, qc, pipeline, scene, qcfg, mode="build")
    try:
        for frame in frames:
            j = stem2j[frame]
            idx_img = int(dm.cached_train[j].get("image_idx", j))
            fg = read_mask(HL, frame)
            gt = read_exr_gt(HL, frame)
            batch_tr = dm.cached_train[j]["image"].float().numpy()[..., :3].astype(np.float64)
            gt_diff = float(np.abs(gt - batch_tr).max())
            need(gt_diff == 0.0, ("EXR training scale mismatch", frame, gt_diff))
            pix, grp = R512.pick(frame, fg)
            need(len(np.unique(pix)) == len(pix), "pick unique")
            frame_rec = {"group": rots[j], "n_pixels": int(len(pix)),
                         "layer_counts": np.bincount(grp, minlength=4).tolist(),
                         "seeds": {str(s): {} for s in seeds}}
            for seed in seeds:
                out_npz = outdir / f"{frame}_{seed}.npz"
                if args.skip_existing and out_npz.exists():
                    print(f"[build512] skip existing {out_npz}", flush=True)
                    continue
                t0 = time.perf_counter()
                sensor = sensor_gen(j)
                rot.apply_sdf_scene(scene, idx_img)
                rot.apply_mi_sensor(sensor, idx_img)
                raw_sum = np.zeros((512, 512, 3), np.float64)
                M = None
                batch_recs = []
                layer_samples = np.zeros(4, np.int64)
                for b in range(NB):
                    cap.start_batch(frame, seed, b, selected_pix=pix)
                    ctxmgr = dr.suspend_grad() if b < NB - 1 else contextlib.nullcontext()
                    with ctxmgr:
                        raw = mi.render(scene, sensor=sensor, params=pipeline.params,
                                        spp=SPP_BATCH, spp_grad=SPP_BATCH,
                                        seed=seed + b, seed_grad=seed + NB + b)
                    torch.cuda.synchronize()
                    out_b = cap.finish_batch()
                    raw_np = np.asarray(raw, dtype=np.float64)[..., :3]
                    need(raw_np.shape == (512, 512, 3), ("raw shape", raw_np.shape))
                    raw_sum += raw_np
                    need(out_b["uv_equal"],
                         ("actual film uv mismatch", frame, seed, b,
                          out_b.get("uv_match_first")))
                    if M is None:
                        M = out_b["M"]
                    elif out_b["M"] is not None:
                        for c in range(3):
                            M[c] = M[c] + out_b["M"][c]
                    if out_b["n_sel_samples"]:
                        loc = out_b["local"]
                        layer_samples += np.bincount(grp[loc], minlength=4)
                    batch_recs.append({
                        "batch": b, "n_all": out_b["n_all"],
                        "n_active": out_b["n_active"],
                        "n_sel_samples": out_b["n_sel_samples"],
                        "uv_equal": bool(out_b["uv_equal"]),
                        "t": out_b.get("t"), "raw_mean": float(raw_np.mean())})
                    print(f"[build512] {frame} {seed} b{b} sel={out_b['n_sel_samples']} "
                          f"raw_mean={raw_np.mean():.5f} uv={out_b['uv_equal']} "
                          f"wall={time.perf_counter()-t0:.1f}s", flush=True)
                    del raw, raw_np
                    gc.collect()
                    torch.cuda.empty_cache()
                need(M is not None, "no batches")
                j_raw = raw_sum / float(NB)
                for c in range(3):
                    M[c] = M[c].tocsr()
                    M[c].sum_duplicates()
                    M[c].eliminate_zeros()
                    M[c].sort_indices()
                row_nnz = np.asarray(M[0].getnnz(axis=1)).ravel() + \
                    np.asarray(M[1].getnnz(axis=1)).ravel() + \
                    np.asarray(M[2].getnnz(axis=1)).ravel()
                zero_px = row_nnz == 0
                layer_recs = {}
                for gl in range(4):
                    pm = grp == gl
                    layer_recs[str(gl)] = {
                        "n_pixels": int(pm.sum()),
                        "zero_response_pixels": int((zero_px & pm).sum()),
                        "zero_response_frac": (float((zero_px & pm).mean())
                                               if pm.any() else None),
                    }
                R512.save_block(outdir, frame, seed, fg, j_raw, gt, M)
                with np.load(out_npz, allow_pickle=False) as zz:
                    need(np.array_equal(zz["pix"], pix) and
                         np.array_equal(zz["group"], grp), "saved pick mismatch")
                    j_sel = j_raw.reshape(-1, 3)[pix]
                    gt_sel = gt.reshape(-1, 3)[pix]
                    need(np.array_equal(zz["J"], j_sel) and
                         np.array_equal(zz["gt"], gt_sel), "saved array mismatch")
                mhashes = [matrix_hash(M[c]) for c in range(3)]
                e0_contrib = np.zeros((len(pix), 3))
                for c in range(3):
                    e0_contrib[:, c] = M[c] @ e0[:, c]
                trans_rec = {}
                for gl in range(4):
                    pm = grp == gl
                    trans_rec[str(gl)] = {
                        "n_pixels": int(pm.sum()),
                        "sum_M_e0_rgb": e0_contrib[pm].sum(0).tolist(),
                        "sum_M_e0_absY": float((np.abs(e0_contrib[pm]) @ HL.Y).sum()),
                        "sum_M_e0_signedY": float((e0_contrib[pm] @ HL.Y).sum()),
                    }
                seed_rec = {
                    "n_samples": int(layer_samples.sum()),
                    "layer_samples": layer_samples.tolist(),
                    "n_pixels": int(len(pix)),
                    "layer_zero_response": layer_recs,
                    "M_nnz": [int(M[c].nnz) for c in range(3)],
                    "M_nonzero_cols": [int(np.unique(M[c].indices).size) for c in range(3)],
                    "M_sha": mhashes,
                    "j_raw_sha256": sha_arr(j_raw.astype(np.float32)),
                    "gt_sha256": sha_arr(gt.astype(np.float32)),
                    "gt_vs_training_maxabs": gt_diff,
                    "real_transport": trans_rec,
                    "total_M_e0_rgb": e0_contrib.sum(0).tolist(),
                    "batches": batch_recs,
                    "wall_s": float(time.perf_counter() - t0),
                }
                frame_rec["seeds"][str(seed)] = seed_rec
                meta["frames"][frame] = frame_rec
                dump(args.meta_out, meta)
                print(f"[build512] DONE {frame} {seed} nsel={layer_samples.sum()} "
                      f"nnz={seed_rec['M_nnz']} wall={seed_rec['wall_s']:.1f}s",
                      flush=True)
                del M, j_raw, raw_sum, e0_contrib
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        cap.restore()
    meta["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    dump(args.meta_out, meta)
    print("[build512] ALL DONE", args.meta_out, flush=True)


if __name__ == "__main__":
    main()

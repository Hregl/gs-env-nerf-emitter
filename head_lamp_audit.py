#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Head 近灯合成深度诊断，基于 Hregl/gs-env-nerf-emitter @ 26dcc1b3d520ab385133dc714b172b01d354e447。

直接运行 python head_lamp_audit.py 即可复现合成探针，只依赖 NumPy。
在项目根目录可加 --repo . 读取该版本的原始 JSON，也可指定
--camera results/head_lamp_learn_65/camera_obs.npz 读取 §4.65 训练相机观测。
可选 --figure lamp.png 绘图（Matplotlib），相机四折重拟合需要 SciPy。

仅检查固定椭圆内的 13 个近灯高斯。中心探针既不是场景采样，也不是材质、
物体光照或 PSNR 的测量。相机四折只验证固定几何下的亮度拟合，几何本身
来自全部训练图像。脚本不使用测试集，不读取模型，不修改项目。
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

# 从 split180.json、ellipse_light/fit.json 和 head_row_69/fit.json 摘取。
# e_rows 是 §4.69 修改前的原始线性亮度，按 4605 至 4617 行排列。
SNAPSHOT = {
    "boundary_center": [
        -0.5291722478176436,
        0.04549098682058346,
        0.5397215379589693
    ],
    "boundary_u": [
        -0.6988295025281885,
        0.0600757953963979,
        0.7127609874310564
    ],
    "depth": 0.7572265422441842,
    "theta_deg": 1.9941049333004446,
    "a": 0.03742697688100237,
    "b": 0.014512814948077263,
    "phi": 1.641497627502477,
    "e_rows": [
        0,
        0,
        157.94036604614257,
        0,
        0,
        2004.996834423828,
        2147.0807369140625,
        0,
        1482.1664932861327,
        2047.5136885498046,
        0,
        0,
        0
    ]
}
DEPTHS = (2, 4, 8, 13)


def read_parameters(repo):
    if repo is None:
        return SNAPSHOT
    def read(name):
        return json.loads((repo / "results" / name).read_text(encoding="utf-8"))
    geo = read("head_build_180/split180.json")
    fit = read("head_build_180/ellipse_light/fit.json")
    rows = read("head_row_69/fit.json")
    if (fit["n_shell"], fit["n_local"], rows["near_rows"]) != (4605, 13, [4605, 4618]):
        raise ValueError("归档与 Head §4.49 的 13 个近灯高斯不匹配")
    return dict(geo, a=fit["a"], b=fit["b"], phi=fit["phi"], e_rows=rows["e_rows"])


class Lamp:
    def __init__(self, meta):
        # 与 experiments/head_build180_light.py 的六角网格顺序相同。
        self.cen = np.asarray(meta["boundary_center"], dtype=float)
        self.u = np.asarray(meta["boundary_u"], dtype=float)
        self.u /= np.linalg.norm(self.u)
        self.a, self.b = meta["a"], meta["b"]
        h = meta["depth"]
        phi = meta["phi"]
        tmp = [0, 0, 1] if abs(self.u[2]) < 0.9 else [1, 0, 0]
        t = np.cross(self.u, tmp)
        t /= np.linalg.norm(t)
        b = np.cross(self.u, t)
        self.fx = math.cos(phi)*t + math.sin(phi)*b
        self.fy = -math.sin(phi)*t + math.cos(phi)*b
        # 用整数格条件包含恰好落在圆周的六个点，避免浮点边界差异。
        ij = [(2*i + (j % 2), j) for i in range(-3, 4) for j in range(-3, 4)
              if (2*i + (j % 2))**2 + 3*j*j <= 12]
        x, y = np.array(ij, dtype=float).T
        x *= math.atan(self.a/h) / math.sqrt(12)
        y *= math.atan(self.b/h) / 2
        d = self.u + x[:, None]*self.fx + y[:, None]*self.fy
        c = h*d/np.linalg.norm(d, axis=1, keepdims=True)
        self.offset = c.astype(np.float32).astype(float) - self.cen
        self.sigma = float(np.float32(h*math.tan(math.radians(meta["theta_deg"])/3)))
        self.emit = np.array(meta["e_rows"], dtype=float)
        if self.emit.shape != (len(ij),) or len(ij) != 13 or np.any(self.emit < 0):
            raise ValueError("需要 13 个非负的近灯亮度值")

    def plane(self, x, y):
        return (self.a*x[:, None])*self.fx + (self.b*y[:, None])*self.fy

    def query(self, plane, directions):
        """沿穿过椭圆的射线合成。入射起点在近灯支撑体之前。
        把灯平面当作 t=0，负的进入距离是合法的。只计算相对次序。
        返回按命中顺序排列的全局近灯行号（从 0 起）、权重、有效命中。
        """
        d = directions / np.linalg.norm(directions, axis=1, keepdims=True)
        delta = self.offset[None, :, :] - plane[:, None, :]
        t_peak = np.einsum("nki,ni->nk", delta, d)
        rr = np.einsum("nki,nki->nk", delta, delta) - t_peak*t_peak
        rr = np.maximum(rr, 0.)
        disc = (3*self.sigma)**2 - rr
        t = np.where(disc > 0, t_peak - np.sqrt(np.maximum(0., disc)), np.inf)
        order = np.argsort(t, axis=1, kind="stable")
        hit = np.take_along_axis(disc > 0, order, axis=1)
        rr = np.take_along_axis(rr, order, axis=1)
        alpha = np.where(hit, float(np.float32(0.95))*np.exp(-0.5*rr/self.sigma**2), 0.)
        trans = np.ones_like(alpha)
        trans[:, 1:] = np.cumprod(1. - alpha[:, :-1], axis=1)
        weights = np.where(trans > 0.01, alpha*trans, 0.)
        return order, weights, hit

    def probe(self, x, y):
        p = self.plane(x, y)
        order, weights, hit = self.query(p, p + self.cen)
        cumulative = np.cumsum(self.emit[order] * weights, axis=1)
        return cumulative[:, np.array(DEPTHS)-1], hit.sum(1)


def probe(lamp, n):
    # 黄金角等面积采样。固定 GL 原点，探针数量不代表训练射线分布。
    i = np.arange(n, dtype=float) + 0.5
    r = np.sqrt(i/n)
    phi = math.pi*(math.sqrt(5)-1)*i
    x, y = r*np.cos(phi), r*np.sin(phi)
    val = np.empty((n, len(DEPTHS)))
    hits = np.empty(n, dtype=int)
    for start in range(0, n, 16384):
        sl = slice(start, start+16384)
        val[sl], hits[sl] = lamp.probe(x[sl], y[sl])
    if hits.min() < 2:
        raise ValueError("有射线不足两个近灯命中，需加入远场后再比较")
    print(f"合成探针  N={n:,}  最少命中 {hits.min()} 个近灯高斯")
    print("合成上限    零亮度条数    零亮度比例    平均线性亮度")
    for k, v in zip(DEPTHS, val.T):
        print(f"{k:>5}       {(v==0).sum():>7,}        {(v==0).mean():>7.3%}      {v.mean():>8.3f}")
    restored = (val[:, 0] == 0) & (val[:, -1] > 0)
    print(f"前两个命中均无发光、继续合成后有贡献的探针  {restored.sum():,}/{n:,}")
    print(f"近灯上限 2 → 13，平均亮度变化  {val[:, -1].mean()/val[:, 0].mean()-1:+.2%}")
    return val


def camera_check(lamp, path):
    """检查 §4.65 原始相机射线，绝不删掉 GS 为零的样本。"""
    with np.load(path, allow_pickle=False) as z:
        x, y, ct, ph, obs, cached, group = (np.asarray(z[k], float) for k in
            ("X", "Y", "cos_theta", "phi", "obs", "gs", "group"))
    data = (x, y, ct, ph, obs, cached, group)
    if not len(x) or any(v.shape != (len(x),) or not np.isfinite(v).all() for v in data):
        raise ValueError("相机观测形状或数值无效")
    if np.any(x*x + y*y > 1.00001) or np.any(ct <= 0) or np.any(ct > 1.00001):
        raise ValueError("输入应为 §4.65 正向穿过椭圆的样本")
    # head_lamp_obs_65.py 保存 phi=atan2(-d·fy, -d·fx)，cos_theta=d·u。
    st = np.sqrt(np.maximum(0., 1.-ct*ct))
    d = (ct[:, None]*lamp.u - (st*np.cos(ph))[:, None]*lamp.fx
         - (st*np.sin(ph))[:, None]*lamp.fy)
    order, weights, hit = lamp.query(lamp.plane(x, y), d)
    base = np.sum(weights[:, :2]*lamp.emit[order[:, :2]], axis=1)
    err = np.abs(base-cached)
    rel_l1 = err.sum()/max(np.abs(cached).sum(), 1e-12)
    mismatch = np.mean(~np.isclose(base, cached, rtol=1e-3, atol=1e-3))
    print(f"相机 {len(x):,} 条    与缓存深度 2 的相对 L1 {rel_l1:.3%}    不一致 {mismatch:.3%}")
    # 诊断保护条件。几何版本、索引过滤、浮点次序或边界不一致时先查原始管线。
    if rel_l1 > .01 or mismatch > .01 or np.any(hit.sum(1) < 2):
        raise RuntimeError("离线复算和缓存未对齐，停止推断。请核对光源版本、索引和坐标。")
    zero = base == 0
    core = obs > 20.0
    print(f"双零命中 {zero.sum():,} 条，其中观测亮度 >20 的有 {(zero & core).sum():,} 条")
    print(f"双零命中占灯面相机观测总亮度 {(obs[zero].sum()/max(obs.sum(),1e-12)):.3%}")
    print(f"双零命中占原 GS 灯面相机平方误差 {(((obs-cached)[zero]**2).sum()/max(((obs-cached)**2).sum(),1e-12)):.3%}")
    from scipy.optimize import nnls
    groups = np.unique(group)
    if len(groups) != 4:
        raise ValueError("四折检查需要四个旋转组")
    print("固定几何，按旋转组留一折。各深度都从零拟合全部 13 个非负亮度。")
    print("仅比较相机椭圆内的线性 RMSE，不含 LP 约束，不等同于前景渲染。")
    for k in DEPTHS:
        mat = np.zeros_like(weights)
        np.put_along_axis(mat, order[:, :k], weights[:, :k], axis=1)
        pred = np.zeros_like(obs)
        rms = []
        for g in groups:
            test = group == g
            coef, _ = nnls(mat[~test], obs[~test])
            pred[test] = mat[test] @ coef
            rms.append(f"{g:g}° {np.mean((pred[test]-obs[test])**2)**.5:.3f}")
        print(f"上限 {k:>2}    汇总 {np.mean((pred-obs)**2)**.5:.3f}    " + "    ".join(rms))


def main():
    ap = argparse.ArgumentParser(description="Head 近灯高斯合成诊断")
    ap.add_argument("--repo", type=Path, help="归档项目根目录，默认直接使用内置快照")
    ap.add_argument("--camera", type=Path, help="可选，§4.65 的 camera_obs.npz")
    ap.add_argument("--figure", type=Path, help="可选，生成 PNG 诊断图")
    ap.add_argument("--n", type=int, default=100000, help="等面积探针数量，默认 100000")
    args = ap.parse_args()
    if args.n < 100:
        ap.error("建议至少 100 个探针")
    lamp = Lamp(read_parameters(args.repo))
    val = probe(lamp, args.n)
    if args.figure:
        if args.figure.suffix.lower() != ".png" or args.figure.exists():
            ap.error("--figure 应指定尚未存在的 PNG 文件")
        draw(lamp, val, args.figure)
    if args.camera:
        camera_check(lamp, args.camera)


def draw(lamp, val, path):
    """灯面诊断图。二值区域由逐点求交和合成结果直接生成。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Ellipse, Rectangle
    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next((n for n in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei",
                             "PingFang SC", "SimHei", "WenQuanYi Zen Hei") if n in names), None)
    if font:
        plt.rcParams["font.family"] = font
    def tr(zh, en):
        return zh if font else en
    dark, grey, blank, lit = "#112B45", "#455D73", "#FFFFFF", "#71D5C2"
    fig = plt.figure(figsize=(13.4, 4.55), facecolor=blank)
    label = fig.text
    label(.035, .87, tr("Head 近灯  |  哪些方向算出的亮度为零？", "Head lamp  |  Which directions return zero?"),
          color=dark, fontsize=22, weight="bold")
    label(.036, .776, tr("固定灯面几何与发光参数，仅改变每条射线最多合成的近灯高斯数量。",
                          "Fixed geometry and emission. Only the near-lamp hit limit changes."),
          fontsize=13, color=grey)
    for x0, color, txt in ((.725,dark,tr("亮度为零","Zero")), (.84,lit,tr("亮度大于零","Positive"))):
        fig.add_artist(Rectangle((x0, .876), .016, .042, transform=fig.transFigure, fc=color))
        label(x0+.022, .878, txt, fontsize=13, color=dark)
    nx = 800
    ny = round(nx*lamp.b/lamp.a)
    xx, yy = np.meshgrid((np.arange(nx)+.5)*2/nx-1, (np.arange(ny)+.5)*2/ny-1)
    mask = xx*xx+yy*yy < 1.
    x, y = xx[mask], yy[mask]
    light = np.empty((x.size, len(DEPTHS)))
    for start in range(0, len(x), 16384):
        sl = slice(start, start + 16384)
        light[sl], _ = lamp.probe(x[sl], y[sl])
    for j, k in enumerate((2, 4, 13)):
        idx = DEPTHS.index(k)
        cx = .185 + .315*j
        ax = fig.add_axes([cx-.14,.316,.28,.35])
        ax.set(xlim=(-lamp.a,lamp.a), ylim=(-lamp.b,lamp.b), aspect="equal")
        ax.axis("off")
        image = np.ones(mask.shape+(3,))
        image[mask] = np.where((light[:,idx] == 0)[:,None],
                               matplotlib.colors.to_rgb(dark), matplotlib.colors.to_rgb(lit))
        im = ax.imshow(image, extent=(-lamp.a,lamp.a,-lamp.b,lamp.b), origin="lower", interpolation="nearest")
        im.set_clip_path(Ellipse((0.,0.), 2*lamp.a, 2*lamp.b, transform=ax.transData))
        label(cx, .685, tr(f"最多 {k} 层", f"Up to {k} hits"), color=dark, fontsize=15, ha="center")
        label(cx, .212, f"{(val[:,idx]==0).mean():.2%}", fontsize=21, color=dark, weight="bold", ha="center")
    fig.add_artist(Rectangle((.035, .155), .93, .002, transform=fig.transFigure, fc="#DDE5ED"))
    label(.036, .059, tr(f"数字为零亮度比例。由场景原点向椭圆内等面积采样 {len(val):,} 次，未计入远场、物体遮挡或材质响应。",
                        f"Zero fraction from {len(val):,} equal-area samples viewed from the origin. No shell, object occlusion or BSDF."),
          fontsize=12, color=grey)
    fig.savefig(path, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()


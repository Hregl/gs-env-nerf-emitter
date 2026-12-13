"""Head 5.4 | Reproducible near-lamp calculation. Python 3.9+, NumPy.
Run from this directory: python head54_pilot.py --out pilot54.json
Optional: --repo D:/projPaperNew   (local public metadata cross-check)
Optional: --figure pilot54.png     (Matplotlib and a Chinese font)
No checkpoint, renderer, trained model or test images are read. No downloads.
Numerical inputs follow Hregl/gs-env-nerf-emitter commit 4b62553. Only luminance
is available per Gaussian. This is a synthetic geometric test with fixed alpha.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

REV = "4b6255378e0069544c038aad572f4db84341a6d3"
# Numerical metadata from results/head_build_180/{split180,ellipse/geometry}.json
C = np.array([-0.5291722478176436, 0.04549098682058346, 0.5397215379589693])
U = np.array([-0.6988295025281885, 0.0600757953963979, 0.7127609874310564])
DEPTH = 0.7572265422441842
A, B, PHI = 0.03742697688100237, 0.014512814948077263, 1.641497627502477
TH = math.radians(1.9941049333004446)
SIG = float(np.float32(DEPTH * math.tan(TH / 3)))
OPA = float(np.float32(0.95))
# results/head_row_69/fit.json, e_rows BEFORE the 4.69 correction.
E = np.array([0., 0., 157.94036604614257, 0., 0., 2004.996834423828,
              2147.0807369140625, 0., 1482.1664932861327, 2047.5136885498046, 0., 0., 0.])
START = 4605
DONOR = np.array([4610, 4614]) - START
CENTER = 4612 - START
T = 0.5
E1 = np.cross(U, [0., 0., 1.])
E1 /= np.linalg.norm(E1)
E2 = np.cross(U, E1)
F = math.cos(PHI)*E1 + math.sin(PHI)*E2
G = math.cos(PHI)*E2 - math.sin(PHI)*E1


def geometry():
    # Triangular lattice in normalized coordinates. Include all unit-radius nodes.
    xy = [( (i + (j % 2)/2)/math.sqrt(3), j/2)
          for i in range(-3, 4) for j in range(-3, 4)
          if (i + (j % 2)/2)**2/3 + (j/2)**2 <= 1 + 1e-13]
    xy = np.asarray(xy)
    v = (U + xy[:, :1]*math.atan(A/DEPTH)*F +
         xy[:, 1:]*math.atan(B/DEPTH)*G)
    center = DEPTH*v/np.linalg.norm(v, axis=1)[:, None]
    assert len(xy) == 13 and np.all(xy[CENTER] == 0) and E[CENTER] == 0
    return xy, center.astype(np.float32).astype(np.float64)


XY, CENTERS = geometry()


def origins(radius):
    if radius == 0:
        return np.zeros((1, 3))
    i = np.arange(64) + .5
    z = 1 - i/32
    az = math.pi*(1 + math.sqrt(5))*i
    h = np.sqrt(1-z*z)
    return radius * np.column_stack([h*np.cos(az), h*np.sin(az), z])


def responses(x, y, oo):
    """Equal-area coordinates inside the ellipse, all 13 near rows compete."""
    v = C + (A*x[:, None])*F + (B*y[:, None])*G - oo
    t2 = np.einsum('ij,ij->i', v, v)
    d = v/np.sqrt(t2[:, None])
    omega = math.pi*A*B*np.abs(np.einsum('ij,j->i', d, U))/t2
    p = CENTERS[None, :, :] - oo[:, None, :]
    proj = np.einsum('ijk,ik->ij', p, d)
    p2 = np.einsum('ijk,ijk->ij', p, p)
    perp2 = np.maximum(0., p2 - proj**2)
    disc = 9*SIG**2 - perp2
    t = proj - np.sqrt(np.maximum(disc, 0.))
    ok = (disc > 0) & (p2 > 9*SIG**2) & (t > 0)
    ids = np.argsort(np.where(ok, t, np.inf), axis=1, kind="stable")[:, :2]
    ii = np.arange(len(x))
    w = np.zeros_like(t)
    trans = np.ones(len(x))
    for j in ids.T:
        a = np.minimum(.9999, OPA * np.exp(-.5 * perp2[ii, j] / SIG**2))
        a = np.where(ok[ii, j] & (trans > .01), a, 0.)
        w[ii, j] = trans*a
        trans *= 1-a
    return w, omega


def measure(radius, seed, n):
    rng = np.random.default_rng(seed)
    r = np.sqrt(rng.random(n))
    ang = 2*math.pi*rng.random(n)
    pts = origins(radius)
    M = np.zeros((3, 13))
    total, zero = 0., 0
    for i in range(0, n, 16384):
        sl = slice(i, min(i+16384, n))
        oo = pts[np.arange(i, sl.stop) % len(pts)]
        w, weight = responses(r[sl]*np.cos(ang[sl]), r[sl]*np.sin(ang[sl]), oo)
        band = np.searchsorted([.7, .9], r[sl], side="right")
        Y = np.einsum('ij,j->i', w, E)
        total += Y.sum()
        zero += int((Y == 0).sum())
        for k in range(3):
            M[k] += np.einsum('i,ij->j', weight*(band == k), w)
    return M/n, float(total/n), zero/n


def transfer(M):
    q = M.sum(axis=0)
    e = E.copy()
    e[DONOR] *= 1-T
    e[CENTER] += T*(q[DONOR] @ E[DONOR])/q[CENTER]
    np.testing.assert_allclose(q @ e, q @ E, rtol=1e-12)
    return e


def shares(M, e):
    z = M @ e
    return (z/z.sum()).tolist()


def check_metadata(repo, runs):
    root = repo / 'results'
    def read(path):
        return json.loads((root/path).read_text(encoding='utf-8'))
    a = read("head_build_180/split180.json")
    b = read("head_build_180/ellipse/geometry.json")["ellipse_params"]
    np.testing.assert_allclose(a['boundary_center'], C)
    np.testing.assert_allclose(a['boundary_u'], U)
    np.testing.assert_allclose([a['depth'], math.radians(a['theta_deg'])], [DEPTH, TH])
    np.testing.assert_allclose([b[k] for k in ('a','b','phi')], [A,B,PHI])
    np.testing.assert_allclose(read("head_row_69/fit.json")['e_rows'], E)
    hist = read("head_compositing_50/geom.json")['seeds']
    for rec in runs:
        h = hist[str(rec['seed'])]['K']['2']
        np.testing.assert_allclose(rec['zero_fraction'], h['zero_frac'], atol=1e-5)
        np.testing.assert_allclose(rec['area_mean_Y'], h['mean'], atol=.02)


def plot(path, e, base, moved):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Ellipse
    avail = {f.name for f in font_manager.fontManager.ttflist}
    mpl.rcParams['font.family'] = next((x for x in ('Noto Sans CJK JP', 'Noto Sans CJK SC',
        'Microsoft YaHei', 'PingFang SC', 'SimHei') if x in avail), 'sans-serif')
    X, Y = np.meshgrid(np.linspace(-1,1,740), np.linspace(1,-1,290))
    mask = X**2 + Y**2 < 1
    aa = np.column_stack([E, e])
    arr = np.full((*X.shape, 2), np.nan)
    pix = np.column_stack([X[mask], Y[mask]])
    vals = []
    for i in range(0, len(pix), 16384):
        u = pix[i:i+16384]
        w, _ = responses(u[:, 0], u[:, 1], np.zeros((len(u),3)))
        vals.append(w @ aa)
    arr[mask] = np.vstack(vals)
    fig = plt.figure(figsize=(11.6,5.8), facecolor='#f6f7f9')
    ink = '#102942'
    def label(x,y,s,sz,**kw):
        fig.text(x,y,s,fontsize=sz,color=kw.pop('color',ink),**kw)
    label(.052,.905, '近灯中心重新发光后，亮度分布怎样变化？',21,weight='bold')
    label(.053,.835, 'Head  /  从坐标原点看向灯面   ·   仅近灯 13 个高斯   ·   K = 2   ·   虚线对应 r = 0.7 和 0.9',11,color='#435972')
    norm = mpl.colors.Normalize(0, 2200)
    for k, (left,title,S) in enumerate([(.051,'当前光源',base),(.533,'将 4610 和 4614 的一半贡献移至 4612',moved)]):
        ax=fig.add_axes([left,.365,.415,.34],facecolor='none')
        im=ax.imshow(arr[:,:,k],extent=(-1,1,-1,1),aspect='auto',cmap='inferno',norm=norm,interpolation='nearest')
        for rad in (.7,.9):
            ax.add_patch(Ellipse((0,0),2*rad,2*rad, fill=False, edgecolor='white',lw=.9,ls=(0,(3,4)),alpha=.85))
        ax.axis('off')
        label(left,.744,title,13,weight='bold')
        label(left+.001,.292,'    '.join('R%d   %.1f%%' % (j+1,100*z) for j,z in enumerate(S)),12,weight='bold')
    cax=fig.add_axes([.27,.193,.46,.024])
    bar=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[0,550,1100,1650,2200])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9,colors=ink,length=0)
    label(.053,.192,'线性亮度 Y（同色标）',10)
    label(.053,.053,'下方百分比为近灯亮度按立体角积分后的分区占比。两图在原点匹配总积分，未使用物体或真实图像。',10,color='#435972')
    fig.savefig(path,dpi=165)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, help='Optional local repository for cross-checking public numbers.')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--figure', type=Path)
    args = ap.parse_args()
    n=100000
    report = dict(revision=REV, seed_count=5, rays_per_seed=n, near_ids=list(range(4605,4618)),
                  fraction=T, normalized_layout=XY.tolist(), baseline_luminance=E.tolist(),
                  scope="Synthetic, near only. Independent normalizations are diagnostics, not a deployed emitter.",
                  probes={})
    e_origin = None
    for name, radius in [('origin', 0.), ('sphere_64', .35)]:
        mats, records = [], []
        for seed in range(5):
            M, mean, zero = measure(radius, seed, n)
            mats.append(M)
            records.append(dict(seed=seed, area_mean_Y=mean, zero_fraction=zero))
        M = np.mean(mats, axis=0)
        q = M.sum(axis=0)
        e = transfer(M)
        if e_origin is None:
            e_origin = e
        d = dict(radius=radius, origins=len(origins(radius)), seeds=records,
                 total_weight_by_band_and_id=M.tolist(), row_shares=(M/q).T.tolist(),
                 base=shares(M,E), local_match=shares(M,e), center_Y=float(e[CENTER]),
                 donors_fraction=float((q[DONOR] @ E[DONOR])/(q @ E)),
                 ratio_local=float((q @ e)/(q @ E)),
                 ratio_frozen_origin=float((q @ e_origin)/(q @ E)),
                 fixed_origin_candidate=shares(M, e_origin))
        report['probes'][name]=d
        print(name, 'baseline', d['base'], 'locally matched', d['local_match'],
              'center response', d['row_shares'][CENTER], 'frozen energy ratio', d['ratio_frozen_origin'])
    d0 = report['probes']['origin']
    if args.repo:
        check_metadata(args.repo, d0['seeds'])
        print('Metadata and baseline matched for five seeds.')
    if args.figure:
        plot(args.figure, e_origin, d0['base'], d0['local_match'])
    if args.out:
        args.out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')


if __name__ == '__main__':
    main()

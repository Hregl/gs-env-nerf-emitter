"""Offline audit of committed §5.4 JSON. No GPU, images, models or test split.
Optional --eval55 DIR reads native §5.5 files named gs_A.json, nerf_U.json etc.
"""
import argparse
import json
from pathlib import Path
import numpy as np

HOSTS = ('gs', 'nerf')
METRICS = ('psnr', 'fg_srgb_psnr', 'fg_srgb_mae', 'lpips', 'ssim')
KEYS = '0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191'.split()
GROUP = np.repeat(np.arange(0, 360, 90), 4)
Y = np.array([.2126, .7152, .0722])
SEEDS = ('1', '1001')


def check(test, what):
    if not test:
        raise ValueError(what)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def pairs(path, host, tag):
    d = read(Path(path) / (host + '_' + tag + '.json'))
    check((d['spp'], d['spp_per_batch'], d['host'], d['light']) == (256, 64, host, tag), (host, tag))
    check(d['seed_sequences'] == {s: list(range(int(s), int(s)+4)) for s in SEEDS}, 'seed sequence')
    f = d['frames']
    check(sorted(f) == KEYS, 'unexpected frame list')
    for k, g in zip(KEYS, GROUP):
        check(f[k]['group'] == g and set(f[k]['seeds']) == set(SEEDS), k)
    v = np.array([[[f[k]['seeds'][s][m] for m in METRICS] for s in SEEDS] for k in KEYS], float)
    check(np.isfinite(v).all(), 'non-finite scores')
    return v


def corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def stats(v):
    d = v[:, :, 0].mean(1)
    rng = np.random.default_rng(55)
    idx = rng.integers(0, 4, (10000, 4, 4)) + np.arange(4)[None, :, None]*4
    interval = np.percentile(d[idx].mean((1, 2)), [2.5, 97.5])
    return dict(mean=dict(zip(METRICS, v.mean((0, 1)).tolist())),
                paired_psnr_by_frame=dict(zip(KEYS, d.tolist())),
                psnr_seed=v[:, :, 0].mean(0).tolist(), psnr_group=d.reshape(4, 4).mean(1).tolist(),
                n_positive=int((d > 0).sum()), psnr_stratified_ci95=interval.tolist(),
                lpips_lower_frames=int((v[:, :, 3].mean(1) < 0).sum()))


def energies(src):
    meta = read(src/'lights.json')
    rows = read(src/'check54.json')['rows']
    check([r['id'] for r in rows] == list(range(4605, 4618)), 'row order')
    a = np.array([r['e_rgb'] for r in rows], float)
    b = a.copy()
    b[np.array(meta['D'])-4605] *= 1-meta['beta']
    c = b.copy()
    c[meta['centre']-4605] += np.array(meta['rows']['C']['M']) / meta['rows']['C']['q_centre']
    l = b.copy()
    l[np.array(meta['H'])-4605] *= np.array(meta['rows']['L']['H_scale'])
    g = np.array(meta['rows']['B']['E']) / np.array(meta['rows']['A']['E'])
    e = dict(A=a, B=b, C=c, L=l, G=a*g, U=b/g)
    ret = dict(g=g.tolist(), scope='G/U are arithmetic predictions only. RGB reconstructed before fp32 writeback.')
    for qname in ['q_calib_gs', 'q_check_gs', 'q_check_nerf']:
        obj = read(src / (qname + '.json'))
        q = np.asarray(obj['q_band_local'])
        np.testing.assert_allclose(q.sum(0), obj['q_local'], atol=1e-14, rtol=0.)
        ret[qname] = dict(unweighted_share=(q.sum(1)/q.sum()).tolist())
        for name, light in e.items():
            v = q @ light
            lum = v @ Y
            total = v.sum(0)
            if qname == 'q_calib_gs' and name in 'ABCL':
                np.testing.assert_allclose(total, meta['rows'][name]['E'], rtol=1e-6)
            ret[qname][name] = dict(rgb=total.tolist(), Y_bands=lum.tolist(),
                Y_share=(lum/lum.sum()).tolist(), rgb_relative_to_A=(total/(q@a).sum(0)-1).tolist())
    return ret


def audit(repo, new=None):
    src = repo / 'results' / 'head_radial_54'
    v = {host: {tag: pairs(src/'eval', host, tag) for tag in 'ABCL'} for host in HOSTS}
    out = dict(source='head_radial_54', energy=energies(src), hosts={}, frames=KEYS, group=GROUP.tolist())
    for host, x in v.items():
        out['hosts'][host] = {
            'absolute': {t: dict(zip(METRICS, z.mean((0, 1)).tolist())) for t, z in x.items()},
            'paired': {i+'-'+j: stats(x[i]-x[j]) for i,j in ['BA','CA','LA','CB','CL']}}
    bg = (v['gs']['B'] - v['gs']['A'])[:, :, 0]
    bn = (v['nerf']['B'] - v['nerf']['A'])[:, :, 0]
    old = read(repo/'results'/'head_bridge_74'/'analysis74.json')['frames']
    od = np.array([old[k]['d256_official'] for k in KEYS])
    oa = np.array([old[k]['orig256'] for k in KEYS])
    out['historical'] = dict(row69_via_74_seed1=od.tolist(), B_minus_A_gs_seed1=bg[:, 0].tolist(),
        r_B_across_hosts=corr(bg.mean(1), bn.mean(1)),
        r_B_gs_vs_row69_seed1=corr(bg[:, 0], od),
        r_B_gs_vs_row69_seed1_excluding180_descriptive=corr(bg[GROUP!=180, 0], od[GROUP!=180]),
        max_baseline_abs_db=float(abs(v['gs']['A'][:, 0, 0]-oa).max()))
    rec = read(src/'recover.json')
    out['historical']['archived_rel_l1_using_A_reference'] = {k:rec[k+'_vs_q1']['rel_l1'] for k in 'AC'}
    if new is not None:
        out['native55'] = {}
        for host in HOSTS:
            w = {t: pairs(new, host, t) for t in 'AGUB'}
            h = {i+'-'+j: stats(w[i]-w[j]) for i,j in ['BA','GA','BU','UA','BG']}
            h['interaction_low_minus_high'] = stats((w['B']-w['G'])-(w['U']-w['A']))
            h['mean_level_change'] = stats(.5*((w['G']-w['A'])+(w['B']-w['U'])))
            h['mean_spatial_change'] = stats(.5*((w['U']-w['A'])+(w['B']-w['G'])))
            h['peak_AB_drift_db_vs_54'] = {t:float(abs(w[t][:,:,0]-v[host][t][:,:,0]).max()) for t in 'AB'}
            h['r_BA_GA'] = corr((w['B']-w['A'])[:,:,0].mean(1), (w['G']-w['A'])[:,:,0].mean(1))
            h['rms_BG_over_BA'] = float(np.linalg.norm((w['B']-w['G'])[:,:,0].mean(1)) /
                                             max(np.linalg.norm((w['B']-w['A'])[:,:,0].mean(1)),1e-12))
            if any((new/(host+'_'+t+'.json')).exists() for t in 'TFP'):
                w.update({t:pairs(new,host,t) for t in 'TFP'})
                h.update({i+'-'+j:stats(w[i]-w[j]) for i,j in ['TA','FA','PA','FP','FT']})
            out['native55'][host] = h
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', required=True, type=Path)
    ap.add_argument('--out', type=Path, default=Path('audit55.json'))
    ap.add_argument('--eval55', type=Path)
    args = ap.parse_args()
    report = audit(args.repo, args.eval55)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')
    print('g =', report['energy']['g'])
    for t in 'ABCL':
        print(t, np.round(report['energy']['q_calib_gs'][t]['Y_share'], 6))
    for host in HOSTS:
        print(host, {k: round(d['mean']['psnr'],6) for k,d in report['hosts'][host]['paired'].items()})
    print('Pearson B vs 4.69 (seed 1):', report['historical']['r_B_gs_vs_row69_seed1'])
    print('Wrote', args.out)

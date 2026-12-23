"""Render human-readable tables from archived sufficient statistics."""
from pathlib import Path
import argparse
from audit522 import OUT,read,need
from scale522 import ARMS,PRIMARY
from score522 import thin
def pc(x):
    return 'NA' if x is None else f'{100*x:+.2f}%'
def ci(x,v):
    return pc(x) if v is None else f'{pc(x)} [{pc(v[0])}, {pc(v[1])}]'
def table(repo):
    d=repo/OUT
    dec=thin(repo)
    info=read(d/'gains522.json')['coefficients']
    sc=read(d/'scores522.json')
    lines=['# §5.22 训练背景校准与固定材质换灯诊断','',
        '主检验 `shell_gray`，判定 `'+dec['branch']+'`。只报告训练帧的条件性诊断。','',
        '## 背景误差下降率与增益','',
        '| 模式 | 相对原灯 [95% 区间] | 相对两灯共用系数 [95% 区间] | 分灯 J / U | 改善组 | 异常重采样 | 背景通过 |',
        '|---|---|---|---|---|---|---|']
    for arm in ARMS:
        t=info[arm];part=t['relative_by_lamp']
        pp=' / '.join(map(pc,part)) if part else 'NA'
        lines.append(f"| {arm} | {ci(t['relative_drop'],t['relative_ci'])} | {ci(t['drop_vs_tied'],t['drop_vs_tied_ci'])} | {pp} | {t['better_groups']}/4 | {t['bootstrap_bad']} | {t['bg_supported']} |")
    lines+=['','| 留出组 | J | U | U / J | 共用 |','|---|---|---|---|---|']
    h=info[PRIMARY]
    for i,(j,u) in enumerate(h['held_out']):
        lines.append(f"| {90*i}° | {j[0]:.6f} | {u[0]:.6f} | {u[0]/j[0]:.6f} | {h['tied_held_out'][i][0]:.6f} |")
    lines+=['','## 固定材质的前景变化','',
       '| 模式 | 几何 | Q(L) 下降 | 相对共用 Q(L) 下降 | 全局投影系数前后 | 绝对投影下降 | κ 前后 | 原配优势前后 dB |',
       '|---|---|---|---|---|---|---|---|']
    def fmt(v):return 'NA' if v is None else f'{v:.5f}'
    for arm in ARMS:
        for g in 'JU':
            v=sc['foreground'][arm][g]['pooled'];x,y=v['axis']
            b=sc['baseline'][g];z=sc['calibrated'][g][arm]
            lines.append(f"| {arm} | {g} | {ci(v['LL_drop'],v['LL_ci'])} | {ci(v['drop_vs_tied'],v['drop_vs_tied_ci'])} | {x:+.6f} → {y:+.6f} | {ci(v['abs_axis_drop'],v['axis_drop_ci'])} | {fmt(b['kappa'])} → {fmt(z['kappa'])} | {b['matched']:.4f} → {z['matched']:.4f} |")
    lines+=['','## 主检验的诊断前景分数','',
            '| 几何 | 灯·材质 | PSNR 前后 dB | MAE 前后 |','|---|---|---|---|']
    for g in 'JU':
        for m in ('JJ','UJ','JU','UU','J0','U0'):
            a=sc['baseline'][g]['means'][m];b=sc['calibrated'][g][PRIMARY]['means'][m]
            lines.append(f"| {g} | {m} | {a['psnr']:.5f} → {b['psnr']:.5f} | {a['mae']:.6f} → {b['mae']:.6f} |")
    lines+=['','区间按四旋转组内相机重采样，并逐次重新拟合背景系数。没有训练、独立测试或重光照结论。','']
    return '\n'.join(lines)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path('.'))
    repo=p.parse_args().repo.resolve()
    f=repo/OUT/'tables522.md';txt=table(repo)
    if f.exists():need(f.read_text(encoding='utf8')==txt,'report drift')
    else:f.write_bytes(txt.encode())
    print(txt)

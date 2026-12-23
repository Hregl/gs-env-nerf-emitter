"""Generate the diagnostic tables without touching the archived light or image data."""
from pathlib import Path
import argparse
from audit523 import read,need,OUT
from score523 import thin
def pct(x):
    return 'NA' if x is None else f'{x*100:.4f}%'
def band(x):
    if x['ci'] is None:return 'NA'
    return f"{pct(x['drop'])} [{pct(x['ci'][0])}, {pct(x['ci'][1])}]"
def make(z,h,a):
    d=z['decision'];lines=['# §5.23 冻结 HU 的方向消融与近灯路径分解','',
        '主检验 M−I 采用 32 个训练视角、3 个已训练端点和 2 个抽样。旧 16 帧单列。','',
        '判定为 `'+d['outcome']+'`。所有分支保留原灯，禁止自动训练。','',
        '## §5.22 目标函数的事后下降上界','',
        '| 自由度 | 理论上限 |','|---|---:|']
    for n,x in a['max_drop'].items():lines.append(f'| {n} | {pct(x)} |')
    prev=h['summary']['123_U_U']
    lines+=['',f"旧 16 帧同一 HU 端点 seed 123，0181 与 0017 的背景损失合计占比从稀疏的 {pct(prev['old_pair_share'])} 到全背景的 {pct(z['old_dense']['old_pair_share'])}。", '',
        '## 固定 HU 端点的主对比','',
        '| 相减次序 | 前景 PSNR 差 [95% 区间] | 前景 MAE 差 | 前景 PSNR 胜帧 | 背景 PSNR 差 |','|---|---:|---:|---:|---:|']
    for name,metrics in z['paired']['foreground'].items():
        p=metrics['psnr'];mae=metrics['mae']['delta'];bg=z['paired']['background'][name]['psnr']
        lines.append(f"| {name} | {p['delta']:+.5f} [{p['ci'][0]:+.5f}, {p['ci'][1]:+.5f}] | {mae:+.6f} | {p['positive']}/32 | {bg['delta']:+.5f} |")
    p=z['paired']['foreground']['M-I']['psnr']
    for k,n in [('seeds','训练种子'),('groups','旋转组'),('draws','双抽样')]:
        lines+=['','M−I 按'+n+'的 PSNR 差值为 '+', '.join(f'{x:+.4f}' for x in p[k])+' dB。']
    lines+=['','## 交叉抽样损失相对原灯下降率','',
        '| 条件 | 全背景加权 [95% 区间] | 前景线性 [95% 区间] | 背景方向一致组数 |','|---|---:|---:|---:|']
    for n in ('M','D','noC','noO','S'):
        b=z['loss_change']['bg'][n]
        lines.append(f"| {n} | {band(b)} | {band(z['loss_change']['fg'][n])} | {b['lower_groups']}/4 |")
    lines+=['','| 区域 | 原始损失 | 仅远场 | 直视分量分摊 | 受光分量分摊 | 交互 |','|---|---:|---:|---:|---:|---:|']
    for n,v in z['attribution'].items():
        lines.append('| '+n+' | '+' | '.join(f'{v[x]:.6g}' for x in ['I','S','phi_C','phi_O','interaction'])+' |')
    lines+=['','分摊和等于原始损失减去仅远场损失。正值表示增加误差，负值表示减少误差。交互已被平分。三个背景亮度段均按整帧背景像素数归一化。','',
       '各帧误差最高 0.1% 像素合计占新增训练组正定背景损失的 '+pct(z['new_dense']['top_001_positive_share'])+'。这里采用各抽样平方后平均，仅用于集中度。','',
       '所有结果限定于训练侧冻结端点。未测独立新视角、XML 重光照或优化后的材质。','']
    lines+=['## 旧训练帧的稠密复核','',
        '| 训练帧 | 原始 | 去直视近灯 | 去受光近灯 | 仅远场 | 近灯均值 | 原始 DC 近灯 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for f,t in z['old_dense']['selected'].items():
        lines.append('| '+f+' | '+' | '.join(f'{t[k]:.6g}' for k in ['I','noC','noO','S','M','D'])+' |')
    lines+=['','各列均为 seed 123 的 HU 终点全背景加权交叉损失，不与主检验合并。','']
    return '\n'.join(lines)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,default=Path('.'))
    r=ap.parse_args().repo.resolve();d=r/OUT
    t=make(thin(r),read(d/'historical523.json'),read(d/'audit523.json'))
    f=d/'tables523.md'
    if f.exists():need(f.read_text(encoding='utf8')==t,'report drift')
    else:f.write_bytes(t.encode('utf8'))
    print(t)

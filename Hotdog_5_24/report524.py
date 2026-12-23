"""Generate a small human-readable table from the checked archive."""
import argparse
from pathlib import Path
from audit524 import read,need,OUT,sha,SEEDS
import score524

def generate(repo):
    d=repo/OUT
    sc=read(d/'scores524.json')
    dec=sc['decision'];co=read(d/'cost524.json')
    a=read(d/'audit524.json')
    text=['# §5.24 Hotdog 冻结 HU 的空间反射率修正','',
         '本轮用 32 个训练相机拟合，另 32 个训练相机评分。仅报告固定端点的未降噪前景诊断。',
         '没有进行官方新视角或 XML 评估。X 是四个留组解的验证结果，不能按相机部署。','',
         '判定为 '+dec['outcome']+'。','',
         '## 1　§5.23R 的双抽样复核','',
         '单次前景线性 MSE 为 %.8f，交叉残差为 %.8f，抽样差项为 %.8f，占 %.2f%%。'%(
             a['mean_raw_mse'],a['mean_cross'],a['half_pair_mse'],100*a['fluctuation_fraction']),'',
         '## 2　固定前景绝对值','',
         '|条件|sRGB PSNR|MAE|单次线性 MSE|交叉残差|抽样差项|','|---|---:|---:|---:|---:|---:|']
    for k in ('I','P','X'):
        t=sc['means'][k]
        text.append('|%s|%.5f|%.7f|%.8g|%.8g|%.8g|'%(k,t['psnr'],t['mae'],t['raw_mse'],t['cross'],t['half_pair_mse']))
    fmt=lambda v:' / '.join('%+.6g'%x for x in v)
    text+=['','## 3　配对结果','',
        '|比较|指标|均值|95% CI|三个种子|四组|两次抽样|','|---|---|---:|---|---|---|---|']
    for comp in ('P-I','X-I','P-X'):
        for name,m in sc['contrasts'][comp].items():
            text.append('|%s|%s|%+.7g|%s|%s|%s|%s|'%(comp,name,m['delta'],fmt(m['ci']),fmt(m['seeds']),
                       fmt(m['groups']),fmt(m['draws']) if m['draws'] else '—'))
    text+=['','## 4　稳定性和耗时','']
    for c in ('P-I','X-I'):
        m=sc['contrasts'][c]['psnr']
        text+=['- %s 的 PSNR 胜 / 平 / 负为 %d / %d / %d，最低相机 %s 为 %+.5f dB，留一均值最低 %+.5f dB。'%(
            c,m['positive'],32-m['positive']-m['negative'],m['negative'],m['worst'],m['worst_delta'],m['loo_min'])]
    for name in ['pilot','fit','eval']:
        z=read(d/(name+'524.json'))
        text+=['- %s 有 %d 个 64 spp 批次，进程用时 %.1f 秒，最大恢复误差 %.3g，颜色探针 %d 次，最大误差 %.3g。'%(
            name,z['batch64'],z['wall_s'],z['max_restore'],z['probes'],z['max_probe'])]
    for seed in SEEDS:
        x=read(d/'jobs'/('eval'+str(seed)+'.json'))['applied']['P']
        text+=['- 种子 %d 的 P 在表面带的 RGB 均值变化为 %s，体素最大绝对变化 %.6g。'%(
            seed,fmt(x['mean_shift']),x['peak'])]
    text+=['','共 %d 个进程，累计 %.1f 秒，工作目录占 %.3f GiB。'%(co['processes'],co['wall_s'],co['bytes']/2**30),
           '','## 5　门槛与摘要','']
    text.extend('- '+k+' = '+str(v) for k,v in sorted(dec['gates'].items()))
    text+=['']
    text.extend('- '+n+'  SHA256 '+sha(d/n) for n in ('plan524.json','coefficients524.lock.json','scores524.json','manifest524.json'))
    return '\n'.join(text)+'\n'
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path('.'))
    repo=ap.parse_args().repo.resolve()
    score524.replay(repo,True)
    table=generate(repo)
    path=repo/OUT/'tables524.md'
    if path.exists():need(path.read_text(encoding='utf8')==table,'existing table differs')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:f.write(table)
    print('Table OK',sha(path))

"""Build a small review table after the locked scores have been verified."""
import argparse
from pathlib import Path
from audit525 import OUT,need,save,read,sha,SEEDS
import score525 as sc

def nums(x):
    return ' / '.join('NA' if k is None else '%.6g'%k for k in x)
def report(repo):
    sc.replay(repo,True)
    d=repo/OUT
    r=read(d/'scores525.json');l=read(d/'gains525.lock.json');p=read(d/'plan525.json')
    a=read(d/'audit525.json');cost=read(d/'cost525.json')
    h=read(d/'manifest525.json')
    y=r['decision']
    stages=[read(d/(v+'525.json')) for v in ('pilot','fit','eval')]
    n=sum(j['batch64'] for j in stages)
    need(n==4775 and sum(j['neural_calls'] for j in stages)==0 and cost['processes']==5,'inventory')
    s=['# Hotdog §5.25 固定 HU 近灯分组增益','',
       '结果 **%s**。只限训练相机诊断。没有模型选择、测试集或 XML 结论。'%y['outcome'],'',
       '拟合种子 123。主统计等权使用 2027 与 3407，先按抽样和端点配对，再按 32 相机统计。下表种子顺序为 123、2027、3407。','',
       '## 归档核对与拟合','',
       '§5.24R 触限 %d/%d。P−I 交叉残差降低 %d/32 帧。完整均值 %.7g，留一范围 %s。'%(
           a['at_bound'],a['entries'],a['contrasts']['P-I']['cross']['neg'],a['contrasts']['P-I']['cross']['mean'],
           nums(a['contrasts']['P-I']['cross']['loo'])),'',
       '|几何组|行数|拟合权重 q|T|B|B−T|','|---|---:|---:|---:|---:|---:|']
    for j,(ng,q,t,b) in enumerate(zip(p['geometry']['size'],l['q'],l['T'],l['B'])):
        s.append('|%d|%d|%.8g|%.8g|%.8g|%+.8g|'%(j,ng,q,t,b,b-t))
    s+=['','目标 I/T/B 为 '+nums(l['objective'][k] for k in ('I','T','B'))+'。拟合传输相对差 %.4g，响应闭合 %.4g。'%(l['mass_mismatch'],l['closure']),
        '','相对奇异值 '+nums(l['sv_relative'])+'。高于 1%% 的方向数 %d，响应形状相对 RMS %.6g。'%(l['effective_rank'],l['relative_shape_rms']),
        '','## 端点外诊断','',
        '|区域|模式|sRGB PSNR|MAE|线性 MSE|交叉残差|半差方差项|','|---|---|---:|---:|---:|---:|---:|']
    for mask in ('fg','bg'):
        for k in ('I','T','B','S'):
            m=r['means'][mask][k]
            s.append('|%s|%s|%.5f|%.7f|%.6g|%.6g|%.6g|'%(mask,k,m['psnr'],m['mae'],m['raw_mse'],m['cross'],m['half']))
    s+=['','|区域|配对|ΔPSNR [95% CI]|正 / 平 / 负|ΔMAE [95% CI]|三端点 PSNR|两抽样|四旋转组|留一范围|最差帧及 Δ|',
        '|---|---|---|---|---|---|---|---|---|---|']
    for mask in ('fg','bg'):
        for k in ('B-I','B-T','T-I'):
            row=r['contrasts'][mask][k];q=row['psnr'];m=row['mae']
            s.append('|%s|%s|%+.5f [%s]|%d / %d / %d|%+.6g [%s]|%s|%s|%s|%s|%s %+.5f|'%(mask,k,q['delta'],
                nums(q['ci']),q['pos'],32-q['pos']-q['neg'],q['neg'],m['delta'],nums(m['ci']),nums(q['seeds']),
                nums(q['draws']),nums(q['groups']),nums(q['loo']),q['worst'],q['worst_delta']))
    s+=['','## 保护条件与成本','',
        '|端点|前景近灯 T/I|B/T|B/T 四组|渲染秒 I/T/B/S 中位数|B/I|','|---|---:|---:|---|---|---:|']
    for j,seed in enumerate(SEEDS):
        m=r['mass'];t=r['timing']
        s.append('|%d|%.6g|%.6g|%s|%s|%.6g|'%(seed,m['T_over_I'][j],m['B_over_T'][j],
            nums(m['B_over_T_groups'][j]),nums(t[k][j] for k in ('I','T','B','S')),t['B_over_I'][j]))
    s+=['','每端点 32 相机，组内近灯信号不足时组比值记 NA。亮度统计仅指所选前景上的近灯贡献。计时不含建灯、绑定、读盘和指标。','',
        '|阶段|64 spp 批次|GS 调用|监测到的神经查询|恢复误差|闭合误差|进程秒|','|---|---:|---:|---:|---:|---:|---:|']
    for x in stages:
        s.append('|%s|%d|%d|%d|%.5g|%.5g|%.2f|'%(x['phase'],x['batch64'],x['gs_calls'],x['neural_calls'],
            x['max_restore'],x['max_closure'],x['wall_s']))
    s+=['','进程合计 %.3f 小时，工作目录 %.3f GiB。'%(cost['wall_s']/3600,cost['bytes']/2**30),'']
    s+=['- %s  %s'%(k,'PASS' if v else 'FAIL') for k,v in y['gates'].items()]
    s+=['','判据只决定是否另拟配对训练方案。本轮不执行训练，也不改变归档 HU。','',
        '计划 SHA256 '+h['plan'],'','增益 SHA256 '+h['lock'],'']
    fp=d/'tables525.md';b='\n'.join(s).encode('utf8')
    if fp.exists():need(fp.read_bytes()==b,'old table')
    else:
        with fp.open('xb') as f:f.write(b)
    save(d/'report_verify525.json',dict(manifest=sha(d/'manifest525.json'),table=sha(fp),batch64=n,decision=y))
    print('Table OK',fp,y['outcome'])
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,default=Path('.'))
    report(ap.parse_args().repo.resolve())


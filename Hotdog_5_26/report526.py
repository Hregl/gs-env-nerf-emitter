"""Small Markdown results, after verifying the sealed diagnostic records."""
import argparse
from pathlib import Path
from audit526 import OUT,need,save,sha
from run526 import replay

def fmt(xs):return ' / '.join('%.6g'%x for x in xs)
def show(v):
    return '%+.6g [%+.6g, %+.6g]'%(v['delta'],v['ci'][0],v['ci'][1])
def render(a):
    van=a['audit526.json'];e=van['predicted_linear']
    raw=a['raw526.json'];den=a['den526.json'];v=a['decision526.json'];idx=a['den_index526.json']
    out=['# §5.26 Hotdog 双抽样与 OptiX 离线验证','',
         '判定 **%s**。仅使用 §5.25 训练相机缓存。主分析等权使用 2027 和 3407，123 单列复核。'%v['outcome'],
         '','## §5.25 核对','',
         '核对 %d 个轻量文件和 %d 个配对区间。0091 只参与 §5.24 历史诊断。MAE 差值为负代表改善。'%(van['inputs'],van['prior_contrasts']),
         '','|前景 MAE|改善 / 持平 / 退步|最大改善|最大退步|','|---|---:|---|---|']
    for label in ['B-I','B-T','T-I']:
        q=van['paired'][label+'_mae']
        out.append('|%s|%d / %d / %d|%s %+.6g|%s %+.6g|'%(label,q['win'],q['tie'],q['loss'],q['best'],q['best_value'],q['worst'],q['worst_value']))
    out+=['','归档恒等式给出的原灯线性 MSE 从 %.9g 到 %.9g，等帧线性 PSNR 差 %s dB。'%(e['mean256'],e['mean512'],show(e['contrast'])),
          '','## 先合并两次线性抽样，再做相同的处理','',
          '单次列是两次各自评分的均值。合并列使用输入均值。区间为 32 相机四组分层配对 bootstrap。','',
          '|阶段|区域|口径|单次|合并|差 [95% CI]|改善 / 平 / 退步|','|---|---|---|---:|---:|---|---:|']
    stages=[('raw',raw),('OptiX',den)]
    for name,st in stages:
        for area in ['fg','bg']:
            for k in ['psnr','mae','mse','linear_psnr','linear_mse']:
                b=st['areas'][area][k];q=b['delta']
                out.append('|%s|%s|%s|%.7g|%.7g|%s|%d / %d / %d|'%(name,area,k,b['single'],b['merged'],show(q),q['win'],q['tie'],q['loss']))
    out+=['','psnr、mae 和 mse 采用裁剪 sRGB。linear 指未裁剪 RGB，PSNR 峰值约定为 1。','',
          '|前景 sRGB PSNR|123 / 2027 / 3407|四旋转组|留一最小 / 最大|最差帧|','|---|---|---|---|---|']
    for name,st in stages:
        q=st['areas']['fg']['psnr']['delta']
        out.append('|%s|%s|%s|%s|%s %+.5f|'%(name,fmt(q['seeds']),fmt(q['groups']),fmt(q['loo']),q['worst'],q['worst_value']))
    d=den['areas']['fg']['psnr']
    out+=['','## 诊断项','',
        '先各自降噪再合并线性输出相对单次的 sRGB PSNR 差 %s dB。先合并再降噪相对该次序差 %s dB。两项之和等于预定主差值。'%(
            show(d['post_minus_single']),show(d['merged_minus_post'])),
        '','降噪前后双抽样增益之差 %+.6g dB。两种合并次序只用于检查降噪器的影响，禁止事后选优。'%v['interaction'],
        '','|前景|单次 sRGB MSE|半差项|交叉残差|同抽样跨端点乘积|异抽样跨端点乘积|端点分散项|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,st in stages:
        p=st['endpoint_terms'];k=st['areas']['fg']['display']
        out.append('|%s|%.8g|%.8g|%.8g|%.8g|%.8g|%.8g|'%(name,k['single'],k['half'],k['cross'],p['same'],p['opposite'],p['dispersion']))
    k=raw['areas']['fg']['split']
    out+=['','原始线性前景半差项 %.8g。近灯项 %.8g，余项 %.8g，二倍协方差 %.8g。均分协方差后两项为 %.8g 和 %.8g。'%(
        k['total'],k['near'],k['complement'],k['cov2'],k['near_alloc'],k['complement_alloc']),
        '','半差项描述本次两抽样差异。共享残差还可能来自几何、材质、光场、掩码或显示处理，不能直接归因。','',
        '## 预定门槛','']
    out+=['- %s  %s'%(k,'PASS' if ok else 'FAIL') for k,ok in v['gates'].items()]
    out+=['','离线 OptiX %d 次，重复最大相对 L1 %.5g。该阶段耗时 %.2f s，数组 %.3f GiB。没有新增渲染、训练或正式评估。'%(
        idx['calls'],max(idx['repeats'].values()),idx['wall_s'],idx['bytes']/2**30),
        '','这些读数不代表正式 512 spp 单次原生渲染、独立视角质量或 XML 重光照收益。']
    return '\n'.join(out)+'\n'

def report(repo):
    a=replay(repo,True)
    d=repo/OUT
    data=render(a).encode('utf8')
    path=d/'tables526.md'
    if path.exists():need(path.read_bytes()==data,'table drift')
    else:
        with path.open('xb') as f:f.write(data)
    save(d/'report_verify526.json',dict(manifest=sha(d/'manifest526.json'),table=sha(path)))
    print('Table OK',path)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path('.'))
    report(ap.parse_args().repo.resolve())


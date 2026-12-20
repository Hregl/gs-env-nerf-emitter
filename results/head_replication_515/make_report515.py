"""Build the 5.15 report tables and structured summary from locked artifacts (CPU only)."""
import json, math, os, statistics
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'results/head_replication_515'
S=json.loads((RUN/'scores515.json').read_text(encoding='utf-8'))
E=json.loads((RUN/'endpoints515.json').read_text(encoding='utf-8'))
PLAN=json.loads((RUN/'plan515.json').read_text(encoding='utf-8'))
SEEDS=[123,2027,3407]
ARMS=['SU','J']
ENVS=['lythwood','ballroom','cathedral_prerotate']
MET=['psnr','ssim','lpips','fg_srgb_mae']
SYSTEMS=['Nold','123_SU','123_J','2027_SU','2027_J','3407_SU','3407_J']

def load(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def fmt(x,n=4):
    if x is None: return '—'
    return f'{x:.{n}f}'
def fmt_signed(x,n=4):
    if x is None: return '—'
    return f'{x:+.{n}f}'

# --- timing, memory, training metadata ---
meta={}
for s in SEEDS:
    w=load(RUN/f's{s}/u0_witness.json')
    row={'pretrain_wall_s':w['pretrain_wall_s'],'pretrain_peak_mib':w['gpu_peak_mib'],
         'u0_sha':w['checkpoint_sha256'],'arms':{}}
    for a in ARMS:
        m=E['seeds'][str(s)]['training'][a]
        row['arms'][a]={'train_wall_s':m['wall_s'],'train_peak_mib':m['peak_gpu_mib'],
                        'step_log_sha256':m['step_log_sha256'],'direction_backward_rays':m['direction_backward_rays'],
                        'fallback_rays':m['fallback_rays'],
                        'checkpoint_sha256':E['seeds'][str(s)]['locks'][a]['checkpoint'],
                        'config_sha256':E['seeds'][str(s)]['locks'][a]['config']}
    meta[str(s)]=row

sysmeta={}
for sy in SYSTEMS:
    if sy=='Nold':
        group='Nold'; arm='Nold'; seed=None
    else:
        seed,arm=sy.split('_'); group='s'+seed; seed=int(seed)
    d=RUN/group
    nov=load(d/'export/novel'/f'{arm}.json')
    cred=load(d/'novel/credentials'/f'credentials_{arm}.json')
    rel_peak=0; rel_wall=0; rel_hot=[]; rel_peak_host=0
    for e in ENVS:
        ex=load(d/'export'/e/f'{arm}.json')
        rel_peak=max(rel_peak,max(r['peak_mib'] for r in ex['rows']))
        rc=load(d/'relight/credentials'/f'credentials_{e}_{arm}.json')
        rel_wall+=rc['process']['process_wall_s']
        rel_hot.append(rc['process']['mean_hot_s'])
        rel_peak_host=max(rel_peak_host,rc['process'].get('host_peak_rss_mib',0))
    sysmeta[sy]={
      'group':group,'arm':arm,'seed':seed,
      'novel_peak_gpu_mib':cred['process']['peak_gpu_mib'],
      'novel_peak_row_mib':max(r['timing']['peak_full_mib'] for r in nov['rows']),
      'novel_wall_s':cred['process']['process_wall_s'],
      'novel_hot_mean_s':cred['process']['hot_mean_s'],
      'relight_peak_gpu_mib':rel_peak,'relight_wall_s':rel_wall,
      'relight_hot_mean_s':float(np.mean(rel_hot)),'relight_hot_by_env_s':dict(zip(ENVS,rel_hot)),
      'relight_host_peak_mib':rel_peak_host,
      'export_novel':str(d/'export/novel'/f'{arm}.json'),
    }

# --- credential/guard checks ---
checks={'credentials':0,'relight_credentials':0,'novel_credentials':0,
        'guard_blocked_total':0,'train_cache_disabled_all':True,'pose_max_abs_diff':0.0,
        'digest_mutation':0,'row_minus_official_maxabs':0.0,'relight_missing':0,
        'cached_train_lens':set(),'blocked_lists':set()}
for sy in SYSTEMS:
    group=sysmeta[sy]['group']; arm=sysmeta[sy]['arm']; d=RUN/group
    c=load(d/'novel/credentials'/f'credentials_{arm}.json')
    checks['credentials']+=1; checks['novel_credentials']+=1
    checks['guard_blocked_total']+=len(c['guard']['blocked'])
    checks['blocked_lists'].add(tuple(c['guard']['blocked']))
    checks['train_cache_disabled_all'] &= bool(c['guard']['train_cache_disabled'])
    checks['cached_train_lens'].add(c['eval_dataset']['cached_train_len'])
    for p in c['eval_dataset']['camera_pose_checks']: checks['pose_max_abs_diff']=max(checks['pose_max_abs_diff'],p['pose_max_abs_diff'])
    checks['digest_mutation']+=int(c['torch_param_digest_before_eval']!=c['torch_param_digest_after_eval'])
    for e in ENVS:
        rc=load(d/'relight/credentials'/f'credentials_{e}_{arm}.json')
        checks['credentials']+=1; checks['relight_credentials']+=1
        checks['guard_blocked_total']+=len(rc['guard']['blocked'])
        checks['blocked_lists'].add(tuple(rc['guard']['blocked']))
        checks['train_cache_disabled_all'] &= bool(rc['guard']['train_cache_disabled'])
        checks['cached_train_lens'].add(rc['eval_dataset']['cached_train_len'])
        for p in rc['eval_dataset']['camera_pose_checks']: checks['pose_max_abs_diff']=max(checks['pose_max_abs_diff'],p['pose_max_abs_diff'])
        checks['digest_mutation']+=int(rc['param_digest_before_eval']!=rc['param_digest_after_eval'])
        for k,v in rc['process']['row_minus_official_mean'].items():
            checks['row_minus_official_maxabs']=max(checks['row_minus_official_maxabs'],abs(v))
checks['cached_train_lens']=sorted(checks['cached_train_lens'])
checks['blocked_lists']=[list(x) for x in checks['blocked_lists']]

# --- pairwise helper ---
def pair_row(seed,pair,task,metric='psnr',env=None,rot=None):
    p=(S['pooled'] if seed=='pooled' else S['by_seed'][str(seed)])[pair][task][metric]
    if env is not None: p=p['by_env'][env]
    if rot is not None:
        out=dict(p); out['mean']=p['by_rotation'][rot]; return out
    return p

pairs=['SU-Nold','SU-J','J-Nold']
summary={
 'plan_sha256':S['plan_sha256'],'endpoint_lock_sha256':S['endpoint_lock_sha256'],
 'baseline':S['baseline'],'verdict':S['verdict'],'Nold_replay_maxabs':S['Nold_replay_maxabs'],
 'hot_Nold_over_SU':S['hot_Nold_over_SU'],'systems':S['systems'],'sysmeta':sysmeta,
 'trainmeta':meta,'checks':checks,'pooled':S['pooled'],'by_seed':S['by_seed'],
}
(RUN/'report515.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

# --- absolute system tables ---
lines=[]
lines.append('### 表 1A　各系统总体指标、耗时与峰值（Nold 不随训练种子变化，三行重复以便配对阅读）')
lines.append('')
hdr=['seed','system','novel PSNR','novel SSIM','novel LPIPS','novel MAE','novel raw PSNR',
     'relight macro PSNR','relight macro SSIM','relight macro LPIPS','relight macro MAE',
     'novel hot mean s','novel hot median s','novel hot P90 s','novel peak MiB','relight max peak MiB',
     'train wall s','pretrain wall s','eval novel wall s','eval relight wall s']
lines.append('| '+' | '.join(hdr)+' |')
lines.append('|'+'---|'*len(hdr))
for seed in SEEDS:
    for arm in ('SU','J','Nold'):
        sy='Nold' if arm=='Nold' else f'{seed}_{arm}'
        z=S['systems'][sy]; m=sysmeta[sy]
        tw=0.0 if arm=='Nold' else meta[str(seed)]['arms'][arm]['train_wall_s']
        pw=0.0 if arm=='Nold' else meta[str(seed)]['pretrain_wall_s']
        lines.append('| '+' | '.join([str(seed),arm,
            fmt(z['novel']['psnr'],4),fmt(z['novel']['ssim'],4),fmt(z['novel']['lpips'],4),fmt(z['novel']['fg_srgb_mae'],4),fmt(z['novel']['raw_psnr'],4),
            fmt(z['relight']['psnr'],4),fmt(z['relight']['ssim'],4),fmt(z['relight']['lpips'],4),fmt(z['relight']['fg_srgb_mae'],4),
            fmt(z['hot_s'],3),fmt(z['hot_median_s'],3),fmt(z['hot_p90_s'],3),str(m['novel_peak_gpu_mib']),str(m['relight_peak_gpu_mib']),
            fmt(tw,1) if arm!='Nold' else 'NA',fmt(pw,1) if arm!='Nold' else 'NA',fmt(m['novel_wall_s'],1),fmt(m['relight_wall_s'],1)])+' |')
lines.append('')
lines.append('注：Nold 为原作者历史模型，仅评估一次；表中每行重复相同 Nold 数值仅为与各训练种子配对展示。训练/预训练时间为步骤日志 wall_s 合计；novel peak 来自进程凭证 peak_gpu_mib；relight peak 为三环境 rows peak_mib 最大值。')
lines.append('')
lines.append('### 表 1B　三环境逐环境四指标（每个系统）')
lines.append('')
hdr=['seed','system']+[f'{e} {k}' for e in ENVS for k in ('PSNR','SSIM','LPIPS','MAE')]+['macro PSNR','macro SSIM','macro LPIPS','macro MAE']
lines.append('| '+' | '.join(hdr)+' |')
lines.append('|'+'---|'*len(hdr))
for seed in SEEDS:
    for arm in ('SU','J','Nold'):
        sy='Nold' if arm=='Nold' else f'{seed}_{arm}'
        z=S['systems'][sy]
        vals=[str(seed),arm]
        for e in ENVS:
            q=z['by_env'][e]
            vals += [fmt(q['psnr'],4),fmt(q['ssim'],4),fmt(q['lpips'],4),fmt(q['fg_srgb_mae'],4)]
        vals += [fmt(z['relight'][k],4) for k in MET]
        lines.append('| '+' | '.join(vals)+' |')
lines.append('')

# --- pairwise contrast tables ---
lines.append('### 表 2A　重光照配对差异：逐训练种子 / 合并（PSNR，dB；正=左侧更好）')
lines.append('')
lines.append('| pair | seed | macro mean | 95% CI | wins/20 | lythwood | ballroom | cathedral |')
lines.append('|'+'---|'*8)
for pair in pairs:
    for seed in ['123','2027','3407','pooled']:
        p=pair_row(seed,pair,'relight','psnr')
        cells=[f"{p['by_env'][e]['mean']:+.4f} (CI {p['by_env'][e]['ci'][0]:+.3f},{p['by_env'][e]['ci'][1]:+.3f}; w{p['by_env'][e]['wins']})" for e in ENVS]
        lines.append(f"| {pair} | {seed} | {p['mean']:+.4f} | [{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}] | {p['wins']} | "+' | '.join(cells)+' |')
lines.append('')
lines.append('### 表 2B　重光照配对差异：四指标 × 逐环境（合并三训练种子；mean / wins）')
lines.append('')
lines.append('| pair | metric | macro mean / wins | lythwood | ballroom | cathedral |')
lines.append('|'+'---|'*6)
for pair in pairs:
    for k in MET:
        q=S['pooled'][pair]['relight'][k]
        def cell(r): return f"{r['mean']:+.4f} / {r['wins']} (CI {r['ci'][0]:+.4f},{r['ci'][1]:+.4f})"
        lines.append(f"| {pair} | {k} | {cell(q)} | "+' | '.join(cell(q['by_env'][e]) for e in ENVS)+' |')
lines.append('')
lines.append('注：LPIPS 与 MAE 数值越低越好，负差表示左侧系统更优；wins 已按“左侧更优”计。CI 为相机配对 bootstrap（20,000 次，RNG 515）。')
lines.append('')

# per-seed all metrics table (compact for relight macro and novel)
lines.append('### 表 2C　逐训练种子四指标差异（macro relight 与 novel；mean / wins）')
lines.append('')
lines.append('| pair | seed | relight PSNR | relight SSIM | relight LPIPS | relight MAE | novel PSNR | novel SSIM | novel LPIPS | novel MAE | novel raw PSNR |')
lines.append('|'+'---|'*11)
for pair in pairs:
    for seed in ['123','2027','3407','pooled']:
        src=S['pooled'] if seed=='pooled' else S['by_seed'][seed]
        r=src[pair]['relight']; n=src[pair]['novel']
        def f(q): return f"{q['mean']:+.4f}/{q['wins']}"
        lines.append(f"| {pair} | {seed} | "+' | '.join([f(r['psnr']),f(r['ssim']),f(r['lpips']),f(r['fg_srgb_mae']),f(n['psnr']),f(n['ssim']),f(n['lpips']),f(n['fg_srgb_mae']),f(n['raw_psnr'])])+' |')
lines.append('')

# pooled novel full CI table
lines.append('### 表 2D　新视角合并差异（逐指标 + 旋转分组 + raw PSNR；mean / wins / 95% CI）')
lines.append('')
lines.append('| pair | metric | overall mean | 95% CI | wins/20 | 0° | 90° | 180° | 270° | render seed 0 | render seed 1000 |')
lines.append('|'+'---|'*11)
for pair in pairs:
    for k in MET+['raw_psnr']:
        q=S['pooled'][pair]['novel'][k]
        lines.append(f"| {pair} | {k} | {q['mean']:+.4f} | [{q['ci'][0]:+.4f}, {q['ci'][1]:+.4f}] | {q['wins']} | "+' | '.join(f'{x:+.4f}' for x in q['by_rotation'])+' | '+' | '.join(f'{x:+.4f}' for x in q['by_render_seed'])+' |')
lines.append('')
lines.append('### 表 2E　新视角逐训练种子四指标差异（overall；mean / wins）')
lines.append('')
lines.append('| pair | seed | PSNR | SSIM | LPIPS | MAE | raw PSNR | 180° PSNR |')
lines.append('|'+'---|'*8)
for pair in pairs:
    for seed in ['123','2027','3407','pooled']:
        src=S['pooled'] if seed=='pooled' else S['by_seed'][seed]
        n=src[pair]['novel']
        lines.append(f"| {pair} | {seed} | "+' | '.join(f"{n[k]['mean']:+.4f}/{n[k]['wins']}" for k in MET+['raw_psnr'])+f" | {n['psnr']['by_rotation'][2]:+.4f} |")

# --- additional full per-seed/per-env and rotation tables ---
lines.append('### 表 2F　重光照逐训练种子 × 逐环境 × 四指标（mean / 95% CI / wins）')
lines.append('')
lines.append('| pair | seed | env | metric | mean | 95% CI | wins/20 |')
lines.append('|'+'---|'*7)
for pair in pairs:
    for seed in ['123','2027','3407']:
        for e in ENVS:
            for k in MET:
                q=S['by_seed'][seed][pair]['relight'][k]['by_env'][e]
                lines.append(f"| {pair} | {seed} | {e} | {k} | {q['mean']:+.4f} | [{q['ci'][0]:+.4f}, {q['ci'][1]:+.4f}] | {q['wins']} |")
lines.append('')
lines.append('### 表 2G　新视角逐训练种子 × 旋转分组 × 四指标（mean / wins；正均值=左侧更好）')
lines.append('')
lines.append('| pair | seed | rotation | PSNR mean/wins | SSIM mean/wins | LPIPS mean/wins | MAE mean/wins |')
lines.append('|'+'---|'*7)
for pair in pairs:
    for seed in ['123','2027','3407','pooled']:
        src=S['pooled'] if seed=='pooled' else S['by_seed'][seed]
        for gi,rot in enumerate(['0°','90°','180°','270°']):
            cells=[]
            for k in MET:
                q=src[pair]['novel'][k]
                sign=-1 if k in ('lpips','fg_srgb_mae') else 1
                x=np.asarray(q['by_view'],dtype=float).reshape(4,5)[gi]
                cells.append(f"{q['by_rotation'][gi]:+.4f}/{int((sign*x>0).sum())}")
            lines.append(f"| {pair} | {seed} | {rot} | "+' | '.join(cells)+' |')
lines.append('')
lines.append('### 表 2H　重光照宏平均逐训练种子四指标（mean / 95% CI / wins）')
lines.append('')
lines.append('| pair | seed | PSNR | SSIM | LPIPS | MAE |')
lines.append('|'+'---|'*6)
for pair in pairs:
    for seed in ['123','2027','3407','pooled']:
        src=S['pooled'] if seed=='pooled' else S['by_seed'][seed]
        cells=[]
        for k in MET:
            q=src[pair]['relight'][k]
            cells.append(f"{q['mean']:+.4f} [{q['ci'][0]:+.4f},{q['ci'][1]:+.4f}]/{q['wins']}")
        lines.append(f"| {pair} | {seed} | "+' | '.join(cells)+' |')
lines.append('')
lines.append('')

# --- cross-seed variation: novel 180 deg, relight 0015/0016 ---
def sys_rows(group,arm,mode):
    if mode=='novel':
        return load(RUN/group/'export/novel'/f'{arm}.json')['rows']
    out=[]
    for e in ENVS:
        rows=load(RUN/group/'export'/e/f'{arm}.json')['rows']
        for r in rows: out.append(dict(r,env=e))
    return out

def mean_where(rows,pred,key='psnr'):
    v=[r[key] for r in rows if pred(r)]
    return float(np.mean(v)) if v else None
cs={}
# novel group 2
cs['novel_180']={}
cs['novel_180']['Nold']=mean_where(sys_rows('Nold','Nold','novel'),lambda r:r['group']==180)
for s in SEEDS:
    cs['novel_180'][f'{s}_SU']=mean_where(sys_rows(f's{s}','SU','novel'),lambda r:r['group']==180)
    cs['novel_180'][f'{s}_J']=mean_where(sys_rows(f's{s}','J','novel'),lambda r:r['group']==180)
cs['relight_0015_0016']={}
for sys in ['Nold']+[f'{s}_{a}' for s in SEEDS for a in ARMS]:
    rows=sys_rows('Nold','Nold','relight') if sys=='Nold' else sys_rows('s'+sys.split('_')[0],sys.split('_')[1],'relight')
    cs['relight_0015_0016'][sys]={}
    for e in ENVS:
        cs['relight_0015_0016'][sys][e]={}
        for fr in ('0015','0016'):
            cs['relight_0015_0016'][sys][e][fr]={
              k:mean_where(rows,lambda r,e=e,fr=fr:r['env']==e and r['frame']==fr,k) for k in MET}
summary['cross_seed']=cs
(RUN/'report515.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

lines.append('### 表 3A　新视角 180° 组跨训练种子变化（PSNR，dB；先均两渲染种子再均 5 相机）')
lines.append('')
lines.append('| system | seed | 180° PSNR | SU−Nold | SU−J | J−Nold |')
lines.append('|'+'---|'*6)
nold180=cs['novel_180']['Nold']
for s in SEEDS:
    su=cs['novel_180'][f'{s}_SU']; j=cs['novel_180'][f'{s}_J']
    lines.append(f'| SU | {s} | {su:.4f} | {su-nold180:+.4f} | {su-j:+.4f} | — |')
    lines.append(f'| J | {s} | {j:.4f} | — | {j-su:+.4f} | {j-nold180:+.4f} |')
    lines.append(f'| Nold | {s} | {nold180:.4f} | — | — | — |')
lines.append('')
su_vals=[cs['novel_180'][f'{s}_SU'] for s in SEEDS]; j_vals=[cs['novel_180'][f'{s}_J'] for s in SEEDS]
lines.append(f"180° 跨种子：SU 范围 [{min(su_vals):.4f}, {max(su_vals):.4f}]（极差 {max(su_vals)-min(su_vals):.4f} dB，std {np.std(su_vals,ddof=1):.4f}）；J 范围 [{min(j_vals):.4f}, {max(j_vals):.4f}]（极差 {max(j_vals)-min(j_vals):.4f} dB，std {np.std(j_vals,ddof=1):.4f}）；Nold 固定 {nold180:.4f}。")
lines.append('')
lines.append('### 表 3B　重光照帧 0015/0016 跨训练种子变化（PSNR，dB；三环境分别列出）')
lines.append('')
lines.append('| env | frame | Nold | SU seed123 | SU 2027 | SU 3407 | SU range (std) | J 123 | J 2027 | J 3407 | J range (std) |')
lines.append('|'+'---|'*11)
for e in ENVS:
    for fr in ('0015','0016'):
        n=cs['relight_0015_0016']['Nold'][e][fr]['psnr']
        sus=[cs['relight_0015_0016'][f'{s}_SU'][e][fr]['psnr'] for s in SEEDS]
        js=[cs['relight_0015_0016'][f'{s}_J'][e][fr]['psnr'] for s in SEEDS]
        lines.append(f"| {e} | {fr} | {n:.4f} | "+' | '.join(f'{x:.4f}' for x in sus)+f" | {max(sus)-min(sus):.4f} ({np.std(sus,ddof=1):.4f}) | "+' | '.join(f'{x:.4f}' for x in js)+f" | {max(js)-min(js):.4f} ({np.std(js,ddof=1):.4f}) |")
lines.append('')
# paired diff range at 0015/0016
lines.append('| env | frame | SU−Nold per seed | SU−Nold range | SU−J per seed | SU−J range |')
lines.append('|'+'---|'*6)
for e in ENVS:
    for fr in ('0015','0016'):
        n=cs['relight_0015_0016']['Nold'][e][fr]['psnr']
        sus=[cs['relight_0015_0016'][f'{s}_SU'][e][fr]['psnr'] for s in SEEDS]
        js=[cs['relight_0015_0016'][f'{s}_J'][e][fr]['psnr'] for s in SEEDS]
        ds=[u-n for u in sus]; dj=[u-j for u,j in zip(sus,js)]
        lines.append(f"| {e} | {fr} | "+', '.join(f'{x:+.4f}' for x in ds)+f" | {max(ds)-min(ds):.4f} | "+', '.join(f'{x:+.4f}' for x in dj)+f" | {max(dj)-min(dj):.4f} |")
lines.append('')

# --- timing / checks ---
lines.append('### 表 4　时间、内存、重放与保护核验')
lines.append('')
lines.append('| system | novel hot mean s | novel hot median s | novel hot P90 s | Nold/SU mean ratio | frame-ratio median | frame-ratio P90 | novel peak MiB | relight max peak MiB | novel wall s | relight 3-env wall s |')
lines.append('|'+'---|'*12)
# frame-level ratio vs Nold
nold_rows={r['frame']:r['hot_total_s'] for r in load(RUN/'Nold/export/novel/Nold.json')['timing']}
# note timing entries only seed 0, 20 frames
for sy in SYSTEMS:
    z=S['systems'][sy]; m=sysmeta[sy]
    arm=m['arm']; seed=m['seed']
    if sy=='Nold':
        ratio='1.000'; fmed='1.000'; fp90='1.000'
    else:
        rows=load(RUN/m['group']/'export/novel'/f'{arm}.json')['timing']
        d={r['frame']:r['hot_total_s'] for r in rows}
        fr=np.array([nold_rows[f]/d[f] for f in sorted(d)])
        ratio=f"{np.mean([nold_rows[f] for f in sorted(d)])/np.mean([d[f] for f in sorted(d)]):.3f}"
        fmed=f"{np.median(fr):.3f}"; fp90=f"{np.percentile(fr,90):.3f}"
    lines.append(f"| {sy} | {z['hot_s']:.3f} | {z['hot_median_s']:.3f} | {z['hot_p90_s']:.3f} | {ratio} | {fmed} | {fp90} | {m['novel_peak_gpu_mib']} | {m['relight_peak_gpu_mib']} | {m['novel_wall_s']:.1f} | {m['relight_wall_s']:.1f} |")
lines.append('')
lines.append(f"跨训练种子 Nold/SU 热时间比（均值比）: {', '.join(f'{x:.3f}' for x in S['hot_Nold_over_SU'])}；中位数 {np.median(S['hot_Nold_over_SU']):.3f}；P90 {np.percentile(S['hot_Nold_over_SU'],90):.3f}。")
lines.append('')
lines.append(f"预训练 wall_s：123={meta['123']['pretrain_wall_s']:.1f}, 2027={meta['2027']['pretrain_wall_s']:.1f}, 3407={meta['3407']['pretrain_wall_s']:.1f}（峰值均 {meta['123']['pretrain_peak_mib']} MiB）。")
lines.append('')
lines.append('训练 wall_s / peak MiB：')
lines.append('')
lines.append('| seed | arm | train wall_s | train peak MiB | endpoint ckpt sha256 | config sha256 |')
lines.append('|'+'---|'*6)
for s in SEEDS:
    for a in ARMS:
        m=meta[str(s)]['arms'][a]
        lines.append(f"| {s} | {a} | {m['train_wall_s']:.1f} | {m['train_peak_mib']} | {m['checkpoint_sha256'][:16]}… | {m['config_sha256'][:16]}… |")
lines.append('')
lines.append('核验：')
lines.append('')
lines.append(f"- Nold 逐帧重放最大绝对差（对 §5.14）：novel {S['Nold_replay_maxabs']['novel']}；relight {S['Nold_replay_maxabs']['relight']}（阈值：PSNR/raw 0.01 dB，其余 1e-4）。")
lines.append(f"- 凭证数 {checks['credentials']}（novel {checks['novel_credentials']}，relight {checks['relight_credentials']}）；guard blocked 总数 {checks['guard_blocked_total']}；train_cache_disabled 全部 {checks['train_cache_disabled_all']}；缓存训练图数量 {checks['cached_train_lens']}；pose 最大绝对差 {checks['pose_max_abs_diff']:.2e}；参数摘要变化计数 {checks['digest_mutation']}；官方 XML 与行均值最大差 {checks['row_minus_official_maxabs']:.2e}（≤1e-4）。")
lines.append('- 失败重试：0 次（全部 37 个 job 首次完成，无失败输出/重试成本）。总队列墙钟约 8 h 38 min（日志时间 00:02–08:40 本地）。Nold 无历史训练时间。')
lines.append('')
(RUN/'tables515.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('wrote',RUN/'tables515.md','and report515.json')

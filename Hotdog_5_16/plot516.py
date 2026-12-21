"""Plot prior Head evidence only. No Hotdog measurements."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
here=Path(__file__).resolve().parent
def draw(repo,out):
    z=json.loads((repo/'results/head_replication_515/scores515.json').read_text(encoding='utf8'))
    font=next((f.name for f in fm.fontManager.ttflist if any(v in f.name for v in
        ('Noto Sans CJK','Microsoft YaHei','Source Han Sans','SimHei','PingFang'))),'sans-serif')
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':12})
    navy='#162E46'
    slate='#446176'
    green='#00776A'
    rust='#B34833'
    f=plt.figure(figsize=(14.4,8.25),facecolor='white')
    def txt(x,y,s,size=12,color=navy,w='normal',ha='left'):
        f.text(x,y,s,fontsize=size,color=color,weight=w,ha=ha,va='center')
    txt(.034,.946,'Head   /   三次训练对原生 NeRF 的质量差异',22,navy,'bold')
    txt(.965,.948,'§5.15    ·    SU − Nold    ·    PSNR 差值（dB）',12,slate,ha='right')
    txt(.034,.875,'重光照均值提高 1.67 dB，原场景新视角均值低 0.12 dB。原场景热渲染加速 38.6–39.0 倍。',14,slate)
    txt(.034,.787,'各训练种子的结果',16,navy,'bold')
    txt(.54,.787,'合并三次训练后，各组差异有多大？',16,navy,'bold')
    n=z['pooled']['SU-Nold']['novel']
    r=z['pooled']['SU-Nold']['relight']['psnr']
    ax=f.add_axes([.132,.23,.327,.51])
    b=[z['by_seed'][k]['SU-Nold'] for k in ('123','2027','3407')]+[z['pooled']['SU-Nold']]
    ax.axhspan(-.5,1.5,color='#EAF3F6')
    ax.axvline(0,color='#94A6B2',lw=1.3)
    for j,t in enumerate(['relight','novel']):
        for i,row in enumerate(b):
            y=7-2*i-j
            v=row[t]['psnr']
            lo,hi=v['ci']
            col=green if j==0 else '#305B97'
            ax.plot([lo,hi],[y,y],lw=2,color=col,solid_capstyle='round')
            ax.scatter([v['mean']],[y],s=78 if i==3 else 58,c=col,zorder=4,edgecolor='white',linewidth=.8)
            ax.text(2.94,y,'%+.2f'%v['mean'],ha='left',va='center',color=col,fontsize=12,weight='bold')
    ax.set_xlim(-1.9,3.9)
    ax.set_ylim(-.5,7.5)
    ax.set_yticks(np.arange(8)[::-1],[v+'   '+k for v in ['123','2027','3407','合并'] for k in ['重光照','新视角']])
    ax.set_xticks([-1,0,1,2,3])
    ax.tick_params(length=0,pad=7,labelcolor=slate)
    for spine in ax.spines.values():spine.set_visible(False)
    ax=f.add_axes([.657,.23,.31,.51])
    ax.axvline(0,color=slate,lw=1.)
    labels=['lythwood','ballroom','cathedral*','0°','90°','180°','270°']
    vals=[x['mean'] for x in r['by_env'].values()]+n['psnr']['by_rotation']
    yy=[7,6,5,3.4,2.4,1.4,.4]
    for v,h in zip(vals,yy):
        col=green if v>=0 else rust
        ax.barh(h,v,height=.56,color=col)
        ax.text(v+(.12 if v>=0 else -.12),h,'%+.2f'%v,ha='left' if v>=0 else 'right',va='center',color=col,fontsize=12,weight='bold')
    ax.axhline(4.2,color='#D5E0E5',lw=1)
    ax.set_xlim(-3.65,3.3)
    ax.set_ylim(-.5,7.5)
    ax.set_yticks(yy,labels)
    ax.tick_params(length=0,pad=7,labelcolor=slate)
    for spine in ax.spines.values():spine.set_visible(False)
    txt(.034,.133,'左图横线为固定训练种子与环境下、按相机配对重采样的 95% 区间。每种模式有 20 个相机，Nold 只评一次。',12,slate)
    txt(.034,.079,'右图上三行为 XML 重光照，下四行为原场景新视角。* cathedral_prerotate。两种模式使用不同相机集合。',11,slate)
    txt(.965,.035,'Hregl/gs-env-nerf-emitter    ·    793629e',10,slate,ha='right')
    f.savefig(out,dpi=146,facecolor='white')
    plt.close(f)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--out',type=Path,default=here/'audit515.png')
    args=ap.parse_args()
    draw(args.repo,args.out)


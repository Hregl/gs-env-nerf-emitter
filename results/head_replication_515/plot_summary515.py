"""Lightweight summary figure for locked 5.15 results (reads scores515.json only)."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
RUN=Path(__file__).resolve().parent
S=json.loads((RUN/'scores515.json').read_text(encoding='utf-8'))
SEEDS=['123','2027','3407']
ENVS=['lythwood','ballroom','cathedral_prerotate']
ENVLAB=['lythwood','ballroom','cathedral']
COL={'123':'#0072B2','2027':'#E69F00','3407':'#009E73','pooled':'#333333'}
def setup():
    name=next((f.name for f in fm.fontManager.ttflist if any(s in f.name for s in
              ('Microsoft YaHei','SimHei','Noto Sans CJK','Source Han Sans'))),'sans-serif')
    plt.rcParams.update({'font.family':name,'axes.unicode_minus':False,'font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#7A8791','axes.labelcolor':'#142E47',
                         'xtick.color':'#435E72','ytick.color':'#435E72'})
def clean(ax,grid_axis='y'):
    ax.grid(axis=grid_axis,color='#E3E9EE',lw=.8,zorder=0)
    ax.set_axisbelow(True)
def main():
    setup(); fig,axs=plt.subplots(2,2,figsize=(14,8.6),dpi=150,facecolor='white')
    # A: relight macro per seed + pooled
    ax=axs[0,0]; clean(ax)
    xs=np.arange(4); vals=[]; los=[]; his=[]
    for s in SEEDS:
        q=S['by_seed'][s]['SU-Nold']['relight']['psnr']; vals.append(q['mean']); los.append(q['mean']-q['ci'][0]); his.append(q['ci'][1]-q['mean'])
    q=S['pooled']['SU-Nold']['relight']['psnr']; vals.append(q['mean']); los.append(q['mean']-q['ci'][0]); his.append(q['ci'][1]-q['mean'])
    cols=[COL[s] for s in SEEDS]+[COL['pooled']]
    bars=ax.bar(xs,vals,color=cols,width=.62,zorder=3)
    ax.errorbar(xs,vals,yerr=[los,his],fmt='none',ecolor='#142E47',capsize=4,lw=1.2,zorder=4)
    for x,v in zip(xs,vals): ax.text(x,v+.08,f'{v:+.2f}',ha='center',va='bottom',fontsize=10,color='#142E47',weight='bold')
    ax.axhline(0,color='#7A8791',lw=1)
    ax.set_xticks(xs,['seed\n123','seed\n2027','seed\n3407','pooled']); ax.set_ylabel('SU − Nold PSNR (dB)')
    ax.set_title('A  重光照宏平均 PSNR：三种子均正，合并 95%CI > 0',loc='left',fontsize=12,color='#142E47',weight='bold')
    ax.set_ylim(0,3.05)
    # B pooled per env + seed dots
    ax=axs[0,1]; clean(ax)
    xs=np.arange(3); vals=[]; los=[]; his=[]
    for e in ENVS:
        q=S['pooled']['SU-Nold']['relight']['psnr']['by_env'][e]; vals.append(q['mean']); los.append(q['mean']-q['ci'][0]); his.append(q['ci'][1]-q['mean'])
    ax.bar(xs,vals,color=['#4C78A8','#4C78A8','#4C78A8'],width=.58,zorder=3,alpha=.85)
    ax.errorbar(xs,vals,yerr=[los,his],fmt='none',ecolor='#142E47',capsize=4,lw=1.2,zorder=4)
    for i,e in enumerate(ENVS):
        for si,s in enumerate(SEEDS):
            v=S['by_seed'][s]['SU-Nold']['relight']['psnr']['by_env'][e]['mean']
            ax.scatter(i+(si-1)*.12,v,s=34,color=COL[s],edgecolor='white',linewidth=.8,zorder=5)
        ax.text(i,vals[i]+.09,f'{vals[i]:+.2f}',ha='center',va='bottom',fontsize=10,color='#142E47',weight='bold')
    ax.set_xticks(xs,ENVLAB); ax.set_ylabel('SU − Nold PSNR (dB)'); ax.set_ylim(0,3.05)
    ax.set_title('B  重光照逐环境合并差异（点=三种子；误差棒=95%CI）',loc='left',fontsize=12,color='#142E47',weight='bold')
    # C novel rotation
    ax=axs[1,0]; clean(ax)
    rots=['0°','90°','180°','270°']; x=np.arange(4); w=.24
    for si,s in enumerate(SEEDS):
        y=S['by_seed'][s]['SU-Nold']['novel']['psnr']['by_rotation']
        ax.bar(x+(si-1)*w,y,width=w*.9,color=COL[s],label=f'seed {s}',zorder=3)
    ax.axhline(0,color='#7A8791',lw=1)
    ax.set_xticks(x,rots); ax.set_ylabel('SU − Nold PSNR (dB)')
    ax.set_title('C  新视角按旋转组：180° 三种子均明显退化',loc='left',fontsize=12,color='#142E47',weight='bold')
    ax.legend(frameon=False,ncol=3,loc='lower left',fontsize=9)
    ax.annotate('180°  pooled −2.46 dB',xy=(2,-2.46),xytext=(2.25,-3.0),ha='center',fontsize=9,color='#AD4436',weight='bold',
                arrowprops=dict(arrowstyle='->',color='#AD4436',lw=1))
    ax.set_ylim(-3.5,1.7)
    # D speedup
    ax=axs[1,1]; clean(ax)
    xs=np.arange(3); vals=S['hot_Nold_over_SU']
    ax.bar(xs,vals,color=[COL[s] for s in SEEDS],width=.55,zorder=3)
    for x,v in zip(xs,vals): ax.text(x,v+.5,f'{v:.2f}×',ha='center',va='bottom',fontsize=11,color='#142E47',weight='bold')
    ax.set_ylim(0,45); ax.set_xticks(xs,['seed 123','seed 2027','seed 3407']); ax.set_ylabel('Nold / SU 热渲染时间比')
    ax.set_title('D  新视角热渲染加速（20 帧均值；峰值 4338 vs 5340 MiB）',loc='left',fontsize=12,color='#142E47',weight='bold')
    fig.suptitle('§5.15 固定 SU Emitter 跨训练种子复现（Head；3 个训练种子；20 个相机）',x=.02,ha='left',fontsize=15,color='#142E47',weight='bold')
    fig.text(.02,.015,'数据：scores515.json；Nold 仅评估一次；每次 bootstrap 联动全部种子/渲染种子/环境，仅重采样相机；区间不代表跨场景泛化。',fontsize=9,color='#435E72')
    fig.tight_layout(rect=[0,0.035,1,.94]); fig.savefig(RUN/'summary515.png',dpi=150); plt.close(fig)
if __name__=='__main__': main()

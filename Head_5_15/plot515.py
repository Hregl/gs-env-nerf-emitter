"""Plot the locked 5.14 secondary analysis, without loading any dataset."""
import argparse,json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
P=Path(__file__).resolve().parent
def draw(out,font=None):
    if font:
        fm.fontManager.addfont(font)
        name=fm.FontProperties(fname=font).get_name()
    else:
        name=next((f.name for f in fm.fontManager.ttflist if any(s in f.name for s in
                  ('Noto Sans CJK','Microsoft YaHei','Source Han Sans','SimHei','PingFang'))),'sans-serif')
    plt.rcParams.update({'font.family':name,'axes.unicode_minus':False,'font.size':12})
    z=json.loads((P/'reference514.json').read_text(encoding='utf8'))
    c=z['pairs']['SU-Nold']
    q=c['relight']['psnr']
    r=np.array([b['by_view'] for b in q['by_env'].values()]+[q['by_view']])
    n=np.array(c['novel']['psnr']['by_view'])
    navy='#142E47'
    gray='#435E72'
    pos='#006D68'
    neg='#AD4436'
    fig=plt.figure(figsize=(15.7,9.1),facecolor='white')
    def label(x,y,t,size,col=navy,w='normal',align='left'):
        fig.text(x,y,t,fontsize=size,color=col,weight=w,va='center',ha=align)
    label(.035,.952,'Head   /   SU 相对原作者 NeRF 的 PSNR 变化',23,navy,'bold')
    label(.98,.95,'§5.14     ·     SU 训练种子 42     ·     dB',13,gray,align='right')
    label(.035,.886,'原场景新视角     −0.74 dB',17,navy,'bold')
    label(.98,.884,'同一视角先平均两个渲染种子。正值表示 SU 得分更高。',12,gray,align='right')
    ax=fig.add_axes([.081,.564,.899,.265])
    for i,m in enumerate(c['novel']['psnr']['by_rotation']):
        ax.axvspan(i*5-.5,i*5+4.5,color=['#F4F7FA','#EBF1F6'][i%2],lw=0)
        ax.text(2+i*5,5.18,f'{i*90}°    {m:+.2f}',ha='center',va='center',fontsize=13,color=navy,weight='bold')
    ax.set_xlim(-.5,19.5)
    ax.set_ylim(-10.5,6.15)
    ax.set_xticks(range(20),z['novel_view_order'])
    ax.set_yticks([-8,-4,0,4])
    ax.axhline(0,color=gray,lw=1.1)
    ax.bar(np.arange(20),n,width=.65,color=[pos if i>=0 else neg for i in n])
    for i,v in enumerate(n):
        ax.text(i,v+(.65 if v>=0 else -.76),f'{v:+.1f}',color=pos if v>=0 else neg,
                fontsize=11,ha='center',va='center')
    ax.tick_params(length=0,labelsize=11,labelcolor=gray,pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    label(.035,.461,'相同 XML 环境下重光照     +1.75 dB',17,navy,'bold')
    label(.98,.46,'三套环境共用同一组 20 个相机位置，逐环境各胜 18 帧。',12,gray,align='right')
    ax=fig.add_axes([.122,.206,.858,.205])
    cmap=LinearSegmentedColormap.from_list('paired',[neg,'#FAF8F4',pos])
    ax.imshow(r,cmap=cmap,norm=TwoSlopeNorm(vmin=-5,vcenter=0,vmax=5),aspect='auto')
    for i,row in enumerate(r):
        for j,v in enumerate(row):
            ax.text(j,i,f'{v:+.1f}',fontsize=11,ha='center',va='center',
                    color='white' if abs(v)>2.8 else navy,weight='bold' if i==3 else 'normal')
    for i in range(19):ax.axvline(i+.5,color='white',lw=1.8)
    for i in range(3):ax.axhline(i+.5,color='white',lw=3.5 if i==2 else 1.8)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.set_yticks(range(4),['lythwood','ballroom','cathedral*','相机均值'])
    ax.set_xticks(range(20),z['relight_view_order'])
    ax.tick_params(length=0,pad=7,labelsize=11,labelcolor=gray)
    for j in (15,16):
        ax.get_xticklabels()[j].set_color(neg)
        ax.get_xticklabels()[j].set_weight('bold')
    label(.035,.102,'按相机配对重采样，重光照均值差的 95% 区间为 [+0.81, +2.53] dB。逐一去掉任意一个相机，均值差仍在 +1.63 至 +2.03 dB 之间。',13,navy)
    label(.035,.049,'两图使用不同的相机集合。* cathedral_prerotate。区间只描述既定模型与三个环境下的视角变化。数据取自 382232c，SU 为原实验的次要对照。',11,gray)
    fig.savefig(out,dpi=134)
    plt.close(fig)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--font')
    a.add_argument('--out',default=P/'audit514.png')
    args=a.parse_args()
    draw(args.out,args.font)


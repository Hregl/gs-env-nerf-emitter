"""Make the descriptive figure from the §5.13 CPU audit. Requires matplotlib and a CJK font."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from pathlib import Path
from audit514 import read
root=Path(__file__).parent
r=read(root/'reference513.json')
font=next((f for f in ['Noto Sans CJK SC','Microsoft YaHei','PingFang SC','SimHei','Noto Sans CJK JP'] if f in {k.name for k in font_manager.fontManager.ttflist}),None)
if not font:raise RuntimeError('No CJK font. See the prerendered chart in the package.')
plt.rcParams.update({'font.family':font,'font.size':10,'axes.unicode_minus':False})
fig=plt.figure(figsize=(12.4,7.1),dpi=160,facecolor='white')
navy='#152D46';muted='#4F6578';blue='#036A99';teal='#00816B';red='#B44520'
def label(x,y,s,size=11,c=navy,b=False):
    fig.text(x,y,s,fontsize=size,fontweight='bold' if b else 'normal',va='center',color=c)
label(.052,.942,'HEAD   /   §5.13     •     16 个训练内视角，2 个渲染种子，256 spp',10,muted)
label(.052,.873,'相比原版 NeRF，SF、SU 渲染快约 38 倍，PSNR 低 1.01–1.41 dB',19,navy,True)
label(.052,.784,'01    六系统的平均画质与热渲染时间',12,navy,True)
label(.547,.784,'02    同一视角下的 PSNR 差值和 95% 区间',12,navy,True)
a=fig.add_axes([.100,.255,.332,.426]); b=fig.add_axes([.646,.255,.308,.426])
for ax in [a,b]:
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5,colors=muted)
    ax.grid(axis='x',color='#DEE7EF',lw=.8);ax.set_axisbelow(True)
arms=['Nold','SU','SF','J','A','N'];co=[navy,teal,blue,'#547795','#8199AD',red]
for i,(k,c) in enumerate(zip(arms,co)):
    x=r['mean'][k]['psnr'];y=5-i
    a.hlines(y,22,x,color=c,lw=2)
    a.scatter(x,y,s=54,c=c,zorder=3)
    a.text(x-.36,y+.22,f'{x:.2f}',ha='right',color=c,size=10,fontweight='bold')
    a.text(39.7,y,f"{r['hot_s'][k][0]:.2f}",color=c,ha='right',va='center',size=10)
a.set_xlim(22,36.3);a.set_ylim(-.55,5.7);a.set_yticks(range(6),arms[::-1]);a.set_xticks(np.arange(22,37,2))
a.set_xlabel('PSNR（dB）',color=muted,labelpad=9)
a.text(39.7,5.85,'秒 / 帧',size=9,ha='right',color=muted)
keys=['SF-Nold','SU-Nold','J-A','SF-J','SU-J','SF-SU']
b.axvline(0,c=navy,lw=1.1)
for i,k in enumerate(keys):
    m=r['paired'][k]['psnr'];x=m['mean'];l,h=m['ci'];y=5-i
    c=[blue,teal,navy,blue,teal,'#657989'][i]
    b.errorbar(x,y,xerr=np.array([[x-l],[h-x]]),fmt='o',capsize=4,color=c,lw=1.7)
    b.text(x,y+.21,f'{x:+.2f}',color=c,ha='center',fontsize=10,fontweight='bold')
b.set_yticks(range(6),[k.replace('-',' − ') for k in keys[::-1]])
b.set_xlim(-2.8,3.55);b.set_ylim(-.55,5.7);b.set_xlabel('PSNR 差值（dB）',color=muted,labelpad=9)
fig.add_artist(plt.Line2D([.052,.956],[.152,.152],color='#CCD9E0'))
label(.052,.107,'Nold 为原作者 v3，N 为新训 NeRF。SF 是预先指定的主方案，SU 是联合监督对照。',10,muted)
label(.052,.059,'每帧先平均两个渲染种子，再按旋转组重采样。区间仅反映视角差异。所有 16 帧均参与过物体训练。',10,muted)
fig.savefig(root/'audit513.png')

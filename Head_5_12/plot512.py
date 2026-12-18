"""Regenerate the audit chart using the reference JSON or an independent audit output."""
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--src',type=Path,default=Path(__file__).with_name('reference512.json'))
p.add_argument('--out',type=Path,default=Path(__file__).with_name('audit512.png'))
a=p.parse_args()
d=json.loads(a.src.read_text(encoding='utf8'))
families={f.name for f in font_manager.fontManager.ttflist}
fn=next((s for s in ['Noto Sans CJK SC','Microsoft YaHei','PingFang SC','SimHei','Noto Sans CJK JP'] if s in families),None)
if not fn:raise ValueError('Install a CJK font to regenerate. The package contains a rendered PNG.')
plt.rcParams.update({'font.family':fn,'axes.unicode_minus':False,'font.size':11})
ink='#142B43';muted='#52677B';cl=['#066C9D','#CE551F'];hs=['gs','nerf']
fig=plt.figure(figsize=(13,7.5),dpi=155,facecolor='white')
def tx(x,y,v,s=11,c=ink,w='normal'):
    fig.text(x,y,v,color=c,fontsize=s,fontweight=w,va='center')
tx(.055,.944,'Head  /  §5.11     •     d0b613b     /     16 个内部视角，双种子，256 spp',10,muted)
tx(.055,.874,'相机外区替换的收益集中在少数帧',22,w='bold')
tx(.055,.81,'每帧官方 PSNR 差值  JC − J  （dB）         JC 仅将椭圆外相机直视路径改用 NeRF 光',11,muted)
ax=fig.add_axes([.075,.374,.87,.375])
for x in [3.5,7.5,11.5]:ax.axvline(x,c='#CCDAE4',ls='--',lw=.9)
for j,h in enumerate(hs):
    y=np.array(d['contrast'][h]['JC-J']['psnr']['values'])
    x=np.arange(len(y))+(j-.5)*.35
    ax.bar(x,y,.32,color=cl[j],zorder=3)
    for xx,yy in zip(x,y):
        if yy>1.9:ax.text(xx,yy+.085,'%.2f'%yy,ha='center',color=cl[j],size=9,fontweight='bold')
    tx(.60+.18*j,.875,['●  GS 宿主','●  NeRF 宿主'][j],12,cl[j],'bold')
ax.axhline(0,color=ink,lw=.8)
ax.set_xlim(-.6,15.6);ax.set_ylim(-.55,5.85)
ax.set_xticks(range(16),d['frames'])
ax.set_yticks(range(6))
ax.tick_params(length=0,pad=6,colors=muted,labelsize=10)
ax.grid(axis='y',color='#E0E9ED',lw=.75);ax.spines[:].set_visible(False)
for i in range(4):
    ax.text(i*4+1.5,-1.51,str(i*90)+'°',ha='center',color=muted,size=10)
fig.add_artist(plt.Line2D([.055,.945],[.245,.245],color='#C9D9E3',lw=.9))
for i,(label,fmt) in enumerate([('平均增益','mean'),('中位增益','median'),('增益为正','positive')]):
    tx(.06+i*.292,.202,label,11,muted)
    for j,h in enumerate(hs):
        val=d['contrast'][h]['JC-J']['psnr'][fmt]
        tx(.06+i*.292+.127*j,.144,(f'{val}/16' if i==2 else f'{val:+.3f} dB'),14,cl[j],'bold')
tx(.06,.057,'两宿主同帧均改善 10/16。相机路径替换用于诊断，未测量新的纯 GS 候选。',10,muted)
fig.savefig(a.out,dpi=155)

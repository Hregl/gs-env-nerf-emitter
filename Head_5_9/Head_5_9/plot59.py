"""Plot the observed §5.8 paired contrasts. Requires a Chinese font and Matplotlib."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from audit59 import FRAMES,read
d=Path(__file__).resolve().parent
a=read(d/'audit59.json')
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Noto Sans CJK JP","Microsoft YaHei","SimHei","DejaVu Sans"],
                     "axes.unicode_minus":False,"font.size":11})
ink="#152f47"
gray="#4a6379"
c1="#02756f"
c2="#b74d22"
fig,axs=plt.subplots(1,2,figsize=(13.5,7.85))
fig.subplots_adjust(top=.748,bottom=.20,left=.08,right=.96,wspace=.19)
fig.text(.043,.917,"同样替换光源，两个冻结物体的反应有何不同？",size=21,color=ink,weight="bold")
fig.text(.043,.85,"●  GS 光训练的物体",color=c1,size=12)
fig.text(.24,.85,"●  NeRF 光训练的物体",color=c2,size=12)
fig.text(.68,.85,"官方 PSNR 变化（dB）    256 spp    双种子",color=gray,size=11)
for ax,key,title in zip(axs,["O256-A256","N256-O256"],["只替换椭圆内物体路径   O − A","继续替换其余全部路径   N − O"]):
    gs,ne=[a["hosts"][h]["scores"][key] for h in ("gs","nerf")]
    z,w=[np.array([m["frame_db"][f] for f in FRAMES]) for m in [gs,ne]]
    y=np.arange(16)
    for j in [4,12]:
        ax.axhspan(j-.5,j+3.5,color="#f0f5f8",zorder=-2)
    ax.axvline(0,color=ink,lw=1.)
    ax.hlines(y,z,w,color='#adc2d1',lw=2)
    ax.scatter(z,y,color=c1,s=41,zorder=3)
    ax.scatter(w,y,color=c2,s=28,zorder=4)
    ax.set_yticks(y,FRAMES,color=ink)
    ax.set_xticks(np.arange(-9,10,3))
    ax.set_ylim(15.5,-.5)
    ax.set_xlim(-9.3,9.3)
    ax.grid(axis='x',alpha=.20)
    ax.tick_params(length=0,pad=6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title,loc="left",size=13,pad=13,color=ink)
    ax.text(.0,-.138,"平均   %+.3f dB"%z.mean(),transform=ax.transAxes,color=c1,size=12,weight="bold")
    ax.text(.45,-.138,"平均   %+.3f dB"%w.mean(),transform=ax.transAxes,color=c2,size=12,weight="bold")
fig.text(.043,.047,"A 为纯 GS，O 只替换椭圆内物体受光查询，N 为完整 NeRF。右图包含椭圆外照明与直视环境，不能单独归因于远场。    §5.8   44b97bb",size=10,color=gray)
fig.savefig(d/'paired59.png',dpi=165,facecolor='white')

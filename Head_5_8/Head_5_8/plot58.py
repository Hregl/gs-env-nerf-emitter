"""Optional chart. Requires Matplotlib and a Chinese font."""
from pathlib import Path
import json
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
dirpath=Path(__file__).resolve().parent
d=json.loads((dirpath/'audit58.json').read_text(encoding="utf-8"))
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Noto Sans CJK JP","Microsoft YaHei","SimHei","DejaVu Sans"],
                     "axes.unicode_minus":False,"font.size":11})
ink="#142d42"
muted="#435d71"
orange="#bc4b23"
teal="#007967"
fig,axes=plt.subplots(1,2,figsize=(13.2,7.7))
fig.subplots_adjust(left=.08,right=.97,top=.755,bottom=.19,wspace=.22)
fig.text(.045,.925,"换灯后，两个宿主的 16 帧方差估计都下降了",size=21,weight="bold",color=ink)
fig.text(.045,.87,"每帧方差估计除以该帧 A 的线性前景 MSE，两种灯共用分母。每条线连接同一帧的两次测量。",size=12,color=muted)
for ax,host,label in zip(axes,["gs","nerf"],["GS 训练的物体","NeRF 训练的物体"]):
    r=d["hosts"][host]
    frames=d["frames"]
    seq=[r["A_to_O"]["per_frame"][f] for f in frames]
    a=np.array([x["A_V_M"] for x in seq])*100
    b=a-np.array([x["drop_norm_M_C_V"][2] for x in seq])*100
    y=np.arange(16)
    for i in [3,4]:
        ax.axhspan(i-.45,i+.45,color="#fef2dc")
    ax.hlines(y,b,a,color="#aabfce",lw=2.7)
    ax.scatter(a,y,color=orange,s=39,zorder=3)
    ax.scatter(b,y,color=teal,s=28,zorder=4)
    ax.set_yticks(y,frames,color=ink)
    ax.set_xlim(-1,101)
    ax.set_xticks(range(0,101,20),[str(i)+"%" for i in range(0,101,20)],color=muted)
    ax.set_ylim(15.6,-.6)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x",alpha=.3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(label+"    平均下降 %.1f 个百分点"%np.mean(a-b),size=13,loc="left",pad=12,color=ink)
fig.text(.045,.098,"●  A   原始 GS 光",color=orange,weight="bold",size=11)
fig.text(.22,.098,"●  O   仅将物体受光的椭圆内查询换成 NeRF",color=teal,weight="bold",size=11)
fig.text(.045,.046,"浅黄色两帧占 A 各帧 MSE 之和的 99.70% / 99.53%。双种子估计仅用于线性域诊断，无法直接换算为官方 PSNR 增益。    §5.7   f37a720",size=10,color=muted)
fig.savefig(dirpath/'paired58.png',dpi=160,facecolor="white")

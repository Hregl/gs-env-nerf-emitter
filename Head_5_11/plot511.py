"""Optional chart of the historical archive. Requires matplotlib and a CJK font."""
from pathlib import Path
from audit511 import read
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
src=Path(__file__).resolve().parent
a=read(src/'reference511.json')
for family in ['Noto Sans CJK SC','Microsoft YaHei','SimHei','PingFang SC','Noto Sans CJK JP']:
    if any(f.name==family for f in fm.fontManager.ttflist):break
plt.rcParams.update({'font.family':family,'axes.unicode_minus':False,'font.size':12})
fig=plt.figure(figsize=(14,8.3),facecolor='#F6F8FB')
navy='#122943'; muted='#486078'; dark='#1167A6'; orange='#BE4B19'
def label(x,y,t,size=13,color=navy,bold=False):
    fig.text(x,y,t,fontsize=size,color=color,va='center',weight='bold' if bold else 'normal')
label(.045,.925,'椭圆外光照的宿主差异与近灯命中份额',24,navy,True)
label(.046,.87,'Head  §5.10     /     1fe115f     /     近灯命中包含发光被裁掉的路径。两张图的样本范围与计量单位不同。',12,muted)
label(.046,.778,'物体照明的替换效果  E_J',16,navy,True)
label(.046,.731,'16 帧，256 spp，双种子均值与分层 95% 区间，单位 dB',11,muted)
label(.548,.778,'椭圆外近灯命中的差异份额',16,navy,True)
label(.548,.731,'8 帧，64 spp，含相机直视和物体照明，按每帧绝对亮度差统计',11,muted)
ax=fig.add_axes([.11,.224,.345,.45],facecolor='none')
ay=fig.add_axes([.608,.224,.335,.45],facecolor='none')
for u in (ax,ay):
    for v in u.spines.values():v.set_visible(False)
    u.grid(axis='x',color='#DDE5ED',linewidth=1)
    u.tick_params(axis='both',length=0,pad=7,colors=muted,labelsize=11)
    u.set_axisbelow(True)
ax.set_xlim(-3,4.4);ax.set_ylim(-.4,3.8)
ax.set_xticks([-3,-2,-1,0,1,2,3,4])
ax.set_yticks([3,1.68,.35],['GS 宿主','NeRF 宿主','宿主差'])
ax.axvline(0,color='#899EB0',lw=1.1)
for host,y,col in zip(['gs','nerf','H'],[3,1.68,.35],[dark,orange,navy]):
    r=a['contrasts'][host]['jE']['psnr'];m=r['mean'];l,h=r['ci']
    ax.plot([l,h],[y,y],lw=4,c=col,solid_capstyle='round')
    ax.scatter([m],[y],s=155,color=col,edgecolors='white',lw=2,zorder=3)
    ax.text(m,y+.26,f'{m:+.2f}',color=col,ha='center',weight='bold',fontsize=15)
    ax.text(m,y-.355,f'[{l:+.2f}, {h:+.2f}]',color=muted,ha='center',fontsize=11)
rs=a['probe'];names=list(rs['gs']['frames']);yy=np.arange(len(names))
for h,dy,col in zip(['gs','nerf'],[-.14,.14],[dark,orange]):
    x=np.array([rs[h]['frames'][s]['near_fraction'] for s in names])*100
    ay.barh(yy+dy,x,height=.24,color=col)
    if h=='gs':
        for y,v in zip(yy,x):ay.text(v+1.2,y-.1,f'{v:.1f}%',va='center',fontsize=10,color=dark)
ay.set_yticks(yy,names);ay.set_xlim(0,102);ay.set_ylim(7.5,-.5)
ay.set_xticks([0,25,50,75,100],['0','25%','50%','75%','100%'])
ay.get_yticklabels()[5].set_weight('bold');ay.get_yticklabels()[5].set_color(navy)
label(.048,.132,'16 帧的宿主差均为正，方向一致。',13,navy,True)
label(.048,.082,'宿主差按同帧 NeRF 宿主减 GS 宿主计算。',11,muted)
label(.55,.132,'0116 贡献了约 81% 的近灯命中差异总量。',13,navy,True)
label(.55,.082,'蓝色为 GS 宿主，橙色为 NeRF 宿主。标注给出蓝条数值。',11,muted)
fig.savefig(src/'audit511.png',dpi=150)

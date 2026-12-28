"""Draw the headline comparisons from the audit tables."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
pairs=pd.read_csv(root/'paired.csv')
groups=pd.read_csv(root/'subsets.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':'#112f43','axes.labelcolor':'#465f71',
                     'xtick.color':'#476074','ytick.color':'#112f43','font.size':10})
fig,axes=plt.subplots(1,2,figsize=(12,5.5))
fig.subplots_adjust(left=.105,right=.964,wspace=.58,top=.71,bottom=.23)
fig.text(.025,.925,'Khi nào tin tức giúp dự báo biến động?',fontsize=20,fontweight='bold')
fig.text(.026,.86,'Chênh lệch QLIKE trên Test tháng 3–12/2025   •   Điểm âm có lợi cho mô hình đứng trước',fontsize=11)
for i,(c,col) in enumerate([('study','#067b72'),('preperiod','#6558be')]):
    ps=pairs[pairs.cohort==c].set_index(['variant','baseline'])
    keys=[('U-P','M0'),('U-P','M1'),('U-S','U-P'),('W-S','U-S')]
    data=ps.loc[keys]
    y=np.arange(4)[::-1]+.11*(-1)**i
    axes[0].errorbar(1000*data.delta,y,xerr=1000*np.array([data.delta-data.lo95,data.hi95-data.delta]),
                     fmt='o',color=col,capsize=4,lw=2,label=c.capitalize(),ms=6)
    g=groups[(groups.cohort==c)&(groups.variant=='U-P')&(groups.baseline=='M0')].set_index('subset')
    values=1000*g.loc[['fresh','older_only','none_10'],'delta'].values
    y=np.arange(3)[::-1]+.155*(-1)**i
    axes[1].barh(y,values,height=.27,color=col)
    for yy,val in zip(y,values):
        axes[1].text(val+(-.5 if val<0 else .5),yy,f'{val:+.2f}'.replace('.',','),fontsize=9,
                     va='center',ha='right' if val<0 else 'left',color=col,fontweight='bold')
axes[0].set_yticks(range(4),['W-S − U-S','U-S − U-P','U-P − M1','U-P − M0'])
axes[1].set_yticks(range(3),['Không tin\ntrong 10 phiên','Chỉ có tin cũ\ntrong cửa sổ','Có tin mới'])
axes[0].set_xlim(-9,4)
axes[1].set_xlim(-33,14)
axes[0].set_ylim(-.5,3.5)
axes[1].set_ylim(-.5,2.5)
for ax,title in zip(axes,['So sánh từng cặp, khoảng 95%','U-P trừ M0 theo thời điểm có tin']):
    ax.set_title(title,loc='left',pad=15,fontweight='bold',fontsize=12)
    ax.spines[:].set_visible(False)
    ax.axvline(0,color='#738594',lw=1)
    ax.grid(axis='x',color='#e5ebef')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=7)
    ax.set_xlabel('Δ QLIKE × 1.000',labelpad=8)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.015,.04),ncol=2,frameon=False)
fig.text(.340,.077,'Khoảng 95% từng cặp dùng bootstrap theo khối 10 phiên, chưa hiệu chỉnh đa kiểm định.',fontsize=9,color='#476074')
fig.text(.340,.036,'U-P so với M0 ở Preperiod và phân tích theo thời điểm có tin là kết quả thăm dò.',fontsize=9,color='#476074')
fig.savefig(root/'comparison.png',dpi=160,facecolor='white')

from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
table=pd.read_csv(root/'comparison.csv')
months=pd.read_csv(root/'months.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#15334a','xtick.color':'#405b71','ytick.color':'#233f52','axes.labelcolor':'#385167'})
fig,(a,b)=plt.subplots(1,2,figsize=(13,5.7),gridspec_kw={'width_ratios':[.92,1.27]})
fig.subplots_adjust(left=.105,bottom=.25,top=.73,right=.976,wspace=.33)
fig.text(.028,.92,'Gate-U-P giữ được lợi thế dự báo trong năm 2026',fontsize=21,weight='bold')
fig.text(.03,.852,'233 phiên từ 19/01 đến 25/12   •   Cả hai biểu đồ đều lấy M0 làm mốc   •   Giá trị dương là cải thiện',fontsize=12)
palette=['#007764','#6a58b4']
for i,c in enumerate(['preperiod','study']):
    df=table[table.cohort==c].set_index('variant').loc[['M1','U-P','Gate-M1','Gate-U-P']]
    y=np.arange(4)[::-1]+(.16 if i==0 else -.16)
    a.barh(y,df.gain_pct,height=.275,color=palette[i])
    for v,yy in zip(df.gain_pct,y):
        a.text(v+.013,yy,('%.3f%%'%v).replace('.',','),va='center',fontsize=10,weight='bold',color=palette[i])
    m=months[(months.cohort==c)&(months.baseline=='M0')].sort_values('month')
    b.bar(np.arange(1,13)+(i-.5)*.39,-1000*m.delta,width=.36,color=palette[i])
a.set_yticks(range(4),['Gate-U-P','Gate-M1','U-P','M1'])
a.set_xlim(0,1.065)
a.set_xticks([0,.25,.5,.75,1],['0','0,25','0,50','0,75','1,00'])
a.set_xlabel('Mức giảm QLIKE tương đối (%)',labelpad=9)
b.set_xticks(range(1,13))
b.set_xlim(.4,12.6)
b.set_ylim(-1.6,12.7)
b.axhline(0,color='#597182',lw=.9)
b.set_xlabel('Tháng trong năm 2026',labelpad=9)
for ax,axis,title in [(a,'x','Mức cải thiện cả kỳ'),(b,'y','QLIKE của M0 trừ Gate-U-P, nhân 1.000')]:
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color='#e0e9ed')
    ax.set_title(title,loc='left',pad=13,weight='bold',fontsize=13)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
fig.legend(handles=[Patch(color=x,label=s) for x,s in zip(palette,['Preperiod','Study'])],ncol=2,loc='lower left',bbox_to_anchor=(.018,.042),frameon=False)
fig.text(.30,.078,'Gate-U-P thắng M0 ở 12/12 tháng Preperiod và 8/12 tháng Study. Tháng 1 và 12 chỉ tính phần có dữ liệu.',fontsize=10,color='#385167')
fig.savefig(root/'forecast_2026.png',dpi=140,facecolor='white')

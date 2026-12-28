"""Generate the primary comparison from the audited Phase E reports."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
from matplotlib.ticker import FuncFormatter

base=Path(__file__).resolve().parent
def table(key):
    return pd.read_csv(base/(key+'.csv')).query('cohort=="preperiod"')
nav=table('nav_2026')
d=table('strategies').query('year==2026').set_index('strategy')
t=table('paired')
ink='#132e48'; grey='#50667a'; green='#007969'; orange='#bb542b'; blue='#326da4'
plt.rcParams.update({'font.size':10.5,'text.color':ink,'axes.labelcolor':grey,
    'xtick.color':grey,'ytick.color':ink,'axes.edgecolor':'none','font.family':'DejaVu Sans'})
fig=plt.figure(figsize=(12,8.3),facecolor='#f5f8fa')
fig.text(.06,.94,'VIEVOLATILITY    /    E1–E4         •         PREPERIOD     19.01 – 25.12.2026',color=green,weight='bold',size=10)
fig.text(.06,.88,'P1 giữ lại nhiều vốn nhất. P6 và M0 đi gần như cùng nhau.',weight='bold',size=19)
fig.text(.06,.837,'Vốn ban đầu 100 triệu đồng   •   233 phiên   •   Tái cân bằng hằng ngày   •   Phí 0,10% mỗi chiều',color=grey,size=11)
a=fig.add_axes([.075,.495,.86,.26])
b=fig.add_axes([.114,.133,.348,.24])
c=fig.add_axes([.593,.133,.337,.24])
for ax in [a,b,c]:
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis='y' if ax==a else 'x',color='#dae4eb',lw=.75)
dates=pd.to_datetime(nav.date)
for s,color,label,style in [('P1',green,'P1 · Lịch sử 22 phiên','-'),('P6',orange,'P6 · Gate-U-P','-'),('P2',ink,'P2 · M0','--')]:
    a.plot(dates,nav[s]/1e6,color=color,label=label,lw=1.35 if s=='P2' else 2,ls=style)
a.xaxis.set_major_locator(md.MonthLocator())
a.xaxis.set_major_formatter(md.DateFormatter('T%m'))
a.set_xlim(pd.Timestamp('2026-01-01'),pd.Timestamp('2026-12-31'))
a.set_yticks([70,80,90,100])
a.legend(ncol=3,loc='lower right',bbox_to_anchor=(1,1.0),frameon=False,fontsize=10)
a.text(0,1.06,'NAV sau phí  /  triệu đồng',transform=a.transAxes,weight='bold')
fig.text(.065,.404,'Lợi nhuận ròng từng chiến lược (%)',weight='bold',size=12)
fig.text(.55,.404,'P6 có giảm biến động năm hóa?',weight='bold',size=12)
names=['P1','P0','P4','P6','P7','P3','P5','P2']
for i,s in enumerate(names):
    v=d.loc[s,'net_return_pct']
    col={'P1':green,'P6':orange,'P2':ink}.get(s,blue)
    b.scatter(v,i,color=col,s=45,zorder=4)
    b.text(v+.08,i,format(v,'.3f').replace('.',','),va='center',size=9.7,color=col)
b.set_yticks(range(8),names)
b.set_xlim(-31.85,-29.53); b.set_ylim(7.65,-.65)
b.set_xticks([-31.5,-31,-30.5,-30])
b.xaxis.set_major_formatter(FuncFormatter(lambda x,_:('%g'%x).replace('.',',')))
c.axvline(0,color=ink,lw=1.25,ls='--')
for i,row in enumerate(t.itertuples()):
    c.plot([row.lo95_pp,row.hi95_pp],[i,i],color=orange,lw=2.5,marker='|',ms=10)
    c.scatter(row.delta_vol_pp,i,s=55,color=orange,zorder=3)
    c.text(row.delta_vol_pp,i-.21,format(row.delta_vol_pp,'+.4f').replace('.',','),ha='center',fontsize=10,color=orange,weight='bold')
c.set_yticks([0,1,2],['so P2','so P5','so P7'])
c.set_ylim(2.45,-.64);c.set_xlim(-.012,.039)
c.set_xticks([-.01,0,.01,.02,.03]);c.xaxis.set_major_formatter(FuncFormatter(lambda x,_:('%g'%x).replace('.',',')))
fig.text(.065,.055,'P1 có mức lỗ thấp nhất trong kịch bản chính.',color=grey,size=10)
fig.text(.55,.055,'Chênh lệch theo điểm %. Cả 3 khoảng 95% đều chứa 0.',color=grey,size=10)
fig.savefig(base/'portfolio_2026.png',dpi=160)

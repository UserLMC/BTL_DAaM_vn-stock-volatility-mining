"""Static view of the primary 2026 ledger. Derived solely from audit.py outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
from matplotlib.ticker import FuncFormatter

out=Path(__file__).resolve().parent
nav=pd.read_csv(out/'nav_2026.csv').query('cohort=="preperiod"')
b=pd.read_csv(out/'comparison.csv').query('period==2026 and cohort=="preperiod"').set_index('strategy')
dates=pd.to_datetime(nav.date)
ink='#122d46';green='#007665';orange='#ba4d25';muted='#50667a';blue='#4468a2'
plt.rcParams.update({'font.size':11,'text.color':ink,'xtick.color':muted,'ytick.color':muted,
                     'font.family':'DejaVu Sans','axes.edgecolor':'none'})
fig=plt.figure(figsize=(12,8.4),facecolor='#f5f8fa')
fig.text(.066,.944,'VIEVOLATILITY    /    F1–F4       •       PREPERIOD      19.01 – 25.12.2026',color=green,weight='bold',size=10)
fig.text(.066,.88,'Giữ tỷ lệ cổ phiếu cố định bảo toàn vốn tốt hơn trong kỳ',size=19,weight='bold')
fig.text(.066,.836,'100 triệu đồng ban đầu    •    233 phiên    •    0,10% mỗi chiều    •    VN-Index quy về cùng mốc 100',color=muted)
a=fig.add_axes([.081,.508,.86,.243])
c=fig.add_axes([.081,.313,.86,.121])
x=fig.add_axes([.081,.091,.86,.118])
for ax in [a,c,x]:
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',lw=.8,color='#dfe6ec')
    ax.set_xlim(pd.Timestamp('2026-01-15'),pd.Timestamp('2026-12-31'))
    ax.xaxis.set_major_locator(md.MonthLocator())
    ax.xaxis.set_major_formatter(md.DateFormatter('T%m'))
    if ax!=x:ax.tick_params(labelbottom=False)
for name,color,lw in [('VNINDEX',muted,1.4),('P6',blue,1.4),('P6_FIXED',green,2),('P6_VT',orange,2)]:
    a.plot(dates,nav[name]/1e6,label=name,color=color,lw=lw,ls='--' if name=='VNINDEX' else '-')
a.set_yticks([70,80,90,100])
a.legend(ncol=4,frameon=False,fontsize=10,bbox_to_anchor=(1,1),loc='lower right')
a.text(0,1.065,'NAV sau phí  /  triệu đồng',transform=a.transAxes,weight='bold')
c.fill_between(dates,nav.VT_cash_pct.to_numpy(),color=orange,alpha=.19,lw=0)
c.plot(dates,nav.VT_cash_pct,color=orange,lw=1.4)
c.axhline(12.47942158,color=green,ls='--')
c.set_yticks([0,25,50])
c.set_ylim(-2,55)
c.text(0,1.15,'Tiền mặt P6_VT sau lệnh (%)',transform=c.transAxes,weight='bold')
c.text(1,1.15,'Nét đứt  ·  Mức mục tiêu P6_FIXED 12,48%',transform=c.transAxes,ha='right',color=green,fontsize=10)
gap=(nav.P6_VT-nav.P6_FIXED).values/1e6
x.fill_between(dates,gap,0,color=orange,alpha=.18)
x.plot(dates,gap,color=orange,lw=1.8)
x.set_ylim(-6.5,1)
x.set_yticks([-6,-3,0])
x.text(0,1.15,'Chênh NAV  /  P6_VT trừ P6_FIXED (triệu đồng)',transform=x.transAxes,weight='bold')
x.text(1,1.15,'Cuối kỳ   −5,617 triệu đồng',transform=x.transAxes,ha='right',color=orange,weight='bold')
fig.text(.081,.018,'P6_VT thay tỷ lệ theo rủi ro mục tiêu 15%/năm. P6_FIXED dùng tỷ lệ cổ phiếu 87,52% ước lượng từ kỳ 2025.',fontsize=10,color=muted)
fig.savefig(out/'risk_2026.png',dpi=160)

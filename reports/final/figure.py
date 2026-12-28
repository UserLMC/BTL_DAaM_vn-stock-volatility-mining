from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
def data(k):return pd.read_csv(P/(k+'.csv'))
def v(x):return f'{x:+.2f}'.replace('.',',')
navy='#163147'
green='#007963'
red='#b04431'
blue='#416ca1'
grey='#536b7f'
bg='#f5f8fa'
plt.rcParams.update({'font.size':11,'text.color':navy,'axes.labelcolor':navy,
    'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.spines.right':False,
    'xtick.color':grey,'ytick.color':navy,'font.family':'DejaVu Sans'})
fig=plt.figure(figsize=(13,7.6),facecolor=bg)
fig.text(.045,.934,'VieVolatility    /    Tổng kết thực nghiệm',fontsize=13,color=green,weight='bold')
fig.text(.045,.865,'PhoBERT giảm sai số dự báo, lợi nhuận tăng thêm chưa rõ',fontsize=21,weight='bold')
fig.text(.045,.81,'So sánh P6 với P5. Hai nhánh cùng biết số tin và chỉ chuyển mô hình khi mã có tin mới.',fontsize=12)
tests=data('tests')
groups=[(2025,'preperiod'),(2026,'preperiod'),(2025,'study'),(2026,'study')]
pos=[3,2,1,0]
for i,(left,x,y,title,sub,unit) in enumerate([
    (.166,'P6','P5','Sai số dự báo','Chênh lệch QLIKE  ·  âm là tốt hơn','QLIKE'),
    (.614,'P6_FIXED','P5_FIXED','Lợi nhuận sau phí','Cùng vốn cổ phiếu  ·  dương là tốt hơn','điểm %')]):
    ax=fig.add_axes([left,.285,.337,.363],facecolor='white')
    fig.text(left,.73,title,fontsize=16,weight='bold')
    fig.text(left,.686,sub,color=grey,fontsize=11)
    b=tests[(tests.strategy==x)&(tests.baseline==y)&(tests.metric==['qlike','return_pp'][i])].set_index(['period','cohort']).loc[groups]
    ax.axvline(0,color=navy,lw=1.3,ls='--')
    ax.grid(axis='x',alpha=.18)
    for j,(_,r) in zip(pos,b.iterrows()):
        col=green if r.p_holm<.05 else blue
        ax.plot([r.lo95,r.hi95],[j,j],color=col,lw=2.5,solid_capstyle='round')
        ax.scatter(r.delta,j,s=75,color=col,zorder=3,edgecolor='white')
        label=(f'{r.delta:+.5f}' if i==0 else f'{r.delta:+.3f}').replace('.',',')
        ax.text(r.delta,j+.27,label+(' *' if r.p_holm<.05 else ''),ha='center',weight='bold',color=col)
    ax.set_ylim(-.5,3.62)
    ax.set_yticks(pos,['Preperiod 2025','Preperiod 2026','Study 2025','Study 2026'] if not i else ['2025','2026','2025','2026'])
    if i==0:ax.set_xticks([-.008,-.006,-.004,-.002,0])
    else:ax.set_xticks([-.3,-.2,-.1,0,.1,.2])
    ax.tick_params(axis='both',length=0,pad=8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: ('0' if abs(x)<1e-8 else f'{x:g}').replace('.',',')))
    ax.set_xlabel(unit,labelpad=7)
fig.text(.045,.142,'*  Chỉ Preperiod 2026 có QLIKE giảm đạt ngưỡng 5% sau hiệu chỉnh Holm. Không cặp lợi nhuận nào đạt ngưỡng.',color=green,weight='bold',fontsize=11.5)
fig.text(.045,.088,'Đoạn ngang là khoảng bootstrap 95% riêng từng cặp, chưa hiệu chỉnh. Điểm là chênh lệch P6 trừ P5.',color=grey,fontsize=10.7)
fig.text(.045,.05,'5.000 mẫu ghép theo khối 10 phiên. Hai rổ trùng 25/30 mã. Kết quả hồi cứu, mỗi kỳ bắt đầu lại từ 100 triệu đồng.',color=grey,fontsize=10.7)
fig.savefig(P/'phobert.png',dpi=124)

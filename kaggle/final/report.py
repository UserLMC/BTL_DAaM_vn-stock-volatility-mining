import json
import numpy as np
import pandas as pd
from design import CANDIDATE as A,BASE

def daily(folder,p,names,b,m,budget,net,loss):
    folder.mkdir(exist_ok=True)
    ix=pd.MultiIndex.from_product([p['dates'],names],names=['date','strategy'])
    frame=pd.DataFrame({k:x.ravel() for k,x in b.items() if x.ndim==2},index=ix)
    frame['index_net']=np.repeat(net.VNINDEX.to_numpy(),len(names))
    frame.to_csv(folder/'daily.csv',float_format='%.12g')
    pd.DataFrame(loss,index=p['dates'],columns=BASE[1:]).to_csv(folder/'daily_qlike.csv',index_label='date')
    np.savez_compressed(folder/'ledger.npz',dates=p['dates'],tickers=p['tickers'],strategies=np.array(names),
        weights=b['weights'],trades_vnd=b['trades'],targets=b['targets'],sources=np.array(BASE),budget=budget,
        **{k:m[k] for k in ('risk','old','ew','scale','stress','guard','realized')})
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(3,1,figsize=(11,8),sharex=True)
    days=pd.to_datetime(p['dates'])
    for name,color in zip(['VNINDEX','BUY_HOLD','P1_COST','P5_COST','P6_FIXED',A],
                          ['#72778a','#b49232','#7257b8','#3573af','#d86c42','#008269']):
        nav=np.cumprod(1+net[name].to_numpy())
        for axis,values in zip(ax,[100*nav,100*net[name].rolling(21).std()*np.sqrt(252),
                                100*(nav/np.maximum.accumulate(np.maximum(1,nav))-1)]):
            axis.plot(days,values,label=name,color=color,lw=2 if name==A else 1.1)
    ax[1].axhline(15,color='#333333',ls='--',lw=.9)
    for axis,label in zip(ax,['NAV (gốc 100)','Biến động 21 phiên (%)','Sụt giảm (%)']):
        axis.set_ylabel(label)
        axis.grid(alpha=.18)
    ax[0].legend(ncol=3,fontsize=9)
    fig.suptitle(folder.name+'  ·  Mô phỏng sau phí  ·  10 bps mỗi chiều')
    fig.tight_layout()
    fig.savefig(folder/'summary.png',dpi=120)
    plt.close(fig)

def conclude(out,full,scores,tests,status,capstatus,simulated):
    main=full[full.scenario=='main']
    lines=['# VieVolatility · Kết luận hồi cứu','',
           'Preperiod là phân tích chính. Study dùng kiểm tra độ nhạy, có 25 mã chung. Hai kỳ đều đã được xem trước.',
           'Chênh lệch lợi nhuận và biến động tính bằng điểm phần trăm. QLIKE thấp hơn là tốt hơn.',
           'Kiểm định ghép theo ngày với khối 10 phiên. p đã hiệu chỉnh Holm trong từng kỳ.',
           '']
    if simulated:lines.insert(0,'# DỮ LIỆU KIỂM THỬ · KHÔNG BÁO CÁO')
    decisions=[]
    for (year,c),df in main.groupby(['period','cohort']):
        a=df.set_index('strategy')
        s=scores[(scores.period==year)&(scores.cohort==c)&(scores.subset=='all')].set_index('strategy')
        tab=tests[(tests.period==year)&(tests.cohort==c)&(tests.block==10)]
        def test(metric,x,y):
            return tab[(tab.metric==metric)&(tab.strategy==x)&(tab.baseline==y)].iloc[0]
        q=test('qlike','P6','P5')
        cash=test('return_pp','P6_FIXED','P5_FIXED')
        net=test('return_pp',A,'P5_COST')
        vol=test('vol_pp',A,'P6_FIXED')
        ni=test('noninferiority',A,'P6_FIXED')
        d=a.loc[A]
        group=full[(full.period==year)&(full.cohort==c)]
        risk=group.pivot(index='scenario',columns='strategy',values='vol_pct')
        stable=bool((risk[A]<risk.P6_FIXED).all())
        ok=vol.delta<0 and vol.p_holm<.05 and ni.p_holm<.05 and ni.delta>-1 and stable
        decisions.append(dict(period=year,cohort=c,lower_qlike_vs_count=bool(q.delta<0 and q.p_holm<.05),
            fixed_gain_vs_count=bool(cash.delta>0 and cash.p_holm<.05),stable_risk=stable,
            passes_risk_screen=bool(ok),candidate=A))
        lines.extend([f'## {year} · {c} · {d.sessions} phiên','',
            f'**1. Dự báo biến động.** P6 đạt {s.qlike.P6:.6f}, P5 đạt {s.qlike.P5:.6f}, P2 đạt {s.qlike.P2:.6f}. '
            f'P6 − P5 = {q.delta:+.6f} (p Holm {q.p_holm:.4f}). '
            +('Có bằng chứng P6 giảm sai số so với nhánh đếm tin.' if decisions[-1]['lower_qlike_vs_count'] else
              'Chưa đủ bằng chứng P6 giảm sai số so với nhánh đếm tin.'),'',
            f'**2. Mô phỏng đầu tư.** {A} đạt {d.net_pct:+.2f}% sau phí, biến động {d.vol_pct:.2f}%, '
            f'sụt giảm tối đa {d.max_dd_pct:.2f}%, tiền mặt bình quân {d.mean_cash_pct:.2f}%. '
            f'Mua giữ {a.net_pct.BUY_HOLD:+.2f}%, chia đều {a.net_pct.P0:+.2f}%, VN-Index {a.net_pct.VNINDEX:+.2f}%.','',
            f'Cùng tỷ lệ cổ phiếu cố định, P6 − P5 đạt {cash.delta:+.3f} điểm (p Holm {cash.p_holm:.4f}). '
            f'Khi mỗi nhánh tự điều chỉnh vốn và hạn chế giao dịch, chênh lệch là {net.delta:+.3f} điểm (p Holm {net.p_holm:.4f}).','',
            f'So với P6_FIXED, biến động thay đổi {vol.delta:+.3f} điểm (p Holm {vol.p_holm:.4f}), '
            f'lợi nhuận {ni.delta:+.3f} điểm (p Holm cho biên −1 điểm là {ni.p_holm:.4f}). '
            f'Sai số bám mục tiêu 21 phiên của VT mới {a.rolling_mae_pp.P6_VT:.2f} điểm, VT cũ {a.rolling_mae_pp.P6_FVT:.2f} điểm. '
            +('Đạt tiêu chí sàng lọc rủi ro.' if ok else 'Chưa đạt tiêu chí sàng lọc rủi ro.'),''])
        if year!='forward':
            lot=group[group.scenario=='lots100'].set_index('strategy')
            stress=lot.loc[A]
            lines.extend([f'**Nếu bắt đầu với 100 triệu đồng**, mô phỏng lô 100 và T+2,5 còn {stress.end_nav/1e6:.2f} triệu đồng. '
                f'Tổng phí và trượt giá {stress.fee_vnd/1e6:.3f} triệu. Chênh so với P5_COST {stress.net_pct-lot.net_pct.P5_COST:+.3f} điểm. '
                f'Có {int(stress.cap_breach_days)} phiên vượt trần sau giao dịch. Đây là giá trị cuối kỳ, chưa thanh lý.',''])
        lines.extend(['Có bằng chứng lợi nhuận tăng thêm khi dùng PhoBERT với cùng tỷ lệ vốn cố định.'
            if decisions[-1]['fixed_gain_vs_count'] else
            'Chưa đủ bằng chứng PhoBERT tăng lợi nhuận sau phí khi giữ cùng tỷ lệ vốn cố định.',''])
    lines.extend(['## Phạm vi kết luận','',f'Vốn hóa · {capstatus}. Kiểm chứng 126 phiên · {status}.',
       'Kết quả mô phỏng không chứng minh quan hệ nhân quả. Không tự động chuyển sang giao dịch thật. '
       'Cần xác minh độc lập biên nhận, lịch phiên, quyền cổ đông và khả năng khớp lệnh.'])
    (out/'conclusions.md').write_text('\n'.join(lines))
    decision=dict(history='EXPLORATORY_ONLY',forward=status,market_cap=capstatus,live_deployment=False,
                  candidate=A,screen=decisions,simulated=simulated)
    (out/'decision.json').write_text(json.dumps(decision,indent=2))
    (out/'dashboard.json').write_text(json.dumps(dict(schema='vie-final-1',decision=decision,
        rows=json.loads(full.to_json(orient='records',double_precision=10))),allow_nan=False))

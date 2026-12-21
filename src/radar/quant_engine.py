"""Quant Engine: Mô phỏng Danh mục Đầu tư & Live Paper-Trading chuẩn vi cấu trúc TTCK Việt Nam.

Cài đặt đầy đủ các ràng buộc thực chiến:
1. Chu kỳ thanh toán T+2.5 (mua ATO phiên t -> bị khóa tại ATO t+1 và ATO t+2, bán được từ ATO t+3).
2. Kiểm soát Turnover (No-trade band + EWMA weight smoothing + trần tỷ trọng từng mã + kỳ tái cân bằng).
3. Chi phí bất đối xứng tại VN: Mua 15 bps (0.15%), Bán 25 bps (0.15% phí CTCK + 0.10% thuế TNCN bán CK).
4. Kiểm tra khóa thanh khoản biên độ trần/sàn HOSE (+/-7%).
5. Sổ lệnh Live Paper-Trading vốn 1 tỷ VND khớp theo lô chẵn 100 cổ phiếu.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEFAULT_MARKET_RULES, VNMarketRules

TRADING_DAYS_PER_YEAR = 252


def project_bounded_simplex(
    target: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    max_iter: int = 60,
) -> np.ndarray:
    """Chiếu vector tỷ trọng `target` lên miền khả thi {w : sum(w) = 1, lower <= w <= upper}."""
    lo = np.maximum(np.asarray(lower, dtype=np.float64), 0.0)
    hi = np.maximum(np.asarray(upper, dtype=np.float64), lo)

    if lo.sum() >= 1.0 - 1e-9:
        s = lo.sum()
        return lo / s if s > 0 else np.full_like(lo, 1.0 / len(lo))
    if hi.sum() <= 1.0 + 1e-9:
        s = hi.sum()
        return hi / s if s > 0 else np.full_like(hi, 1.0 / len(hi))

    w = np.clip(np.asarray(target, dtype=np.float64), lo, hi)
    # Tìm nhân tử Lagrange tau sao cho sum(clip(target - tau, lo, hi)) = 1 bằng chia đôi tất định
    tau_low = float(np.min(target - hi)) - 1.0
    tau_high = float(np.max(target - lo)) + 1.0
    for _ in range(max_iter):
        mid = 0.5 * (tau_low + tau_high)
        w = np.clip(target - mid, lo, hi)
        diff = float(w.sum()) - 1.0
        if abs(diff) < 1e-10:
            break
        if diff > 0:
            tau_low = mid
        else:
            tau_high = mid
    w = np.clip(target - 0.5 * (tau_low + tau_high), lo, hi)
    return w / w.sum()


def compute_capped_inverse_variance_weights(
    pred_vol: np.ndarray,
    vol_floor: float = DEFAULT_MARKET_RULES.vol_floor,
    max_weight: float = DEFAULT_MARKET_RULES.default_max_weight,
) -> np.ndarray:
    """Tính tỷ trọng mục tiêu ngược phương sai có áp trần tỷ trọng từng mã `max_weight`."""
    arr = np.asarray(pred_vol, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    safe_sigma = np.maximum(arr, vol_floor)
    inv_var = 1.0 / (safe_sigma ** 2)
    raw_w = inv_var / inv_var.sum(axis=-1, keepdims=True)

    n_stocks = raw_w.shape[-1]
    eff_cap = max(float(max_weight), 1.0 / n_stocks + 1e-6)
    lo = np.zeros(n_stocks, dtype=np.float64)
    hi = np.full(n_stocks, eff_cap, dtype=np.float64)
    out = np.vstack([project_bounded_simplex(row, lo, hi) for row in raw_w])
    return out[0] if single else out


def simulate_vn_portfolio(
    target_weights: np.ndarray,
    open_prices: np.ndarray,
    close_prices: np.ndarray,
    prev_first_close: np.ndarray | None = None,
    enforce_t25: bool = True,
    no_trade_buffer: float = DEFAULT_MARKET_RULES.default_no_trade_buffer,
    smoothing_alpha: float = DEFAULT_MARKET_RULES.default_smoothing_alpha,
    rebalance_freq: int = DEFAULT_MARKET_RULES.default_rebalance_freq,
    max_weight: float = DEFAULT_MARKET_RULES.default_max_weight,
    buy_cost_bps: float = DEFAULT_MARKET_RULES.total_buy_cost_bps,
    sell_cost_bps: float = DEFAULT_MARKET_RULES.total_sell_cost_bps,
    price_limit_pct: float = DEFAULT_MARKET_RULES.price_limit_pct,
    settlement_lock_sessions: int = DEFAULT_MARKET_RULES.settlement_lock_sessions,
) -> dict:
    """
    Mô phỏng danh mục chuẩn thực tế TTCK Việt Nam:
    - Tái cân bằng tại giá mở cửa (ATO) phiên t, định giá NAV tại đóng cửa (ATC) phiên t.
    - Lô mua mới ở ATO ngày t bị khóa T+2.5 qua `settlement_lock_sessions` buổi sáng kế tiếp
      (mặc định = 2: khóa ở ATO t+1 và ATO t+2; bán được từ ATO t+3).
    - Khóa mua khi giá mở cửa kịch trần (+7%) và khóa bán khi giá mở cửa kịch sàn (-7%).
    - Kiểm soát đảo danh mục bằng EWMA smoothing (`smoothing_alpha`), vùng đệm `no_trade_buffer`
      và chu kỳ `rebalance_freq`.
    """
    targets = np.asarray(target_weights, dtype=np.float64)
    opens = np.asarray(open_prices, dtype=np.float64)
    closes = np.asarray(close_prices, dtype=np.float64)
    if targets.shape != opens.shape or opens.shape != closes.shape or targets.ndim != 2:
        raise ValueError("Kích thước target_weights, open_prices, close_prices không khớp.")

    n_days, n_stocks = opens.shape
    eff_cap = max(float(max_weight), 1.0 / n_stocks + 1e-6)
    alpha = float(np.clip(smoothing_alpha, 0.01, 1.0))
    buf = max(float(no_trade_buffer), 0.0)
    freq = max(int(rebalance_freq), 1)
    lock_len = max(int(settlement_lock_sessions), 0) if enforce_t25 else 0

    exec_weights = np.zeros((n_days, n_stocks), dtype=np.float64)
    locked_weights_hist = np.zeros((n_days, n_stocks), dtype=np.float64)
    buy_turn = np.zeros(n_days, dtype=np.float64)
    sell_turn = np.zeros(n_days, dtype=np.float64)
    gross_ret = np.zeros(n_days, dtype=np.float64)
    net_ret = np.zeros(n_days, dtype=np.float64)

    # Mỗi phần tử lưu mảng `buy_fraction_at_open_tau` kèm giá mở cửa `opens[tau]` để trượt giá trị đúng theo thị giá
    recent_buys: list[tuple[int, np.ndarray]] = []
    t25_bind_events = 0
    limit_lock_events = 0

    # Trạng thái cuối phiên trước dưới dạng giá trị tương đối từng mã trên tổng NAV = 1
    drifted_open = np.zeros(n_stocks, dtype=np.float64)  # Phiên 0 bắt đầu từ 100% tiền mặt
    overnight_mult = 1.0

    for t in range(n_days):
        if t == 0:
            # Phiên đầu tiên giải ngân từ 100% tiền mặt
            lo = np.zeros(n_stocks, dtype=np.float64)
            hi = np.full(n_stocks, eff_cap, dtype=np.float64)
            if prev_first_close is not None:
                hit_ceil = opens[0] >= prev_first_close * (1.0 + price_limit_pct - 0.0015)
                if np.any(hit_ceil) and not np.all(hit_ceil):
                    hi[hit_ceil] = 0.0
                    limit_lock_events += int(np.sum(hit_ceil))
            w_t = project_bounded_simplex(targets[0], lo, hi)
            b_vec = w_t.copy()
            s_vec = np.zeros(n_stocks, dtype=np.float64)
            overnight_mult = 1.0
        else:
            # 1. Tính tỷ trọng trôi dạt từ đóng cửa t-1 sang mở cửa t
            at_close_prev = exec_weights[t - 1] * (closes[t - 1] / opens[t - 1])
            intraday_prev = float(at_close_prev.sum())
            at_open_now = at_close_prev * (opens[t] / closes[t - 1])
            open_sum = float(at_open_now.sum())
            overnight_mult = open_sum / intraday_prev
            drifted_open = at_open_now / open_sum

            # 2. Tính tỷ trọng đang bị khóa T+2.5 (mua ở t-1, t-2 chưa về tài khoản lúc ATO ngày t)
            locked_now = np.zeros(n_stocks, dtype=np.float64)
            if lock_len > 0:
                # Tổng giá trị danh mục từ lúc mua tau đến mở cửa t đã thay đổi theo tích gross_nav
                for tau, buy_w_tau in recent_buys:
                    if t - tau <= lock_len:
                        # Giá trị lô mua ở mở cửa tau khi đến mở cửa t (tính theo tỷ lệ tài sản hiện hữu)
                        cum_port_growth = float(np.prod(1.0 + gross_ret[tau:t])) * overnight_mult
                        price_growth = opens[t] / opens[tau]
                        locked_frac = buy_w_tau * price_growth / max(cum_port_growth, 1e-9)
                        locked_now += locked_frac
                locked_now = np.minimum(locked_now, drifted_open)
            locked_weights_hist[t] = locked_now

            # 3. Kiểm tra lịch tái cân bằng
            if t % freq != 0:
                w_t = drifted_open.copy()
            else:
                # Làm mượt EWMA + áp vùng đệm không giao dịch (No-Trade Buffer)
                blended = alpha * targets[t] + (1.0 - alpha) * drifted_open
                small_diff = np.abs(blended - drifted_open) < buf
                proposed = np.where(small_diff, drifted_open, blended)

                lo = locked_now.copy()
                hi = np.maximum(np.full(n_stocks, eff_cap, dtype=np.float64), locked_now)

                # Kiểm tra biên độ trần/sàn HOSE (+/-7% so với tham chiếu đóng cửa t-1)
                hit_ceil = opens[t] >= closes[t - 1] * (1.0 + price_limit_pct - 0.0015)
                hit_floor = opens[t] <= closes[t - 1] * (1.0 - price_limit_pct + 0.0015)
                if np.any(hit_ceil):
                    hi = np.where(hit_ceil, np.maximum(drifted_open, lo), hi)
                    limit_lock_events += int(np.sum(hit_ceil & (proposed > drifted_open + 1e-5)))
                if np.any(hit_floor):
                    lo = np.where(hit_floor, drifted_open, lo)
                    limit_lock_events += int(np.sum(hit_floor & (proposed < drifted_open - 1e-5)))

                t25_binds = int(np.sum((proposed < locked_now - 1e-4)))
                t25_bind_events += t25_binds

                # Nếu tất cả các mã đều nằm trong vùng đệm không giao dịch và không vi phạm ràng buộc -> giữ nguyên
                if np.all(small_diff) and np.all(drifted_open >= lo - 1e-7) and np.all(drifted_open <= hi + 1e-7):
                    w_t = drifted_open.copy()
                else:
                    # Cố định các mã nằm trong no-trade band nếu khả thi, phân bổ phần dư trên các mã giao dịch
                    w_t = project_bounded_simplex(proposed, lo, hi)

            diff_w = w_t - drifted_open
            b_vec = np.maximum(diff_w, 0.0)
            s_vec = np.maximum(-diff_w, 0.0)

        exec_weights[t] = w_t
        buy_turn[t] = float(b_vec.sum())
        sell_turn[t] = float(s_vec.sum())
        if b_vec.sum() > 1e-8:
            recent_buys.append((t, b_vec))
        # Chỉ giữ các lô mua còn trong cửa sổ khóa T+2.5
        if lock_len > 0:
            recent_buys = [(tau, bw) for tau, bw in recent_buys if t - tau < lock_len]
        else:
            recent_buys.clear()

        intraday_mult = float((w_t * (closes[t] / opens[t])).sum())
        gross_mult = overnight_mult * intraday_mult
        cost_frac = buy_turn[t] * (buy_cost_bps * 1e-4) + sell_turn[t] * (sell_cost_bps * 1e-4)
        gross_ret[t] = gross_mult - 1.0
        net_ret[t] = gross_mult * (1.0 - cost_frac) - 1.0

    total_turnover = buy_turn + sell_turn
    gross_nav = np.cumprod(1.0 + gross_ret)
    net_nav = np.cumprod(1.0 + net_ret)

    def _calc_stats(ret_arr: np.ndarray, nav_arr: np.ndarray) -> tuple[dict, np.ndarray]:
        peak = np.maximum.accumulate(np.concatenate([[1.0], nav_arr]))[1:]
        dd = (nav_arr - peak) / peak
        mdd = float(np.max(np.abs(dd)))
        cum_r = float(nav_arr[-1] - 1.0)
        cagr = float(nav_arr[-1] ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0)
        mu = float(np.mean(ret_arr))
        sd = float(np.std(ret_arr, ddof=1)) if n_days > 1 else 0.0
        ann_vol = float(sd * np.sqrt(TRADING_DAYS_PER_YEAR))
        sharpe = float((mu / sd) * np.sqrt(TRADING_DAYS_PER_YEAR)) if sd > 1e-12 else 0.0
        calmar = float(cagr / mdd) if mdd > 1e-12 else 0.0
        downside = np.minimum(ret_arr, 0.0)
        down_sd = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
        sortino = float((mu * TRADING_DAYS_PER_YEAR) / down_sd) if down_sd > 1e-12 else 0.0
        return {
            "cum_return_pct": round(cum_r * 100.0, 2),
            "cagr_pct": round(cagr * 100.0, 2),
            "ann_vol_pct": round(ann_vol * 100.0, 2),
            "sharpe": round(sharpe, 4),
            "max_drawdown_pct": round(mdd * 100.0, 2),
            "calmar": round(calmar, 4),
            "sortino": round(sortino, 4),
        }, dd

    gross_stats, gross_dd = _calc_stats(gross_ret, gross_nav)
    net_stats, net_dd = _calc_stats(net_ret, net_nav)

    metrics = {
        "cumulative_return_pct": net_stats["cum_return_pct"],
        "gross_cumulative_return_pct": gross_stats["cum_return_pct"],
        "cagr_pct": net_stats["cagr_pct"],
        "annualized_vol_pct": net_stats["ann_vol_pct"],
        "gross_sharpe_ratio": gross_stats["sharpe"],
        "net_sharpe_ratio": net_stats["sharpe"],
        "max_drawdown_pct": net_stats["max_drawdown_pct"],
        "calmar_ratio": net_stats["calmar"],
        "sortino_ratio": net_stats["sortino"],
        "avg_daily_turnover_pct": round(float(np.mean(total_turnover)) * 100.0, 2),
        "t25_bind_count": int(t25_bind_events),
        "limit_lock_count": int(limit_lock_events),
        "enforce_t25": bool(enforce_t25),
    }
    return {
        "metrics": metrics,
        "net_nav": net_nav,
        "gross_nav": gross_nav,
        "net_drawdown": net_dd,
        "gross_drawdown": gross_dd,
        "exec_weights": exec_weights,
        "locked_weights": locked_weights_hist,
        "daily_turnover": total_turnover,
    }


def run_paper_trading_ledger(
    dates: list[str],
    tickers: list[str],
    sectors: list[str],
    target_weights: np.ndarray,
    open_prices_raw: np.ndarray,
    close_prices_raw: np.ndarray,
    vni_opens_raw: np.ndarray | None = None,
    vni_closes_raw: np.ndarray | None = None,
    rules: VNMarketRules = DEFAULT_MARKET_RULES,
    no_trade_buffer: float | None = None,
    smoothing_alpha: float | None = None,
    rebalance_freq: int | None = None,
) -> dict:
    """
    Sổ cái Live Paper-Trading vốn 1 tỷ VND khớp lệnh lô chẵn 100 cổ phiếu + quản lý kho T+2.5:
    - Tự động quy đổi đơn vị giá (nếu giá lưu theo nghìn đồng như 25.4 -> nhân 1,000 thành 25,400 VND/cp).
    - Theo dõi chính xác từng lô mua chờ về: `locked_t1_shares` (mới mua hôm qua), `locked_t2_shares` (mua hôm kia, chiều nay mới về), và `sellable_shares` (khả dụng bán ngay tại ATO).
    """
    buf = rules.default_no_trade_buffer if no_trade_buffer is None else float(no_trade_buffer)
    alpha = rules.default_smoothing_alpha if smoothing_alpha is None else float(smoothing_alpha)
    freq = rules.default_rebalance_freq if rebalance_freq is None else max(int(rebalance_freq), 1)

    median_px = float(np.nanmedian(close_prices_raw))
    px_mult = 1000.0 if median_px < 1000.0 else 1.0
    opens = np.asarray(open_prices_raw, dtype=np.float64) * px_mult
    closes = np.asarray(close_prices_raw, dtype=np.float64) * px_mult
    n_days, n_stocks = opens.shape

    # Benchmark VN-Index quy chuẩn gốc 1.0
    if vni_opens_raw is not None and vni_closes_raw is not None and len(vni_closes_raw) == n_days:
        vni_nav = closes[:, 0] * 0.0 + (np.asarray(vni_closes_raw, dtype=np.float64) / float(vni_opens_raw[0]))
    else:
        vni_nav = np.ones(n_days, dtype=np.float64)

    cash = float(rules.initial_capital_vnd)
    sellable = np.zeros(n_stocks, dtype=np.int64)
    # Hàng đợi lô mua chưa về: mỗi phần tử là (buy_day_idx, shares_vec_int64)
    pending_lots: list[tuple[int, np.ndarray]] = []

    buy_fee_rate = rules.total_buy_cost_bps * 1e-4
    sell_fee_rate = rules.total_sell_cost_bps * 1e-4
    lot = int(rules.lot_size)

    nav_rows: list[dict] = []
    order_rows: list[dict] = []
    peak_nav = float(rules.initial_capital_vnd)
    prev_nav = float(rules.initial_capital_vnd)

    def _settle_date_str(day_idx: int) -> str:
        sellable_idx = day_idx + rules.settlement_lock_sessions + 1
        if sellable_idx < n_days:
            return dates[sellable_idx]
        dt = pd.Timestamp(dates[-1])
        steps = sellable_idx - (n_days - 1)
        for _ in range(steps):
            dt += pd.Timedelta(days=1)
            while dt.dayofweek >= 5:
                dt += pd.Timedelta(days=1)
        return dt.strftime("%Y-%m-%d")

    last_target_w = np.full(n_stocks, 1.0 / n_stocks, dtype=np.float64)

    for t in range(n_days):
        d_str = dates[t]
        # 1. Đầu phiên sáng ATO: giải phóng các lô mua đã qua `settlement_lock_sessions` (t - buy_idx > lock_sessions)
        still_pending: list[tuple[int, np.ndarray]] = []
        for b_idx, sh_vec in pending_lots:
            if t - b_idx > rules.settlement_lock_sessions:
                sellable += sh_vec
            else:
                still_pending.append((b_idx, sh_vec))
        pending_lots = still_pending

        locked_vec = (
            np.sum([sh for _, sh in pending_lots], axis=0)
            if pending_lots
            else np.zeros(n_stocks, dtype=np.int64)
        )
        total_sh = sellable + locked_vec

        open_eq_val = float(np.sum(total_sh * opens[t]))
        port_open_val = cash + open_eq_val
        cur_w = (total_sh * opens[t]) / max(port_open_val, 1.0)

        traded_notional = 0.0
        fees_today = 0.0
        should_trade = (t == 0) or (t % freq == 0)

        if should_trade:
            desired_w = targets_t = alpha * target_weights[t] + (1.0 - alpha) * cur_w if t > 0 else target_weights[0]
            last_target_w = desired_w.copy()

            # Bước A: Thực hiện lệnh BÁN trước để thu tiền mặt (chỉ được bán tối đa số cổ phiếu `sellable`)
            for i in range(n_stocks):
                diff_w = desired_w[i] - cur_w[i]
                if t > 0 and abs(diff_w) < buf:
                    continue
                if diff_w < 0 and sellable[i] >= lot:
                    # Kiểm tra khóa sàn HOSE
                    if t > 0 and opens[t, i] <= closes[t - 1, i] * (1.0 - rules.price_limit_pct + 0.0015):
                        continue
                    excess_vnd = (-diff_w) * port_open_val
                    raw_sell_sh = int(excess_vnd // (opens[t, i] * lot)) * lot
                    sell_sh = min(raw_sell_sh, int(sellable[i] // lot) * lot)
                    if sell_sh >= lot:
                        gross_vnd = float(sell_sh * opens[t, i])
                        fee_vnd = gross_vnd * sell_fee_rate
                        sellable[i] -= sell_sh
                        cash += gross_vnd - fee_vnd
                        traded_notional += gross_vnd
                        fees_today += fee_vnd
                        reason = (
                            f"Giảm tỷ trọng rủi ro ({cur_w[i]*100:.1f}% -> {desired_w[i]*100:.1f}%)"
                            if locked_vec[i] == 0
                            else f"Bán phần khả dụng ({locked_vec[i]} cp đang khóa T+2.5)"
                        )
                        order_rows.append(
                            {
                                "trading_date": d_str,
                                "settle_sellable_date": d_str,
                                "ticker": tickers[i],
                                "side": "SELL",
                                "shares": int(sell_sh),
                                "exec_price_vnd": round(float(opens[t, i]), 0),
                                "gross_vnd": round(gross_vnd, 0),
                                "fee_tax_vnd": round(fee_vnd, 0),
                                "status": "FILLED_ATO",
                                "reason": reason,
                            }
                        )

            # Bước B: Thực hiện lệnh MUA bằng tiền mặt hiện có (giữ lại 0.5% đệm tiền mặt phí)
            total_sh_after_sell = sellable + locked_vec
            cur_val_after_sell = total_sh_after_sell * opens[t]
            buy_deficits = np.maximum(targets_t * port_open_val - cur_val_after_sell, 0.0)
            if t > 0:
                within_buf = np.abs(targets_t - cur_w) < buf
                buy_deficits = np.where(within_buf, 0.0, buy_deficits)

            total_deficit = float(buy_deficits.sum())
            avail_cash_for_buys = max(cash / (1.0 + buy_fee_rate) - 50_000.0, 0.0)
            scale = min(1.0, avail_cash_for_buys / total_deficit) if total_deficit > 0 else 0.0

            bought_today = np.zeros(n_stocks, dtype=np.int64)
            for i in np.argsort(-buy_deficits):
                if buy_deficits[i] <= 0:
                    continue
                if t > 0 and opens[t, i] >= closes[t - 1, i] * (1.0 + rules.price_limit_pct - 0.0015):
                    continue
                alloc_vnd = buy_deficits[i] * scale
                buy_sh = int(alloc_vnd // (opens[t, i] * lot)) * lot
                max_afford_sh = int((cash / ((1.0 + buy_fee_rate) * opens[t, i])) // lot) * lot
                buy_sh = min(buy_sh, max_afford_sh)
                if buy_sh >= lot:
                    gross_vnd = float(buy_sh * opens[t, i])
                    fee_vnd = gross_vnd * buy_fee_rate
                    cash -= gross_vnd + fee_vnd
                    bought_today[i] += buy_sh
                    traded_notional += gross_vnd
                    fees_today += fee_vnd
                    settle_d = _settle_date_str(t)
                    order_rows.append(
                        {
                            "trading_date": d_str,
                            "settle_sellable_date": settle_d,
                            "ticker": tickers[i],
                            "side": "BUY",
                            "shares": int(buy_sh),
                            "exec_price_vnd": round(float(opens[t, i]), 0),
                            "gross_vnd": round(gross_vnd, 0),
                            "fee_tax_vnd": round(fee_vnd, 0),
                            "status": "LOCKED_T25",
                            "reason": (
                                f"Phân bổ Volatility-Timing ({cur_w[i]*100:.1f}% -> {targets_t[i]*100:.1f}%, "
                                f"khả dụng từ ATO {settle_d})"
                            ),
                        }
                    )
            if np.any(bought_today > 0):
                pending_lots.append((t, bought_today))

        # 2. Định giá cuối phiên (Mark-to-Market tại giá đóng cửa)
        locked_eod = (
            np.sum([sh for _, sh in pending_lots], axis=0)
            if pending_lots
            else np.zeros(n_stocks, dtype=np.int64)
        )
        total_eod = sellable + locked_eod
        eq_close_vnd = float(np.sum(total_eod * closes[t]))
        locked_close_vnd = float(np.sum(locked_eod * closes[t]))
        nav_close = cash + eq_close_vnd
        peak_nav = max(peak_nav, nav_close)
        dd_pct = (nav_close - peak_nav) / peak_nav * 100.0
        daily_ret_pct = (nav_close / prev_nav - 1.0) * 100.0
        prev_nav = nav_close

        nav_rows.append(
            {
                "trading_date": d_str,
                "nav_vnd": round(nav_close, 0),
                "nav_unit": round(nav_close / rules.initial_capital_vnd, 6),
                "daily_ret_pct": round(daily_ret_pct, 4),
                "drawdown_pct": round(dd_pct, 3),
                "cash_vnd": round(cash, 0),
                "equity_vnd": round(eq_close_vnd, 0),
                "locked_equity_vnd": round(locked_close_vnd, 0),
                "turnover_pct": round(traded_notional / max(port_open_val, 1.0) * 100.0, 2),
                "fees_taxes_vnd": round(fees_today, 0),
                "benchmark_nav_unit": round(float(vni_nav[t]), 6),
            }
        )

    # Xuất trạng thái nắm giữ hiện tại (tách bạch Sellable vs Khóa T+1 vs Khóa T+2)
    last_idx = n_days - 1
    locked_t1 = np.zeros(n_stocks, dtype=np.int64)  # Vừa mua hôm nay -> còn khóa 2 sáng
    locked_t2 = np.zeros(n_stocks, dtype=np.int64)  # Mua hôm qua -> còn khóa 1 sáng
    for b_idx, sh_vec in pending_lots:
        age = last_idx - b_idx
        if age == 0:
            locked_t1 += sh_vec
        else:
            locked_t2 += sh_vec

    total_final = sellable + locked_t1 + locked_t2
    final_nav = nav_rows[-1]["nav_vnd"] if nav_rows else rules.initial_capital_vnd
    position_rows = []
    for i, tk in enumerate(tickers):
        mkt_val = float(total_final[i] * closes[last_idx, i])
        position_rows.append(
            {
                "ticker": tk,
                "sector": sectors[i],
                "total_shares": int(total_final[i]),
                "sellable_shares": int(sellable[i]),
                "locked_t1_shares": int(locked_t1[i]),
                "locked_t2_shares": int(locked_t2[i]),
                "last_price_vnd": round(float(closes[last_idx, i]), 0),
                "market_value_vnd": round(mkt_val, 0),
                "current_weight": round(mkt_val / max(final_nav, 1.0), 5),
                "target_weight": round(float(last_target_w[i]), 5),
                "updated_date": dates[last_idx],
            }
        )
    position_rows.sort(key=lambda r: r["market_value_vnd"], reverse=True)

    return {
        "nav_rows": nav_rows,
        "position_rows": position_rows,
        "order_rows": order_rows,
    }

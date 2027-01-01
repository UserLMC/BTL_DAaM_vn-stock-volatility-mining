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

from .calendar import next_business_date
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
    price_limits: np.ndarray | None = None,
    observed_mask: np.ndarray | None = None,
    slippage_bps: float = 0.0,
    target_ann_vol: float | None = None,
    est_vols: np.ndarray | None = None,
    settlement_lock_sessions: int = DEFAULT_MARKET_RULES.settlement_lock_sessions,
) -> dict:
    """
    Mô phỏng danh mục chuẩn thực tế TTCK Việt Nam:
    - Tái cân bằng tại giá mở cửa (ATO) phiên t, định giá NAV tại đóng cửa (ATC) phiên t.
    - Khóa T+2.5, khóa trần/sàn riêng theo từng sàn (HOSE ±7%, HNX ±10%, UPCoM ±15%).
    - Khóa giao dịch (không mua/bán ảo) đối với các phiên `observed_mask == False` (tạm ngừng giao dịch).
    - Hỗ trợ trượt giá (`slippage_bps`) và mục tiêu biến động (`target_ann_vol` -> tự động giữ tiền mặt lãi 0%).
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
    limits = (
        np.asarray(price_limits, dtype=np.float64)
        if price_limits is not None
        else np.full(n_stocks, float(price_limit_pct), dtype=np.float64)
    )
    obs = (
        np.asarray(observed_mask, dtype=bool)
        if observed_mask is not None
        else np.ones((n_days, n_stocks), dtype=bool)
    )
    eff_buy_bps = float(buy_cost_bps) + max(float(slippage_bps), 0.0)
    eff_sell_bps = float(sell_cost_bps) + max(float(slippage_bps), 0.0)

    # Nếu bật Volatility Targeting: tính tỷ lệ phơi nhiễm cổ phiếu expo_t in [0, 1], phần còn lại giữ tiền mặt
    use_vt = target_ann_vol is not None and float(target_ann_vol) > 0 and est_vols is not None
    if use_vt:
        vols_arr = np.maximum(np.asarray(est_vols, dtype=np.float64), DEFAULT_MARKET_RULES.vol_floor)
        # Ước lượng bảo thủ biến động danh mục (giả định tương quan bình quân ~0.55)
        w_sum_sigma = np.sum(targets * vols_arr, axis=1)
        w_sq_sigma = np.sqrt(np.sum((targets * vols_arr) ** 2, axis=1))
        est_port_daily = np.sqrt(0.55 * (w_sum_sigma ** 2) + 0.45 * (w_sq_sigma ** 2))
        est_port_ann = est_port_daily * np.sqrt(TRADING_DAYS_PER_YEAR)
        raw_expo = np.clip(float(target_ann_vol) / np.maximum(est_port_ann, 1e-4), 0.0, 1.0)
        # Làm mượt tỷ lệ cổ phiếu để giảm vòng quay
        exposures = np.empty(n_days, dtype=np.float64)
        exposures[0] = raw_expo[0]
        for ti in range(1, n_days):
            exposures[ti] = alpha * raw_expo[ti] + (1.0 - alpha) * exposures[ti - 1]
    else:
        exposures = np.ones(n_days, dtype=np.float64)

    exec_weights = np.zeros((n_days, n_stocks), dtype=np.float64)
    cash_weights = np.zeros(n_days, dtype=np.float64)
    locked_weights_hist = np.zeros((n_days, n_stocks), dtype=np.float64)
    buy_turn = np.zeros(n_days, dtype=np.float64)
    sell_turn = np.zeros(n_days, dtype=np.float64)
    gross_ret = np.zeros(n_days, dtype=np.float64)
    net_ret = np.zeros(n_days, dtype=np.float64)

    recent_buys: list[tuple[int, np.ndarray]] = []
    t25_bind_events = 0
    limit_lock_events = 0
    suspended_lock_events = 0

    drifted_open = np.zeros(n_stocks, dtype=np.float64)
    drifted_cash = 1.0
    overnight_mult = 1.0

    for t in range(n_days):
        if t == 0:
            lo = np.zeros(n_stocks, dtype=np.float64)
            hi = np.full(n_stocks, eff_cap, dtype=np.float64)
            if not obs[0].all():
                hi = np.where(obs[0], hi, 0.0)
                suspended_lock_events += int(np.sum(~obs[0]))
            if prev_first_close is not None:
                hit_ceil = opens[0] >= prev_first_close * (1.0 + limits - 0.0015)
                if np.any(hit_ceil) and not np.all(hit_ceil):
                    hi[hit_ceil] = 0.0
                    limit_lock_events += int(np.sum(hit_ceil))
            w_eq = project_bounded_simplex(targets[0], lo, hi)
            w_t = w_eq * exposures[0]
            c_t = max(1.0 - float(w_t.sum()), 0.0)
            b_vec = w_t.copy()
            s_vec = np.zeros(n_stocks, dtype=np.float64)
            overnight_mult = 1.0
        else:
            at_close_prev = exec_weights[t - 1] * (closes[t - 1] / opens[t - 1])
            intraday_prev = float(at_close_prev.sum()) + cash_weights[t - 1]
            at_open_now = at_close_prev * (opens[t] / closes[t - 1])
            open_sum = float(at_open_now.sum()) + cash_weights[t - 1]
            overnight_mult = open_sum / max(intraday_prev, 1e-12)
            drifted_open = at_open_now / max(open_sum, 1e-12)
            drifted_cash = cash_weights[t - 1] / max(open_sum, 1e-12)

            locked_now = np.zeros(n_stocks, dtype=np.float64)
            if lock_len > 0:
                for tau, buy_w_tau in recent_buys:
                    if t - tau <= lock_len:
                        cum_port_growth = float(np.prod(1.0 + gross_ret[tau:t])) * overnight_mult
                        price_growth = opens[t] / opens[tau]
                        locked_frac = buy_w_tau * price_growth / max(cum_port_growth, 1e-9)
                        locked_now += locked_frac
                locked_now = np.minimum(locked_now, drifted_open)
            locked_weights_hist[t] = locked_now

            if t % freq != 0:
                w_t = drifted_open.copy()
                c_t = drifted_cash
            else:
                target_scaled = targets[t] * exposures[t]
                blended = alpha * target_scaled + (1.0 - alpha) * drifted_open
                small_diff = np.abs(blended - drifted_open) < buf
                proposed = np.where(small_diff, drifted_open, blended)

                lo = locked_now.copy()
                hi = np.maximum(np.full(n_stocks, eff_cap, dtype=np.float64), locked_now)

                # Chặn giao dịch các mã không quan sát / ngừng giao dịch trong phiên t
                if not obs[t].all():
                    lo = np.where(obs[t], lo, drifted_open)
                    hi = np.where(obs[t], hi, drifted_open)
                    suspended_lock_events += int(np.sum((~obs[t]) & (np.abs(proposed - drifted_open) > 1e-5)))

                hit_ceil = opens[t] >= closes[t - 1] * (1.0 + limits - 0.0015)
                hit_floor = opens[t] <= closes[t - 1] * (1.0 - limits + 0.0015)
                if np.any(hit_ceil):
                    hi = np.where(hit_ceil, np.maximum(drifted_open, lo), hi)
                    limit_lock_events += int(np.sum(hit_ceil & (proposed > drifted_open + 1e-5)))
                if np.any(hit_floor):
                    lo = np.where(hit_floor, drifted_open, lo)
                    limit_lock_events += int(np.sum(hit_floor & (proposed < drifted_open - 1e-5)))

                t25_binds = int(np.sum((proposed < locked_now - 1e-4)))
                t25_bind_events += t25_binds

                if np.all(small_diff) and np.all(drifted_open >= lo - 1e-7) and np.all(drifted_open <= hi + 1e-7):
                    w_t = drifted_open.copy()
                    c_t = drifted_cash
                elif use_vt:
                    w_t = np.clip(proposed, lo, hi)
                    if w_t.sum() > 1.0:
                        w_t = project_bounded_simplex(w_t, lo, hi)
                    c_t = max(1.0 - float(w_t.sum()), 0.0)
                else:
                    w_t = project_bounded_simplex(proposed, lo, hi)
                    c_t = max(1.0 - float(w_t.sum()), 0.0)

            diff_w = w_t - drifted_open
            b_vec = np.maximum(diff_w, 0.0)
            s_vec = np.maximum(-diff_w, 0.0)

        exec_weights[t] = w_t
        cash_weights[t] = c_t
        buy_turn[t] = float(b_vec.sum())
        sell_turn[t] = float(s_vec.sum())
        if b_vec.sum() > 1e-8:
            recent_buys.append((t, b_vec))
        if lock_len > 0:
            recent_buys = [(tau, bw) for tau, bw in recent_buys if t - tau < lock_len]
        else:
            recent_buys.clear()

        intraday_mult = float((w_t * (closes[t] / opens[t])).sum()) + c_t
        gross_mult = overnight_mult * intraday_mult
        cost_frac = buy_turn[t] * (eff_buy_bps * 1e-4) + sell_turn[t] * (eff_sell_bps * 1e-4)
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
        "mean_cash_pct": round(float(np.mean(cash_weights)) * 100.0, 2),
        "t25_bind_count": int(t25_bind_events),
        "limit_lock_count": int(limit_lock_events),
        "suspended_lock_count": int(suspended_lock_events),
        "enforce_t25": bool(enforce_t25),
    }
    return {
        "metrics": metrics,
        "net_nav": net_nav,
        "gross_nav": gross_nav,
        "net_drawdown": net_dd,
        "gross_drawdown": gross_dd,
        "exec_weights": exec_weights,
        "cash_weights": cash_weights,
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
    observed_mask: np.ndarray | None = None,
    volumes: np.ndarray | None = None,
    price_limits: np.ndarray | None = None,
    slippage_bps: float = 0.0,
    adv_cap_pct: float = 0.0,
    enforce_cash_t25: bool = True,
    initial_state: dict | None = None,
) -> dict:
    """
    Sổ cái Live Paper-Trading vốn 1 tỷ VND khớp lệnh lô chẵn 100 cổ phiếu + quản lý kho & tiền bán T+2.5:
    - Khóa cả cổ phiếu mới mua T+2.5 lẫn tiền bán chờ về T+2.5 (không chi tiêu tiền bán chưa về tài khoản).
    - Hỗ trợ tiếp bước tăng dần (`initial_state` -> `final_state`) theo cơ chế append-only mà không xóa lịch sử cũ.
    - Chặn giao dịch các phiên `observed_mask == False` hoặc `volume == 0`, áp biên độ trần/sàn riêng theo từng sàn và giới hạn thanh khoản ADV.
    """
    buf = rules.default_no_trade_buffer if no_trade_buffer is None else float(no_trade_buffer)
    alpha = rules.default_smoothing_alpha if smoothing_alpha is None else float(smoothing_alpha)
    freq = rules.default_rebalance_freq if rebalance_freq is None else max(int(rebalance_freq), 1)

    median_px = float(np.nanmedian(close_prices_raw))
    px_mult = 1000.0 if median_px < 1000.0 else 1.0
    opens = np.asarray(open_prices_raw, dtype=np.float64) * px_mult
    closes = np.asarray(close_prices_raw, dtype=np.float64) * px_mult
    n_days, n_stocks = opens.shape

    obs = (
        np.asarray(observed_mask, dtype=bool)
        if observed_mask is not None
        else np.ones((n_days, n_stocks), dtype=bool)
    )
    limits = (
        np.asarray(price_limits, dtype=np.float64)
        if price_limits is not None
        else np.full(n_stocks, rules.price_limit_pct, dtype=np.float64)
    )
    vols = np.asarray(volumes, dtype=np.float64) if volumes is not None else None

    if initial_state is not None:
        vni_base = float(initial_state.get("vni_base", float(vni_opens_raw[0]) if vni_opens_raw is not None else 1.0))
        day_offset = int(initial_state.get("day_offset", 0))
        cash = float(initial_state["cash"])
        sellable = np.asarray(initial_state["sellable"], dtype=np.int64).copy()
        pending_lots: list[tuple[int, np.ndarray]] = [
            (int(b), np.asarray(sh, dtype=np.int64)) for b, sh in initial_state.get("pending_lots", [])
        ]
        pending_cash: list[tuple[int, float]] = [
            (int(s), float(amt)) for s, amt in initial_state.get("pending_cash", [])
        ]
        peak_nav = float(initial_state["peak_nav"])
        prev_nav = float(initial_state["prev_nav"])
        prev_closes_vec = np.asarray(initial_state["prev_closes"], dtype=np.float64) if "prev_closes" in initial_state else None
        last_target_w = np.asarray(initial_state.get("last_target_w", np.full(n_stocks, 1.0 / n_stocks)), dtype=np.float64)
    else:
        vni_base = float(vni_opens_raw[0]) if (vni_opens_raw is not None and len(vni_opens_raw) > 0) else 1.0
        day_offset = 0
        cash = float(rules.initial_capital_vnd)
        sellable = np.zeros(n_stocks, dtype=np.int64)
        pending_lots = []
        pending_cash = []
        peak_nav = float(rules.initial_capital_vnd)
        prev_nav = float(rules.initial_capital_vnd)
        prev_closes_vec = None
        last_target_w = np.full(n_stocks, 1.0 / n_stocks, dtype=np.float64)

    if vni_closes_raw is not None and len(vni_closes_raw) == n_days:
        vni_nav = np.asarray(vni_closes_raw, dtype=np.float64) / max(vni_base, 1e-9)
    else:
        vni_nav = np.ones(n_days, dtype=np.float64)

    buy_fee_rate = (rules.total_buy_cost_bps + max(float(slippage_bps), 0.0)) * 1e-4
    sell_fee_rate = (rules.total_sell_cost_bps + max(float(slippage_bps), 0.0)) * 1e-4
    lot = int(rules.lot_size)

    nav_rows: list[dict] = []
    order_rows: list[dict] = []

    def _settle_date_str(day_idx: int) -> str:
        sellable_idx = day_idx + rules.settlement_lock_sessions + 1
        if sellable_idx < n_days:
            return dates[sellable_idx]
        settlement = dates[-1]
        steps = sellable_idx - (n_days - 1)
        for _ in range(steps):
            settlement = next_business_date(settlement)
        return settlement

    for t in range(n_days):
        abs_t = day_offset + t
        d_str = dates[t]
        ref_close = closes[t - 1] if t > 0 else prev_closes_vec

        # 1. Đầu phiên sáng ATO: giải phóng các lô mua & tiền bán đã qua `settlement_lock_sessions`
        still_pending: list[tuple[int, np.ndarray]] = []
        for b_idx, sh_vec in pending_lots:
            if abs_t - b_idx > rules.settlement_lock_sessions:
                sellable += sh_vec
            else:
                still_pending.append((b_idx, sh_vec))
        pending_lots = still_pending

        still_cash: list[tuple[int, float]] = []
        for s_idx, amt in pending_cash:
            if abs_t - s_idx > rules.settlement_lock_sessions:
                cash += amt
            else:
                still_cash.append((s_idx, amt))
        pending_cash = still_cash
        unsettled_cash_open = float(sum(amt for _, amt in pending_cash))

        locked_vec = (
            np.sum([sh for _, sh in pending_lots], axis=0)
            if pending_lots
            else np.zeros(n_stocks, dtype=np.int64)
        )
        total_sh = sellable + locked_vec

        open_eq_val = float(np.sum(total_sh * opens[t]))
        port_open_val = cash + unsettled_cash_open + open_eq_val
        cur_w = (total_sh * opens[t]) / max(port_open_val, 1.0)

        traded_notional = 0.0
        fees_today = 0.0
        should_trade = (abs_t == 0) or (abs_t % freq == 0)

        # Giới hạn khối lượng tối đa theo ADV (nếu cung cấp volumes & adv_cap_pct > 0)
        adv_limit_shares = None
        if vols is not None and adv_cap_pct > 0:
            win_lo = max(0, t - 20)
            med_vol = np.median(vols[win_lo : t + 1], axis=0) if t > 0 else vols[0]
            adv_limit_shares = np.floor((med_vol * adv_cap_pct) / lot).astype(np.int64) * lot

        if should_trade:
            desired_w = targets_t = alpha * target_weights[t] + (1.0 - alpha) * cur_w if abs_t > 0 else target_weights[0]
            last_target_w = desired_w.copy()

            # Bước A: Thực hiện lệnh BÁN (chỉ bán phần sellable, chặn mã ngừng GD / sàn)
            sold_proceeds_today = 0.0
            for i in range(n_stocks):
                if not obs[t, i] or (vols is not None and vols[t, i] <= 0):
                    continue
                diff_w = desired_w[i] - cur_w[i]
                if abs_t > 0 and abs(diff_w) < buf:
                    continue
                if diff_w < 0 and sellable[i] >= lot:
                    if ref_close is not None and opens[t, i] <= ref_close[i] * (1.0 - limits[i] + 0.0015):
                        continue
                    excess_vnd = (-diff_w) * port_open_val
                    raw_sell_sh = int(excess_vnd // (opens[t, i] * lot)) * lot
                    sell_sh = min(raw_sell_sh, int(sellable[i] // lot) * lot)
                    if adv_limit_shares is not None and adv_limit_shares[i] >= lot:
                        sell_sh = min(sell_sh, int(adv_limit_shares[i]))
                    if sell_sh >= lot:
                        gross_vnd = float(sell_sh * opens[t, i])
                        fee_vnd = gross_vnd * sell_fee_rate
                        sellable[i] -= sell_sh
                        net_proceeds = gross_vnd - fee_vnd
                        if enforce_cash_t25:
                            sold_proceeds_today += net_proceeds
                        else:
                            cash += net_proceeds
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
                                "settle_sellable_date": _settle_date_str(t) if enforce_cash_t25 else d_str,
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
            if sold_proceeds_today > 0:
                pending_cash.append((abs_t, sold_proceeds_today))

            # Bước B: Thực hiện lệnh MUA CHỈ bằng tiền mặt khả dụng (`cash`, không dùng tiền bán chờ về T+2.5)
            total_sh_after_sell = sellable + locked_vec
            cur_val_after_sell = total_sh_after_sell * opens[t]
            buy_deficits = np.maximum(targets_t * port_open_val - cur_val_after_sell, 0.0)
            if abs_t > 0:
                within_buf = np.abs(targets_t - cur_w) < buf
                buy_deficits = np.where(within_buf, 0.0, buy_deficits)
            buy_deficits = np.where(obs[t], buy_deficits, 0.0)
            if vols is not None:
                buy_deficits = np.where(vols[t] > 0, buy_deficits, 0.0)

            total_deficit = float(buy_deficits.sum())
            avail_cash_for_buys = max(cash / (1.0 + buy_fee_rate) - 50_000.0, 0.0)
            scale = min(1.0, avail_cash_for_buys / total_deficit) if total_deficit > 0 else 0.0

            bought_today = np.zeros(n_stocks, dtype=np.int64)
            for i in np.argsort(-buy_deficits):
                if buy_deficits[i] <= 0:
                    continue
                if ref_close is not None and opens[t, i] >= ref_close[i] * (1.0 + limits[i] - 0.0015):
                    continue
                alloc_vnd = buy_deficits[i] * scale
                buy_sh = int(alloc_vnd // (opens[t, i] * lot)) * lot
                max_afford_sh = int((cash / ((1.0 + buy_fee_rate) * opens[t, i])) // lot) * lot
                buy_sh = min(buy_sh, max_afford_sh)
                if adv_limit_shares is not None and adv_limit_shares[i] >= lot:
                    buy_sh = min(buy_sh, int(adv_limit_shares[i]))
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
                                f"Phân bổ rủi ro ({cur_w[i]*100:.1f}% -> {targets_t[i]*100:.1f}%, "
                                f"khả dụng từ ATO {settle_d})"
                            ),
                        }
                    )
            if np.any(bought_today > 0):
                pending_lots.append((abs_t, bought_today))

        # 2. Định giá cuối phiên (Mark-to-Market tại giá đóng cửa)
        locked_eod = (
            np.sum([sh for _, sh in pending_lots], axis=0)
            if pending_lots
            else np.zeros(n_stocks, dtype=np.int64)
        )
        unsettled_cash_eod = float(sum(amt for _, amt in pending_cash))
        total_eod = sellable + locked_eod
        eq_close_vnd = float(np.sum(total_eod * closes[t]))
        locked_close_vnd = float(np.sum(locked_eod * closes[t]))
        nav_close = cash + unsettled_cash_eod + eq_close_vnd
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
                "unsettled_cash_vnd": round(unsettled_cash_eod, 0),
                "equity_vnd": round(eq_close_vnd, 0),
                "locked_equity_vnd": round(locked_close_vnd, 0),
                "turnover_pct": round(traded_notional / max(port_open_val, 1.0) * 100.0, 2),
                "fees_taxes_vnd": round(fees_today, 0),
                "benchmark_nav_unit": round(float(vni_nav[t]), 6),
            }
        )

    last_abs_idx = day_offset + n_days - 1
    locked_t1 = np.zeros(n_stocks, dtype=np.int64)
    locked_t2 = np.zeros(n_stocks, dtype=np.int64)
    for b_idx, sh_vec in pending_lots:
        age = last_abs_idx - b_idx
        if age == 0:
            locked_t1 += sh_vec
        else:
            locked_t2 += sh_vec

    total_final = sellable + locked_t1 + locked_t2
    final_nav = nav_rows[-1]["nav_vnd"] if nav_rows else rules.initial_capital_vnd
    position_rows = []
    for i, tk in enumerate(tickers):
        mkt_val = float(total_final[i] * closes[-1, i])
        position_rows.append(
            {
                "ticker": tk,
                "sector": sectors[i],
                "total_shares": int(total_final[i]),
                "sellable_shares": int(sellable[i]),
                "locked_t1_shares": int(locked_t1[i]),
                "locked_t2_shares": int(locked_t2[i]),
                "last_price_vnd": round(float(closes[-1, i]), 0),
                "market_value_vnd": round(mkt_val, 0),
                "current_weight": round(mkt_val / max(final_nav, 1.0), 5),
                "target_weight": round(float(last_target_w[i]), 5),
                "updated_date": dates[-1],
            }
        )
    position_rows.sort(key=lambda r: r["market_value_vnd"], reverse=True)

    final_state = {
        "vni_base": vni_base,
        "day_offset": day_offset + n_days,
        "cash": float(cash),
        "sellable": sellable.tolist(),
        "pending_lots": [(int(b), sh.tolist()) for b, sh in pending_lots],
        "pending_cash": [(int(s), float(amt)) for s, amt in pending_cash],
        "peak_nav": float(peak_nav),
        "prev_nav": float(prev_nav),
        "prev_closes": closes[-1].tolist(),
        "last_target_w": last_target_w.tolist(),
    }

    return {
        "nav_rows": nav_rows,
        "position_rows": position_rows,
        "order_rows": order_rows,
        "final_state": final_state,
    }

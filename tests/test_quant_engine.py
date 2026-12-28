"""Kiểm tra lịch giao dịch và các quy tắc mô phỏng."""
import unittest

import numpy as np

from src.radar.calendar import next_business_date
from src.radar.config import VNMarketRules
from src.radar.quant_engine import (
    compute_capped_inverse_variance_weights,
    project_bounded_simplex,
    run_paper_trading_ledger,
    simulate_vn_portfolio,
)


class QuantEngineVNTests(unittest.TestCase):
    def test_next_session_skips_exchange_closures(self):
        for last, expected in [
            ("2025-01-24", "2025-02-03"), ("2025-12-31", "2026-01-05"),
            ("2026-02-13", "2026-02-23"), ("2026-08-28", "2026-09-03"),
            ("2026-11-23", "2026-11-25"), ("2027-02-03", "2027-02-11"),
        ]:
            with self.subTest(last=last):
                self.assertEqual(next_business_date(last), expected)

    def test_t25_settlement_blocks_early_sell_until_t_plus_3(self):
        # 5 phiên, 2 tài sản giá đứng yên = 10 -> kiểm tra thuần túy cơ chế khóa T+2.5
        # Phiên 0: mua 100% mã A ([1, 0]).
        # Phiên 1 & 2: muốn đảo 100% sang mã B ([0, 1]), nhưng lô mua phiên 0 đang bị khóa T+2.5 (lock_sessions=2)!
        # Phiên 3 (ATO T+3): lô mua phiên 0 đã về tài khoản -> được phép bán A chuyển sang B!
        targets = np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 1.0],
            ]
        )
        prices = np.full((5, 2), 10.0)
        res_t25 = simulate_vn_portfolio(
            target_weights=targets,
            open_prices=prices,
            close_prices=prices,
            enforce_t25=True,
            no_trade_buffer=0.0,
            smoothing_alpha=1.0,
            rebalance_freq=1,
            max_weight=1.0,
            buy_cost_bps=0.0,
            sell_cost_bps=0.0,
            settlement_lock_sessions=2,
        )
        w = res_t25["exec_weights"]
        np.testing.assert_allclose(w[0], [1.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(w[1], [1.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(w[2], [1.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(w[3], [0.0, 1.0], atol=1e-7)
        self.assertGreaterEqual(res_t25["metrics"]["t25_bind_count"], 2)

    def test_turnover_control_reduces_turnover_and_preserves_simplex(self):
        rng = np.random.default_rng(42)
        vols = rng.uniform(0.008, 0.035, size=(60, 10))
        targets = compute_capped_inverse_variance_weights(vols, max_weight=0.18)
        self.assertTrue(np.allclose(targets.sum(axis=1), 1.0, atol=1e-8))
        self.assertTrue((targets <= 0.18 + 1e-7).all())

        rets = rng.normal(0.0005, 0.015, size=(60, 10))
        closes = 20.0 * np.exp(np.cumsum(rets, axis=0))
        opens = np.vstack([np.full((1, 10), 20.0), closes[:-1]])

        naive = simulate_vn_portfolio(
            target_weights=targets,
            open_prices=opens,
            close_prices=closes,
            enforce_t25=True,
            no_trade_buffer=0.0,
            smoothing_alpha=1.0,
            rebalance_freq=1,
            max_weight=1.0,
        )
        controlled = simulate_vn_portfolio(
            target_weights=targets,
            open_prices=opens,
            close_prices=closes,
            enforce_t25=True,
            no_trade_buffer=0.02,
            smoothing_alpha=0.35,
            rebalance_freq=1,
            max_weight=0.18,
        )
        self.assertLess(
            controlled["metrics"]["avg_daily_turnover_pct"],
            naive["metrics"]["avg_daily_turnover_pct"] * 0.55,
        )
        np.testing.assert_allclose(controlled["exec_weights"].sum(axis=1), 1.0, atol=1e-7)

    def test_paper_trading_lot_size_100_and_t25_inventory(self):
        dates = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
        tickers = ["VCB", "FPT"]
        sectors = ["Ngân hàng", "Công nghệ"]
        targets = np.array([[0.6, 0.4], [0.1, 0.9], [0.1, 0.9], [0.1, 0.9]])
        opens = np.full((4, 2), 50.0)   # 50 nghìn đồng -> tự nhân 1,000 = 50,000 VND/cp
        closes = np.full((4, 2), 50.5)
        ledger = run_paper_trading_ledger(
            dates=dates,
            tickers=tickers,
            sectors=sectors,
            target_weights=targets,
            open_prices_raw=opens,
            close_prices_raw=closes,
            rules=VNMarketRules(),
            no_trade_buffer=0.01,
            smoothing_alpha=1.0,
        )
        self.assertEqual(len(ledger["nav_rows"]), 4)
        self.assertTrue(all(o["shares"] % 100 == 0 and o["shares"] >= 100 for o in ledger["order_rows"]))
        # Không được có lệnh SELL nào trong ngày 06 hoặc 07 vì hàng mua ngày 05 phải tới ngày 08 mới bán được
        early_sells = [
            o for o in ledger["order_rows"]
            if o["side"] == "SELL" and o["trading_date"] in {"2026-01-06", "2026-01-07"}
        ]
        self.assertEqual(early_sells, [])
        day4_sells = [
            o for o in ledger["order_rows"]
            if o["side"] == "SELL" and o["trading_date"] == "2026-01-08"
        ]
        self.assertEqual(len(day4_sells), 1)

    def test_bounded_simplex_projection(self):
        w = project_bounded_simplex(
            target=np.array([0.7, 0.2, 0.1]),
            lower=np.array([0.15, 0.25, 0.0]),
            upper=np.array([0.45, 0.50, 0.50]),
        )
        self.assertAlmostEqual(float(w.sum()), 1.0, places=9)
        self.assertTrue(np.all(w >= np.array([0.15, 0.25, 0.0]) - 1e-8))
        self.assertTrue(np.all(w <= np.array([0.45, 0.50, 0.50]) + 1e-8))

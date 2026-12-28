"""Cấu hình phát lại và quy tắc mô phỏng danh mục."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from src.settings import PROJECT as PROJECT_ROOT, SETTINGS as RESEARCH_SETTINGS


@dataclass(frozen=True)
class VNMarketRules:
    """Quy tắc vi cấu trúc thị trường chứng khoán Việt Nam (HOSE/HNX)."""

    initial_capital_vnd: float = 1_000_000_000.0  # 1 tỷ VND cho tài khoản Paper-Trading
    lot_size: int = 100                           # Lô chẵn 100 cổ phiếu
    # Mua tại ATO phiên t -> chiều t+2 (13:00) hàng mới về -> khóa tại ATO t+1 và ATO t+2, bán được từ ATO t+3
    settlement_lock_sessions: int = 2
    buy_fee_bps: float = 15.0                     # Phí môi giới mua 0.15% (15 bps)
    sell_fee_bps: float = 15.0                    # Phí môi giới bán 0.15% (15 bps)
    sell_tax_bps: float = 10.0                    # Thuế TNCN bán chứng khoán tại VN 0.10% (10 bps)
    price_limit_pct: float = 0.07                 # Biên độ trần/sàn HOSE +/-7%
    vol_floor: float = 3e-3                       # Sàn biến động ngày (0.30%/phiên)
    default_no_trade_buffer: float = 0.015        # Vùng đệm không giao dịch |w_new - w_cur| < 1.5%
    default_smoothing_alpha: float = 0.35         # Làm mượt tỷ trọng EWMA giảm đảo danh mục
    default_max_weight: float = 0.12              # Trần tỷ trọng tối đa 12% mỗi cổ phiếu
    default_rebalance_freq: int = 1               # Kỳ kiểm tra tái cân bằng (1 = mỗi phiên, 5 = mỗi tuần)

    @property
    def total_buy_cost_bps(self) -> float:
        return self.buy_fee_bps

    @property
    def total_sell_cost_bps(self) -> float:
        return self.sell_fee_bps + self.sell_tax_bps

    def to_dict(self) -> dict:
        data = asdict(self)
        data["total_buy_cost_bps"] = self.total_buy_cost_bps
        data["total_sell_cost_bps"] = self.total_sell_cost_bps
        return data


DEFAULT_MARKET_RULES = VNMarketRules()

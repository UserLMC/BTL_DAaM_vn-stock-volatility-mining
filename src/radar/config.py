"""Cấu hình tập trung cho hệ thống VieVolatility (Production Layer)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import tomllib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_CONFIG_PATH = Path(os.environ.get("STOCK_CONFIG", PROJECT_ROOT / "pipeline.toml"))

with PIPELINE_CONFIG_PATH.open("rb") as _stream:
     RESEARCH_SETTINGS = tomllib.load(_stream)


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


@dataclass(frozen=True)
class RadarConfig:
    """Cấu hình đường dẫn dữ liệu live, MLflow và API."""

    cohort: str = os.environ.get("RADAR_COHORT", "preperiod")
    live_dir: Path = Path(os.environ.get("RADAR_LIVE_DIR", PROJECT_ROOT / "data/live")).resolve()
    mlflow_tracking_uri: str = os.environ.get(
        "MLFLOW_TRACKING_URI", f"file://{(PROJECT_ROOT / 'mlruns').resolve().as_posix()}"
    )
    mlflow_experiment: str = os.environ.get("MLFLOW_EXPERIMENT_NAME", "vn_stock_risk_contagion_radar")
    mlflow_model_name: str = os.environ.get("MLFLOW_MODEL_NAME", "vn_volatility_stgat")
    admin_token: str = os.environ.get("RADAR_ADMIN_TOKEN", "")
    window_size: int = int(RESEARCH_SETTINGS["graph"]["window"])
    fevd_horizon: int = int(RESEARCH_SETTINGS["graph"]["horizon"])
    train_pct: int = int(RESEARCH_SETTINGS["evaluation"]["train_pct"])
    validation_pct: int = int(RESEARCH_SETTINGS["evaluation"]["validation_pct"])

    @property
    def research_data_dir(self) -> Path:
        if self.cohort == "preperiod":
            return PROJECT_ROOT / "data/preperiod"
        return PROJECT_ROOT / "data"

    @property
    def registry_dir(self) -> Path:
        override = os.environ.get("RADAR_REGISTRY_DIR")
        if override and self.live_dir == Path(os.environ.get("RADAR_LIVE_DIR", "")).resolve():
            return Path(override)
        return self.live_dir / "registry"

    @property
    def sqlite_path(self) -> Path:
        return self.live_dir / "radar_state.db"


DEFAULT_MARKET_RULES = VNMarketRules()


def get_radar_config(live_dir: Path | None = None, cohort: str | None = None) -> RadarConfig:
    cfg = RadarConfig()
    if live_dir is None and cohort is None:
        return cfg
    return RadarConfig(
        cohort=cohort or cfg.cohort,
        live_dir=(live_dir or cfg.live_dir).resolve(),
        mlflow_tracking_uri=cfg.mlflow_tracking_uri,
        mlflow_experiment=cfg.mlflow_experiment,
        mlflow_model_name=cfg.mlflow_model_name,
        admin_token=cfg.admin_token,
        window_size=cfg.window_size,
        fevd_horizon=cfg.fevd_horizon,
        train_pct=cfg.train_pct,
        validation_pct=cfg.validation_pct,
    )

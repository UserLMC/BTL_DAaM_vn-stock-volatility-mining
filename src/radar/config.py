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

EXCHANGE_PRICE_LIMITS: dict[str, float] = {
    "HOSE": 0.07,
    "HNX": 0.10,
    "UPCoM": 0.15,
    "UPCOM": 0.15,
}

# Ánh xạ sàn niêm yết hiện tại cho rổ cổ phiếu theo dõi (mặc định HOSE nếu không nằm trong danh sách dưới).
DEFAULT_TICKER_EXCHANGE: dict[str, str] = {
    "SHS": "HNX",
    "MBS": "HNX",
    "BCC": "HNX",
    "PLC": "HNX",
    "VGI": "UPCoM",
}


def get_ticker_exchange(ticker: str) -> str:
    return DEFAULT_TICKER_EXCHANGE.get(str(ticker).strip().upper(), "HOSE")


def get_ticker_price_limit(ticker: str, exchange: str | None = None) -> float:
    ex = (exchange or get_ticker_exchange(ticker)).strip()
    return float(EXCHANGE_PRICE_LIMITS.get(ex, EXCHANGE_PRICE_LIMITS.get(ex.upper(), 0.07)))


def _parse_cutoff(raw: str) -> tuple[int, int]:
    try:
        parts = raw.strip().split(":")
        h, m = int(parts[0]), int(parts[1])
        if 0 <= h <= 23 and 0 <= m <= 59:
            return h, m
    except Exception:
        pass
    return 8, 50


def _parse_cors_origins(raw: str | None) -> tuple[str, ...]:
    if not raw or not raw.strip():
        return ("http://127.0.0.1:8000", "http://localhost:8000")
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class VNMarketRules:
    """Quy tắc vi cấu trúc thị trường chứng khoán Việt Nam (HOSE/HNX/UPCoM)."""

    initial_capital_vnd: float = 1_000_000_000.0  # 1 tỷ VND cho tài khoản Paper-Trading
    lot_size: int = 100                           # Lô chẵn 100 cổ phiếu
    # Mua tại ATO phiên t -> chiều t+2 (13:00) hàng mới về -> khóa tại ATO t+1 và ATO t+2, bán được từ ATO t+3
    settlement_lock_sessions: int = 2
    buy_fee_bps: float = 15.0                     # Phí môi giới mua 0.15% (15 bps)
    sell_fee_bps: float = 15.0                    # Phí môi giới bán 0.15% (15 bps)
    sell_tax_bps: float = 10.0                    # Thuế TNCN bán chứng khoán tại VN 0.10% (10 bps)
    default_slippage_bps: float = 5.0             # Trượt giá ước tính mỗi chiều (5 bps)
    default_adv_cap_pct: float = 0.05             # Giới hạn khối lượng lệnh tối đa 5% thanh khoản TB 20 phiên
    price_limit_pct: float = 0.07                 # Biên độ trần/sàn mặc định HOSE +/-7%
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
        data["exchange_price_limits"] = {"HOSE": 0.07, "HNX": 0.10, "UPCoM": 0.15}
        return data


@dataclass(frozen=True)
class RadarConfig:
    """Cấu hình đường dẫn dữ liệu live, MLflow, bảo mật, cảnh báo và API."""

    cohort: str = os.environ.get("RADAR_COHORT", "preperiod")
    live_dir: Path = Path(os.environ.get("RADAR_LIVE_DIR", PROJECT_ROOT / "data/live")).resolve()
    mlflow_tracking_uri: str = os.environ.get(
        "MLFLOW_TRACKING_URI", f"file://{(PROJECT_ROOT / 'mlruns').resolve().as_posix()}"
    )
    mlflow_experiment: str = os.environ.get("MLFLOW_EXPERIMENT_NAME", "vn_stock_risk_contagion_radar")
    mlflow_model_name: str = os.environ.get("MLFLOW_MODEL_NAME", "vn_volatility_stgat")
    admin_token: str = os.environ.get("RADAR_ADMIN_TOKEN", "")
    cors_origins: tuple[str, ...] = _parse_cors_origins(os.environ.get("RADAR_CORS_ORIGINS"))
    premarket_cutoff_hour: int = _parse_cutoff(os.environ.get("RADAR_PREMARKET_CUTOFF", "08:50"))[0]
    premarket_cutoff_minute: int = _parse_cutoff(os.environ.get("RADAR_PREMARKET_CUTOFF", "08:50"))[1]
    telegram_bot_token: str = os.environ.get("RADAR_TELEGRAM_BOT_TOKEN", "")
    telegram_chat_id: str = os.environ.get("RADAR_TELEGRAM_CHAT_ID", "")
    webhook_url: str = os.environ.get("RADAR_WEBHOOK_URL", "")
    window_size: int = int(RESEARCH_SETTINGS["graph"]["window"])
    fevd_horizon: int = int(RESEARCH_SETTINGS["graph"]["horizon"])
    train_pct: int = int(RESEARCH_SETTINGS["evaluation"]["train_pct"])
    validation_pct: int = int(RESEARCH_SETTINGS["evaluation"]["validation_pct"])

    @property
    def premarket_cutoff(self) -> tuple[int, int]:
        return (self.premarket_cutoff_hour, self.premarket_cutoff_minute)

    @property
    def research_data_dir(self) -> Path:
        if self.cohort == "preperiod":
            return PROJECT_ROOT / "data/preperiod"
        return PROJECT_ROOT / "data"

    @property
    def registry_dir(self) -> Path:
        override = os.environ.get("RADAR_REGISTRY_DIR", "").strip()
        env_live = os.environ.get("RADAR_LIVE_DIR", "").strip()
        if override and env_live and self.live_dir == Path(env_live).resolve():
            candidate = Path(override)
            # Tránh dùng nhầm đường dẫn Linux `/app/...` khi chạy trực tiếp trên Windows local.
            if os.name != "nt" or not override.startswith("/app/"):
                return candidate
        return self.live_dir / "registry"

    @property
    def sqlite_path(self) -> Path:
        return self.live_dir / "radar_state.db"


DEFAULT_MARKET_RULES = VNMarketRules()


def get_radar_config(live_dir: Path | None = None, cohort: str | None = None) -> RadarConfig:
    cut_h, cut_m = _parse_cutoff(os.environ.get("RADAR_PREMARKET_CUTOFF", "08:50"))
    default_dir = PROJECT_ROOT / "data/live"
    pointer = default_dir / "rolling.active"
    if not live_dir and not os.environ.get("RADAR_LIVE_DIR") and pointer.is_file():
        from .universe_version import version_dir
        version = pointer.read_text(encoding="utf-8-sig").strip()
        default_dir = default_dir / "rolling" if version in ("", "1", "rolling") else version_dir(default_dir, version)
        if not (default_dir / "rolling.enabled").is_file():
            raise RuntimeError("Thiếu kho rolling đã kích hoạt.")
    cfg = RadarConfig(
        cohort=os.environ.get("RADAR_COHORT", "preperiod"),
        live_dir=Path(os.environ.get("RADAR_LIVE_DIR", default_dir)).resolve(),
        mlflow_tracking_uri=os.environ.get(
            "MLFLOW_TRACKING_URI", f"file://{(PROJECT_ROOT / 'mlruns').resolve().as_posix()}"
        ),
        mlflow_experiment=os.environ.get("MLFLOW_EXPERIMENT_NAME", "vn_stock_risk_contagion_radar"),
        mlflow_model_name=os.environ.get("MLFLOW_MODEL_NAME", "vn_volatility_stgat"),
        admin_token=os.environ.get("RADAR_ADMIN_TOKEN", ""),
        cors_origins=_parse_cors_origins(os.environ.get("RADAR_CORS_ORIGINS")),
        premarket_cutoff_hour=cut_h,
        premarket_cutoff_minute=cut_m,
        telegram_bot_token=os.environ.get("RADAR_TELEGRAM_BOT_TOKEN", ""),
        telegram_chat_id=os.environ.get("RADAR_TELEGRAM_CHAT_ID", ""),
        webhook_url=os.environ.get("RADAR_WEBHOOK_URL", ""),
    )
    if live_dir is None and cohort is None:
        return cfg
    return RadarConfig(
        cohort=cohort or cfg.cohort,
        live_dir=(live_dir or cfg.live_dir).resolve(),
        mlflow_tracking_uri=cfg.mlflow_tracking_uri,
        mlflow_experiment=cfg.mlflow_experiment,
        mlflow_model_name=cfg.mlflow_model_name,
        admin_token=cfg.admin_token,
        cors_origins=cfg.cors_origins,
        premarket_cutoff_hour=cfg.premarket_cutoff_hour,
        premarket_cutoff_minute=cfg.premarket_cutoff_minute,
        telegram_bot_token=cfg.telegram_bot_token,
        telegram_chat_id=cfg.telegram_chat_id,
        webhook_url=cfg.webhook_url,
        window_size=cfg.window_size,
        fevd_horizon=cfg.fevd_horizon,
        train_pct=cfg.train_pct,
        validation_pct=cfg.validation_pct,
    )

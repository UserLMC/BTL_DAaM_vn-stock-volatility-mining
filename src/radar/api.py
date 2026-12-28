"""API chỉ đọc cho bản phát lại Preperiod-2025.1."""
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import DEFAULT_MARKET_RULES, PROJECT_ROOT
from .service import ResearchRadar

DASHBOARD_DIR = PROJECT_ROOT / "dashboard/web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail startup if the release does not match the published results.
    app.state.replay = ResearchRadar()
    try:
        yield
    finally:
        del app.state.replay


def get_service(request: Request) -> ResearchRadar:
    return request.app.state.replay


app = FastAPI(title="VieVolatility · Preperiod-2025.1", lifespan=lifespan)


@app.get("/api/v1/ready", tags=["System"])
def api_ready(service: ResearchRadar = Depends(get_service)):
    return {"status": "ready"}


@app.get("/api/v1/health", tags=["System"])
def api_health(service: ResearchRadar = Depends(get_service)):
    return service.get_health()


@app.get("/api/v1/radar/latest", tags=["Risk Radar"])
def api_pre_market_radar(service: ResearchRadar = Depends(get_service)):
    return service.get_pre_market_radar()


@app.get("/api/v1/radar/ticker/{ticker}", tags=["Risk Radar"])
def api_ticker_detail(
    ticker: str,
    lookback: int = Query(default=90, ge=20, le=300),
    service: ResearchRadar = Depends(get_service),
):
    try:
        return service.get_ticker_detail(ticker=ticker, lookback=lookback)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/spillover/network", tags=["Contagion Graph"])
def api_spillover_network(
    date: str | None = Query(default=None, description="Ngày ISO YYYY-MM-DD (mặc định: phiên dự báo mới nhất)."),
    service: ResearchRadar = Depends(get_service),
):
    return service.get_spillover_network(target_date=date)


@app.get("/api/v1/portfolio/backtest", tags=["Quant & Paper-Trading"])
def api_portfolio_backtest(
    enforce_t25: bool = Query(default=True, description="Áp dụng khóa thanh toán T+2.5 của TTCK Việt Nam."),
    no_trade_buffer: float = Query(
        default=DEFAULT_MARKET_RULES.default_no_trade_buffer,
        ge=0.0,
        le=0.10,
        description="Vùng đệm không giao dịch |w_target - w_current|.",
    ),
    smoothing_alpha: float = Query(
        default=DEFAULT_MARKET_RULES.default_smoothing_alpha,
        ge=0.05,
        le=1.0,
        description="Hệ số làm mượt tỷ trọng EWMA.",
    ),
    rebalance_freq: int = Query(
        default=DEFAULT_MARKET_RULES.default_rebalance_freq,
        ge=1,
        le=22,
        description="Chu kỳ tái cân bằng (số phiên).",
    ),
    max_weight: float = Query(
        default=DEFAULT_MARKET_RULES.default_max_weight,
        ge=0.04,
        le=1.0,
        description="Trần tỷ trọng tối đa trên 1 cổ phiếu.",
    ),
    buy_cost_bps: float = Query(
        default=DEFAULT_MARKET_RULES.total_buy_cost_bps,
        ge=0.0,
        le=100.0,
        description="Phí mua (bps).",
    ),
    sell_cost_bps: float = Query(
        default=DEFAULT_MARKET_RULES.total_sell_cost_bps,
        ge=0.0,
        le=100.0,
        description="Phí bán + thuế TNCN 0.1% (bps).",
    ),
    service: ResearchRadar = Depends(get_service),
):
    return service.run_backtest_comparison(
        enforce_t25=enforce_t25,
        no_trade_buffer=no_trade_buffer,
        smoothing_alpha=smoothing_alpha,
        rebalance_freq=rebalance_freq,
        max_weight=max_weight,
        buy_cost_bps=buy_cost_bps,
        sell_cost_bps=sell_cost_bps,
    )


@app.get("/api/v1/portfolio/paper-trading", tags=["Quant & Paper-Trading"])
def api_paper_trading(service: ResearchRadar = Depends(get_service)):
    return service.get_paper_trading_summary()


@app.get("/api/v1/monitoring/overview", tags=["Đánh giá mô hình"])
def api_monitoring_overview(
    rolling_window: int = Query(default=20, ge=5, le=60),
    service: ResearchRadar = Depends(get_service),
):
    return service.get_monitoring_overview(rolling_window=rolling_window)


if DASHBOARD_DIR.exists():
    app.mount("/static", StaticFiles(directory=DASHBOARD_DIR), name="dashboard_static")


@app.get("/", include_in_schema=False)
def serve_dashboard_root():
    index_file = DASHBOARD_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse({"message": "VieVolatility API đang hoạt động. Xem /docs."})

"""FastAPI Serving Layer + Interactive Dashboard Host cho VieVolatility.

Chạy local:
    uvicorn src.radar.api:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import csv
import io
import os
import secrets
import threading
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import DEFAULT_MARKET_RULES, PROJECT_ROOT, get_radar_config
from .flows import (
    bootstrap_radar_flow,
    catchup_and_refresh_flow,
    eod_reverify_flow,
    post_market_sync_flow,
    pre_market_forecast_flow,
)
from .service import CheckpointUnavailable, RadarService
from .rolling import history
from .discovery import check_candidate
from .job_results import feedback
from . import management
from filelock import FileLock, Timeout

DASHBOARD_DIR = PROJECT_ROOT / "dashboard/web"

_service_singleton: RadarService | None = None
_job_guard = threading.Lock()
_active_job_id: int | None = None


def get_service() -> RadarService:
    global _service_singleton
    cfg = get_radar_config()
    if _service_singleton is None or _service_singleton.store.live_dir != cfg.live_dir:
        _service_singleton = RadarService(cfg)
    return _service_singleton


@asynccontextmanager
async def lifespan(_app: FastAPI):
    provider = _app.dependency_overrides.get(get_service, get_service)
    svc = provider()
    management.init_key(svc)
    state = svc.ensure_ready()
    if state["status"] == "checkpoint_missing":
        print(state["message"], flush=True)
    if not svc.research_mode and os.environ.get("RADAR_SYNC_ON_STARTUP", "").lower() in {"1", "true", "yes"}:
        threading.Thread(target=catchup_and_refresh_flow, args=(svc.config,), daemon=True).start()
    yield


app = FastAPI(
    title="VieVolatility API",
    description=(
        "Hệ thống MLOps & Định lượng dự báo biến động Garman-Klass trước giờ mở cửa, "
        "phân tích mạng lan truyền rủi ro liên ngành Diebold-Yilmaz, và mô phỏng danh mục chuẩn TTCK Việt Nam."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(get_radar_config().cors_origins),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Radar-Token"],
)


@app.exception_handler(CheckpointUnavailable)
async def missing_checkpoint(_request, exc):
    return JSONResponse(status_code=503, content={"code": "checkpoint_missing", "detail": str(exc)})


class JobTriggerRequest(BaseModel):
    max_news_pages: int = Field(default=1, ge=1, le=5, description="Số trang tin quét mỗi mã.")


def _verify_admin_token(x_radar_token: str | None = Header(default=None), service=Depends(get_service)) -> None:
    expected = management.admin_key(service)
    if service.store.rolling and not expected:
        raise HTTPException(status_code=503, detail="Chưa cấu hình khóa quản lý.")
    if expected and not secrets.compare_digest((x_radar_token or "").encode(),expected.encode()):
        raise HTTPException(status_code=401, detail="Thiếu hoặc sai X-Radar-Token.")


@app.get("/api/v1/auth/status", tags=["System"])
def api_auth_status(service=Depends(get_service)):
    return {"admin_token_required": bool(management.admin_key(service))}


def _manager(service=Depends(get_service), _auth=Depends(_verify_admin_token)):
    if service.research_mode or not service.store.rolling:
        raise HTTPException(409, "Quản lý chỉ dành cho bản live động.")
    return service


class EditRequest(BaseModel):
    revision: str
    edit_id: int
    target: str
    action: Literal["REMOVE","PAUSE","RESTORE"]
    ticker: str
    replacement: str | None = None
    reason: str = Field(min_length=1,max_length=300)


class ControlRequest(BaseModel):
    target: int = Field(ge=7,le=10)
    auto_build: bool


class BuildRequest(BaseModel):
    additions: dict[str,str] = Field(default_factory=dict)
    version: str = ""


@app.get("/api/v1/admin/state")
def admin_state(service=Depends(_manager)):
    return JSONResponse(management.overview(service),headers={"Cache-Control":"no-store"})


@app.get("/api/v1/admin/guide")
def admin_guide(service=Depends(_manager)):
    content = (DASHBOARD_DIR.parent / "admin-guide.html").read_text(encoding="utf8")
    return JSONResponse({"html": content}, headers={"Cache-Control": "no-store"})


class CandidateRequest(BaseModel):
    ticker: str = Field(pattern="^[A-Z0-9]{2,10}$")
    sector: str = Field(min_length=1, max_length=80)


@app.post("/api/v1/admin/check")
def admin_check(body: CandidateRequest, service=Depends(_manager)):
    store = service.store
    try:
        with FileLock(str(store.live_dir / "admin.lock"), timeout=0):
            return check_candidate(store, body.ticker, body.sector)
    except Timeout as exc:
        raise HTTPException(409, "Đang cập nhật rổ. Hãy thử lại sau.") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/v1/admin/edits")
def admin_edits(body: EditRequest, service=Depends(_manager)):
    try:
        with FileLock(str(service.store.live_dir / "admin.lock"),timeout=0):
            service._forecast_state()
            result=management.edit(service.store,**body.model_dump())
            service._forecast_state()
            return result
    except (Timeout,ValueError) as e:
        raise HTTPException(409, "Đang cập nhật rổ." if isinstance(e,Timeout) else str(e)) from e


@app.post("/api/v1/admin/settings")
def admin_settings(body: ControlRequest, service=Depends(_manager)):
    store=service.store
    try:
        with FileLock(str(store.live_dir / "admin.lock"),timeout=0):
            management.save_json(store.live_dir/"control.json",body.model_dump())
            store.log_audit(category="DISCOVERY_SETTINGS",severity="INFO",message="Cập nhật cấu hình quét",details=body.model_dump())
    except Timeout as exc:
        raise HTTPException(409,"Đang cập nhật rổ.") from exc
    return body


@app.post("/api/v1/admin/tasks/{operation}")
def admin_task(operation: Literal["scan","build","activate"],body: BuildRequest, service=Depends(_manager)):
    store=service.store
    lock_path=str(store.live_dir/"admin.lock")
    if operation=="activate":
        try:
            with FileLock(lock_path,timeout=0):
                return management.activate(service,body.version)
        except (ValueError,Timeout) as exc:
            raise HTTPException(409,"Đang cập nhật rổ." if isinstance(exc,Timeout) else str(exc)) from exc
    job=store.record_job_start("universe_"+operation)
    def worker():
        try:
            with FileLock(lock_path,timeout=0):
                result=management.scan(store) if operation=="scan" else management.build(store,body.additions)
            store.record_job_finish(job,"SUCCESS",summary=result)
        except Exception as exc:
            store.record_job_finish(job,"FAILED",error_text="Đang có tác vụ khác." if isinstance(exc,Timeout) else str(exc))
    threading.Thread(target=worker,daemon=True).start()
    return JSONResponse({"job_id":job},status_code=202)


@app.get("/api/v1/ready", tags=["System"])
def api_ready(service: RadarService = Depends(get_service)):
    """Sau lifespan, Docker chỉ cần kiểm tra kho dữ liệu và checkpoint còn sẵn sàng."""
    service.require_checkpoint()
    if not service.store.is_bootstrapped():
        raise HTTPException(status_code=503, detail="Thiếu dữ liệu hoặc mô hình Radar.")
    return {"status": "ready"}


@app.get("/api/v1/health", tags=["System"])
def api_health(response: Response, service: RadarService = Depends(get_service)):
    response.headers["Cache-Control"] = "no-store"
    return service.get_health()


def _reader_result(service, snapshot, load):
    """A file update, new seal or universe change must not cross a reader request."""
    if not snapshot:
        return load()
    def check():
        if service.research_mode or not service.store.rolling or service.reader_version() != snapshot:
            raise HTTPException(409, "Dữ liệu phiên đã thay đổi. Hãy đồng bộ lại hai tab.")
    check()
    result = load()
    check()
    return result


@app.get("/api/v1/radar/latest", tags=["Risk Radar"])
def api_pre_market_radar(
    response: Response,
    service: RadarService = Depends(get_service),
    snapshot: str | None = None,
):
    response.headers["Cache-Control"] = "no-store"
    if service.research_mode or not service.store.rolling:
        if snapshot:
            raise HTTPException(409, "Dữ liệu phiên đã thay đổi. Hãy đồng bộ lại hai tab.")
        return service.get_pre_market_radar()
    if snapshot:
        result = _reader_result(service, snapshot, service.get_pre_market_radar)
        return {**result, "snapshot_id": snapshot}
    for attempt in range(2):
        version = service.reader_version()
        try:
            result = _reader_result(service, version, service.get_pre_market_radar)
            return {**result, "snapshot_id": version}
        except HTTPException:
            if attempt == 1:
                raise


@app.get("/api/v1/radar/universe", tags=["Risk Radar"])
def api_universe(limit: int = Query(default=1, ge=1, le=250), service: RadarService = Depends(get_service)):
    if service.research_mode or not service.store.rolling:
        return {"mode": "fixed", "snapshots": []}
    service._forecast_state()
    return {"mode": "rolling", "snapshots": history(service.store, limit)}


@app.get("/api/v1/radar/ticker/{ticker}", tags=["Risk Radar"])
def api_ticker_detail(
    ticker: str,
    response: Response,
    lookback: int = Query(default=90, ge=20, le=300),
    service: RadarService = Depends(get_service),
    snapshot: str | None = None,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return _reader_result(service, snapshot, lambda: service.get_ticker_detail(ticker=ticker, lookback=lookback))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/spillover/network", tags=["Contagion Graph"])
def api_spillover_network(
    response: Response,
    date: str | None = Query(default=None, description="Ngày ISO YYYY-MM-DD (mặc định: phiên dự báo mới nhất)."),
    service: RadarService = Depends(get_service),
    snapshot: str | None = None,
):
    response.headers["Cache-Control"] = "no-store"
    return _reader_result(service, snapshot, lambda: service.get_spillover_network(target_date=date))


@app.get("/api/v1/portfolio/backtest", tags=["Quant & Paper-Trading"])
def api_portfolio_backtest(
    response: Response,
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
    slippage_bps: float = Query(
        default=0.0,
        ge=0.0,
        le=50.0,
        description="Trượt giá ước tính mỗi chiều (bps).",
    ),
    target_ann_vol: float | None = Query(
        default=None,
        ge=0.05,
        le=0.50,
        description="Mục tiêu biến động năm hóa (ví dụ 0.15 = 15%, phần vượt giữ tiền mặt).",
    ),
    service: RadarService = Depends(get_service),
    snapshot: str | None = None,
):
    response.headers["Cache-Control"] = "no-store"
    return _reader_result(service, snapshot, lambda: service.run_backtest_comparison(
        enforce_t25=enforce_t25,
        no_trade_buffer=no_trade_buffer,
        smoothing_alpha=smoothing_alpha,
        rebalance_freq=rebalance_freq,
        max_weight=max_weight,
        buy_cost_bps=buy_cost_bps,
        sell_cost_bps=sell_cost_bps,
        slippage_bps=slippage_bps,
        target_ann_vol=target_ann_vol,
    ))


@app.get("/api/v1/portfolio/paper-trading", tags=["Quant & Paper-Trading"])
def api_paper_trading(
    response: Response,
    service: RadarService = Depends(get_service),
    snapshot: str | None = None,
):
    response.headers["Cache-Control"] = "no-store"
    return _reader_result(service, snapshot, service.get_paper_trading_summary)


@app.get("/api/v1/monitoring/overview", tags=["MLOps & Monitoring"])
def api_monitoring_overview(
    response: Response,
    rolling_window: int = Query(default=20, ge=5, le=60),
    service: RadarService = Depends(get_service),
    snapshot: str | None = None,
):
    response.headers["Cache-Control"] = "no-store"
    return _reader_result(service, snapshot, lambda: service.get_monitoring_overview(rolling_window=rolling_window))


@app.get("/api/v1/monitoring/forward-log", tags=["MLOps & Monitoring"])
def api_forward_log(
    limit: int = Query(default=200, ge=1, le=500),
    format: Literal["json", "csv"] = Query(default="json"),
    service: RadarService = Depends(get_service),
):
    rows = service.get_forward_log(limit=limit)
    if format == "csv":
        buf = io.StringIO()
        fields = [
            "target_date", "issued_at", "receipt_hash", "scored_at",
            "n_actuals", "n_issued", "fresh_news_tickers", "champion_qlike", "challenger_qlike", "delta_qlike",
        ]
        writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return PlainTextResponse(
            buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": "attachment; filename=vievolatility_forward_log.csv"},
        )
    return {"count": len(rows), "rows": rows}


def _dispatch_flow(job_name: str, cfg, body: JobTriggerRequest) -> dict:
    if job_name == "bootstrap":
        return bootstrap_radar_flow(cfg)
    if job_name == "catchup":
        return catchup_and_refresh_flow(cfg)
    if job_name == "pre_market":
        return pre_market_forecast_flow(cfg, max_news_pages=body.max_news_pages)
    if job_name == "post_market":
        return post_market_sync_flow(cfg)
    if job_name == "eod_reverify":
        return eod_reverify_flow(cfg)
    raise HTTPException(status_code=400, detail=f"Job không hỗ trợ: {job_name}")


@app.post("/api/v1/jobs/{job_name}", tags=["Orchestration"])
def api_trigger_job(
    job_name: Literal["bootstrap", "catchup", "pre_market", "post_market", "eod_reverify"],
    body: JobTriggerRequest = JobTriggerRequest(),
    async_run: bool = Query(default=False, description="Chạy nền trả về HTTP 202 và job_id để tránh timeout."),
    _auth: None = Depends(_verify_admin_token),
    service: RadarService = Depends(get_service),
):
    global _active_job_id
    if service.research_mode:
        raise HTTPException(status_code=409, detail="Bản nghiên cứu chỉ đọc, không đồng bộ dữ liệu.")
    cfg = service.config

    if not async_run:
        return _dispatch_flow(job_name, cfg, body)

    with _job_guard:
        if _active_job_id is not None:
            raise HTTPException(
                status_code=409,
                detail=f"Đang có tác vụ đồng bộ khác đang chạy (job_id={_active_job_id}).",
            )
        job_id = service.store.record_job_start(job_type=f"async_{job_name}")
        _active_job_id = job_id

    def _worker():
        global _active_job_id
        try:
            res = _dispatch_flow(job_name, cfg, body)
            service.store.record_job_finish(job_id, status="SUCCESS", summary=res)
        except Exception as exc:
            service.store.record_job_finish(job_id, status="FAILED", error_text=str(exc))
        finally:
            with _job_guard:
                if _active_job_id == job_id:
                    _active_job_id = None

    threading.Thread(target=_worker, daemon=True).start()
    return JSONResponse(status_code=202, content={"job_id": job_id, "job_name": job_name, "status": "RUNNING"})


@app.get("/api/v1/jobs/{job_id}", tags=["Orchestration"])
def api_job_status(job_id: int, service: RadarService = Depends(get_service),
                   x_radar_token: str | None = Header(default=None)):
    if service.store.rolling:
        _verify_admin_token(x_radar_token,service)
    job = service.store.get_job_run(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy job_id={job_id}.")
    if service.store.rolling:
        job.update(feedback(job))
    return job


if DASHBOARD_DIR.exists():
    app.mount("/static", StaticFiles(directory=DASHBOARD_DIR), name="dashboard_static")


@app.get("/", include_in_schema=False)
def serve_dashboard_root(service=Depends(get_service)):
    index_file = DASHBOARD_DIR / ("live.html" if service.store.rolling and not service.research_mode else "index.html")
    if index_file.exists():
        return FileResponse(index_file, headers={"Cache-Control": "no-store"})
    return JSONResponse({"message": "VieVolatility API đang hoạt động. Xem /docs."})


@app.get("/admin", include_in_schema=False)
def serve_admin(service=Depends(get_service)):
    if service.research_mode or not service.store.rolling:
        raise HTTPException(404)
    return FileResponse(DASHBOARD_DIR / "admin.html",headers={"Cache-Control":"no-store"})


@app.get("/details", include_in_schema=False)
def serve_details(service=Depends(get_service)):
    return serve_dashboard_root(service)

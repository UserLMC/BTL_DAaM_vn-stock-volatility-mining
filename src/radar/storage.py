"""Live Operational Data Store (Parquet + DuckDB/PyArrow + SQLite State & Audit Ledger).

Hoàn toàn tách biệt với `data/reference`, `data/processed` và `data/preperiod` để bảo toàn
100% tính tái lập và bộ kiểm thử hồi quy của nhánh nghiên cứu.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

import pandas as pd

from src.data_collection.align_and_eda import align_to_trading_day, parse_published_time

from .config import PROJECT_ROOT, RadarConfig, get_radar_config, get_ticker_exchange
from .plugins import SCORE_COLUMNS, get_sentiment_plugin

try:
    import duckdb  # type: ignore

    HAS_DUCKDB = True
except ImportError:
    duckdb = None
    HAS_DUCKDB = False


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_parquet(df: pd.DataFrame, target: Path) -> None:
    """Ghi Parquet nguyên tử (atomic replace) để API đang đọc không bao giờ gặp file dở dang."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".parquet", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        df.to_parquet(tmp_path, index=False)
        tmp_path.replace(target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class LiveRadarStore:
    """Quản lý toàn bộ dữ liệu vận hành live, sổ lệnh Paper-Trading T+2.5 và nhật ký kiểm toán."""

    def __init__(self, config: RadarConfig | None = None):
        self.config = config or get_radar_config()
        self.live_dir = self.config.live_dir
        self.ohlcv_path = self.live_dir / "ohlcv_live.parquet"
        self.vnindex_path = self.live_dir / "vnindex_live.parquet"
        self.news_path = self.live_dir / "news_live.parquet"
        self.tickers_path = self.live_dir / "tickers_live.csv"
        self.db_path = self.config.sqlite_path

    @property
    def rolling(self) -> bool:
        return (self.live_dir / "rolling.enabled").is_file()

    def ensure_schema(self) -> None:
        self.live_dir.mkdir(parents=True, exist_ok=True)
        self.config.registry_dir.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    category TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    ticker TEXT,
                    trading_date TEXT,
                    message TEXT NOT NULL,
                    details_json TEXT
                );

                -- Immutable issued forecasts, independent of the recalculated dashboard history.
                CREATE TABLE IF NOT EXISTS paired_forecasts (
                    target_date TEXT PRIMARY KEY,
                    issued_at TEXT NOT NULL,
                    pair_key TEXT NOT NULL,
                    champion_run TEXT NOT NULL,
                    forecasts TEXT NOT NULL,
                    scored_at TEXT,
                    actuals TEXT,
                    scores TEXT,
                    receipt_hash TEXT,
                    fresh_counts TEXT
                );
                CREATE INDEX IF NOT EXISTS paired_window ON paired_forecasts(pair_key, target_date);

                CREATE TABLE IF NOT EXISTS universe_snapshots (
                    target_date TEXT PRIMARY KEY,
                    source_date TEXT NOT NULL,
                    snapshot TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS job_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trading_date TEXT,
                    slot_name TEXT,
                    job_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    attempts INTEGER DEFAULT 1,
                    summary_json TEXT,
                    error_text TEXT
                );
                CREATE INDEX IF NOT EXISTS job_runs_slot ON job_runs(trading_date, slot_name, status);

                CREATE TABLE IF NOT EXISTS paper_state_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS forecast_ledger (
                    target_date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    pred_vol REAL NOT NULL,
                    realized_vol REAL,
                    qlike_error REAL,
                    sq_error REAL,
                    risk_regime TEXT NOT NULL,
                    vol_percentile REAL NOT NULL,
                    top_spillover_from TEXT,
                    news_count_3d INTEGER DEFAULT 0,
                    sentiment_score REAL DEFAULT 0.0,
                    aspect_driver TEXT DEFAULT 'MARKET_SECTOR',
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (target_date, ticker, model_name)
                );

                CREATE TABLE IF NOT EXISTS paper_nav_history (
                    trading_date TEXT PRIMARY KEY,
                    nav_vnd REAL NOT NULL,
                    nav_unit REAL NOT NULL,
                    daily_ret_pct REAL NOT NULL,
                    drawdown_pct REAL NOT NULL,
                    cash_vnd REAL NOT NULL,
                    unsettled_cash_vnd REAL DEFAULT 0.0,
                    equity_vnd REAL NOT NULL,
                    locked_equity_vnd REAL NOT NULL,
                    turnover_pct REAL NOT NULL,
                    fees_taxes_vnd REAL NOT NULL,
                    benchmark_nav_unit REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS paper_positions (
                    ticker TEXT PRIMARY KEY,
                    sector TEXT NOT NULL,
                    total_shares INTEGER NOT NULL,
                    sellable_shares INTEGER NOT NULL,
                    locked_t1_shares INTEGER NOT NULL,
                    locked_t2_shares INTEGER NOT NULL,
                    last_price_vnd REAL NOT NULL,
                    market_value_vnd REAL NOT NULL,
                    current_weight REAL NOT NULL,
                    target_weight REAL NOT NULL,
                    updated_date TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS paper_orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trading_date TEXT NOT NULL,
                    settle_sellable_date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL,
                    shares INTEGER NOT NULL,
                    exec_price_vnd REAL NOT NULL,
                    gross_vnd REAL NOT NULL,
                    fee_tax_vnd REAL NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            # Di trú cột mới an toàn cho DB hiện có
            self._ensure_column(conn, "paired_forecasts", "receipt_hash", "TEXT")
            self._ensure_column(conn, "paired_forecasts", "fresh_counts", "TEXT")
            self._ensure_column(conn, "paper_nav_history", "unsettled_cash_vnd", "REAL DEFAULT 0.0")
            if self.rolling:
                conn.execute("""CREATE TABLE IF NOT EXISTS live_edits (
                    id INTEGER PRIMARY KEY, created TEXT NOT NULL, effective TEXT NOT NULL,
                    ticker TEXT NOT NULL, action TEXT NOT NULL, replacement TEXT, role TEXT,
                    reason TEXT NOT NULL)""")

    def edit_revision(self):
        with self._connect() as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='live_edits'").fetchone():
                self.ensure_schema()
            return conn.execute("SELECT COALESCE(MAX(id),0) FROM live_edits").fetchone()[0]

    @staticmethod
    def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")

    @contextmanager
    def _connect(self):
        self.live_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def is_bootstrapped(self) -> bool:
        return (
            self.ohlcv_path.exists()
            and self.vnindex_path.exists()
            and self.tickers_path.exists()
            and self.db_path.exists()
        )

    def latest_issue(self) -> tuple[str, str] | None:
        """The scheduler may have sealed a forecast without changing any parquet file."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT target_date, issued_at FROM paired_forecasts ORDER BY target_date DESC LIMIT 1"
            ).fetchone()
        return tuple(row) if row else None

    def news_sync_status(self) -> dict:
        with self._connect() as conn:
            row = conn.execute(
                """SELECT created_at, category, details_json FROM audit_events
                   WHERE category IN ('DAILY_NEWS_SYNC','NEWS_SCRAPE_ERROR') ORDER BY id DESC LIMIT 1"""
            ).fetchone()
        if not row:
            return {"status": "unknown"}
        details = json.loads(row["details_json"] or "{}")
        errors = details.get("errors_by_source", details.get("counts", {}))
        failed = row["category"] == "NEWS_SCRAPE_ERROR"
        return {
            "status": "unverified" if failed else ("partial" if details.get("scrape_errors") else "ok"),
            "checked_at": row["created_at"],
            "errors_by_source": errors,
        }

    def engine_info(self) -> dict:
        return {
            "analytics_engine": "duckdb+parquet" if HAS_DUCKDB else "pyarrow+parquet",
            "state_store": "sqlite_wal",
            "duckdb_enabled": HAS_DUCKDB,
            "live_dir": str(self.live_dir),
            "bootstrapped": self.is_bootstrapped(),
        }

    def bootstrap_from_research(self, force: bool = False) -> dict:
        """Khởi tạo Live Store từ snapshot nghiên cứu đã kiểm chứng mà không chạm vào file gốc."""
        self.ensure_schema()
        if self.is_bootstrapped() and not force:
            ohlcv = self.load_ohlcv()
            return {
                "status": "already_bootstrapped",
                "rows_ohlcv": len(ohlcv),
                "last_trading_date": str(ohlcv["trading_date"].max()),
            }

        if self.rolling:
            raise RuntimeError("Kho rolling thiếu tệp, cần khôi phục đúng phiên bản rổ.")
        src_dir = self.config.research_data_dir / "processed"
        ohlcv_df = pd.read_parquet(src_dir / "market_ohlcv_vol.parquet").sort_values(
            ["ticker", "trading_date"]
        ).reset_index(drop=True)
        vni_df = pd.read_parquet(src_dir / "vnindex_ohlcv_vol.parquet").sort_values(
            "trading_date"
        ).reset_index(drop=True)
        tickers_df = pd.read_csv(src_dir / "selected_30_tickers.csv").drop(columns=["icbCode2"], errors="ignore")
        icb_df = pd.read_csv(PROJECT_ROOT / "data/reference/icb.csv", dtype=str)
        tickers_merged = tickers_df.merge(icb_df[["ticker", "icbCode2"]], on="ticker", how="left")
        tickers_merged["exchange"] = tickers_merged["ticker"].map(get_ticker_exchange)

        atomic_write_parquet(ohlcv_df, self.ohlcv_path)
        atomic_write_parquet(vni_df, self.vnindex_path)
        tickers_merged.to_csv(self.tickers_path, index=False)

        # Ưu tiên lịch sử đúng rổ, kể cả các mã chỉ có trong Preperiod.
        news_src = src_dir / "news_aligned.parquet"
        if not news_src.exists():
            news_src = PROJECT_ROOT / "data/processed/news_cleaned.parquet"
        news_count = 0
        if news_src.exists():
            raw_news = pd.read_parquet(news_src)
            live_tickers = set(tickers_merged["ticker"].str.upper())
            sector_map = dict(zip(tickers_merged["ticker"].str.upper(), tickers_merged["sector"]))
            sub_news = raw_news[raw_news["ticker"].str.upper().isin(live_tickers)].copy()

            sub_news["published_dt"] = sub_news["published_at"].apply(parse_published_time)
            if news_src.name == "news_aligned.parquet" and "trading_date" in sub_news:
                # The return series starts one session after the research news calendar.
                sub_news["trading_date_dt"] = pd.to_datetime(sub_news["trading_date"])
            else:
                t_list = list(pd.to_datetime(vni_df["trading_date"]).dt.normalize().sort_values().unique())
                t_set = set(t_list)
                sub_news["trading_date_dt"] = sub_news["published_dt"].apply(
                    lambda dt: align_to_trading_day(dt, t_list, t_set)
                )
            sub_news = sub_news.dropna(subset=["trading_date_dt"]).copy()
            sub_news["trading_date"] = sub_news["trading_date_dt"].dt.strftime("%Y-%m-%d")
            sub_news["ticker"] = sub_news["ticker"].str.upper()
            sub_news["sector"] = sub_news["ticker"].map(sector_map)
            sub_news["ingested_at"] = sub_news["published_dt"].dt.strftime("%Y-%m-%dT%H:%M:%S+07:00")
            if "sapo" not in sub_news.columns:
                sub_news["sapo"] = ""

            plugin = get_sentiment_plugin()
            annotated = plugin.annotate_news_frame(sub_news)
            keep_cols = [
                "ticker", "sector", "source", "title", "sapo", "url",
                "published_at", "ingested_at", "trading_date", "aspect", "sentiment_score",
            ]
            for c in keep_cols:
                if c not in annotated.columns:
                    annotated[c] = ""
            if plugin.is_phobert:
                keep_cols.extend(SCORE_COLUMNS)
            annotated = annotated[keep_cols].drop_duplicates(subset=["ticker", "url"]).reset_index(drop=True)
            atomic_write_parquet(annotated, self.news_path)
            news_count = len(annotated)
        else:
            empty_news = pd.DataFrame(
                columns=[
                    "ticker", "sector", "source", "title", "sapo", "url",
                    "published_at", "ingested_at", "trading_date", "aspect", "sentiment_score",
                ]
            )
            atomic_write_parquet(empty_news, self.news_path)

        # Nạp lịch sử nhật ký đối chiếu OHLC & chuyển sàn vào bảng audit_events để minh bạch hóa Data Quality
        with self._connect() as conn:
            conn.execute("DELETE FROM audit_events WHERE category IN ('HISTORICAL_OHLC_RECONCILE', 'EXCHANGE_TRANSFER', 'BOOTSTRAP')")

        corr_path = src_dir / "ohlc_corrections.csv"
        if corr_path.exists():
            corr_df = pd.read_csv(corr_path)
            for row in corr_df.to_dict(orient="records"):
                self.log_audit(
                    category="HISTORICAL_OHLC_RECONCILE",
                    severity="INFO",
                    ticker=str(row.get("ticker", "")),
                    trading_date=str(row.get("time", "")),
                    message=f"Đối chiếu & hiệu chỉnh biên OHLC Vietcap qua CafeF/DNSE cho {row.get('ticker')}",
                    details=row,
                )

        nontrade_path = src_dir / "nontrading_sessions.csv"
        if nontrade_path.exists():
            nt_df = pd.read_csv(nontrade_path)
            for row in nt_df.to_dict(orient="records"):
                self.log_audit(
                    category="EXCHANGE_TRANSFER",
                    severity="WARNING",
                    ticker=str(row.get("ticker", "")),
                    trading_date=str(row.get("time", "")),
                    message=f"Phiên ngừng giao dịch chuyển sàn đã xác minh ({row.get('raw_status')})",
                    details=row,
                )

        last_date = str(ohlcv_df["trading_date"].max())
        self.log_audit(
            category="BOOTSTRAP",
            severity="INFO",
            message=f"Khởi tạo Live Store thành công từ rổ '{self.config.cohort}' ({len(ohlcv_df)} dòng giá, {news_count} bản tin, đến {last_date}).",
            details={"cohort": self.config.cohort, "rows_ohlcv": len(ohlcv_df), "rows_news": news_count, "last_date": last_date},
        )
        return {
            "status": "bootstrapped",
            "cohort": self.config.cohort,
            "rows_ohlcv": len(ohlcv_df),
            "rows_news": news_count,
            "last_trading_date": last_date,
        }

    def load_ohlcv(self) -> pd.DataFrame:
        if not self.ohlcv_path.exists():
            self.bootstrap_from_research()
        if HAS_DUCKDB:
            con = duckdb.connect()
            try:
                return con.execute("SELECT * FROM read_parquet(?) ORDER BY ticker, trading_date", [self.ohlcv_path.as_posix()]).df()
            finally:
                con.close()
        return pd.read_parquet(self.ohlcv_path).sort_values(["ticker", "trading_date"]).reset_index(drop=True)

    def load_vnindex(self) -> pd.DataFrame:
        if not self.vnindex_path.exists():
            self.bootstrap_from_research()
        return pd.read_parquet(self.vnindex_path).sort_values("trading_date").reset_index(drop=True)

    def load_news(self) -> pd.DataFrame:
        if not self.news_path.exists():
            self.bootstrap_from_research()
        return pd.read_parquet(self.news_path)

    def load_tickers(self) -> pd.DataFrame:
        if not self.tickers_path.exists():
            self.bootstrap_from_research()
        df = pd.read_csv(self.tickers_path, dtype={"icbCode2": str})
        if "exchange" not in df.columns:
            df["exchange"] = df["ticker"].map(get_ticker_exchange)
        return df

    def log_audit(
        self,
        category: str,
        message: str,
        severity: str = "INFO",
        ticker: str | None = None,
        trading_date: str | None = None,
        details: dict | None = None,
    ) -> None:
        self.ensure_schema()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_events (created_at, category, severity, ticker, trading_date, message, details_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    utc_now_iso(),
                    category,
                    severity,
                    ticker,
                    trading_date,
                    message,
                    json.dumps(details or {}, ensure_ascii=False),
                ),
            )

    def get_audit_events(self, limit: int = 100) -> list[dict]:
        self.ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_events ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        result = []
        for r in rows:
            item = dict(r)
            item["details"] = json.loads(item.pop("details_json") or "{}")
            result.append(item)
        return result

    def upsert_forecasts(self, records: list[dict], *, replace_pending: str | None = None) -> None:
        if not records and not replace_pending:
            return
        self.ensure_schema()
        now = utc_now_iso()
        with self._connect() as conn:
            if replace_pending:
                conn.execute("DELETE FROM forecast_ledger WHERE target_date=? AND realized_vol IS NULL", (replace_pending,))
            conn.executemany(
                """
                INSERT INTO forecast_ledger (
                    target_date, ticker, sector, model_name, model_version,
                    pred_vol, realized_vol, qlike_error, sq_error,
                    risk_regime, vol_percentile, top_spillover_from,
                    news_count_3d, sentiment_score, aspect_driver, created_at
                ) VALUES (
                    :target_date, :ticker, :sector, :model_name, :model_version,
                    :pred_vol, :realized_vol, :qlike_error, :sq_error,
                    :risk_regime, :vol_percentile, :top_spillover_from,
                    :news_count_3d, :sentiment_score, :aspect_driver, :created_at
                )
                ON CONFLICT(target_date, ticker, model_name) DO UPDATE SET
                    model_version=excluded.model_version,
                    pred_vol=excluded.pred_vol,
                    realized_vol=COALESCE(excluded.realized_vol, forecast_ledger.realized_vol),
                    qlike_error=COALESCE(excluded.qlike_error, forecast_ledger.qlike_error),
                    sq_error=COALESCE(excluded.sq_error, forecast_ledger.sq_error),
                    risk_regime=excluded.risk_regime,
                    vol_percentile=excluded.vol_percentile,
                    top_spillover_from=excluded.top_spillover_from,
                    news_count_3d=excluded.news_count_3d,
                    sentiment_score=excluded.sentiment_score,
                    aspect_driver=excluded.aspect_driver
                """,
                [{**rec, "created_at": rec.get("created_at", now)} for rec in records],
            )

    def get_latest_forecasts(self, model_name: str | None = None) -> list[dict]:
        self.ensure_schema()
        with self._connect() as conn:
            if model_name:
                latest = conn.execute(
                    "SELECT MAX(target_date) AS d FROM forecast_ledger WHERE model_name = ?",
                    (model_name,),
                ).fetchone()
                if not latest or not latest["d"]:
                    return []
                rows = conn.execute(
                    "SELECT * FROM forecast_ledger WHERE model_name = ? AND target_date = ? ORDER BY pred_vol DESC",
                    (model_name, latest["d"]),
                ).fetchall()
            else:
                latest = conn.execute("SELECT MAX(target_date) AS d FROM forecast_ledger").fetchone()
                if not latest or not latest["d"]:
                    return []
                rows = conn.execute(
                    "SELECT * FROM forecast_ledger WHERE target_date = ? ORDER BY pred_vol DESC",
                    (latest["d"],),
                ).fetchall()
        return [dict(r) for r in rows]

    def save_paper_trading_snapshot(
        self,
        nav_rows: list[dict],
        position_rows: list[dict],
        order_rows: list[dict],
    ) -> None:
        self.ensure_schema()
        with self._connect() as conn:
            conn.execute("DELETE FROM paper_nav_history")
            conn.execute("DELETE FROM paper_positions")
            conn.execute("DELETE FROM paper_orders")
            if nav_rows:
                conn.executemany(
                    """
                    INSERT INTO paper_nav_history (
                        trading_date, nav_vnd, nav_unit, daily_ret_pct, drawdown_pct,
                        cash_vnd, unsettled_cash_vnd, equity_vnd, locked_equity_vnd,
                        turnover_pct, fees_taxes_vnd, benchmark_nav_unit
                    ) VALUES (
                        :trading_date, :nav_vnd, :nav_unit, :daily_ret_pct, :drawdown_pct,
                        :cash_vnd, :unsettled_cash_vnd, :equity_vnd, :locked_equity_vnd,
                        :turnover_pct, :fees_taxes_vnd, :benchmark_nav_unit
                    )
                    """,
                    [{"unsettled_cash_vnd": 0.0, **r} for r in nav_rows],
                )
            if position_rows:
                conn.executemany(
                    """
                    INSERT INTO paper_positions (
                        ticker, sector, total_shares, sellable_shares, locked_t1_shares, locked_t2_shares,
                        last_price_vnd, market_value_vnd, current_weight, target_weight, updated_date
                    ) VALUES (
                        :ticker, :sector, :total_shares, :sellable_shares, :locked_t1_shares, :locked_t2_shares,
                        :last_price_vnd, :market_value_vnd, :current_weight, :target_weight, :updated_date
                    )
                    """,
                    position_rows,
                )
            if order_rows:
                now = utc_now_iso()
                conn.executemany(
                    """
                    INSERT INTO paper_orders (
                        trading_date, settle_sellable_date, ticker, side, shares,
                        exec_price_vnd, gross_vnd, fee_tax_vnd, status, reason, created_at
                    ) VALUES (
                        :trading_date, :settle_sellable_date, :ticker, :side, :shares,
                        :exec_price_vnd, :gross_vnd, :fee_tax_vnd, :status, :reason, :created_at
                    )
                    """,
                    [{**o, "created_at": o.get("created_at", now)} for o in order_rows],
                )

    def get_paper_trading_state(self, max_orders: int = 120) -> dict:
        self.ensure_schema()
        with self._connect() as conn:
            nav = [dict(r) for r in conn.execute("SELECT * FROM paper_nav_history ORDER BY trading_date").fetchall()]
            positions = [
                dict(r)
                for r in conn.execute("SELECT * FROM paper_positions ORDER BY market_value_vnd DESC").fetchall()
            ]
            orders = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM paper_orders ORDER BY trading_date DESC, id DESC LIMIT ?",
                    (int(max_orders),),
                ).fetchall()
            ]
        return {"nav_history": nav, "positions": positions, "orders": orders}

    def append_paper_trading_delta(
        self,
        new_nav_rows: list[dict],
        position_rows: list[dict],
        new_order_rows: list[dict],
    ) -> None:
        """Cập nhật sổ cái Paper-Trading theo cơ chế append-only (không xóa lịch sử lệnh cũ)."""
        self.ensure_schema()
        with self._connect() as conn:
            if new_nav_rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO paper_nav_history (
                        trading_date, nav_vnd, nav_unit, daily_ret_pct, drawdown_pct,
                        cash_vnd, unsettled_cash_vnd, equity_vnd, locked_equity_vnd,
                        turnover_pct, fees_taxes_vnd, benchmark_nav_unit
                    ) VALUES (
                        :trading_date, :nav_vnd, :nav_unit, :daily_ret_pct, :drawdown_pct,
                        :cash_vnd, :unsettled_cash_vnd, :equity_vnd, :locked_equity_vnd,
                        :turnover_pct, :fees_taxes_vnd, :benchmark_nav_unit
                    )
                    """,
                    [{"unsettled_cash_vnd": 0.0, **r} for r in new_nav_rows],
                )
            conn.execute("DELETE FROM paper_positions")
            if position_rows:
                conn.executemany(
                    """
                    INSERT INTO paper_positions (
                        ticker, sector, total_shares, sellable_shares, locked_t1_shares, locked_t2_shares,
                        last_price_vnd, market_value_vnd, current_weight, target_weight, updated_date
                    ) VALUES (
                        :ticker, :sector, :total_shares, :sellable_shares, :locked_t1_shares, :locked_t2_shares,
                        :last_price_vnd, :market_value_vnd, :current_weight, :target_weight, :updated_date
                    )
                    """,
                    position_rows,
                )
            if new_order_rows:
                now = utc_now_iso()
                conn.executemany(
                    """
                    INSERT INTO paper_orders (
                        trading_date, settle_sellable_date, ticker, side, shares,
                        exec_price_vnd, gross_vnd, fee_tax_vnd, status, reason, created_at
                    ) VALUES (
                        :trading_date, :settle_sellable_date, :ticker, :side, :shares,
                        :exec_price_vnd, :gross_vnd, :fee_tax_vnd, :status, :reason, :created_at
                    )
                    """,
                    [{**o, "created_at": o.get("created_at", now)} for o in new_order_rows],
                )

    def get_paper_meta(self) -> dict[str, str]:
        self.ensure_schema()
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM paper_state_meta").fetchall()
        return {r["key"]: r["value"] for r in rows}

    def set_paper_meta(self, mapping: dict[str, str]) -> None:
        self.ensure_schema()
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO paper_state_meta (key, value) VALUES (?, ?)",
                list(mapping.items()),
            )

    def record_job_start(
        self,
        job_type: str,
        trading_date: str | None = None,
        slot_name: str | None = None,
        attempts: int = 1,
        started_at: str | None = None,
    ) -> int:
        self.ensure_schema()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO job_runs (trading_date, slot_name, job_type, status, started_at, attempts)
                VALUES (?, ?, ?, 'RUNNING', ?, ?)
                """,
                (trading_date, slot_name, job_type, started_at or utc_now_iso(), int(attempts)),
            )
            return int(cur.lastrowid)

    def record_job_finish(
        self,
        job_id: int,
        status: str,
        summary: dict | None = None,
        error_text: str | None = None,
    ) -> None:
        self.ensure_schema()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE job_runs
                SET status = ?, finished_at = ?, summary_json = ?, error_text = ?
                WHERE id = ?
                """,
                (
                    status,
                    utc_now_iso(),
                    json.dumps(summary or {}, ensure_ascii=False, default=str),
                    error_text,
                    int(job_id),
                ),
            )

    def get_job_run(self, job_id: int) -> dict | None:
        self.ensure_schema()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM job_runs WHERE id = ?", (int(job_id),)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["summary"] = json.loads(item.pop("summary_json") or "{}")
        return item

    def get_recent_jobs(self, limit: int = 20) -> list[dict]:
        self.ensure_schema()
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM job_runs ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["summary"] = json.loads(item.pop("summary_json") or "{}")
            out.append(item)
        return out

    def has_succeeded_slot(self, trading_date: str, slot_name: str) -> bool:
        self.ensure_schema()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM job_runs WHERE trading_date = ? AND slot_name = ? AND status = 'SUCCESS' LIMIT 1",
                (trading_date, slot_name),
            ).fetchone()
        return row is not None

    def get_slot_attempts(self, trading_date: str, slot_name: str) -> tuple[int, str | None]:
        self.ensure_schema()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt, MAX(started_at) AS last_at FROM job_runs WHERE trading_date = ? AND slot_name = ?",
                (trading_date, slot_name),
            ).fetchone()
        return int(row["cnt"] or 0), row["last_at"]

    def backup_sqlite(self, destination: Path) -> Path:
        """Sao lưu trực tuyến SQLite an toàn ngay cả khi API đang phục vụ."""
        self.ensure_schema()
        destination.parent.mkdir(parents=True, exist_ok=True)
        src = sqlite3.connect(self.db_path, timeout=30.0)
        dst = sqlite3.connect(destination)
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        return destination

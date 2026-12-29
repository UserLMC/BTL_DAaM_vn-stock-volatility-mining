"""Cảnh báo vận hành và bản tin rủi ro trước phiên qua Telegram Bot / Webhook JSON."""

from __future__ import annotations

import logging
import requests

from .config import RadarConfig, get_radar_config
from .storage import LiveRadarStore

LOGGER = logging.getLogger(__name__)


class AlertDispatcher:
    """Gửi thông báo ra Telegram / Webhook nếu đã cấu hình biến môi trường; không bao giờ làm lỗi luồng chính."""

    def __init__(self, config: RadarConfig | None = None, store: LiveRadarStore | None = None):
        self.config = config or get_radar_config()
        self.store = store or LiveRadarStore(self.config)

    @property
    def has_telegram(self) -> bool:
        return bool(self.config.telegram_bot_token and self.config.telegram_chat_id)

    @property
    def has_webhook(self) -> bool:
        return bool(self.config.webhook_url)

    @property
    def is_configured(self) -> bool:
        return self.has_telegram or self.has_webhook

    def _send_telegram(self, text: str) -> tuple[bool, str]:
        url = f"https://api.telegram.org/bot{self.config.telegram_bot_token}/sendMessage"
        try:
            resp = requests.post(
                url,
                json={"chat_id": self.config.telegram_chat_id, "text": text, "disable_web_page_preview": True},
                timeout=12,
            )
            if resp.status_code == 200:
                return True, "ok"
            return False, f"HTTP {resp.status_code}: {resp.text[:160]}"
        except Exception as exc:
            return False, str(exc)

    def _send_webhook(self, payload: dict) -> tuple[bool, str]:
        try:
            resp = requests.post(self.config.webhook_url, json=payload, timeout=12)
            if 200 <= resp.status_code < 300:
                return True, "ok"
            return False, f"HTTP {resp.status_code}: {resp.text[:160]}"
        except Exception as exc:
            return False, str(exc)

    def send_operational_alert(
        self,
        title: str,
        message: str,
        severity: str = "WARNING",
        details: dict | None = None,
    ) -> dict:
        text = f"[VieVolatility · {severity}] {title}\n{message}"
        results: dict[str, dict] = {}
        if not self.is_configured:
            return {"sent": False, "reason": "not_configured", "channels": results}
        if self.has_telegram:
            ok, info = self._send_telegram(text)
            results["telegram"] = {"ok": ok, "info": info}
        if self.has_webhook:
            ok, info = self._send_webhook(
                {"service": "VieVolatility", "severity": severity, "title": title, "message": message, "details": details or {}}
            )
            results["webhook"] = {"ok": ok, "info": info}
        sent = any(v["ok"] for v in results.values())
        if not sent:
            LOGGER.warning("Gửi cảnh báo thất bại: %s", results)
            try:
                self.store.log_audit(
                    category="ALERT_DELIVERY_FAILED",
                    severity="WARNING",
                    message=f"Không gửi được cảnh báo '{title}'.",
                    details=results,
                )
            except Exception:
                pass
        return {"sent": sent, "channels": results}

    def send_premarket_brief(self, radar_payload: dict) -> dict:
        target = radar_payload.get("target_date", "")
        kpis = radar_payload.get("kpis", {})
        fresh = radar_payload.get("freshness", {})
        top5 = radar_payload.get("forecasts", [])[:5]
        lines = [
            f"Bản tin rủi ro trước phiên {target} ({radar_payload.get('forecast_status', 'PROVISIONAL')})",
            f"TSI: {kpis.get('current_tsi_pct')}% ({kpis.get('contagion_regime')}) | Mã rủi ro cao: {kpis.get('high_risk_tickers', 0)} | Có tin mới: {kpis.get('fresh_news_tickers', 0)}",
        ]
        if fresh.get("is_stale"):
            lines.append(f"CẢNH BÁO DỮ LIỆU CŨ: {fresh.get('message')}")
        lines.append("Top 5 biến động dự báo cao nhất:")
        for row in top5:
            rng = f"[{row.get('pred_low_daily_vol_pct', row['pred_daily_vol_pct']):.2f}%–{row.get('pred_high_daily_vol_pct', row['pred_daily_vol_pct']):.2f}%]"
            news_tag = f" | {row.get('fresh_news_count', 0)} tin mới" if row.get("has_fresh_news") else ""
            lines.append(f"- {row['ticker']} ({row.get('exchange', 'HOSE')}): {row['pred_daily_vol_pct']:.2f}% {rng} · {row['risk_regime']}{news_tag}")
        lines.append("Lưu ý: Dự báo biên độ dao động (Garman-Klass), không phải dự báo chiều giá hay khuyến nghị giao dịch.")
        return self.send_operational_alert(
            title=f"Pre-Market Risk Brief {target}",
            message="\n".join(lines),
            severity="INFO",
            details={"target_date": target, "kpis": kpis},
        )

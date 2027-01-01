"""Compact, reproducible operator feedback from stored job summaries."""

LABELS = {
    "market_scan": "Quét tự động", "universe_scan": "Quét thị trường",
    "universe_build": "Tạo bản thử", "catchup": "Bù giá và tin",
    "post_market": "Cập nhật giá cuối phiên", "eod_reverify": "Kiểm tra lại và sao lưu",
    "pre_market": "Chốt trước phiên", "bootstrap": "Nạp dữ liệu",
}


def _symbols(items):
    return " (" + ", ".join(items[:5]) + ("…" if len(items) > 5 else "") + ")" if items else ""


def _scan(result):
    total = sum(result.get("boards", {}).values())
    parts = [f"Đã quét {total:,} mã".replace(",", ".")]
    changes = result.get("changes")
    if changes is None:
        parts.append("chưa có dữ liệu so sánh" if "changes" not in result else "lần quét đầu tiên")
    else:
        if not any(changes[k] for k in ("added", "absent", "updated")):
            parts.append("danh mục không đổi")
        for key, label in (("added", "mã mới"), ("absent", "mã vắng trên nguồn"),
                           ("updated", "mã đổi thông tin"), ("new_proposals", "đề xuất mới"),
                           ("dropped_proposals", "mã rời danh sách đề xuất")):
            items = changes[key]
            if items:
                parts.append(f"{len(items)} {label}" + _symbols(items))
    parts.append(f"{len(result.get('proposed', []))} mã đang được đề xuất")
    if result.get("failures"):
        parts.append(f"{len(result['failures'])} mã lỗi tải giá")
    if result.get("stage"):
        parts.append("đã tạo bản thử chờ duyệt")
    parts.append("rổ live giữ nguyên")
    return parts


def _sync(result):
    market, news = result.get("market"), result.get("news")
    parts = []
    if market:
        sessions = market.get("new_sessions", 0)
        if sessions:
            parts.append(f"Thêm {sessions} phiên giá")
            if "tickers_with_new_prices" in market:
                parts.append(f"{market['tickers_with_new_prices']} mã có giá mới")
        elif market.get("status") == "reverified":
            revised = market.get("revised_tickers")
            if revised is None:
                parts.append("Đã đối chiếu giá")
            elif revised:
                parts.append(f"Đã sửa giá hoặc khối lượng của {len(revised)} mã" + _symbols(revised))
            else:
                parts.append("Giá và khối lượng cổ phiếu phiên cuối không đổi")
            if market.get("index_revised"):
                parts.append("đã cập nhật VNINDEX")
        else:
            parts.append("Không có phiên giá mới")
        if market.get("last_trading_date"):
            parts.append("đến " + "/".join(reversed(market["last_trading_date"].split("-"))))
        for key, label in (("restated_tickers", "mã điều chỉnh lịch sử"), ("provider_gaps", "lượt thiếu giá")):
            if market.get(key):
                parts.append(f"{len(market[key])} {label}")
        if market.get("quarantined_bars"):
            parts.append(f"{market['quarantined_bars']} bản ghi bị cách ly")
    if news:
        count = news.get("new_articles", 0)
        parts.append(f"{count} tin mới" if count else "không ghi nhận tin mới")
        if news.get("errors_by_source"):
            parts.append("thiếu tin từ " + ", ".join(news["errors_by_source"]))
    if result.get("backup_path"):
        parts.append("đã sao lưu")
    notices = result.get("exchange_notices") or {}
    if notices.get("added"):
        parts.append(f"{notices['added']} sự kiện mới")
    state = result.get("state") or {}
    if state.get("status") in ("stale", "checkpoint_missing"):
        parts.append("dự báo chưa sẵn sàng")
    elif state.get("paired_forecast_issued"):
        parts.append("đã chốt dự báo")
    return parts


def feedback(job):
    kind = job["job_type"].removeprefix("async_")
    label = LABELS.get(kind, kind)
    result = job.get("summary") or {}
    if job["status"] != "SUCCESS":
        return dict(label=label, message=job.get("error_text") or "Đang thực hiện…")
    if kind in ("universe_scan", "market_scan"):
        parts = _scan(result)
    elif kind == "universe_build":
        added = list(result.get("additions", {}))
        parts = [f"Bản thử có {result.get('size', 0)} ứng viên", f"thêm {len(added)} mã" + _symbols(added),
                 "chờ duyệt, rổ live giữ nguyên"]
    else:
        parts = _sync(result)
    message = " · ".join(parts) if parts else "Đã nạp dữ liệu"
    return dict(label=label, message=message[0].upper()+message[1:]+".")

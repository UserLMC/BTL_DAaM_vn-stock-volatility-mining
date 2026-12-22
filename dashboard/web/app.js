const SECTOR_COLORS = {
  "Ngân hàng": "#38bdf8",
  "Bất động sản": "#f87171",
  "Chứng khoán": "#fbbf24",
  "Thép & Vật liệu": "#a78bfa",
  "Bán lẻ": "#34d399",
  "Công nghệ": "#f472b6",
};

// Plotly thay đổi cấu hình trục tại chỗ. Tạo cấu hình riêng cho từng biểu đồ.
const plotAxis = () => ({ gridcolor: "#1e293b", zerolinecolor: "#334155" });
const plotLayout = () => ({
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(15,23,42,0.55)",
  font: { color: "#cbd5e1", size: 11.5 },
  margin: { l: 48, r: 20, t: 26, b: 38 },
  xaxis: plotAxis(),
  yaxis: plotAxis(),
});

let radarCache = null;
let spilloverCache = null;

async function apiGet(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`API error ${res.status}: ${await res.text()}`);
  return res.json();
}

async function apiPost(path, body = {}) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`API error ${res.status}: ${await res.text()}`);
  return res.json();
}

function fmtVnd(num) {
  return Number(num || 0).toLocaleString("vi-VN");
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const panel = document.getElementById(btn.dataset.tab);
      panel.classList.add("active");
      window.dispatchEvent(new Event("resize"));
    });
  });
}

async function loadHealth() {
  const h = await apiGet("/api/v1/health");
  const pill = document.getElementById("health-pill");
  const champVer = h.mlflow?.champion?.version || "v1";
  pill.textContent = `LIVE • Đóng cửa: ${h.last_closed_date} → Dự báo: ${h.next_trading_date} • Champion ${champVer}`;
  pill.className = "pill pill-ok";
}

function renderRadarTable() {
  if (!radarCache) return;
  const secFilter = document.getElementById("sector-filter").value;
  const q = document.getElementById("ticker-search").value.trim().toUpperCase();
  const tbody = document.querySelector("#radar-table tbody");
  tbody.innerHTML = "";

  const filtered = radarCache.forecasts.filter((r) => {
    if (secFilter !== "ALL" && r.sector !== secFilter) return false;
    if (q && !r.ticker.includes(q)) return false;
    return true;
  });

  filtered.forEach((r) => {
    const tr = document.createElement("tr");
    const chgCls = r.vol_change_vs_ma20_pct >= 10 ? "text-neg" : r.vol_change_vs_ma20_pct <= -10 ? "text-pos" : "";
    const sentStr = r.sentiment_score > 0 ? `+${r.sentiment_score.toFixed(2)}` : r.sentiment_score.toFixed(2);
    tr.innerHTML = `
      <td><strong>${r.ticker}</strong></td>
      <td>${r.sector}</td>
      <td><strong>${r.pred_daily_vol_pct.toFixed(2)}%</strong></td>
      <td>${r.pred_ann_vol_pct.toFixed(1)}%</td>
      <td class="${chgCls}">${r.vol_change_vs_ma20_pct >= 0 ? "+" : ""}${r.vol_change_vs_ma20_pct.toFixed(1)}%</td>
      <td>P${r.vol_percentile.toFixed(0)}</td>
      <td><span class="pill regime-${r.risk_regime}">${r.risk_regime}</span></td>
      <td>${r.top_spillover_source}</td>
      <td>${r.dominant_aspect} (${sentStr}, ${r.news_count_5d} tin)</td>
      <td>${r.suggested_weight_pct.toFixed(2)}%</td>
    `;
    tr.addEventListener("click", () => loadTickerDetail(r.ticker));
    tbody.appendChild(tr);
  });
}

async function loadTickerDetail(ticker) {
  const d = await apiGet(`/api/v1/radar/ticker/${ticker}`);
  document.getElementById("detail-title").textContent = `${d.ticker} (${d.sector}) — Dự báo phiên ${d.next_trading_date}: ${d.next_pred_daily_vol_pct.toFixed(2)}%`;
  const badge = document.getElementById("detail-badge");
  badge.textContent = `Next: ${d.next_pred_daily_vol_pct.toFixed(2)}%/ngày`;

  if (window.Plotly) {
    const traces = [
      {
        x: d.dates,
        y: d.realized_daily_vol_pct,
        name: "Biến động thực tế (Garman-Klass)",
        type: "scatter",
        mode: "lines",
        line: { color: "#94a3b8", width: 1.4 },
      },
      {
        x: [...d.dates, d.next_trading_date],
        y: [...d.st_gat_pred_daily_vol_pct, d.next_pred_daily_vol_pct],
        name: "ST-GAT Dự báo",
        type: "scatter",
        mode: "lines+markers",
        marker: { size: 4 },
        line: { color: "#38bdf8", width: 2.1 },
      },
      {
        x: d.dates,
        y: d.har_rv_pred_daily_vol_pct,
        name: "HAR-RV Baseline",
        type: "scatter",
        mode: "lines",
        line: { color: "#f59e0b", width: 1.3, dash: "dot" },
      },
    ];
    Plotly.newPlot(
      "chart-ticker-vol",
      traces,
      {
        ...plotLayout(),
        legend: { orientation: "h", y: 1.14 },
        yaxis: { ...plotAxis(), title: "Biến động ngày (%)" },
      },
      { responsive: true, displayModeBar: false }
    );
  }

  if (d.recent_news && d.recent_news.length > 0) {
    renderNewsList(d.recent_news, d.ticker);
  }
}

function renderNewsList(items, labelTicker = null) {
  const box = document.getElementById("news-feed");
  if (!items || items.length === 0) {
    box.innerHTML = `<p class="hint">Chưa có bản tin mới cho lựa chọn này.</p>`;
    return;
  }
  box.innerHTML = items
    .slice(0, 14)
    .map((n) => {
      const sc = Number(n.sentiment_score || 0);
      const cls = sc > 0.05 ? "text-pos" : sc < -0.05 ? "text-neg" : "";
      const tk = n.ticker || labelTicker || "";
      return `
      <div class="news-item">
        <div class="news-meta">
          <span><strong>${tk}</strong> &bull; ${n.trading_date} &bull; ${n.source}</span>
          <span class="${cls}">${n.aspect} (${sc >= 0 ? "+" : ""}${sc.toFixed(2)})</span>
        </div>
        <a class="news-title" href="${n.url || "#"}" target="_blank" rel="noopener">${n.title}</a>
      </div>`;
    })
    .join("");
}

async function loadRadarTab() {
  radarCache = await apiGet("/api/v1/radar/latest");
  const k = radarCache.kpis;
  const cm = radarCache.champion_model;
  document.getElementById("radar-kpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Phiên Dự Báo Mục Tiêu</div>
      <div class="kpi-value">${radarCache.target_date}</div>
      <div class="kpi-sub">Dữ liệu đóng cửa tới: ${radarCache.last_closed_date}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Chế Độ Lan Truyền (TSI)</div>
      <div class="kpi-value">${k.current_tsi_pct.toFixed(2)}%</div>
      <div class="kpi-sub"><span class="pill regime-${k.contagion_regime}">${k.contagion_regime}</span> (TB lịch sử: ${k.historical_mean_tsi_pct.toFixed(1)}%)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Cảnh Báo Biến Động Cao</div>
      <div class="kpi-value">${k.high_risk_tickers} High / ${k.elevated_risk_tickers} Elev</div>
      <div class="kpi-sub">Trên tổng số 30 mã thanh khoản lớn</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Biến Động Năm Hóa TB Rổ</div>
      <div class="kpi-value">${k.mean_predicted_ann_vol_pct.toFixed(2)}%</div>
      <div class="kpi-sub">Ước lượng Garman-Klass phiên tới</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Model @champion (MLflow)</div>
      <div class="kpi-value">${cm.version} • QLIKE ${cm.test_qlike}</div>
      <div class="kpi-sub">${cm.name} (Val: ${cm.val_qlike})</div>
    </div>
  `;

  const secSelect = document.getElementById("sector-filter");
  if (secSelect.options.length <= 1) {
    const sectors = [...new Set(radarCache.forecasts.map((r) => r.sector))].sort();
    sectors.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = s;
      secSelect.appendChild(opt);
    });
  }

  renderRadarTable();
  renderNewsList(radarCache.recent_news);
  if (radarCache.forecasts.length > 0) {
    await loadTickerDetail(radarCache.forecasts[0].ticker);
  }
}

function renderSpilloverGraph() {
  if (!spilloverCache || !window.Plotly) return;
  const sp = spilloverCache;
  const banner = document.getElementById("spillover-regime-banner");
  banner.textContent = `TSI (${sp.target_date}): ${sp.current_tsi_pct}% • ${sp.contagion_regime}`;
  banner.className = `pill regime-${sp.contagion_regime}`;

  const crossOnly = document.getElementById("cross-sector-only").checked;
  const maxEdges = Number(document.getElementById("edge-limit").value || 45);

  // Xếp 30 mã theo cụm 6 ngành trên đường tròn để dễ quan sát luồng lây lan liên ngành
  const secOrder = sp.sector_names;
  const grouped = [];
  secOrder.forEach((sec) => {
    sp.nodes.filter((n) => n.sector === sec).forEach((n) => grouped.push(n));
  });
  const coords = {};
  grouped.forEach((n, idx) => {
    const angle = (2 * Math.PI * idx) / grouped.length;
    coords[n.ticker] = { x: Math.cos(angle), y: Math.sin(angle), node: n };
  });

  const filteredEdges = sp.top_edges
    .filter((e) => (!crossOnly ? true : e.cross_sector))
    .slice(0, maxEdges);

  const edgeX = [];
  const edgeY = [];
  filteredEdges.forEach((e) => {
    const s = coords[e.source];
    const t = coords[e.target];
    if (s && t) {
      edgeX.push(s.x, t.x, null);
      edgeY.push(s.y, t.y, null);
    }
  });

  const edgeTrace = {
    x: edgeX,
    y: edgeY,
    mode: "lines",
    type: "scatter",
    hoverinfo: "none",
    line: { width: 1.15, color: "rgba(148, 163, 184, 0.35)" },
    showlegend: false,
  };

  const nodeTraces = secOrder.map((sec) => {
    const secNodes = grouped.filter((n) => n.sector === sec);
    return {
      x: secNodes.map((n) => coords[n.ticker].x),
      y: secNodes.map((n) => coords[n.ticker].y),
      text: secNodes.map((n) => n.ticker),
      customdata: secNodes.map((n) => [n.pagerank, n.out_strength, n.in_strength, n.top_contagion_source]),
      hovertemplate:
        "<b>%{text}</b> (" +
        sec +
        ")<br>PageRank: %{customdata[0]:.4f}<br>Phát rủi ro: %{customdata[1]:.3f} | Nhận: %{customdata[2]:.3f}<br>Nguồn lây chính: %{customdata[3]}<extra></extra>",
      mode: "markers+text",
      type: "scatter",
      name: sec,
      textposition: "top center",
      textfont: { size: 10.5, color: "#f1f5f9" },
      marker: {
        size: secNodes.map((n) => Math.max(14, Math.min(38, n.pagerank * 620))),
        color: SECTOR_COLORS[sec] || "#38bdf8",
        line: { width: 1.5, color: "#0f172a" },
      },
    };
  });

  Plotly.newPlot(
    "chart-network-graph",
    [edgeTrace, ...nodeTraces],
    {
      ...plotLayout(),
      xaxis: { visible: false },
      yaxis: { visible: false },
      legend: { orientation: "h", y: -0.04 },
      margin: { l: 10, r: 10, t: 16, b: 36 },
    },
    { responsive: true, displayModeBar: false }
  );

  // Heatmap 6x6 Diebold-Yilmaz
  Plotly.newPlot(
    "chart-sector-heatmap",
    [
      {
        z: sp.sector_matrix_pct,
        x: sp.sector_names,
        y: sp.sector_names,
        type: "heatmap",
        colorscale: "YlOrRd",
        hovertemplate: "Từ %{x} → Sang %{y}: <b>%{z:.2f}%</b><extra></extra>",
      },
    ],
    {
      ...plotLayout(),
      margin: { l: 105, r: 16, t: 14, b: 58 },
    },
    { responsive: true, displayModeBar: false }
  );

  // Net Spillover bar chart
  const sumSorted = [...sp.sector_summary].sort((a, b) => a.net_spillover_pct - b.net_spillover_pct);
  Plotly.newPlot(
    "chart-net-spillover",
    [
      {
        x: sumSorted.map((s) => s.net_spillover_pct),
        y: sumSorted.map((s) => s.sector),
        type: "bar",
        orientation: "h",
        marker: {
          color: sumSorted.map((s) => (s.net_spillover_pct >= 0 ? "#f87171" : "#38bdf8")),
        },
        hovertemplate: "%{y}: <b>%{x:.2f}%</b><extra></extra>",
      },
    ],
    {
      ...plotLayout(),
      margin: { l: 105, r: 18, t: 10, b: 32 },
      xaxis: { ...plotAxis(), title: "Net Spillover = To - From (%)" },
    },
    { responsive: true, displayModeBar: false }
  );

  // Chuỗi thời gian TSI
  const tDates = sp.tsi_timeline.map((r) => r.trading_date);
  const tVals = sp.tsi_timeline.map((r) => r.tsi_pct);
  Plotly.newPlot(
    "chart-tsi-timeline",
    [
      {
        x: tDates,
        y: tVals,
        name: "Total Spillover Index (%)",
        type: "scatter",
        mode: "lines",
        line: { color: "#38bdf8", width: 1.7 },
      },
      {
        x: [tDates[0], tDates[tDates.length - 1]],
        y: [sp.tsi_quantiles.q80, sp.tsi_quantiles.q80],
        name: "Ngưỡng Elevated (P80)",
        type: "scatter",
        mode: "lines",
        line: { color: "#f59e0b", width: 1.2, dash: "dash" },
      },
      {
        x: [tDates[0], tDates[tDates.length - 1]],
        y: [sp.tsi_quantiles.q95, sp.tsi_quantiles.q95],
        name: "Ngưỡng Contagion Alert (P95)",
        type: "scatter",
        mode: "lines",
        line: { color: "#ef4444", width: 1.2, dash: "dot" },
      },
    ],
    {
      ...plotLayout(),
      legend: { orientation: "h", y: 1.14 },
      yaxis: { ...plotAxis(), title: "TSI (%)" },
    },
    { responsive: true, displayModeBar: false }
  );
}

async function loadSpilloverTab(selectedDate = null) {
  const query = selectedDate ? `?date=${encodeURIComponent(selectedDate)}` : "";
  spilloverCache = await apiGet(`/api/v1/spillover/network${query}`);
  const sel = document.getElementById("spillover-date");
  if (sel.options.length === 0) {
    [...spilloverCache.available_dates].reverse().forEach((d) => {
      const opt = document.createElement("option");
      opt.value = d;
      opt.textContent = d;
      if (d === spilloverCache.target_date) opt.selected = true;
      sel.appendChild(opt);
    });
  }
  renderSpilloverGraph();
}

async function loadBacktestAndPaperTab() {
  const enforceT25 = document.getElementById("bt-t25").checked;
  const buf = Number(document.getElementById("bt-buffer").value);
  const alpha = Number(document.getElementById("bt-alpha").value);
  const freq = Number(document.getElementById("bt-freq").value);
  const cap = Number(document.getElementById("bt-cap").value);
  const buyBps = Number(document.getElementById("bt-buy-bps").value);
  const sellBps = Number(document.getElementById("bt-sell-bps").value);

  const qs = new URLSearchParams({
    enforce_t25: String(enforceT25),
    no_trade_buffer: String(buf),
    smoothing_alpha: String(alpha),
    rebalance_freq: String(freq),
    max_weight: String(cap),
    buy_cost_bps: String(buyBps),
    sell_cost_bps: String(sellBps),
  });

  const [bt, pt] = await Promise.all([
    apiGet(`/api/v1/portfolio/backtest?${qs.toString()}`),
    apiGet("/api/v1/portfolio/paper-trading"),
  ]);

  const btBody = document.querySelector("#backtest-table tbody");
  btBody.innerHTML = bt.metrics
    .map((m) => {
      const hi = m.strategy.includes("T+2.5 + Turnover Ctrl") ? "row-highlight" : "";
      const ql = m.test_vol_qlike != null ? m.test_vol_qlike.toFixed(4) : "—";
      return `
      <tr class="${hi}">
        <td><strong>${m.strategy}</strong></td>
        <td>${ql}</td>
        <td class="text-pos">${m.net_sharpe_ratio.toFixed(4)}</td>
        <td>${m.gross_sharpe_ratio.toFixed(4)}</td>
        <td>${m.cumulative_return_pct.toFixed(2)}%</td>
        <td>${m.cagr_pct.toFixed(2)}%</td>
        <td>${m.annualized_vol_pct.toFixed(2)}%</td>
        <td class="text-neg">-${m.max_drawdown_pct.toFixed(2)}%</td>
        <td>${m.calmar_ratio.toFixed(4)}</td>
        <td>${m.avg_daily_turnover_pct.toFixed(2)}%</td>
        <td>${m.t25_bind_count}</td>
      </tr>`;
    })
    .join("");

  if (window.Plotly) {
    const palette = {
      "ST-GAT (T+2.5 + Turnover Ctrl)": "#38bdf8",
      "ST-GAT (Naive Daily Rebalance)": "#f87171",
      "GARCH(1,1) (Controlled)": "#34d399",
      "HAR-RV (Controlled)": "#fbbf24",
      "XGBoost (Controlled)": "#a78bfa",
      "Equal-Weighted (1/N)": "#94a3b8",
      "VN-Index (Benchmark)": "#64748b",
    };

    const navTraces = Object.entries(bt.nav_series).map(([name, vals]) => ({
      x: bt.dates,
      y: vals,
      name,
      type: "scatter",
      mode: "lines",
      line: {
        color: palette[name] || "#e2e8f0",
        width: name.includes("T+2.5") ? 2.5 : 1.4,
        dash: name.includes("Benchmark") ? "dot" : "solid",
      },
    }));
    Plotly.newPlot(
      "chart-bt-nav",
      navTraces,
      { ...plotLayout(), legend: { orientation: "h", y: 1.18 } },
      { responsive: true, displayModeBar: false }
    );

    const ddTraces = Object.entries(bt.drawdown_pct_series)
      .filter(([n]) => n.includes("ST-GAT") || n.includes("GARCH") || n.includes("Equal"))
      .map(([name, vals]) => ({
        x: bt.dates,
        y: vals,
        name,
        type: "scatter",
        mode: "lines",
        line: { color: palette[name] || "#e2e8f0", width: name.includes("T+2.5") ? 2.2 : 1.3 },
      }));
    Plotly.newPlot(
      "chart-bt-dd",
      ddTraces,
      {
        ...plotLayout(),
        legend: { orientation: "h", y: 1.18 },
        yaxis: { ...plotAxis(), title: "Drawdown (%)" },
      },
      { responsive: true, displayModeBar: false }
    );
  }

  // Live Paper-Trading 1B VND Account
  const s = pt.summary;
  const retCls = s.total_return_pct >= 0 ? "text-pos" : "text-neg";
  document.getElementById("paper-kpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">NAV Hiện Tại (Paper-Trading)</div>
      <div class="kpi-value">${fmtVnd(s.current_nav_vnd)} ₫</div>
      <div class="kpi-sub">Vốn gốc: ${fmtVnd(s.initial_capital_vnd)} ₫ (${s.last_marked_date})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Lãi / Lỗ Ròng Sau Phí &amp; Thuế</div>
      <div class="kpi-value ${retCls}">${s.total_return_pct >= 0 ? "+" : ""}${s.total_return_pct}%</div>
      <div class="kpi-sub">${fmtVnd(s.total_pnl_vnd)} ₫</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Tiền Mặt Khả Dụng</div>
      <div class="kpi-value">${fmtVnd(s.cash_vnd)} ₫</div>
      <div class="kpi-sub">Cổ phiếu: ${fmtVnd(s.equity_vnd)} ₫</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Giá Trị CP Đang Khóa T+2.5</div>
      <div class="kpi-value">${fmtVnd(s.locked_t25_equity_vnd)} ₫</div>
      <div class="kpi-sub">${s.tickers_with_locked_t25_lots} mã có lô mua chờ về</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Tổng Phí CTCK + Thuế Bán 0.1%</div>
      <div class="kpi-value">${fmtVnd(s.cumulative_fees_taxes_vnd)} ₫</div>
      <div class="kpi-sub">Drawdown hiện tại: ${s.current_drawdown_pct}%</div>
    </div>
  `;

  document.querySelector("#paper-pos-table tbody").innerHTML = pt.positions
    .map(
      (p) => `
      <tr>
        <td><strong>${p.ticker}</strong></td>
        <td>${p.sector}</td>
        <td>${fmtVnd(p.total_shares)}</td>
        <td class="text-pos">${fmtVnd(p.sellable_shares)}</td>
        <td class="${p.locked_t1_shares > 0 ? "text-neg" : ""}">${fmtVnd(p.locked_t1_shares)}</td>
        <td class="${p.locked_t2_shares > 0 ? "text-neg" : ""}">${fmtVnd(p.locked_t2_shares)}</td>
        <td>${fmtVnd(p.last_price_vnd)}</td>
        <td>${fmtVnd(p.market_value_vnd)}</td>
        <td>${(p.current_weight * 100).toFixed(2)}%</td>
      </tr>`
    )
    .join("");

  document.querySelector("#paper-orders-table tbody").innerHTML = pt.orders
    .slice(0, 60)
    .map(
      (o) => `
      <tr>
        <td>${o.trading_date}</td>
        <td>${o.settle_sellable_date}</td>
        <td><strong>${o.ticker}</strong></td>
        <td class="${o.side === "BUY" ? "text-pos" : "text-neg"}">${o.side}</td>
        <td>${fmtVnd(o.shares)}</td>
        <td>${fmtVnd(o.exec_price_vnd)}</td>
        <td>${fmtVnd(o.fee_tax_vnd)}</td>
        <td>${o.reason}</td>
      </tr>`
    )
    .join("");
}

async function loadMlopsTab() {
  const m = await apiGet("/api/v1/monitoring/overview");
  const dg = m.drift_gate;
  const banner = document.getElementById("drift-banner");
  const cls = dg.status === "HEALTHY" ? "pill-ok" : dg.status === "WATCH" ? "pill-warn" : "pill-danger";
  banner.innerHTML = `<span class="pill ${cls}">${dg.status}</span> &nbsp; ${dg.message}`;

  if (window.Plotly) {
    const rs = m.rolling_series;
    Plotly.newPlot(
      "chart-drift-qlike",
      [
        { x: rs.dates, y: rs.st_gat_qlike, name: "ST-GAT (@champion)", type: "scatter", mode: "lines", line: { color: "#38bdf8", width: 2.2 } },
        { x: rs.dates, y: rs.har_rv_qlike, name: "HAR-RV Baseline", type: "scatter", mode: "lines", line: { color: "#fbbf24", width: 1.5, dash: "dash" } },
        { x: rs.dates, y: rs.garch_qlike, name: "GARCH(1,1)", type: "scatter", mode: "lines", line: { color: "#34d399", width: 1.4, dash: "dot" } },
      ],
      {
        ...plotLayout(),
        legend: { orientation: "h", y: 1.15 },
        yaxis: { ...plotAxis(), title: "Rolling 20D QLIKE (thấp hơn = tốt hơn)" },
      },
      { responsive: true, displayModeBar: false }
    );

    Plotly.newPlot(
      "chart-realized-vs-pred",
      [
        { x: rs.dates, y: rs.market_realized_vol_pct, name: "Realized Garman-Klass TB (%)", type: "scatter", mode: "lines", line: { color: "#94a3b8", width: 1.4 } },
        { x: rs.dates, y: rs.market_predicted_vol_pct, name: "ST-GAT Predicted TB (%)", type: "scatter", mode: "lines", line: { color: "#38bdf8", width: 2.0 } },
      ],
      {
        ...plotLayout(),
        legend: { orientation: "h", y: 1.15 },
        yaxis: { ...plotAxis(), title: "Biến động ngày (%)" },
      },
      { responsive: true, displayModeBar: false }
    );
  }

  document.querySelector("#mlflow-table tbody").innerHTML = m.mlflow_runs
    .map(
      (r) => `
      <tr class="${r.alias === "@champion" ? "row-highlight" : ""}">
        <td><code>${String(r.run_id).slice(0, 14)}</code></td>
        <td><strong>${r.model_name}</strong> ${r.version ? `(v${r.version})` : ""}</td>
        <td>${r.alias ? `<span class="pill pill-ok">${r.alias}</span>` : "baseline"}</td>
        <td>${Number(r.metrics.val_qlike).toFixed(4)}</td>
        <td><strong>${Number(r.metrics.test_qlike).toFixed(4)}</strong></td>
        <td>${Number(r.metrics.test_rmse).toFixed(5)}</td>
        <td>${r.created_at}</td>
      </tr>`
    )
    .join("");

  const p = m.plugins;
  const adf = m.research_evidence?.adf_arch_summary;
  document.getElementById("plugins-panel").innerHTML = `
    <div class="plugin-card">
      <h4>Cảm xúc theo khía cạnh (ABSA)</h4>
      <p class="hint">Provider đang chạy: <strong>${p.tv1_sentiment.active_provider}</strong> &bull; Trạng thái: <span class="pill pill-ok">${p.tv1_sentiment.status}</span></p>
      <p class="micro-hint">${p.tv1_sentiment.phobert_ready ? "PhoBERT đang chấm tin mới." : "Đang chấm tin bằng từ khóa."} Tensor nghiên cứu: ${p.tv1_sentiment.research_tensor_available ? "đã có" : "chưa có"}.</p>
    </div>
    <div class="plugin-card">
      <h4>TV2 Core — Market Data &amp; Diebold–Yilmaz Spillover Graph</h4>
      <p class="hint">Provider đang chạy: <strong>${p.tv2_spillover_graph.active_provider}</strong> &bull; Trạng thái: <span class="pill pill-ok">${p.tv2_spillover_graph.status}</span></p>
      ${
        adf
          ? `<p class="micro-hint">Bằng chứng kiểm định lịch sử (2020–2025): ${adf.return_stationary_count}/${adf.total_series} chuỗi dừng lợi suất (ADF p&lt;0.05), ${adf.arch_effect_count}/${adf.total_series} chuỗi có hiệu ứng cụm biến động ARCH.</p>`
          : ""
      }
    </div>
    <div class="plugin-card">
      <h4>TV3 Plug-in — Spatio-Temporal GAT Forecaster</h4>
      <p class="hint">Provider đang chạy: <strong>${p.tv3_forecaster.active_provider}</strong> &bull; Trạng thái: <span class="pill pill-ok">${p.tv3_forecaster.status}</span></p>
      <p class="micro-hint">Ổ cắm Multimodal ST-GAT: <code>${p.tv3_forecaster.interface}</code></p>
    </div>
  `;

  document.querySelector("#audit-table tbody").innerHTML = m.audit_events
    .map((ev) => {
      const sevCls = ev.severity === "ERROR" ? "pill-danger" : ev.severity === "WARNING" ? "pill-warn" : "pill-ok";
      return `
      <tr>
        <td>${ev.created_at}</td>
        <td><code>${ev.category}</code></td>
        <td><span class="pill ${sevCls}">${ev.severity}</span></td>
        <td>${ev.ticker || "—"}</td>
        <td>${ev.trading_date || "—"}</td>
        <td>${ev.message}</td>
      </tr>`;
    })
    .join("");
}

function showSyncNotice(title, message, tone = "success") {
  const notice = document.createElement("div");
  notice.className = `sync-notice ${tone}`;
  const heading = document.createElement("strong");
  heading.textContent = title;
  notice.append(heading, message);
  document.getElementById("sync-notices").append(notice);
  setTimeout(() => notice.remove(), 7000);
}

function syncSummary(job, { market, news, state, auto_retrained }) {
  const date = (iso) => iso.split("-").reverse().join("/");
  if (job === "pre_market") {
    const articles = news.new_articles ? `${news.new_articles} tin mới` : "Không có tin mới";
    return `${articles}. Đã cập nhật dự báo phiên ${date(state.next_trading_date)}.`;
  }
  if (job === "post_market") {
    const sessions = market.new_sessions ? `Đã thêm ${market.new_sessions} phiên` : "Không có phiên mới";
    return `${sessions}. Giá đóng cửa đến ${date(market.last_trading_date)}.`;
  }
  const added = [];
  if (market.new_sessions) added.push(`${market.new_sessions} phiên`);
  if (news.new_articles) added.push(`${news.new_articles} tin`);
  const summary = added.length ? `Đã bổ sung ${added.join(" và ")}.` : "Không có phiên hoặc tin mới.";
  return auto_retrained ? `${summary} Đã huấn luyện lại mô hình.` : summary;
}

function bindSyncButton(id, job, pendingLabel, body = {}) {
  const btn = document.getElementById(id);
  const label = btn.textContent;
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    btn.textContent = pendingLabel;
    try {
      const result = await apiPost(`/api/v1/jobs/${job}`, body);
      try {
        await initAll();
      } catch (err) {
        console.error(err);
        showSyncNotice(`${label} đã hoàn tất`, "Chưa tải lại được dữ liệu. Hãy làm mới trang.", "warning");
        return;
      }
      showSyncNotice(`${label} đã hoàn tất`, syncSummary(job, result));
    } catch (err) {
      console.error(err);
      showSyncNotice(`${label} chưa hoàn tất`, "Không thể đồng bộ dữ liệu. Vui lòng thử lại.", "error");
    } finally {
      btn.disabled = false;
      btn.textContent = label;
    }
  });
}

function bindEvents() {
  document.getElementById("sector-filter").addEventListener("change", renderRadarTable);
  document.getElementById("ticker-search").addEventListener("input", renderRadarTable);

  document.getElementById("spillover-date").addEventListener("change", (e) => loadSpilloverTab(e.target.value));
  document.getElementById("edge-limit").addEventListener("change", renderSpilloverGraph);
  document.getElementById("cross-sector-only").addEventListener("change", renderSpilloverGraph);

  document.getElementById("bt-buffer").addEventListener("input", (e) => {
    document.getElementById("lbl-buf").textContent = `${(Number(e.target.value) * 100).toFixed(2)}%`;
  });
  document.getElementById("bt-alpha").addEventListener("input", (e) => {
    document.getElementById("lbl-alpha").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("bt-cap").addEventListener("input", (e) => {
    document.getElementById("lbl-cap").textContent = `${Math.round(Number(e.target.value) * 100)}%`;
  });
  document.getElementById("btn-run-backtest").addEventListener("click", loadBacktestAndPaperTab);

  bindSyncButton("btn-catchup", "catchup", "Đang kéo bù dữ liệu...");
  bindSyncButton("btn-sync-pre", "pre_market", "Đang quét tin...", { max_news_pages: 1 });
  bindSyncButton("btn-sync-post", "post_market", "Đang đồng bộ giá...");
}

async function initAll() {
  await loadHealth();
  await Promise.all([loadRadarTab(), loadSpilloverTab(), loadBacktestAndPaperTab(), loadMlopsTab()]);
}

document.addEventListener("DOMContentLoaded", async () => {
  setupTabs();
  bindEvents();
  await initAll();
});

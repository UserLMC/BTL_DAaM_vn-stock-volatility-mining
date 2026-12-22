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

const el = id => document.getElementById(id);
const dateVN = date => date.split("-").reverse().join("/");
const fmt = (value, digits = 2) => Number(value).toFixed(digits).replace(".", ",");
const pct = n => fmt(n) + "%";
const risk = {HIGH:"Cao", ELEVATED:"Tăng", NORMAL:"Bình thường", LOW:"Thấp"};
const regimes = {CALM:"Yên ổn", MODERATE:"Vừa", ELEVATED:"Tăng", CONTAGION_ALERT:"Cảnh báo"};
const aspect = {EARNINGS:"Kinh doanh", MACRO_POLICY:"Vĩ mô", CORP_GOV:"Quản trị", MARKET_SECTOR:"Thị trường", NONE:"Khác"};
const pages = {
  "tab-radar": ["Rủi ro trước phiên", loadRadarTab],
  "tab-spillover": ["Lan truyền rủi ro", loadSpilloverTab],
  "tab-portfolio": ["Danh mục mô phỏng", loadBacktestAndPaperTab],
  "tab-mlops": ["Giám sát mô hình", loadMlopsTab],
};
const loaded = new Set();
let current = "tab-radar", viewRequest = 0, chartScript;
let selected, detail, detailRequest = 0, sortKey = "pred_daily_vol_pct", direction = -1;
const escapeText = value => {
  const span = document.createElement("span");
  span.textContent = value ?? "";
  return span.innerHTML;
};

function chartsReady() {
  if (window.Plotly) return Promise.resolve();
  if (!chartScript) chartScript = new Promise((resolve, reject) => {
    const tag = document.createElement("script");
    tag.src = "https://cdn.plot.ly/plotly-2.35.2.min.js";
    tag.onload = resolve;
    tag.onerror = () => { chartScript = null; tag.remove(); reject(new Error("Plotly")); };
    document.head.append(tag);
  });
  return chartScript;
}

async function showPage(id) {
  const request = ++viewRequest;
  current = id;
  document.querySelectorAll(".tab-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.tab === id);
    if (b.dataset.tab === id) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  });
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === id));
  el("page-title").textContent = pages[id][0];
  const status = el("status");
  status.hidden = loaded.has(id);
  status.textContent = "Đang tải dữ liệu…";
  try {
    if (!loaded.has(id)) {
      if (id !== "tab-radar") {
        await chartsReady().catch(() => showSyncNotice("Không tải được biểu đồ", "Kiểm tra kết nối và thử lại.", "warning"));
        if (request !== viewRequest) return;
      }
      await pages[id][1]();
      if (request !== viewRequest) return;
      if (id === "tab-radar" || window.Plotly) loaded.add(id);
      status.hidden = true;
      if (id !== "tab-radar" && !window.Plotly) throw new Error("Plotly");
    }
    window.dispatchEvent(new Event("resize"));
    return true;
  } catch (err) {
    if (request !== viewRequest) return;
    if (!radarCache && id === "tab-radar") el("health-pill").textContent = "Chưa kết nối";
    status.hidden = false;
    status.innerHTML = (err.message === "Plotly" ? "Không tải được thư viện biểu đồ." : "Không tải được dữ liệu.") +
      ' <button class="btn btn-secondary">Thử lại</button>';
    status.querySelector("button").onclick = () => initAll();
  }
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach(b => b.onclick = () => showPage(b.dataset.tab));
  document.addEventListener("click", e => {
    if (!e.target.closest("#sync-menu summary")) el("sync-menu").open = false;
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape") el("sync-menu").open = false;
  });
  el("risk-filter").onchange = renderRadarTable;
  el("reset").onclick = () => {
    el("risk-filter").value = el("sector-filter").value = "ALL";
    el("ticker-search").value = "";
    renderRadarTable();
  };
  document.querySelectorAll("[data-key]").forEach(btn => btn.onclick = () => {
    const key = btn.dataset.key;
    direction = key === sortKey ? -direction : key === "ticker" ? 1 : -1;
    sortKey = key;
    renderRadarTable();
    btn.closest(".table-wrap").scrollTop = 0;
  });
  el("periods").onclick = e => {
    if (!e.target.matches("button")) return;
    el("periods").querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b === e.target));
    drawChart();
  };
  new ResizeObserver(drawChart).observe(el("chart-ticker-vol"));
}

function setSession(data) {
  el("health-pill").textContent = "Đã kết nối";
  el("health-pill").className = "online";
  el("as-of").textContent = "Dữ liệu đóng cửa đến " + dateVN(data.last_closed_date);
  el("session").textContent = "Phiên dự báo  ·  " + dateVN(data.target_date || data.next_trading_date);
}

function renderRadarTable() {
  if (!radarCache) return;
  const sec = el("sector-filter").value, level = el("risk-filter").value;
  const q = el("ticker-search").value.trim().toUpperCase();
  const rows = radarCache.forecasts.filter(r => (sec === "ALL" || r.sector === sec) &&
    (level === "ALL" || r.risk_regime === level) && r.ticker.includes(q));
  const key = sortKey === "risk_regime" ? "vol_percentile" : sortKey;
  rows.sort((a, b) => direction * (key === "ticker" ? a.ticker.localeCompare(b.ticker) : a[key] - b[key]));
  el("row-count").textContent = rows.length + "/" + radarCache.forecasts.length;
  document.querySelectorAll("[data-key]").forEach(b => {
    b.parentNode.removeAttribute("aria-sort");
    if (b.dataset.key === sortKey) b.parentNode.setAttribute("aria-sort", direction === 1 ? "ascending" : "descending");
  });
  el("empty").hidden = !!rows.length;
  el("details").hidden = !rows.length;
  const body = el("radar-table").tBodies[0];
  body.replaceChildren();
  if (!rows.length) {
    ++detailRequest;
    selected = detail = null;
    return;
  }
  rows.forEach(r => {
    const tr = body.insertRow();
    const change = r.vol_change_vs_ma20_pct;
    tr.dataset.ticker = r.ticker;
    tr.classList.toggle("selected", selected === r.ticker);
    tr.innerHTML = '<td><button></button><small></small></td>' +
      '<td><b>' + pct(r.pred_daily_vol_pct) + '</b></td>' +
      '<td class="' + (change > 0 ? "text-neg" : change < 0 ? "text-pos" : "") + '">' +
      (change > 0 ? "+" : "") + fmt(change,1) + '%</td>' +
      '<td><span class="meter"><i style="width:' + Number(r.vol_percentile) + '%"></i></span>P' +
      Math.round(r.vol_percentile) + '</td><td><span class="pill regime-' + r.risk_regime + '">' +
      risk[r.risk_regime] + '</span></td><td>' + pct(r.suggested_weight_pct) + '</td>';
    tr.querySelector("button").textContent = r.ticker;
    tr.querySelector("small").textContent = r.sector;
    tr.onclick = () => {
      loadTickerDetail(r);
      if (matchMedia("(max-width: 1050px)").matches) el("details").scrollIntoView({block:"start"});
    };
  });
  if (!rows.some(r => r.ticker === selected)) loadTickerDetail(rows[0]);
  else body.querySelector(".selected button").setAttribute("aria-pressed", "true");
}

async function loadTickerDetail(r) {
  const request = ++detailRequest;
  selected = r.ticker;
  detail = null;
  document.querySelectorAll("#radar-table tbody tr").forEach(row => {
    row.classList.toggle("selected", row.dataset.ticker === selected);
    row.querySelector("button").setAttribute("aria-pressed", row.dataset.ticker === selected);
  });
  el("detail-title").textContent = selected;
  el("detail-sector").textContent = r.sector;
  el("news-heading").textContent = "Tin liên quan · " + selected;
  el("detail-badge").textContent = pct(r.pred_daily_vol_pct);
  el("detail-stats").innerHTML = [
    ["Năm hóa", pct(r.pred_ann_vol_pct)], ["Nguồn lan truyền", r.top_spillover_source || "—"],
    ["Tin 5 phiên", r.news_count_5d], ["Điểm cảm xúc", fmt(r.sentiment_score)],
    ["Khía cạnh", Object.values(r.aspect_breakdown || {}).some(Boolean) ? aspect[r.dominant_aspect] : "—"],
    ["Tỷ trọng", pct(r.suggested_weight_pct)],
    ["Phân vị rủi ro", "P" + fmt(r.vol_percentile,1)], ["MA20", pct(r.ma20_vol_pct)], ["Phiên trước", pct(r.last_realized_vol_pct)]
  ].map(([label, value]) => '<div>' + label + '<b>' + escapeText(value) + '</b></div>').join("");
  const chart = el("chart-ticker-vol");
  chart.textContent = "Đang tải…";
  el("news-feed").replaceChildren();
  try {
    const d = await apiGet("/api/v1/radar/ticker/" + encodeURIComponent(selected));
    if (request !== detailRequest) return;
    detail = d;
    drawChart();
    renderNewsList(d.recent_news);
  } catch {
    if (request !== detailRequest) return;
    chart.innerHTML = 'Chưa tải được chi tiết. <button class="btn btn-secondary">Thử lại</button>';
    chart.querySelector("button").onclick = () => loadTickerDetail(r);
  }
}

function renderNewsList(items) {
  const box = el("news-feed");
  box.replaceChildren();
  box.scrollTop = 0;
  if (!items?.length) box.textContent = "Chưa có tin cho mã này.";
  for (const n of items) {
    const item = document.createElement("article");
    item.className = "news-item";
    const score = Number(n.sentiment_score || 0);
    const tone = score > 0.05 ? "text-pos" : score < -0.05 ? "text-neg" : "";
    item.innerHTML = '<div class="news-meta"><span></span><span class="' + tone + '"></span></div>';
    item.querySelector("span").textContent = dateVN(n.trading_date) + " · " + n.source;
    item.querySelector("span:last-child").textContent = (aspect[n.aspect] || n.aspect) + " " + fmt(score);
    const title = document.createElement("a");
    title.className = "news-title";
    title.textContent = n.title;
    if (/^https?:\/\//i.test(n.url)) {
      title.href = n.url;
      title.target = "_blank";
      title.rel = "noopener noreferrer";
    }
    item.append(title);
    box.append(item);
  }
}

async function loadRadarTab() {
  radarCache = await apiGet("/api/v1/radar/latest");
  setSession(radarCache);
  const k = radarCache.kpis, cm = radarCache.champion_model;
  const n = radarCache.forecasts.length;
  const cards = [
    ["Lan truyền thị trường", pct(k.current_tsi_pct), (regimes[k.contagion_regime] || k.contagion_regime) + " · TB " + pct(k.historical_mean_tsi_pct), "M2 13h5l3-9 4 16 3-9h5"],
    ["Cảnh báo rủi ro cao", k.high_risk_tickers + " / " + n, k.elevated_risk_tickers + " mã ở mức tăng", "M12 3 2 21h20ZM12 9v5m0 2v2"],
    ["Biến động năm hóa", pct(k.mean_predicted_ann_vol_pct), "Trung bình " + n + " mã", "M4 20V10m6 10V4m6 16v-7m5 7H2"],
    ["QLIKE trên tập kiểm thử", fmt(cm.test_qlike,4), cm.name + " · " + cm.version, "M3 4v16h18M6 15l5-6 4 3 6-8"]
  ];
  el("radar-kpis").innerHTML = cards.map(([label, value, sub, icon]) =>
    '<div class="kpi-card"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="' + icon + '"/></svg>' +
    '<div class="kpi-label">' + label + '</div><div class="kpi-value">' + escapeText(value) +
    '</div><div class="kpi-sub">' + escapeText(sub) + '</div></div>').join("");
  const select = el("sector-filter"), old = select.value;
  select.options.length = 1;
  [...new Set(radarCache.forecasts.map(r => r.sector))].sort().forEach(s => select.add(new Option(s,s)));
  select.value = [...select.options].some(o => o.value === old) ? old : "ALL";
  const previous = selected;
  renderRadarTable();
  if (selected && selected === previous) loadTickerDetail(radarCache.forecasts.find(r => r.ticker === selected));
}

function drawChart() {
  const box = el("chart-ticker-vol");
  if (!detail || !box.clientWidth) return;
  const count = Number(el("periods").querySelector('[aria-pressed="true"]').textContent);
  const dates = [...detail.dates.slice(-count), detail.next_trading_date];
  const series = [
    ["Thực tế", "#8297b7", detail.realized_daily_vol_pct.slice(-count)],
    ["HAR-RV", "#f3b753", detail.har_rv_pred_daily_vol_pct.slice(-count)],
    ["ST-GAT", "#39e0bd", [...detail.st_gat_pred_daily_vol_pct.slice(-count), detail.next_pred_daily_vol_pct]]
  ];
  const w = box.clientWidth, top = 15, bottom = 177, left = 34, right = w - 18;
  const max = Math.max(2, Math.ceil(Math.max(...series.flatMap(s => s[2])) / 2) * 2);
  const x = i => left + (right-left) * i / (dates.length - 1);
  const y = value => bottom - (bottom-top) * value / max;
  const lines = series.map(([name,color,values], i) => {
    const points = values.map((v,j) => x(j)+","+y(v)).join(" ");
    const area = i === 2 ? '<polygon fill="url(#vol-fill)" points="' + left + ',' + bottom + ' ' + points + ' ' + right + ',' + bottom + '"/>' : "";
    return area + '<polyline fill="none" stroke="' + color + '" stroke-width="' + (i===2 ? 2.5 : 1.5) +
      '" stroke-linejoin="round" stroke-dasharray="' + (i===1 ? "4 3" : "none") + '" points="' + points + '"/>';
  });
  const grid = Array.from({length:5}, (_, i) => {
    const v = max*i/4, h = y(v), j = Math.round((dates.length-1)*i/4);
    return '<path stroke="#263647" d="M'+left+' '+h+' H'+right+'"/><text y="'+(h+4)+'">'+v+'%</text>' +
      '<text text-anchor="middle" x="'+x(j)+'" y="199">'+dateVN(dates[j]).slice(0,5)+'</text>';
  });
  box.innerHTML = '<div class="legend">' + series.map(([name,color]) =>
    '<span style="--line:'+color+'">'+name+'</span>').join("") + '</div>' +
    '<svg tabindex="0" role="img" aria-label="Biến động '+escapeText(selected)+'. Dùng phím trái và phải để xem từng phiên." width="100%" height="208" fill="#9badc1" font-size="11">' +
    '<defs><linearGradient id="vol-fill" x2="0" y2="1"><stop stop-color="#39e0bd" stop-opacity=".23"/><stop offset="1" stop-color="#39e0bd" stop-opacity="0"/></linearGradient></defs>' +
    grid.join("") + lines.join("") + '<circle cx="'+right+'" cy="'+y(detail.next_pred_daily_vol_pct)+'" r="4" fill="#39e0bd"/>' +
    '<path id="cursor" stroke="#bdd3ee" stroke-dasharray="3 3"/></svg><div class="tip" hidden></div>';
  const svg = box.querySelector("svg"), tip = box.querySelector(".tip");
  let index = dates.length - 1;
  function inspect(i) {
    index = Math.max(0, Math.min(i, dates.length-1));
    el("cursor").setAttribute("d", "M"+x(index)+" 12 V"+bottom);
    tip.hidden = false;
    tip.innerHTML = "<b>"+dateVN(dates[index])+"</b>" + series.map(([name,color,values]) =>
      values[index] == null ? "" : '<div style="color:'+color+'">'+name+" · "+pct(values[index])+"</div>").join("");
    tip.style.left = Math.min(w-tip.offsetWidth, Math.max(0,x(index) + (x(index)>w/2 ? -tip.offsetWidth-10 : 10)))+"px";
  }
  svg.onpointermove = svg.onpointerdown = e => inspect(Math.round((e.clientX-svg.getBoundingClientRect().left-left)/(right-left)*(dates.length-1)));
  svg.onblur = svg.onpointerleave = () => { tip.hidden = true; el("cursor").removeAttribute("d"); };
  svg.onkeydown = e => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      inspect(index + (e.key === "ArrowLeft" ? -1 : 1));
    }
  };
}

function renderSpilloverGraph() {
  if (!spilloverCache) return;
  const sp = spilloverCache;
  const banner = document.getElementById("spillover-regime-banner");
  banner.textContent = `TSI · ${dateVN(sp.target_date)} · ${pct(sp.current_tsi_pct)} · ${regimes[sp.contagion_regime]}`;
  banner.className = `pill regime-${sp.contagion_regime}`;

  if (!window.Plotly) return;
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

  Plotly.react(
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
  Plotly.react(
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
  Plotly.react(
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
  Plotly.react(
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
      legend: { orientation: "h", y: 1.03, yanchor: "bottom" },
      yaxis: { ...plotAxis(), title: "TSI (%)" },
    },
    { responsive: true, displayModeBar: false }
  );
}

async function loadSpilloverTab(selectedDate = null) {
  const query = selectedDate ? `?date=${encodeURIComponent(selectedDate)}` : "";
  spilloverCache = await apiGet(`/api/v1/spillover/network${query}`);
  const sel = el("spillover-date");
  sel.replaceChildren(...[...spilloverCache.available_dates].reverse().map(d =>
    new Option(dateVN(d), d, false, d === spilloverCache.target_date)));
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
    Plotly.react(
      "chart-bt-nav",
      navTraces,
      { ...plotLayout(), legend: { orientation: "h", y: 1.03, yanchor: "bottom" } },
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
    Plotly.react(
      "chart-bt-dd",
      ddTraces,
      {
        ...plotLayout(),
        legend: { orientation: "h", y: 1.03, yanchor: "bottom" },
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
    Plotly.react(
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

    Plotly.react(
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
      <p class="hint">Đang dùng: <strong>${p.tv1_sentiment.active_provider}</strong> &bull; Trạng thái: <span class="pill pill-ok">${p.tv1_sentiment.status}</span></p>
      <p class="micro-hint">${p.tv1_sentiment.phobert_ready ? "PhoBERT đang chấm tin mới." : "Đang chấm tin bằng từ khóa."} Tensor nghiên cứu: ${p.tv1_sentiment.research_tensor_available ? "đã có" : "chưa có"}.</p>
    </div>
    <div class="plugin-card">
      <h4>Đồ thị lan truyền Diebold–Yilmaz</h4>
      <p class="hint">Đang dùng: <strong>${p.tv2_spillover_graph.active_provider}</strong> &bull; Trạng thái: <span class="pill pill-ok">${p.tv2_spillover_graph.status}</span></p>
      ${
        adf
          ? `<p class="micro-hint">Bằng chứng kiểm định lịch sử (2020–2025): ${adf.return_stationary_count}/${adf.total_series} chuỗi dừng lợi suất (ADF p&lt;0.05), ${adf.arch_effect_count}/${adf.total_series} chuỗi có hiệu ứng cụm biến động ARCH.</p>`
          : ""
      }
    </div>
    <div class="plugin-card">
      <h4>Mô hình dự báo biến động</h4>
      <p class="hint">Đang dùng: <strong>${p.tv3_forecaster.active_provider}</strong> &bull; Trạng thái: <span class="pill pill-ok">${p.tv3_forecaster.status}</span></p>
      <p class="micro-hint">Giao diện tích hợp: <code>${p.tv3_forecaster.interface}</code></p>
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
        <td>${escapeText(ev.message)}</td>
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
    const buttons = document.querySelectorAll("#sync-menu button");
    buttons.forEach(b => b.disabled = true);
    el("sync-menu").querySelector("summary").firstChild.textContent = pendingLabel;
    btn.textContent = pendingLabel;
    try {
      const result = await apiPost(`/api/v1/jobs/${job}`, body);
      try {
        if (!await initAll()) throw new Error("refresh");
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
      buttons.forEach(b => b.disabled = false);
      el("sync-menu").querySelector("summary").firstChild.textContent = "Đồng bộ ";
      btn.textContent = label;
    }
  });
}

function bindEvents() {
  document.getElementById("sector-filter").addEventListener("change", renderRadarTable);
  document.getElementById("ticker-search").addEventListener("input", renderRadarTable);

  document.getElementById("spillover-date").addEventListener("change", async e => {
    const select = e.target;
    select.disabled = true;
    try { await loadSpilloverTab(select.value); }
    catch {
      select.value = spilloverCache.target_date;
      showSyncNotice("Chưa tải được phiên", "Đang giữ phiên trước.", "error");
    } finally { select.disabled = false; }
  });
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
  el("btn-run-backtest").onclick = async e => {
    const btn = e.currentTarget;
    btn.disabled = true;
    try { await loadBacktestAndPaperTab(); }
    catch { showSyncNotice("Chưa chạy được mô phỏng", "Kiểm tra tham số rồi thử lại.", "error"); }
    finally { btn.disabled = false; }
  };

  bindSyncButton("btn-catchup", "catchup", "Đang kéo bù dữ liệu...");
  bindSyncButton("btn-sync-pre", "pre_market", "Đang quét tin...", { max_news_pages: 1 });
  bindSyncButton("btn-sync-post", "post_market", "Đang đồng bộ giá...");
}

async function initAll() {
  loaded.clear();
  if (current !== "tab-radar") apiGet("/api/v1/health").then(setSession).catch(() => {
    el("health-pill").textContent = "Chưa kết nối";
    el("health-pill").className = "";
  });
  return showPage(current);
}

document.addEventListener("DOMContentLoaded", async () => {
  setupTabs();
  bindEvents();
  await initAll();
});

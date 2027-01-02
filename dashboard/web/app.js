const root = document.documentElement;
const lightMode = () => root.dataset.theme === "light";
const color = name => getComputedStyle(root).getPropertyValue("--" + name).trim();
const chartRenderers = new Map();
const inReaderShell = () => root.classList.contains("analysis-view") && Boolean(window.parent?.__readerBridge);
const isFrameVisible = () => !inReaderShell() || (document.documentElement.clientWidth > 0 && window.parent.__readerBridge.isAnalysisVisible());

// Chi ve lai bieu do dang hien, giu du lieu va cac bo loc cua tab khac.
function refreshChartTheme(id) {
  if (!isFrameVisible()) return;
  const panel = el(id);
  const theme = lightMode() ? "light" : "dark";
  if (panel.dataset.chartTheme === theme || !chartRenderers.has(id)) return;
  chartRenderers.get(id)();
  panel.dataset.chartTheme = theme;
}

function setupTheme() {
  const button = el("theme-toggle");
  function updateLabel() {
    button.title = lightMode() ? "Chuyển sang giao diện tối" : "Chuyển sang giao diện sáng";
    button.setAttribute("aria-label", button.title);
  }
  function applyTheme(theme) {
    root.dataset.theme = theme;
    updateLabel();
    if (isFrameVisible()) refreshChartTheme(current);
  }
  button.onclick = () => {
    const theme = lightMode() ? "dark" : "light";
    applyTheme(theme);
    try { localStorage.setItem("radar.theme", theme); }
    catch { showSyncNotice("Không lưu được giao diện", "Lựa chọn chỉ áp dụng cho lần mở này.", "warning"); }
  };
  if (root.classList.contains("analysis-view")) {
    window.addEventListener("reader-theme", e => applyTheme(e.detail));
    window.addEventListener("reader-stale", () => {
      staleByShell = true;
      el("health-pill").className = "stale";
      el("health-pill").textContent = "Có dữ liệu mới";
    });
    window.addEventListener("reader-visible", () => {
      if (needsRender) {
        needsRender = false;
        showPage(current);
        return;
      }
      refreshChartTheme(current);
      window.dispatchEvent(new Event("resize"));
      if (!inReaderShell()) checkLiveSession();
    });
  } else {
    window.addEventListener("storage", e => {
      if (e.key === "radar.theme") applyTheme(e.newValue === "light" ? "light" : "dark");
    });
  }
  updateLabel();
}

const sectorColors = () => ({
  "Ngân hàng": color("blue"),
  "Bất động sản": color("negative"),
  "Chứng khoán": color("warning"),
  "Thép & Vật liệu": color("purple"),
  "Bán lẻ": color("positive"),
  "Công nghệ": lightMode() ? "#b22775" : "#f472b6",
});

// Plotly thay đổi cấu hình trục tại chỗ. Tạo cấu hình riêng cho từng biểu đồ.
const plotAxis = () => ({ gridcolor: color("separator"), zerolinecolor: color("border") });
const plotLayout = (tickformat = "%m/%y") => ({
  uirevision: "radar",
  paper_bgcolor: "transparent",
  separators: ", ",
  hoverlabel: { bgcolor: color("bg-card"), bordercolor: color("border"), font: { color: color("text") } },
  dragmode: false,
  hovermode: "closest",
  plot_bgcolor: "transparent",
  font: { color: color("secondary"), size: 11.5 },
  margin: { l: 48, r: 20, t: 26, b: 38 },
  xaxis: { ...plotAxis(), tickformat, hoverformat: "%d/%m/%Y", nticks: 6 },
  yaxis: plotAxis(),
});

let radarCache = null;
let stagedResponses = new Map();
let activeSnapshotId = null;
let spilloverCache = null;
let adminTokenRequired = false;
let needsRender = false;
let staleByShell = false;
let syncInProgress = false;
let lastErrorCode = null;

function withSnapshot(path, version = activeSnapshotId) {
  if (!version || !path.startsWith("/api/v1/")) return path;
  if (path.startsWith("/api/v1/health") || path.startsWith("/api/v1/auth/") || path.startsWith("/api/v1/jobs/")) {
    return path;
  }
  const url = new URL(path, location.origin);
  if (!url.searchParams.has("snapshot")) url.searchParams.set("snapshot", version);
  return url.pathname + url.search;
}

async function apiGet(path, { useSnapshot = true, prepare = null } = {}) {
  const version = prepare || activeSnapshotId;
  const target = useSnapshot ? withSnapshot(path, version) : path;
  if (!prepare && stagedResponses.has(target)) {
    const value = stagedResponses.get(target);
    stagedResponses.delete(target);
    return value;
  }
  const res = await fetch(target, { cache: "no-store", signal: AbortSignal.timeout(30000) });
  const obsolete = () => useSnapshot && !prepare && version !== activeSnapshotId;
  if (obsolete()) throw new DOMException("Phiên đã đổi", "AbortError");
  if (res.status === 409) {
    const error = await res.json().catch(() => ({}));
    const msg = error.detail || "Dữ liệu phiên đã thay đổi. Hãy đồng bộ lại hai tab.";
    if (!prepare && !obsolete()) {
      lastErrorCode = "snapshot_conflict";
      if (inReaderShell() && !syncInProgress) window.parent.__readerBridge.notifyConflict(msg);
    }
    throw Object.assign(new Error(msg), { code: "snapshot_conflict", status: 409 });
  }
  if (res.status === 503) {
    const error = await res.json();
    if (error.code === "checkpoint_missing") throw Object.assign(new Error(error.detail), {code:error.code});
    throw new Error("Service unavailable");
  }
  if (!res.ok) throw new Error(`API error ${res.status}: ${await res.text()}`);
  const payload = await res.json();
  if (obsolete()) throw new DOMException("Phiên đã đổi", "AbortError");
  return payload;
}

function getAdminToken() {
  try { return sessionStorage.getItem("radar.adminToken") || ""; }
  catch { return ""; }
}

function ensureAdminToken() {
  if (!adminTokenRequired) return "";
  let token = getAdminToken();
  if (!token) {
    token = window.prompt("Nhập X-Radar-Token để thực hiện đồng bộ dữ liệu:") || "";
    if (token) {
      try { sessionStorage.setItem("radar.adminToken", token); } catch {}
    }
  }
  return token;
}

async function apiPost(path, body = {}) {
  const headers = { "Content-Type": "application/json" };
  const token = ensureAdminToken();
  if (token) headers["X-Radar-Token"] = token;
  const res = await fetch(path, {
    method: "POST",
    headers,
    body: JSON.stringify(body),
  });
  if (res.status === 401) {
    try { sessionStorage.removeItem("radar.adminToken"); } catch {}
    throw new Error("Thiếu hoặc sai X-Radar-Token (401).");
  }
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
const risk = {HIGH:"Cao", ELEVATED:inReaderShell()?"Khá cao":"Tăng", NORMAL:"Bình thường", LOW:"Thấp"};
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

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const tag = document.createElement("script");
    tag.src = src;
    tag.onload = resolve;
    tag.onerror = () => { tag.remove(); reject(new Error(src)); };
    document.head.append(tag);
  });
}

function chartsReady() {
  if (window.Plotly) return Promise.resolve();
  if (!chartScript) {
    chartScript = loadScript("/static/vendor/plotly-2.35.2.min.js")
      .catch(() => loadScript("https://cdn.plot.ly/plotly-2.35.2.min.js"))
      .catch(() => { chartScript = null; throw new Error("Plotly"); });
  }
  return chartScript;
}

async function showPage(id) {
  const request = ++viewRequest;
  lastErrorCode = null;
  current = id;
  document.querySelectorAll(".tab-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.tab === id);
    if (b.dataset.tab === id) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  });
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === id));
  el("page-title").textContent = pages[id][0];
  const status = el("status");
  status.classList.remove("checkpoint");
  el(id).hidden = false;
  el(id).style.visibility = inReaderShell() && !loaded.has(id) && id !== "tab-radar" ? "hidden" : "";
  status.hidden = loaded.has(id);
  status.textContent = "Đang tải dữ liệu…";
  try {
    if (!loaded.has(id)) {
      if (id !== "tab-radar") {
        if (!radarCache) {
          const health = await apiGet("/api/v1/health", { useSnapshot: false });
          if (request !== viewRequest) return;
          if (health.status === "checkpoint_missing") {
            throw Object.assign(new Error(health.message), {code:health.status});
          }
          if (health.snapshot_id && !activeSnapshotId) activeSnapshotId = health.snapshot_id;
          setSession(health);
        }
        await chartsReady().catch(() => showSyncNotice("Không tải được biểu đồ", "Kiểm tra kết nối và thử lại.", "warning"));
        if (request !== viewRequest) return;
      }
      await pages[id][1]();
      if (request !== viewRequest) return;
      el(id).style.visibility = "";
      if (id === "tab-radar" || window.Plotly) loaded.add(id);
      el(id).dataset.chartTheme = lightMode() ? "light" : "dark";
      status.hidden = true;
      if (id !== "tab-radar" && !window.Plotly) throw new Error("Plotly");
    }
    refreshChartTheme(id);
    window.dispatchEvent(new Event("resize"));
    return true;
  } catch (err) {
    if (request !== viewRequest) return;
    if (err.code === "checkpoint_missing") {
      loaded.clear();
      radarCache = null;
      stagedResponses.clear();
      activeSnapshotId = null;
      el(id).hidden = true;
      el("health-pill").className = "";
      el("health-pill").textContent = "Thiếu checkpoint";
      el("as-of").textContent = "";
      el("session").textContent = "";
      status.hidden = false;
      status.classList.add("checkpoint");
      const title = document.createElement("strong");
      title.textContent = "Chưa có mô hình dự báo";
      const retry = document.createElement("button");
      retry.className = "btn btn-primary";
      retry.textContent = "Thử lại";
      retry.onclick = () => inReaderShell() ? window.parent.__readerBridge.requestSync() : initAll();
      status.replaceChildren(title, err.message, retry);
      return false;
    }
    if (err.code === "snapshot_conflict") {
      status.hidden = false;
      const btn = document.createElement("button");
      btn.className = "btn btn-primary";
      btn.textContent = inReaderShell() ? "Đồng bộ hai tab" : "Đồng bộ lại";
      btn.onclick = () => inReaderShell() ? window.parent.__readerBridge.requestSync() : initAll();
      status.replaceChildren(err.message + " ", btn);
      return false;
    }
    if (!radarCache && id === "tab-radar") el("health-pill").textContent = "Chưa kết nối";
    status.hidden = false;
    const message = err.name === "TimeoutError" ? "Máy chủ chưa phản hồi sau 30 giây." :
      err.message === "Plotly" ? "Không tải được thư viện biểu đồ." : "Không tải được dữ liệu.";
    const retryBtn = document.createElement("button");
    retryBtn.className = "btn btn-secondary";
    retryBtn.textContent = "Thử lại";
    retryBtn.onclick = () => {
      if (inReaderShell()) {
        if (!radarCache) window.parent.__readerBridge.requestSync();
        else showPage(current);
      } else {
        initAll();
      }
    };
    status.replaceChildren(message + " ", retryBtn);
    return false;
  }
}

const hiddenSeries = new Set();
const saved = new Set();
try {
  for (const ticker of JSON.parse(localStorage.getItem("radar.saved") || "[]")) saved.add(ticker);
} catch { /* Luu trong phien neu trinh duyet chan bo nho. */ }

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach(b => b.onclick = () => showPage(b.dataset.tab));
  document.addEventListener("click", e => {
    if (!e.target.closest("#sync-menu summary")) el("sync-menu").open = false;
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape") el("sync-menu").open = false;
  });
  el("saved-only").onclick = () => {
    const btn = el("saved-only");
    btn.setAttribute("aria-pressed", btn.getAttribute("aria-pressed") !== "true");
    renderRadarTable();
  };
  document.addEventListener("keydown", e => {
    if (current !== "tab-radar" || e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey ||
        e.target.matches("input,select,textarea,[contenteditable]")) return;
    e.preventDefault();
    el("ticker-search").select();
  });
  el("risk-filter").onchange = renderRadarTable;
  el("role-filter").onchange = renderRadarTable;
  el("reset").onclick = () => {
    el("risk-filter").value = el("sector-filter").value = "ALL";
    el("role-filter").value = "ALL";
    el("ticker-search").value = "";
    el("saved-only").setAttribute("aria-pressed", "false");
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
  document.querySelectorAll(".rolling-context").forEach(e => e.hidden = !data.universe && data.universe_mode !== "rolling");
  const replay = Boolean(data.research_mode);
  const rolling = Boolean(data.universe || data.universe_mode === "rolling");
  el("sync-menu").hidden = replay || rolling;
  if (rolling && !root.classList.contains("analysis-view") && !el("live-home")) {
    const back = document.createElement("a");
    back.id = "live-home";
    back.href = "/";
    back.className = "btn";
    back.textContent = "← Bản tin";
    el("sync-menu").before(back);
  }
  el("research-label").hidden = el("research-info").hidden = !replay;
  if (replay) {
    el("research-caption").textContent = "Tổng quan và Lan truyền dùng dữ liệu đến " +
      dateVN(data.last_closed_date) + ". Danh mục và Giám sát gồm cả kết quả phiên " +
      dateVN(data.target_date || data.next_trading_date) + ".";
  }
  const fresh = data.freshness;
  const staleBanner = el("stale-banner");
  if (!replay && fresh?.is_stale) {
    el("health-pill").textContent = fresh.stale_sessions ? "Chậm " + fresh.stale_sessions + " phiên" : "Sai ngày giá";
    el("health-pill").className = "stale";
    staleBanner.hidden = false;
    staleBanner.innerHTML = '<span class="pill pill-warn">Dữ liệu cũ</span><span>' +
      escapeText(fresh.message) + ' Nhấn <strong>Đồng bộ → Bù giá và tin còn thiếu</strong> để cập nhật.</span>';
  } else if (!replay && data.forecast_status === "MISSED_PREMARKET") {
    el("health-pill").textContent = "Lỡ giờ chốt";
    el("health-pill").className = "stale";
    staleBanner.hidden = false;
    staleBanner.textContent = "Phiên đã mở cửa. Kết quả tính lại chưa được chốt trước phiên và không được tính vào điểm live.";
  } else if (!replay && ["partial", "unverified"].includes(data.news_sync?.status)) {
    const sources = Object.keys(data.news_sync.errors_by_source || {}).join(", ");
    el("health-pill").textContent = "Thiếu nguồn tin";
    el("health-pill").className = "stale";
    staleBanner.hidden = true;
    const warning = "Lần quét gần nhất gặp lỗi" + (sources ? " ở " + sources : "") +
      ". Dự báo có thể thiếu tin mới.";
    if (staleBanner.dataset.lastWarning !== warning) showSyncNotice("Thiếu nguồn tin", warning, "error");
    staleBanner.dataset.lastWarning = warning;
  } else {
    el("health-pill").textContent = "Đã kết nối";
    el("health-pill").className = "online";
    staleBanner.hidden = true;
    delete staleBanner.dataset.lastWarning;
  }
  if (staleByShell) {
    el("health-pill").textContent = "Có dữ liệu mới";
    el("health-pill").className = "stale";
  }
  const fs = data.forecast_status || (replay ? "REPLAY" : "PROVISIONAL");
  const fsPill = el("forecast-status-pill");
  const fsMeta = {
    SEALED_PREMARKET: ["Chốt trước ATO", "pill pill-ok"],
    STALE: ["Giá chưa hợp lệ", "pill pill-danger"],
    MISSED_PREMARKET: ["Chưa chốt trước phiên", "pill pill-danger"],
    PROVISIONAL: ["Dự kiến · chờ tin sáng", "pill pill-warn"],
    REPLAY: ["Phát lại", "pill pill-ok"],
  }[fs] || [fs, "pill"];
  fsPill.hidden = false;
  fsPill.className = fsMeta[1];
  fsPill.textContent = (inReaderShell() && window.parent.__readerBridge.statusText?.[fs]) || fsMeta[0];
  el("as-of").textContent = "Dữ liệu đóng cửa đến " + dateVN(data.last_closed_date);
  el("session").textContent = (replay ? "Phiên phát lại  ·  " : "Phiên dự báo  ·  ") + dateVN(data.target_date || data.next_trading_date);
}

function filteredRadarRows(forecasts) {
  const sector = el("sector-filter").value, level = el("risk-filter").value;
  const sec = forecasts.some(r => r.sector === sector) ? sector : "ALL";
  const role = el("role-filter").value;
  const q = el("ticker-search").value.trim().toUpperCase();
  const savedOnly = el("saved-only").getAttribute("aria-pressed") === "true";
  const rows = forecasts.filter(r => (!savedOnly || saved.has(r.ticker)) && (sec === "ALL" || r.sector === sec) &&
    (role === "ALL" || r.role === role) && (level === "ALL" || r.risk_regime === level) && r.ticker.includes(q));
  const key = sortKey === "risk_regime" ? "vol_percentile" : sortKey;
  rows.sort((a, b) => direction * (key === "ticker" ? a.ticker.localeCompare(b.ticker) : a[key] - b[key]));
  return rows;
}

function renderRadarTable() {
  if (!radarCache) return;
  const rows = filteredRadarRows(radarCache.forecasts);
  el("saved-only").textContent = "★ Đã lưu (" + radarCache.forecasts.filter(r => saved.has(r.ticker)).length + ")";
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
    const hasRange = Number.isFinite(r.pred_low_daily_vol_pct) && Number.isFinite(r.pred_high_daily_vol_pct);
    const rangeHtml = hasRange
      ? '<span class="sub-range">Ước tính 80% · ' + fmt(r.pred_low_daily_vol_pct) + '–' + fmt(r.pred_high_daily_vol_pct) + '%</span>'
      : "";
    const p252 = Number.isFinite(r.vol_percentile_252d) ? '<span class="sub-range">1Y: P' + Math.round(r.vol_percentile_252d) + '</span>' : "";
    const freshBadge = r.has_fresh_news ? '<span class="news-fresh-dot" title="Có tin mới đã vào dự báo">+' + Number(r.fresh_news_count || 1) + ' tin</span>' : "";
    tr.dataset.ticker = r.ticker;
    tr.classList.toggle("selected", selected === r.ticker);
    tr.innerHTML = '<td><div class="symbol"><div><button></button><span class="ex-badge"></span>' + freshBadge + '<small></small></div>' +
      '<button class="star"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2l3 6.5 7 1-5 5 1 7-6-3.5-6 3.5 1-7-5-5 7-1z"/></svg></button></div></td>' +
      '<td><b>' + pct(r.pred_daily_vol_pct) + '</b>' + rangeHtml + '</td>' +
      '<td class="' + (change > 0 ? "text-neg" : change < 0 ? "text-pos" : "") + '">' +
      (change > 0 ? "+" : "") + fmt(change,1) + '%</td>' +
      '<td><span class="meter"><i style="width:' + Number(r.vol_percentile) + '%"></i></span>P' +
      Math.round(r.vol_percentile) + p252 + '</td><td><span class="pill regime-' + escapeText(r.risk_regime) + '">' +
      escapeText(risk[r.risk_regime] || r.risk_regime) + '</span></td><td>' + pct(r.suggested_weight_pct) + '</td>';
    tr.querySelector("button").textContent = r.ticker;
    tr.querySelector(".ex-badge").textContent = r.exchange || "HOSE";
    tr.querySelector("small").textContent = r.sector + (radarCache.universe ? (r.role === "CORE" ? " · Core" : " · Satellite") : "");
    const star = tr.querySelector(".star");
    star.setAttribute("aria-pressed", saved.has(r.ticker));
    star.setAttribute("aria-label", "Lưu mã " + r.ticker);
    star.title = saved.has(r.ticker) ? "Bỏ lưu" : "Lưu mã";
    star.onclick = e => {
      e.stopPropagation();
      if (saved.has(r.ticker)) saved.delete(r.ticker);
      else saved.add(r.ticker);
      try { localStorage.setItem("radar.saved", JSON.stringify([...saved])); } catch {}
      renderRadarTable();
      const next = [...body.rows].find(row => row.dataset.ticker === r.ticker);
      (next?.querySelector(".star") || el("saved-only")).focus({preventScroll:true});
    };
    tr.onclick = () => {
      loadTickerDetail(r);
      if (matchMedia("(max-width: 1050px)").matches) el("details").scrollIntoView({block:"start"});
    };
  });
  if (!rows.some(r => r.ticker === selected)) return loadTickerDetail(rows[0]);
  body.querySelector(".selected button").setAttribute("aria-pressed", "true");
  return null;
}

async function loadTickerDetail(r) {
  const request = ++detailRequest;
  selected = r.ticker;
  detail = null;
  el("realized-check").hidden = true;
  document.querySelectorAll("#radar-table tbody tr").forEach(row => {
    row.classList.toggle("selected", row.dataset.ticker === selected);
    row.querySelector("button").setAttribute("aria-pressed", row.dataset.ticker === selected);
  });
  el("detail-title").textContent = selected;
  el("detail-risk").className = "pill regime-" + r.risk_regime;
  el("detail-risk").textContent = risk[r.risk_regime] || r.risk_regime;
  el("detail-sector").textContent = r.sector + " · " + (r.exchange || "HOSE") + " (±" + fmt(r.price_limit_pct || 7, 0) + "%)";
  el("news-heading").textContent = "Tin liên quan · " + selected;
  el("detail-badge").textContent = pct(r.pred_daily_vol_pct);
  const rangeStr = (Number.isFinite(r.pred_low_daily_vol_pct) && Number.isFinite(r.pred_high_daily_vol_pct))
    ? fmt(r.pred_low_daily_vol_pct) + "% – " + fmt(r.pred_high_daily_vol_pct) + "%"
    : "—";
  const branchLabel = r.routing_branch === "MULTIMODAL" ? "Đa phương thức (có tin)" : "Giá & Đồ thị (M0)";
  el("detail-stats").innerHTML = [
    ["Khoảng ước tính 80%", rangeStr], ["Năm hóa", pct(r.pred_ann_vol_pct)],
    ["Nhánh mô hình", branchLabel], ["Nguồn lan truyền", r.top_spillover_source || "—"],
    ["Tin mới / 5 phiên", (r.fresh_news_count || 0) + " / " + r.news_count_5d],
    ["Điểm cảm xúc", fmt(r.sentiment_score)],
    ["Khía cạnh", Object.values(r.aspect_breakdown || {}).some(Boolean) ? (aspect[r.dominant_aspect] || r.dominant_aspect) : "—"],
    ["Phân vị (toàn kỳ / 1Y)", "P" + fmt(r.vol_percentile,1) + (Number.isFinite(r.vol_percentile_252d) ? " / P" + fmt(r.vol_percentile_252d,1) : "")],
    ["MA20 / Phiên trước", pct(r.ma20_vol_pct) + " / " + pct(r.last_realized_vol_pct)]
  ].map(([label, value]) => '<div>' + label + '<b>' + escapeText(value) + '</b></div>').join("");
  const chart = el("chart-ticker-vol");
  chart.textContent = "Đang tải…";
  el("news-feed").replaceChildren();
  try {
    const d = await apiGet("/api/v1/radar/ticker/" + encodeURIComponent(selected));
    if (request !== detailRequest) return;
    detail = d;
    if (Number.isFinite(d.test_realized_pct)) {
      el("realized-check").hidden = false;
      el("realized-check").textContent = "Đối chiếu " + dateVN(d.next_trading_date) +
        " · Dự báo " + pct(d.next_pred_daily_vol_pct) + " · Thực tế " + pct(d.test_realized_pct);
    }
    drawChart();
    renderNewsList(d.recent_news);
  } catch (err) {
    if (request !== detailRequest) return;
    if (err.code === "snapshot_conflict") {
      const btn = document.createElement("button");
      btn.className = "btn btn-primary";
      btn.textContent = inReaderShell() ? "Đồng bộ hai tab" : "Đồng bộ lại";
      btn.onclick = () => inReaderShell() ? window.parent.__readerBridge.requestSync() : initAll();
      chart.replaceChildren(err.message + " ", btn);
      return;
    }
    const retry = document.createElement("button");
    retry.className = "btn btn-secondary";
    retry.textContent = "Thử lại";
    retry.onclick = () => loadTickerDetail(r);
    chart.replaceChildren("Chưa tải được chi tiết. ", retry);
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
    const usedBadge = n.used_in_next_forecast
      ? '<span class="news-tag-used">Đã vào dự báo</span>'
      : '<span class="news-tag-hist">Lịch sử</span>';
    item.innerHTML = '<div class="news-meta"><span></span><span class="' + tone + '"></span></div>';
    item.querySelector("span").innerHTML = escapeText(dateVN(n.trading_date) + " · " + n.source) + usedBadge;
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

function renderUniverse(u) {
  el("rolling-panel").hidden = el("role-filter").hidden = !u;
  if (!u) {
    el("role-filter").value = "ALL";
    return;
  }
  const members = Object.entries(u.members);
  const count = role => members.filter(([,r]) => r.role === role && r.status === "ACTIVE").length;
  const reserves = members.filter(([,r]) => r.role === "RESERVE" && r.status === "ACTIVE").length;
  el("rolling-summary").textContent = u.active.length + "/" + members.length + " mã · " +
    count("CORE") + " Core · " + count("SATELLITE") + " Satellite · " + reserves + " dự phòng đủ điều kiện";
  el("rolling-window").textContent = "Dữ liệu từ " + dateVN(u.window_start) + " đến " + dateVN(u.source_date)
    + " · Xếp hạng có hiệu lực từ " + dateVN(u.ranked_on)
    + (u.pool_version ? " · Phiên bản " + u.pool_version : "");
  const grid = el("rolling-sectors");
  grid.replaceChildren();
  const roles = {CORE:"Core", SATELLITE:"Satellite", RESERVE:"Dự phòng"};
  for (const sector of [...new Set(members.map(([,r]) => r.sector))].sort()) {
    const box = document.createElement("section");
    const name = document.createElement("strong");
    name.textContent = sector;
    box.append(name);
    const h = u.sector_health?.[sector];
    if (h) {
      const note = document.createElement("p");
      note.textContent = h.available + "/5 có dự báo · " + h.reserves + " dự phòng hợp lệ"
        + (h.gaps ? " · " + h.gaps + " lỗi dữ liệu" : "")
        + (h.status === "LOW" ? " · Ít dự phòng" : h.status === "SHORT" ? " · Thiếu mã" : "");
      note.className = h.status !== "OK" || h.gaps ? "pool-warning" : "";
      box.append(note);
    }
    for (const [role, label] of Object.entries(roles)) {
      const line = document.createElement("div");
      const caption = document.createElement("span");
      caption.textContent = label;
      const names = members.filter(([,r]) => r.sector === sector && r.role === role)
        .map(([tk,r]) => tk + (r.status !== "ACTIVE" ? "*" : "")).sort();
      line.append(caption, names.join(" · ") || "—");
      box.append(line);
    }
    grid.append(box);
  }
  const labels = {coverage:"độ phủ hoặc hoạt động thấp", missing_bar:"thiếu giá cuối phiên",
    provider_gap:"thiếu dữ liệu nguồn", quarantined_ohlc:"giá chưa xác minh",
    SUSPENDED:"đình chỉ", REMOVED:"đã loại"};
  el("rolling-exclusions").textContent = members.filter(([,r]) => r.status !== "ACTIVE")
    .map(([tk,r]) => tk + " (" + (labels[r.reason] || labels[r.status] || r.status)
      + (r.role !== "RESERVE" ? ", giữ vị trí, tạm ẩn dự báo" : "") + ")").join(" · ");
}

async function loadRadarTab() {
  if (inReaderShell()) {
    if (!radarCache) throw Error("Chưa tải được phiên dùng chung.");
  } else {
    radarCache = await apiGet("/api/v1/radar/latest", { useSnapshot: false });
    activeSnapshotId = radarCache.snapshot_id || null;
  }
  renderUniverse(radarCache.universe);
  setSession(radarCache);
  const k = radarCache.kpis, cm = radarCache.champion_model;
  const n = radarCache.forecasts.length;
  const stocks = radarCache.forecasts;
  const above = stocks.filter(r => r.pred_daily_vol_pct > r.ma20_vol_pct).length;
  const vols = stocks.map(r => r.pred_ann_vol_pct).sort((a,b) => a-b);
  const peak = Math.max(1, ...vols);
  const gauge = '<svg class="gauge" viewBox="0 0 100 62" aria-hidden="true">' +
    '<path d="M9 53a41 41 0 0 1 82 0" stroke="var(--track)"/>' +
    '<path d="M9 53a41 41 0 0 1 82 0" pathLength="100" stroke="currentColor" stroke-dasharray="' +
    Number(k.current_tsi_pct) + ' 100"/></svg>';
  const dots = stocks.map(r => '<i class="dot-' + r.risk_regime + '"></i>').join("");
  const bars = vols.map(v => '<i style="height:'+ (100*v/peak) +'%"></i>').join("");
  const ratio = n ? Math.round(100*above/n) : 0;
  const cards = [
    ["Lan truyền thị trường", pct(k.current_tsi_pct), (regimes[k.contagion_regime] || k.contagion_regime) + " · TB " + pct(k.historical_mean_tsi_pct), gauge],
    ["Mã rủi ro cao", k.high_risk_tickers + " / " + n, k.elevated_risk_tickers + " mã ở mức " + risk.ELEVATED.toLowerCase(), '<div class="dots" title="Mỗi chấm là một mã, màu theo mức rủi ro">'+dots+'</div>'],
    ["Biến động năm hóa", pct(k.mean_predicted_ann_vol_pct), "Trung bình " + n + " mã", '<div class="bars" title="Biến động từng mã từ thấp đến cao">'+bars+'</div>'],
    ["Biến động trên MA20", above + " / " + n, "So với trung bình 20 phiên", '<div class="ring" style="--ratio:'+ratio+'%"><b>'+ratio+'%</b></div>']
  ];
  el("radar-kpis").innerHTML = cards.map(([label, value, sub, visual]) =>
    '<div class="kpi-card"><div class="kpi-label">' + label + '</div><div class="kpi-value">' +
    escapeText(value) + '</div><div class="kpi-sub">' + escapeText(sub) + '</div>' + visual + '</div>').join("");
  el("model-info").textContent = "Mô hình chính: " + cm.name + " · " + cm.version + " · QLIKE kiểm thử " + fmt(cm.test_qlike,6);
  const select = el("sector-filter"), old = select.value;
  select.options.length = 1;
  [...new Set(radarCache.forecasts.map(r => r.sector))].sort().forEach(s => select.add(new Option(s,s)));
  select.value = [...select.options].some(o => o.value === old) ? old : "ALL";
  const previous = selected;
  const initialDetail = renderRadarTable();
  if (initialDetail) await initialDetail;
  else if (selected && selected === previous) {
    const match = radarCache.forecasts.find(r => r.ticker === selected);
    if (match) await loadTickerDetail(match);
  }
}

function drawChart() {
  const box = el("chart-ticker-vol");
  if (!detail || !box.clientWidth) return;
  const count = Number(el("periods").querySelector('[aria-pressed="true"]').textContent);
  const hasHar = detail.har_rv_pred_daily_vol_pct.length > 0;
  if (!hasHar && hiddenSeries.has("Thực tế")) hiddenSeries.delete("ST-GAT");
  const dates = detail.dates.slice(-count);
  if (!hiddenSeries.has("ST-GAT")) dates.push(detail.next_trading_date);
  const series = [
    ["Thực tế", "var(--actual)", detail.realized_daily_vol_pct.slice(-count)],
    ["HAR-RV", "var(--baseline)", detail.har_rv_pred_daily_vol_pct.slice(-count)],
    ["ST-GAT", "var(--forecast)", [...detail.st_gat_pred_daily_vol_pct.slice(-count), detail.next_pred_daily_vol_pct]]
  ];
  const available = series.filter(([, , values]) => values.length);
  const visible = available.filter(([name]) => !hiddenSeries.has(name));
  const w = box.clientWidth, top = 15, bottom = 177, left = 34, right = w - 18;
  const bandHigh = Number.isFinite(detail.next_pred_high_pct) ? detail.next_pred_high_pct : detail.next_pred_daily_vol_pct;
  const bandLow = Number.isFinite(detail.next_pred_low_pct) ? detail.next_pred_low_pct : detail.next_pred_daily_vol_pct;
  const max = Math.max(2, Math.ceil(Math.max(...visible.flatMap(s => s[2]), hiddenSeries.has("ST-GAT") ? 0 : bandHigh) / 2) * 2);
  const x = i => left + (right-left) * i / Math.max(1, dates.length - 1);
  const y = value => bottom - (bottom-top) * value / max;
  const lines = series.map(([name,color,values], i) => {
    if (!values.length || hiddenSeries.has(name)) return "";
    const points = values.map((v,j) => x(j)+","+y(v)).join(" ");
    const area = i === 2 ? '<polygon fill="url(#vol-fill)" points="' + left + ',' + bottom + ' ' + points + ' ' + right + ',' + bottom + '"/>' : "";
    return area + '<polyline fill="none" stroke="' + color + '" stroke-width="' + (i===2 ? 2.5 : 1.5) +
      '" stroke-linejoin="round" stroke-dasharray="' + (i===1 ? "4 3" : "none") + '" points="' + points + '"/>';
  });
  const whisker = (!hiddenSeries.has("ST-GAT") && Number.isFinite(detail.next_pred_low_pct) && Number.isFinite(detail.next_pred_high_pct))
    ? '<line x1="'+right+'" y1="'+y(bandLow)+'" x2="'+right+'" y2="'+y(bandHigh)+'" stroke="var(--forecast)" stroke-width="2" opacity=".55"/>' +
      '<line x1="'+(right-5)+'" y1="'+y(bandLow)+'" x2="'+(right+5)+'" y2="'+y(bandLow)+'" stroke="var(--forecast)" stroke-width="1.5" opacity=".7"/>' +
      '<line x1="'+(right-5)+'" y1="'+y(bandHigh)+'" x2="'+(right+5)+'" y2="'+y(bandHigh)+'" stroke="var(--forecast)" stroke-width="1.5" opacity=".7"/>'
    : "";
  const grid = Array.from({length:5}, (_, i) => {
    const v = max*i/4, h = y(v), j = Math.round((dates.length-1)*i/4);
    return '<path stroke="var(--border)" d="M'+left+' '+h+' H'+right+'"/><text y="'+(h+4)+'">'+String(v).replace(".",",")+'%</text>' +
      '<text text-anchor="middle" x="'+x(j)+'" y="199">'+dateVN(dates[j]).slice(0,5)+'</text>';
  });
  box.innerHTML = '<div class="legend">' + available.map(([name,color]) =>
    '<button aria-pressed="'+ !hiddenSeries.has(name) +'" style="--line:'+color+'">'+name+'</button>' ).join("") + '</div>' +
    '<svg tabindex="0" role="img" aria-label="Biến động '+escapeText(selected)+'. Dùng phím trái và phải để xem từng phiên." width="100%" height="208" fill="var(--muted)" font-size="11">' +
    '<defs><linearGradient id="vol-fill" x2="0" y2="1"><stop stop-color="var(--forecast)" stop-opacity=".23"/><stop offset="1" stop-color="var(--forecast)" stop-opacity="0"/></linearGradient></defs>' +
    grid.join("") + lines.join("") + whisker + (hiddenSeries.has("ST-GAT") ? "" : '<circle cx="'+right+'" cy="'+y(detail.next_pred_daily_vol_pct)+'" r="5" stroke="var(--bg-card)" stroke-width="2" fill="var(--forecast)"/>') +
    '<path id="cursor" stroke="var(--cursor)" stroke-dasharray="3 3"/></svg><div class="tip" hidden></div>';
  box.querySelectorAll(".legend button").forEach(btn => {
    const name = btn.textContent;
    btn.disabled = visible.length === 1 && !hiddenSeries.has(name);
    btn.onclick = () => {
      if (hiddenSeries.has(name)) hiddenSeries.delete(name);
      else hiddenSeries.add(name);
      drawChart();
      [...box.querySelectorAll(".legend button")].find(b => b.textContent === name)?.focus({preventScroll:true});
    };
  });
  if (!hasHar) {
    const note = document.createElement("p");
    note.className = "hint";
    note.textContent = "Chưa có dự báo HAR-RV khớp dữ liệu hiện tại.";
    box.append(note);
  }
  const svg = box.querySelector("svg"), tip = box.querySelector(".tip");
  let index = dates.length - 1;
  function inspect(i) {
    index = Math.max(0, Math.min(i, dates.length-1));
    el("cursor").setAttribute("d", "M"+x(index)+" 12 V"+bottom);
    tip.hidden = false;
    tip.innerHTML = "<b>"+dateVN(dates[index])+"</b>" + visible.map(([name,color,values]) =>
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

// Cac duong nho bieu dien toi da 60 phien gan nhat cua tung chi so.
function sparkline(values) {
  const data = values.slice(-60).filter(Number.isFinite);
  if (data.length < 2) return "";
  const low = Math.min(...data), range = Math.max(...data) - low;
  const points = data.map((v,i) => (100*i/(data.length-1)) + "," + (range ? 38-34*(v-low)/range : 21)).join(" ");
  return '<svg class="spark" viewBox="0 0 100 44" aria-hidden="true"><title>Diễn biến ' + data.length + ' phiên gần nhất</title><polygon points="0,44 ' +
    points + ' 100,44" fill="currentColor" opacity=".09"/><polyline points="' + points +
    '" stroke="currentColor" stroke-width="2" stroke-linejoin="round" fill="none"/></svg>';
}

const symbol = path => '<svg class="metric-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="'+path+'"/></svg>';

function summaryCards(tab, cards) {
  el(tab+"-summary").innerHTML = cards.map(([label,value,note,visual]) =>
    '<div class="kpi-card"><div class="kpi-label">'+escapeText(label)+'</div><div class="kpi-value">'+
    escapeText(value)+'</div><div class="kpi-sub">'+escapeText(note)+'</div>'+visual+'</div>').join("");
}

function renderSpilloverGraph() {
  if (!spilloverCache) return;
  const sp = spilloverCache;
  const sectors = [...sp.sector_summary].sort((a,b) => b.net_spillover_pct-a.net_spillover_pct);
  const source = sectors[0], sink = sectors.at(-1);
  const hub = sp.nodes.reduce((a,b) => a.pagerank > b.pagerank ? a : b, {ticker:"—", sector:"", pagerank:0});
  const timeline = sp.tsi_timeline.filter(r => r.trading_date <= sp.target_date);
  summaryCards("spillover", [
    ["Lan truyền thị trường", pct(sp.current_tsi_pct), regimes[sp.contagion_regime]+" · "+dateVN(sp.target_date), sparkline(timeline.map(r => r.tsi_pct))],
    ["Truyền ròng nhiều nhất", source.sector, pct(source.net_spillover_pct), symbol("M5 19 19 5M6 5h13v13")],
    ["Nhận ròng nhiều nhất", sink.sector, pct(sink.net_spillover_pct), symbol("M19 5 5 19M5 6v13h13")],
    ["PageRank cao nhất", hub.ticker, hub.sector+" · "+fmt(hub.pagerank,4), symbol("M12 2 21 7v10l-9 5-9-5V7zM3 7l9 5 9-5M12 12v10")]
  ]);
  const focus = el("focus-node").value;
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
    .filter(e => (!crossOnly || e.cross_sector) && (!focus || e.source === focus || e.target === focus))
    .slice(0, maxEdges);

  el("edge-count").textContent = filteredEdges.length + " liên kết" + (focus ? " · " + focus : "");
  if (!window.Plotly) return;
  const connected = new Set(filteredEdges.flatMap(e => [e.source,e.target]));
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
    hoverinfo: "skip",
    line: { width: focus ? 2 : 1.15, color: focus ? color("accent") : lightMode() ? "rgba(55,91,140,.36)" : "rgba(128, 165, 207, 0.38)" },
    showlegend: false,
  };

  const sectorsPalette = sectorColors();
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
      mode: "markers",
      type: "scatter",
      name: sec,
      marker: {
        opacity: secNodes.map(n => !focus || connected.has(n.ticker) || focus === n.ticker ? 1 : 0.18),
        size: secNodes.map(n => n.ticker === focus ? 26 : Math.max(10, Math.min(24, n.pagerank * 420))),
        color: sectorsPalette[sec] || color("blue"),
        line: { width: 1.5, color: color("bg-card") },
      },
    };
  });

  // Tach nhan khoi cac nut co kich thuoc thay doi theo PageRank.
  const labels = {
    type: "scatter", mode: "text", showlegend: false,
    x: grouped.map(n => coords[n.ticker].x * 1.21),
    y: grouped.map(n => coords[n.ticker].y * 1.15),
    text: grouped.map(n => n.ticker),
    textfont: { size: 10.5, color: color("title") },
    hovertemplate: "%{text}<extra></extra>",
  };
  Plotly.react(
    "chart-network-graph",
    [edgeTrace, ...nodeTraces, labels],
    {
      ...plotLayout(),
      xaxis: { visible: false, range: [-1.39,1.39] },
      yaxis: { visible: false, range: [-1.23,1.23] },
      legend: { orientation: "h", y: -0.04, itemclick:false, itemdoubleclick:false },
      margin: { l: 10, r: 10, t: 16, b: 36 },
    },
    { responsive: true, displayModeBar: false }
  );

  const graph = el("chart-network-graph");
  if (!graph.dataset.bound) {
    graph.dataset.bound = "true";
    graph.on("plotly_click", event => {
      const point = event.points.find(pt => pt.data.text);
      const code = point?.data.text[point.pointNumber];
      if (!code) return;
      el("focus-node").value = el("focus-node").value === code ? "" : code;
      renderSpilloverGraph();
    });
  }

  // Heatmap 6x6 Diebold-Yilmaz
  Plotly.react(
    "chart-sector-heatmap",
    [
      {
        z: sp.sector_matrix_pct,
        x: sp.sector_names,
        y: sp.sector_names,
        type: "heatmap",
        colorscale: [[0,"#18283e"],[0.4,"#245678"],[0.75,"#137e85"],[1,"#22a693"]],
        showscale: false, xgap: 3, ygap: 3,
        texttemplate: "%{z:.1f}", textfont: {size: 11, color: "white"},
        hovertemplate: "Từ %{x} → Sang %{y}: <b>%{z:.2f}%</b><extra></extra>",
      },
    ],
    {
      ...plotLayout(),
      margin: { l: 89, r: 8, t: 4, b: 80 },
      xaxis: {tickangle:-42, automargin:true, ticks:""},
      yaxis: {autorange:"reversed", automargin:true, ticks:""},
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
          color: sumSorted.map((s) => (s.net_spillover_pct >= 0 ? color("negative") : color("blue"))),
        },
        hovertemplate: "%{y}: <b>%{x:.2f}%</b><extra></extra>",
      },
    ],
    {
      ...plotLayout(),
      margin: { l: 105, r: 18, t: 10, b: 32 },
      xaxis: { ...plotAxis(), ticksuffix:"%" }, bargap:0.4,
    },
    { responsive: true, displayModeBar: false }
  );

  // Chuỗi thời gian TSI
  const tDates = timeline.map((r) => r.trading_date);
  const tVals = timeline.map((r) => r.tsi_pct);
  Plotly.react(
    "chart-tsi-timeline",
    [
      {
        x: tDates,
        y: tVals,
        name: "TSI (%)",
        type: "scatter",
        mode: "lines",
        line: { color: color("accent"), width: 1.7 },
      },
      {
        x: [tDates[0], tDates[tDates.length - 1]],
        y: [sp.tsi_quantiles.q80, sp.tsi_quantiles.q80],
        name: "Mức tăng (P80)",
        type: "scatter",
        mode: "lines",
        line: { color: color("orange"), width: 1.2, dash: "dash" },
      },
      {
        x: [tDates[0], tDates[tDates.length - 1]],
        y: [sp.tsi_quantiles.q95, sp.tsi_quantiles.q95],
        name: "Cảnh báo (P95)",
        type: "scatter",
        mode: "lines",
        line: { color: color("negative"), width: 1.2, dash: "dot" },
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
  chartRenderers.set("tab-spillover", renderSpilloverGraph);
  const node = el("focus-node"), previous = node.value;
  const tickers = spilloverCache.nodes.map(n => n.ticker).sort();
  node.replaceChildren(new Option("Tất cả mã",""), ...tickers.map(t => new Option(t,t)));
  if (tickers.includes(previous)) node.value = previous;
  const sel = el("spillover-date");
  sel.replaceChildren(...[...spilloverCache.available_dates].reverse().map(d =>
    new Option(dateVN(d), d, false, d === spilloverCache.target_date)));
  renderSpilloverGraph();
}

function portfolioPaths() {
  const enforceT25 = document.getElementById("bt-t25").checked;
  const buf = Number(document.getElementById("bt-buffer").value);
  const alpha = Number(document.getElementById("bt-alpha").value);
  const freq = Number(document.getElementById("bt-freq").value);
  const cap = Number(document.getElementById("bt-cap").value);
  const buyBps = Number(document.getElementById("bt-buy-bps").value);
  const sellBps = Number(document.getElementById("bt-sell-bps").value);
  const slipBps = Number(document.getElementById("bt-slip-bps")?.value || 0);
  const vtEnabled = Boolean(document.getElementById("bt-vt-enable")?.checked);
  const vtTarget = Number(document.getElementById("bt-vt-target")?.value || 0.15);

  const qs = new URLSearchParams({
    enforce_t25: String(enforceT25),
    no_trade_buffer: String(buf),
    smoothing_alpha: String(alpha),
    rebalance_freq: String(freq),
    max_weight: String(cap),
    buy_cost_bps: String(buyBps),
    sell_cost_bps: String(sellBps),
    slippage_bps: String(slipBps),
  });
  if (vtEnabled) qs.set("target_ann_vol", String(vtTarget));

  return [`/api/v1/portfolio/backtest?${qs.toString()}`, "/api/v1/portfolio/paper-trading"];
}

async function loadBacktestAndPaperTab() {
  const [bt, pt] = await Promise.all(portfolioPaths().map(path => apiGet(path)));

  el("published-results").hidden = el("simulation-heading").hidden = !bt.published;
  if (bt.published) {
    const metric = (v, digits) => Number.isFinite(v) ? fmt(v, digits) : "—";
    el("published-rows").innerHTML = bt.published.map(row =>
      `<tr class="${row.strategy.includes("PhoBERT") ? "row-highlight" : ""}">
        <td>${escapeText(row.strategy)}</td><td>${metric(row.test_vol_qlike,6)}</td>
        <td>${metric(row.test_vol_rmse,6)}</td><td>${pct(row.cumulative_return_pct)}</td>
        <td>${metric(row.net_sharpe_10bps,4)}</td><td>${pct(-row.max_drawdown_pct)}</td>
      </tr>`).join("");
  }
  const missing = bt.missing_baselines || [];
  el("baseline-note").hidden = !missing.length;
  el("baseline-note").textContent = "Chưa có dự báo đối chứng khớp dữ liệu cho " + missing.join(", ") + ".";
  const btBody = document.querySelector("#backtest-table tbody");
  btBody.innerHTML = bt.metrics
    .map((m) => {
      const ql = m.test_vol_qlike != null ? fmt(m.test_vol_qlike,6) : "—";
      return `
      <tr>
        <td><strong>${escapeText(m.strategy)}</strong></td>
        <td>${ql}</td>
        <td class="${m.net_sharpe_ratio >= 0 ? "text-pos" : "text-neg"}">${fmt(m.net_sharpe_ratio,4)}</td>
        <td>${fmt(m.gross_sharpe_ratio,4)}</td>
        <td>${fmt(m.cumulative_return_pct,2)}%</td>
        <td>${fmt(m.cagr_pct,2)}%</td>
        <td>${fmt(m.annualized_vol_pct,2)}%</td>
        <td class="text-neg">-${fmt(m.max_drawdown_pct,2)}%</td>
        <td>${fmt(m.calmar_ratio,4)}</td>
        <td>${fmt(m.avg_daily_turnover_pct,2)}%</td>
        <td>${Number(m.t25_bind_count || 0)}</td>
      </tr>`;
    })
    .join("");

  const strategy = el("strategy"), prior = strategy.value;
  strategy.replaceChildren(...bt.metrics.map(m => new Option(m.strategy, m.strategy)));
  if (bt.metrics.some(m => m.strategy === prior)) strategy.value = prior;
  el("simulation-dates").textContent = dateVN(bt.first_date)+" – "+dateVN(bt.last_date)+" · "+bt.n_sessions+" phiên";
  strategy.onchange = () => {
    const m = bt.metrics[strategy.selectedIndex];
    [...btBody.rows].forEach((row,i) => row.classList.toggle("row-highlight",i === strategy.selectedIndex));
    summaryCards("portfolio", [
      ["Lợi nhuận ròng", pct(m.cumulative_return_pct), "CAGR "+pct(m.cagr_pct), sparkline(bt.nav_series[m.strategy])],
      ["Sụt giảm tối đa", pct(-Math.abs(m.max_drawdown_pct)), "Sau chi phí", sparkline(bt.drawdown_pct_series[m.strategy])],
      ["Sharpe ròng", fmt(m.net_sharpe_ratio,4), "Trước phí "+fmt(m.gross_sharpe_ratio,4), symbol("M3 20h18M6 16v-5m6 5V4m6 12V8")],
      ["Biến động năm hóa", pct(m.annualized_vol_pct), "Vòng quay "+pct(m.avg_daily_turnover_pct)+"/ngày", symbol("M2 12h5l3-9 4 18 3-9h5")]
    ]);
  };
  strategy.onchange();
  function plotPortfolio() {
    if (!window.Plotly) return;
    const palette = {
      "ST-GAT (T+2.5 + Turnover Ctrl)": color("accent"),
      "ST-GAT (Naive Daily Rebalance)": color("negative"),
      "GARCH(1,1) (Controlled)": color("blue"),
      "HAR-RV (Controlled)": color("warning"),
      "XGBoost (Controlled)": color("purple"),
      "Equal-Weighted (1/N)": color("actual"),
      "VN-Index (Benchmark)": lightMode() ? "#ae287b" : "#f6aed5",
    };

    const shortName = name => name.replace(" (T+2.5 + Turnover Ctrl)", " kiểm soát")
      .replace(" (Naive Daily Rebalance)", " hằng ngày").replace(" (Controlled)", "")
      .replace(" (Benchmark)", "").replace("Equal-Weighted (1/N)", "Chia đều");
    const navTraces = Object.entries(bt.nav_series).map(([name, vals]) => ({
      x: bt.dates,
      y: vals,
      name: shortName(name),
      type: "scatter",
      mode: "lines",
      line: {
        color: palette[name] || color("text"),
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
      .map(([name, vals]) => ({
        x: bt.dates,
        y: vals,
        name: shortName(name),
        type: "scatter",
        mode: "lines",
        line: { color: palette[name] || color("text"), width: name.includes("T+2.5") ? 2.2 : 1.3 },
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

  chartRenderers.set("tab-portfolio", plotPortfolio);
  plotPortfolio();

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
      <div class="kpi-sub">Tiền bán chờ về T+2.5: ${fmtVnd(s.unsettled_cash_vnd || 0)} ₫ · CP: ${fmtVnd(s.equity_vnd)} ₫</div>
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
        <td><strong>${escapeText(p.ticker)}</strong></td>
        <td>${escapeText(p.sector)}</td>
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
        <td>${escapeText(o.trading_date)}</td>
        <td>${escapeText(o.settle_sellable_date)}</td>
        <td><strong>${escapeText(o.ticker)}</strong></td>
        <td class="${o.side === "BUY" ? "text-pos" : "text-neg"}">${escapeText(o.side)}</td>
        <td>${fmtVnd(o.shares)}</td>
        <td>${fmtVnd(o.exec_price_vnd)}</td>
        <td>${fmtVnd(o.fee_tax_vnd)}</td>
        <td>${escapeText(o.reason)}</td>
      </tr>`
    )
    .join("");
}

function renderMembershipMetrics(metrics) {
  el("membership-metrics").hidden = !metrics;
  if (!metrics) return;
  const {replay: r, forward: f} = metrics;
  el("replay-summary").textContent = r
    ? "Hồi cứu từ " + dateVN(r.start) + " đến " + dateVN(r.end) + " · " + r.scored + "/" + r.sessions
      + " phiên · " + r.entries + " lượt vào rổ · " + r.short_sessions + " phiên thiếu mã · QLIKE "
      + (r.qlike ?? "—") + " · RMSE " + (r.rmse ?? "—")
      + (r.inputs_changed ? " · Dữ liệu đã cập nhật sau lần hồi cứu" : "")
    : "Chưa chạy hồi cứu cho phiên bản này.";
  el("forward-summary").textContent = f.sessions
    ? "Dự báo đã chốt trước phiên, chấm trên " + f.sessions + " phiên gần nhất của cặp mô hình."
    : "Chưa có dự báo đã chốt đủ dữ liệu để chấm. Dấu gạch ngang biểu thị chưa có điểm.";
  const scores = el("membership-scores");
  scores.replaceChildren();
  const names = new Set([...Object.keys(r?.sectors || {}), ...Object.keys(f.sectors || {})]);
  for (const name of [...names].sort()) {
    const a = r?.sectors[name], b = f.sectors?.[name];
    const row = scores.insertRow();
    for (const value of [name, a?.n, a?.qlike, b?.n, b?.qlike]) row.insertCell().textContent = value ?? "—";
  }
}

async function loadMlopsTab() {
  const m = await apiGet("/api/v1/monitoring/overview");
  renderMembershipMetrics(m.membership_metrics);
  const dg = m.drift_gate;
  const banner = document.getElementById("drift-banner");
  const cls = dg.status === "HEALTHY" ? "pill-ok" : ["WATCH", "BASELINE_UNAVAILABLE"].includes(dg.status) ? "pill-warn" : "pill-danger";
  banner.innerHTML = `<span class="pill ${cls}">${escapeText(dg.status)}</span><span>${escapeText(dg.message)}</span>`;

  const series = m.rolling_series;
  const recent = values => values.at(-1);
  const value = (values, unit = "") => Number.isFinite(recent(values)) ? fmt(recent(values),unit ? 2 : 4)+unit : "—";
  const last = recent(series.dates);
  summaryCards("mlops", [
    ["QLIKE · ST-GAT", value(series.st_gat_qlike), "Mô hình chính · 20 phiên", sparkline(series.st_gat_qlike)],
    ["QLIKE · HAR-RV", value(series.har_rv_qlike), "Đối chiếu 20 phiên", sparkline(series.har_rv_qlike)],
    ["Biến động thực tế", value(series.market_realized_vol_pct,"%"), last ? dateVN(last) : "—", sparkline(series.market_realized_vol_pct)],
    ["Dự báo ST-GAT", value(series.market_predicted_vol_pct,"%"), "Mô hình chính" + (last ? " · " + dateVN(last) : ""), sparkline(series.market_predicted_vol_pct)]
  ]);
  const range = el("monitor-range");
  function plotMonitoring() {
    if (!window.Plotly) return;
    const days = Number(range.querySelector('[aria-pressed="true"]').dataset.days);
    const rs = Object.fromEntries(Object.entries(series).filter(([,v]) => Array.isArray(v)).map(([k,v]) => [k,v.slice(-days)]));
    const qlikeSeries = [
      ["ST-GAT", rs.st_gat_qlike, "accent", "solid"],
      ["HAR-RV", rs.har_rv_qlike, "warning", "dash"],
      ["GARCH(1,1)", rs.garch_qlike, "blue", "dot"],
      ["XGBoost", rs.xgboost_qlike, "purple", "dashdot"],
      ["GRU", rs.gru_qlike, "negative", "longdash"]
    ];
    Plotly.react(
      "chart-drift-qlike",
      qlikeSeries.filter(([, values]) => Array.isArray(values) && values.some(Number.isFinite)).map(([name, y, tone, dash]) => ({
        x: rs.dates, y, name, type: "scatter", mode: "lines", connectgaps: false,
        line: { color: color(tone), width: name === "ST-GAT" ? 2.2 : 1.5, dash }
      })),
      {
        ...plotLayout(days ? "%d/%m" : "%m/%y"),
        legend: { orientation: "h", y: 1.03, yanchor:"bottom" },
        yaxis: { ...plotAxis(), title: "QLIKE" },
      },
      { responsive: true, displayModeBar: false }
    );

    const volSeries = [
      ["Thực tế", rs.market_realized_vol_pct, "actual", "solid"],
      ["ST-GAT", rs.market_predicted_vol_pct, "accent", "solid"],
      ["HAR-RV", rs.har_rv_vol_pct, "warning", "dash"],
      ["GARCH(1,1)", rs.garch_vol_pct, "blue", "dot"],
      ["XGBoost", rs.xgboost_vol_pct, "purple", "dashdot"],
      ["GRU", rs.gru_vol_pct, "negative", "longdash"]
    ];
    const gruVals = Array.isArray(rs.gru_vol_pct) ? rs.gru_vol_pct : [];
    const lastGru = gruVals.findLastIndex(Number.isFinite);
    el("monitor-gru-coverage").textContent = lastGru < 0
      ? ""
      : "Dự báo GRU đã lưu đến phiên " + dateVN(rs.dates[lastGru]) + ".";
    Plotly.react(
      "chart-realized-vs-pred",
      volSeries.filter(([, values]) => Array.isArray(values) && values.some(Number.isFinite)).map(([name, y, tone, dash]) => ({
        x: rs.dates, y, name, type: "scatter", mode: "lines", connectgaps: false,
        line: { color: color(tone), width: name === "ST-GAT" ? 2.0 : 1.5, dash }
      })),
      {
        ...plotLayout(days ? "%d/%m" : "%m/%y"),
        legend: { orientation: "h", y: 1.03, yanchor:"bottom" },
        yaxis: { ...plotAxis(), title: "Biến động ngày (%)" },
      },
      { responsive: true, displayModeBar: false }
    );
  }

  chartRenderers.set("tab-mlops", plotMonitoring);
  range.onclick = e => {
    if (!e.target.matches("button")) return;
    range.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b === e.target));
    plotMonitoring();
  };
  plotMonitoring();

  const graphParams = g => g && g.fevd_horizon != null
    ? `γ = ${fmt(g.gamma, 2)} · H = ${Number(g.fevd_horizon)} · W = ${Number(g.window_size)} · Top-${Number(g.top_k)}`
    : "Chưa có cấu hình";
  const champ = m.champion || {};
  const comp = m.competition;
  const win = champ.window;
  if (champ.source === "research" && win) {
    const scores = champ.metrics;
    el("competition-status").textContent = "Đã đối chiếu " + win.n_predictions.toLocaleString("vi-VN") +
      " dự báo · " + win.sessions + " phiên · " + dateVN(win.test_start) + " – " + dateVN(win.test_end);
    el("competition-rule").textContent = "Mô hình chính · QLIKE Test " + fmt(scores.test_qlike,6) +
      " · RMSE " + fmt(scores.test_rmse,6) + " · MAE " + fmt(scores.test_mae,6) + ".";
  } else if (comp) {
    const scoredText = comp.sessions
      ? `Đối chiếu trực tiếp ${comp.sessions}/${comp.window} phiên hợp lệ gần nhất · Champion QLIKE ${fmt(comp.champion_qlike, 4)} vs Challenger ${fmt(comp.challenger_qlike, 4)} (ứng viên thắng ${comp.challenger_wins}/${comp.sessions} phiên).`
      : "Đang chờ chấm phiên niêm phong đầu tiên giữa Champion và Challenger." + (comp.pending_date ? " Phiên chờ chốt: " + dateVN(comp.pending_date) + "." : "");
    el("competition-status").textContent = scoredText;
    el("competition-rule").textContent = win && win.train_start
      ? `Huấn luyện từ ${dateVN(win.train_start)} đến ${dateVN(win.train_end)} · Kiểm thử từ ${dateVN(win.test_start)} đến ${dateVN(win.test_end)} · ${m.oos_anchor?.live_forward_sessions || 0} phiên giá mới · ${m.competition?.sessions || 0} phiên chốt đã chấm trong cửa sổ đối chiếu.`
      : "";
  } else {
    el("competition-status").textContent = champ.model_name
      ? `${champ.version || "v3"} · ${champ.model_name} là Mô hình chính đang phục vụ.`
      : "Chưa có thông tin Mô hình chính.";
    el("competition-rule").textContent = win && win.train_start
      ? `Tập huấn luyện: ${dateVN(win.train_start)} – ${dateVN(win.train_end)} · Tập kiểm thử: ${dateVN(win.test_start)} – ${dateVN(win.test_end)} (${win.n_dates} phiên).`
      : "";
  }
  const newsLabel = hp => hp?.news_provider === "phobert_absa_v2"
    ? (hp?.event_gated ? "PhoBERT Event-Gated (8 kênh)" : "PhoBERT-ABSA (8 kênh)")
    : "Không dùng tin (M0)";
  document.querySelector("#mlflow-table tbody").innerHTML = m.active_models
    .map(
      (r) => {
        const isChamp = r.alias === "@champion";
        const badge = isChamp
          ? '<span class="pill pill-ok">Champion</span>'
          : '<span class="pill pill-warn">Challenger</span>';
        return `
      <tr class="${isChamp ? "row-highlight" : ""}">
        <td>${badge}</td>
        <td><strong>${escapeText(r.version)}</strong> · ${escapeText(r.model_name)}</td>
        <td>${escapeText(graphParams(r.hyperparams))}</td>
        <td>${escapeText(newsLabel(r.hyperparams))}</td>
        <td>${Number(r.metrics?.val_qlike || 0).toFixed(6)}</td>
        <td class="${isChamp ? "text-pos" : ""}"><strong>${Number(r.metrics?.test_qlike || 0).toFixed(6)}</strong></td>
        <td>${Number(r.metrics?.test_rmse || 0).toFixed(5)}</td>
      </tr>`;
      }
    )
    .join("");

  const fwdBody = document.querySelector("#forward-log-table tbody");
  if (fwdBody) {
    const fwdRows = m.forward_log || [];
    fwdBody.innerHTML = fwdRows.map(r => `
      <tr>
        <td>${escapeText(dateVN(r.target_date))}</td>
        <td>${escapeText((r.issued_at || "").slice(0, 19).replace("T", " "))}</td>
        <td><code>${escapeText((r.receipt_hash || "").slice(0, 12) || "—")}</code></td>
        <td>${Number(r.fresh_news_tickers || 0)}/${Number(r.n_issued || 30)}</td>
        <td>${r.champion_qlike != null ? fmt(r.champion_qlike, 4) : "Chờ chốt"}</td>
        <td>${r.challenger_qlike != null ? fmt(r.challenger_qlike, 4) : "—"}</td>
      </tr>`).join("") || '<tr><td colspan="6">Chưa có phiên dự báo tiến về trước nào được niêm phong trước 09:00.</td></tr>';
  }

  const jobBody = document.querySelector("#job-runs-table tbody");
  if (jobBody) {
    const jobs = m.job_runs || [];
    jobBody.innerHTML = jobs.map(j => {
      const cls = j.status === "SUCCESS" ? "pill-ok" : j.status === "FAILED" ? "pill-danger" : "pill-warn";
      return `
      <tr>
        <td>#${Number(j.id)}</td>
        <td><code>${escapeText(j.job_type)}</code></td>
        <td><span class="pill ${cls}">${escapeText(j.status)}</span></td>
        <td>${Number(j.attempts || 1)}</td>
        <td>${escapeText(j.started_at || "")}</td>
        <td>${escapeText(j.error_text || j.slot_name || "—")}</td>
      </tr>`;
    }).join("") || '<tr><td colspan="6">Chưa có lịch sử tác vụ nào.</td></tr>';
  }

  const comparison = m.research_comparison;
  const scores = comparison?.scores || [];
  el("benchmark-period").textContent = scores.length
    ? `${comparison.cohort} · ${dateVN(comparison.first)} – ${dateVN(comparison.last)} · ${comparison.tickers} mã. QLIKE và MAE càng thấp càng tốt.`
    : "Chưa có điểm trên cùng tập kiểm thử.";
  document.querySelector("#benchmark-table tbody").innerHTML = scores.map(r => {
    const isMain = Boolean(r.version && r.version === champ.version);
    const badge = isMain ? ' <span class="pill pill-ok">Mô hình chính</span>' : "";
    return `<tr class="${isMain ? "row-highlight" : ""}">
    <td>${r.version ? "<strong>" + escapeText(r.version) + "</strong> · " : ""}${escapeText(r.name)}${badge}</td>
    <td class="${isMain ? "text-pos" : ""}">${fmt(r.qlike, 6)}</td><td>${fmt(r.mae_pct, 4)}</td><td>${comparison.sessions}</td>
  </tr>`;
  }).join("");

  const p = m.plugins;
  const adf = m.research_evidence?.adf_arch_summary;
  const selectedGraph = m.research_evidence?.top_graph_configs?.[0];
  document.getElementById("plugins-panel").innerHTML = `
    <div class="plugin-card">
      <h4>Cảm xúc theo khía cạnh (ABSA)</h4>
      <p class="hint">Đang dùng: <strong>${escapeText(p.sentiment.active_provider)}</strong> &bull; Trạng thái: <span class="pill pill-ok">${escapeText(p.sentiment.status)}</span></p>
      <p class="micro-hint">${p.sentiment.status === "snapshot" ? "Đang dùng điểm PhoBERT đã công bố." : p.sentiment.phobert_ready ? "PhoBERT đang chấm tin mới (kèm cache đĩa)." : "Đang chấm tin bằng từ khóa."} Tensor nghiên cứu: ${p.sentiment.research_tensor_available ? "đã có" : "chưa có"}.</p>
    </div>
    <div class="plugin-card">
      <h4>Đồ thị lan truyền Diebold–Yilmaz</h4>
      <p class="hint">Mô hình đang dùng <strong>${escapeText(graphParams(m.forecast_graph))}</strong></p>
      ${selectedGraph?.n_runs ? `<p class="micro-hint">Nghiên cứu hai vòng chọn ${escapeText(graphParams(selectedGraph))} · QLIKE xác nhận ${fmt(selectedGraph.val_qlike, 6)} qua ${Number(selectedGraph.n_runs)} lượt.</p>` : ""}
      <p class="hint">Đang dùng: <strong>${escapeText(p.spillover_graph.active_provider)}</strong> &bull; Trạng thái: <span class="pill pill-ok">${escapeText(p.spillover_graph.status)}</span></p>
      ${
        adf
          ? `<p class="micro-hint">Bằng chứng kiểm định lịch sử (2020–2025): ${Number(adf.return_stationary_count)}/${Number(adf.total_series)} chuỗi dừng lợi suất (ADF p&lt;0.05), ${Number(adf.arch_effect_count)}/${Number(adf.total_series)} chuỗi có hiệu ứng cụm biến động ARCH.</p>`
          : ""
      }
    </div>
    <div class="plugin-card">
      <h4>Mô hình dự báo biến động</h4>
      <p class="hint">Đang dùng: <strong>${escapeText(p.forecaster.active_provider)}</strong> &bull; Trạng thái: <span class="pill pill-ok">${escapeText(p.forecaster.status)}</span></p>
      <p class="micro-hint">Giao diện tích hợp: <code>${escapeText(p.forecaster.interface)}</code></p>
    </div>
  `;

  const filter = el("audit-filter");
  filter.onchange = () => {
    const events = m.audit_events.filter(ev => !filter.value || ev.severity === filter.value);
    el("audit-table").tBodies[0].innerHTML = events
      .map((ev) => {
        const sevCls = ev.severity === "ERROR" ? "pill-danger" : ev.severity === "WARNING" ? "pill-warn" : "pill-ok";
        return `
        <tr>
          <td>${escapeText(ev.created_at)}</td>
          <td><code>${escapeText(ev.category)}</code></td>
          <td><span class="pill ${sevCls}">${escapeText(ev.severity)}</span></td>
          <td>${escapeText(ev.ticker || "—")}</td>
          <td>${escapeText(ev.trading_date || "—")}</td>
          <td>${escapeText(ev.message)}</td>
        </tr>`;
      })
      .join("") || '<tr><td colspan="6">Không có sự kiện phù hợp.</td></tr>';
  };
  filter.onchange();
}

function showSyncNotice(title, message, tone = "success") {
  const notice = document.createElement("div");
  notice.className = `sync-notice ${tone}`;
  const heading = document.createElement("strong");
  heading.textContent = title;
  notice.append(heading, message);
  document.getElementById("sync-notices").append(notice);
  setTimeout(() => notice.remove(), 5000);
}

function syncSummary(job, { market, news, state }) {
  const date = (iso) => iso.split("-").reverse().join("/");
  if (job === "pre_market") {
    const articles = news.new_articles ? `${news.new_articles} tin mới` : "Không có tin mới";
    if (state.forecast_status === "MISSED_PREMARKET") return `${articles}. Đã qua giờ chốt của phiên này.`;
    const label = state.forecast_status === "SEALED_PREMARKET" ? "Đã chốt" : "Tạm tính";
    return `${articles}. ${label} cho phiên ${date(state.next_trading_date)}.`;
  }
  if (job === "post_market") {
    const sessions = market.new_sessions ? `Đã thêm ${market.new_sessions} phiên` : "Không có phiên mới";
    return `${sessions}. Giá đóng cửa đến ${date(market.last_trading_date)}.`;
  }
  const added = [];
  if (market.new_sessions) added.push(`${market.new_sessions} phiên`);
  if (news.new_articles) added.push(`${news.new_articles} tin`);
  const summary = added.length ? `Đã bổ sung ${added.join(" và ")}.` : "Không có phiên hoặc tin mới.";
  return summary;
}

async function pollJobUntilDone(jobId) {
  for (let i = 0; i < 300; i++) {
    await new Promise(r => setTimeout(r, 2000));
    const job = await apiGet(`/api/v1/jobs/${jobId}`);
    if (job.status === "SUCCESS") return job.summary || {};
    if (job.status === "FAILED") throw new Error(job.error_text || "Tác vụ đồng bộ thất bại.");
  }
  throw new Error("Tác vụ đồng bộ quá thời gian chờ.");
}

function bindSyncButton(id, job, pendingLabel, body = {}) {
  const btn = document.getElementById(id);
  const label = btn.textContent;
  btn.addEventListener("click", async () => {
    const buttons = document.querySelectorAll("#sync-menu button");
    buttons.forEach(b => b.disabled = true);
    el("sync-label").textContent = "Đang tải…";
    btn.textContent = pendingLabel;
    try {
      const kickoff = await apiPost(`/api/v1/jobs/${job}?async_run=true`, body);
      const result = kickoff.status === "RUNNING" && kickoff.job_id
        ? await pollJobUntilDone(kickoff.job_id)
        : kickoff;
      try {
        const refreshed = await initAll();
        if (result.state?.status === "stale") {
          showSyncNotice("Giá chưa cập nhật đủ", result.state.freshness.message, "warning");
          return;
        }
        if (result.state?.status === "checkpoint_missing") {
          showSyncNotice("Đã đồng bộ dữ liệu", "Thiếu checkpoint nên chưa cập nhật dự báo.", "warning");
          return;
        }
        if (!refreshed) throw new Error("refresh");
      } catch (err) {
        console.error(err);
        showSyncNotice(`${label} đã hoàn tất`, "Chưa tải lại được dữ liệu. Hãy làm mới trang.", "warning");
        return;
      }
      showSyncNotice(`${label} đã hoàn tất`, syncSummary(job, result));
    } catch (err) {
      console.error(err);
      showSyncNotice(`${label} chưa hoàn tất`, err.message || "Không thể đồng bộ dữ liệu. Vui lòng thử lại.", "error");
    } finally {
      buttons.forEach(b => b.disabled = false);
      el("sync-label").textContent = "Đồng bộ";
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
    catch (err) {
      if (err.name === "AbortError" || !spilloverCache) return;
      select.value = spilloverCache.target_date;
      if (err.code === "snapshot_conflict") {
        showSyncNotice("Dữ liệu phiên đã thay đổi", err.message, "warning");
      } else {
        showSyncNotice("Chưa tải được phiên", "Đang giữ phiên trước.", "error");
      }
    } finally { select.disabled = false; }
  });
  el("focus-node").onchange = renderSpilloverGraph;
  document.getElementById("edge-limit").addEventListener("change", renderSpilloverGraph);
  document.getElementById("cross-sector-only").addEventListener("change", renderSpilloverGraph);

  const form = el("simulation"), note = el("simulation-note");
  function pending() {
    el("lbl-buf").textContent = pct(el("bt-buffer").value*100);
    el("lbl-alpha").textContent = fmt(el("bt-alpha").value);
    el("lbl-cap").textContent = Math.round(el("bt-cap").value*100)+"%";
    if (el("bt-vt-target") && el("bt-vt-enable")) {
      el("bt-vt-target").disabled = !el("bt-vt-enable").checked;
      el("lbl-vt").textContent = Math.round(el("bt-vt-target").value*100)+"%";
    }
    note.textContent = "Tham số đã thay đổi. Chạy mô phỏng để cập nhật kết quả.";
    note.classList.add("pending");
  }
  form.oninput = pending;
  form.onreset = () => queueMicrotask(pending);
  form.onsubmit = async e => {
    e.preventDefault();
    const btn = el("btn-run-backtest");
    btn.textContent = "Đang chạy…";
    for (const field of form.elements) field.disabled = true;
    try {
      await loadBacktestAndPaperTab();
      note.classList.remove("pending");
      note.textContent = "Đã cập nhật kết quả kiểm thử lịch sử.";
    } catch (err) {
      if (err.code === "snapshot_conflict") {
        showSyncNotice("Dữ liệu phiên đã thay đổi", err.message, "warning");
      } else {
        showSyncNotice("Chưa chạy được mô phỏng", "Kiểm tra tham số rồi thử lại.", "error");
      }
    } finally {
      for (const field of form.elements) field.disabled = false;
      btn.textContent = "Chạy mô phỏng";
    }
  };

  bindSyncButton("btn-catchup", "catchup", "Đang kéo bù dữ liệu...");
  bindSyncButton("btn-sync-pre", "pre_market", "Đang quét tin...", { max_news_pages: 1 });
  bindSyncButton("btn-sync-post", "post_market", "Đang đồng bộ giá...");
}

async function initAll() {
  loaded.clear();
  radarCache = null;
  stagedResponses.clear();
  activeSnapshotId = null;
  staleByShell = false;
  needsRender = false;
  return showPage(current);
}

function readerPaths(nextData) {
  if (!isFrameVisible()) return [];
  if (current === "tab-spillover") return ["/api/v1/spillover/network"];
  if (current === "tab-mlops") return ["/api/v1/monitoring/overview"];
  if (current === "tab-portfolio") return portfolioPaths();
  const rows = filteredRadarRows(nextData.forecasts);
  const row = rows.find(r => r.ticker === selected) || rows[0];
  return row ? ["/api/v1/radar/ticker/" + encodeURIComponent(row.ticker)] : [];
}

// Resolve the visible panel's requests first. A failed read leaves the previous DOM intact.
async function prepareReaderSnapshot(nextData) {
  const version = nextData.snapshot_id;
  // A tab switch or a filter edit can change the required data during a request.
  for (let attempt = 0; attempt < 3; attempt++) {
    const paths = readerPaths(nextData);
    const stillCurrent = () => JSON.stringify(paths) === JSON.stringify(readerPaths(nextData));
    try {
      if (paths.length && current !== "tab-radar") await chartsReady();
      const responses = await Promise.all(paths.map(async path => [
        withSnapshot(path, version), await apiGet(path, {prepare: version})
      ]));
      if (stillCurrent()) return () => applyReaderSnapshot(nextData, {visible:isFrameVisible(), responses});
    } catch (err) {
      if (err.code === "snapshot_conflict" || stillCurrent()) throw err;
    }
  }
  throw Object.assign(Error("Mục đang xem đã đổi. Hãy đồng bộ lại."), {code:"view_changed"});
}

async function applyReaderSnapshot(nextData, { visible = true, responses = [] } = {}) {
  syncInProgress = true;
  lastErrorCode = null;
  try {
    activeSnapshotId = nextData.snapshot_id || null;
    ++detailRequest;
    ++viewRequest;
    stagedResponses = new Map(responses);
    chartRenderers.clear();
    spilloverCache = null;
    radarCache = nextData;
    staleByShell = false;
    loaded.clear();
    renderUniverse(nextData.universe);
    setSession(nextData);
    if (!visible) {
      needsRender = true;
      return { ok: true, deferred: true };
    }
    needsRender = false;
    const ok = await showPage(current);
    const conflict = lastErrorCode === "snapshot_conflict";
    // An undefined result means navigation superseded this render.
    return { ok: ok !== false && !conflict, conflict };
  } finally {
    syncInProgress = false;
  }
}

// A separate scheduler can update the store while this tab stays open overnight.
let checkingSession = false;
async function checkLiveSession() {
  if (inReaderShell() || checkingSession || document.hidden || !radarCache || radarCache.research_mode) return;
  const previous = radarCache;
  checkingSession = true;
  try {
    const health = await apiGet("/api/v1/health", { useSnapshot: false });
    if (previous !== radarCache) return;
    if ((health.snapshot_id && activeSnapshotId && health.snapshot_id !== activeSnapshotId) ||
        health.last_closed_date !== previous.last_closed_date ||
        (health.universe_revision || null) !== (previous.universe?.revision || null) ||
        health.forecast_status !== previous.forecast_status ||
        health.news_sync?.checked_at !== previous.news_sync?.checked_at ||
        health.freshness?.expected_last_closed_date !== previous.freshness?.expected_last_closed_date) {
      await initAll();
    } else {
      setSession(health);
    }
  } catch {
    el("health-pill").className = "stale";
    el("health-pill").textContent = "Mất kết nối · dữ liệu đã tải";
  } finally {
    checkingSession = false;
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  setupTheme();
  setupTabs();
  bindEvents();
  try {
    const auth = await apiGet("/api/v1/auth/status", { useSnapshot: false });
    adminTokenRequired = Boolean(auth.admin_token_required);
  } catch {}
  if (inReaderShell()) {
    el("risk-filter").querySelector('[value="ELEVATED"]').textContent = risk.ELEVATED;
    try {
      const snap = await window.parent.__readerBridge.ensureSnapshot();
      window.__prepareReaderSnapshot = prepareReaderSnapshot;
      if (snap?.data) {
        const res = await applyReaderSnapshot(snap.data, { visible: isFrameVisible() });
        if (res?.conflict) {
          window.parent.__readerBridge.notifyConflict("Dữ liệu phiên đã thay đổi. Hãy đồng bộ lại hai tab.");
        }
      }
    } catch {
      window.__prepareReaderSnapshot = prepareReaderSnapshot;
      el("status").hidden = false;
      el("status").textContent = "Chưa tải được phiên chung. Nhấn Đồng bộ để thử lại.";
    }
    return;
  }
  await initAll();
  setInterval(checkLiveSession, 60000);
  document.addEventListener("visibilitychange", checkLiveSession);
});

// Du lieu F chi o trinh duyet, tach khoi luong dong bo Radar.
function setupRiskReport() {
  const get = id => document.getElementById("risk-" + id);
  const period = get("period"), cohort = get("cohort"), scenario = get("scenario"), control = get("control");
  const report = get("report"), file = get("file"), status = get("status");
  const scenarioNames = {
    main:"10 bps · Hằng ngày", free:"Miễn phí", fee5:"5 bps", fee20:"20 bps", fee30:"30 bps",
    weekly:"Hằng tuần", delay1:"Trễ một phiên", adv1pct:"1% thanh khoản", target10:"Mục tiêu 10%",
    target20:"Mục tiêu 20%", vndirect:"Giá VNDIRECT", settled:"T+2,5 · Lẻ · 100 triệu",
    lots100:"T+2,5 · Lô 100 · 100 triệu", lots1000:"T+2,5 · Lô 100 · 1 tỷ",
    frac1000:"T+2,5 · Lẻ · 1 tỷ", slip15:"T+2,5 · Lô 100 · Trượt 15 bps"
  };
  const labels = {preperiod:"Preperiod", study:"Study", forward:"126 phiên mới", ...scenarioNames};
  const number = (v, suffix = "") => Number.isFinite(v)
    ? v.toLocaleString("vi-VN", {minimumFractionDigits:3, maximumFractionDigits:3}) + suffix : "—";
  let rows = [];
  function choices(select, values, fallback) {
    const previous = select.value;
    const items = [...new Set(values)];
    select.replaceChildren(...items.map(v => new Option(labels[v] || v, v)));
    select.value = items.includes(previous) ? previous : items.includes(fallback) ? fallback : items[0];
  }
  function render() {
    const year = rows.filter(r => r.period === period.value);
    choices(cohort, year.map(r => r.cohort), "preperiod");
    const basket = year.filter(r => r.cohort === cohort.value);
    choices(scenario, basket.map(r => r.scenario), "main");
    const selected = basket.filter(r => r.scenario === scenario.value);
    choices(control, selected.map(r => r.strategy), "P1");
    const ref = selected.find(r => r.strategy === control.value);
    const settled = ["settled","lots100","lots1000","frac1000","slip15"].includes(scenario.value);
    get("context").textContent = (period.value === "forward" ? "126 phiên mới · Cần xác minh biên nhận" :
      "Hồi cứu · " + ref.sessions + " phiên") + (ref.capital === 1e9 ? " · Vốn 1 tỷ đồng" : " · Vốn 100 triệu đồng") +
      " · Chênh lệch lợi nhuận so với " +
      ref.strategy + (settled ? " · Mô phỏng T+2,5. Tiền và cổ phiếu dùng lại từ mở cửa T+3. Phí gồm trượt giá."
        : " · Mô phỏng thanh toán ngay.");
    get("rows").replaceChildren(...selected.map(r => {
      const tr = document.createElement("tr");
      if (r === ref) tr.className = "risk-selected";
      for (const value of [r.strategy, number(r.end_nav / 1e6), number(r.net_pct,"%"),
        number(r.net_pct - ref.net_pct), number(r.vol_pct,"%"), number(r.max_dd_pct,"%"),
        number(r.sharpe), r.fee_vnd == null ? "—" : number(r.fee_vnd / 1e6), number(r.mean_cash_pct,"%")]) {
        tr.insertCell().textContent = value;
      }
      return tr;
    }));
  }
  for (const input of [period,cohort,scenario,control]) input.onchange = render;
  get("open").onclick = () => file.click();
  file.onchange = async () => {
    const source = file.files[0];
    if (!source) return;
    report.hidden = true;
    file.value = "";
    try {
      if (source.size > 5000000) throw Error();
      const data = JSON.parse(await source.text());
      if (!["vie-risk-1","vie-final-1"].includes(data.schema) || data.decision?.simulated === true || !Array.isArray(data.rows) || !data.rows.length ||
          data.rows.length > 3000 || !data.rows.every(r =>
            ["2025","2026","forward"].includes(r.period) && ["study","preperiod"].includes(r.cohort) &&
            Object.hasOwn(scenarioNames,r.scenario) && typeof r.strategy === "string" &&
            ["net_pct","vol_pct","max_dd_pct","end_nav","sessions"].every(k => Number.isFinite(r[k])))) throw Error();
      rows = data.rows;
      choices(period, rows.map(r => r.period), "2026");
      render();
      status.textContent = (data.schema === "vie-final-1" ? "G1–G4 · P6_COST dùng VT mới. P5 là đối chứng đếm tin. " : "F1–F4 · ") + (data.decision?.forward === "SCORED_126_VERIFY_RECEIPTS"
        ? "Đã có chuỗi 126 phiên cần kiểm tra." : data.decision?.forward === "REJECTED_FORWARD_INPUT"
        ? "Nhật ký bị từ chối. Xem forward_error.txt." : "Chưa đủ 126 phiên tương lai.") +
        (data.decision?.mv_convergence_warning ? " Kiểm tra sai số tối ưu trong optimization.csv." : "");
      report.hidden = false;
    } catch {
      status.textContent = "Không đọc được báo cáo. Hãy mở dashboard.json đã giải nén từ ZIP kết quả F hoặc G.";
    }
  };
}
document.addEventListener("DOMContentLoaded", setupRiskReport);

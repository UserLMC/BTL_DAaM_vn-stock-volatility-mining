"use strict";
const $ = id => document.getElementById(id);
const pct = v => Number.isFinite(v) ? v.toFixed(2).replace(".",",")+"%" : "—";
const date = d => d?.split("-").reverse().join("/") || "—";
const level = {LOW:"Thấp",NORMAL:"Bình thường",ELEVATED:"Khá cao",HIGH:"Cao"};
const statusText = {PROVISIONAL:"Ước tính sơ bộ", SEALED_PREMARKET:"Đã chốt trước phiên", STALE:"Giá chưa cập nhật", MISSED_PREMARKET:"Chưa chốt trước phiên"};
const node = (tag,text,cls) => {
  const e=document.createElement(tag);
  if (text != null) e.textContent=text;
  if (cls) e.className=cls;
  return e;
};
const panels=["brief","analysis"];
const frame=$("analysis-view");
let data, snapshotId=null, desc=true, selected=null, activeTab, noticeTimer, lastNotice="";
let syncing=false, syncPromise=null, hasUpdate=false, barTimer=null, checkingHealth=false;

function showNotice(text,blocking=false){
  const box=$("notice");
  if(!blocking&&text===lastNotice)return;
  clearTimeout(noticeTimer);
  lastNotice=blocking?null:text;
  box.textContent=text;
  box.hidden=!text;
  if(text&&!blocking)noticeTimer=setTimeout(()=>{box.hidden=true},5000);
}
function showSyncBar(text,{tone="good",action=false,sticky=false}={}){
  clearTimeout(barTimer);
  const bar=$("sync-bar");
  if(!text){
    bar.hidden=true;
    return;
  }
  bar.className="sync-bar"+(tone==="warn"?" warn":tone==="error"?" error":"");
  $("sync-bar-text").textContent=text;
  $("sync-bar-action").hidden=!action;
  $("sync-bar-close").hidden=action;
  bar.hidden=false;
  if(!sticky&&!action)barTimer=setTimeout(()=>{bar.hidden=true},5000);
}
function setUpdateFlag(stale,message){
  hasUpdate=Boolean(stale);
  $("sync-all").classList.toggle("has-update",hasUpdate);
  if(hasUpdate){
    showSyncBar(message||"Dữ liệu phiên đã thay đổi. Nhấn Đồng bộ để cập nhật đồng nhất cả hai tab.",{tone:"warn",action:true,sticky:true});
    try{frame.contentWindow?.dispatchEvent(new Event("reader-stale"))}catch{}
  }
}
async function fetchJson(url){
  const r=await fetch(url,{cache:"no-store",signal:AbortSignal.timeout(30000)});
  if(r.status===409){
    const err=await r.json().catch(()=>({}));
    throw Object.assign(Error(err.detail||"Dữ liệu phiên đã thay đổi. Hãy đồng bộ lại hai tab."),{code:"snapshot_conflict",status:409});
  }
  if(r.status===503){
    const err=await r.json().catch(()=>({}));
    throw Object.assign(Error(err.detail||"Chưa có mô hình dự báo sẵn sàng."),{code:err.code||"service_unavailable",status:503});
  }
  if(!r.ok) throw Error("Không tải được dữ liệu phiên này. Hãy thử đồng bộ lại.");
  return r.json();
}
function get(path,useSnapshot=false){
  const url=new URL("/api/v1/radar/"+path,location.origin);
  if(useSnapshot&&snapshotId)url.searchParams.set("snapshot",snapshotId);
  return fetchJson(url.pathname+url.search);
}
function plot(series,mini=false) {
  const ns="http://www.w3.org/2000/svg", svg=document.createElementNS(ns,"svg");
  const width=mini?110:500, height=mini?32:156;
  const values=series.flat().filter(Number.isFinite);
  const max=Math.max(...values,.01), min=mini?Math.min(...values):0;
  svg.setAttribute("viewBox","0 0 "+width+" "+height);
  svg.setAttribute("aria-label",mini?"Mức biến động thực tế 20 phiên":"Biến động thực tế và dự báo tính lại");
  if (mini) svg.classList.add("spark");
  series.forEach((s,index)=>{
    const path=document.createElementNS(ns,"path");
    let d="", start=true;
    s.forEach((v,i)=>{
      if(!Number.isFinite(v)){start=true;return}
      d+=(start?"M":"L")+(2+i*(width-4)/Math.max(1,s.length-1))+" "+(height-3-(height-6)*(v-min)/Math.max(.001,max-min));
      start=false;
    });
    path.setAttribute("d",d);
    path.setAttribute("fill","none");
    path.setAttribute("stroke",index?"var(--estimate)":"var(--actual)");
    path.setAttribute("stroke-width",mini?"1.55":"2");
    if(index) path.setAttribute("stroke-dasharray","5 3");
    svg.append(path);
  });
  return svg;
}
function render() {
  if(!data) return;
  const q=$("search").value.trim().toUpperCase();
  const rows=data.forecasts.filter(r=>r.ticker.includes(q)&&(!$("industry").value||r.sector===$("industry").value))
    .sort((a,b)=>(desc?1:-1)*(b.pred_daily_vol_pct-a.pred_daily_vol_pct));
  $("rows").replaceChildren();
  $("empty").hidden=!!rows.length;
  $("total").textContent=rows.length+" / "+data.forecasts.length;
  for(const r of rows) {
    const tr=$("rows").insertRow(), btn=node("button",r.ticker,"plain");
    tr.onclick=()=>detail(r);
    tr.insertCell().append(btn,node("span",r.sector,"sub"));
    tr.insertCell().append(node("strong",pct(r.pred_daily_vol_pct)));
    const average=tr.insertCell();average.className="wide";average.textContent=pct(r.ma20_vol_pct);
    const cell=tr.insertCell();cell.className="wide";cell.append(plot([r.trend],true));
    tr.insertCell().append(node("span",level[r.risk_regime]||r.risk_regime,"badge "+r.risk_regime));
    tr.insertCell().textContent="›";
  }
}
let detailRequest=0;
async function detail(r,prepared=null) {
  const request=++detailRequest;
  const version=snapshotId;
  selected=r.ticker;
  $("symbol").textContent=r.ticker+" · "+r.sector;
  const box=$("detail");
  box.replaceChildren(node("p","Đang tải dữ liệu…"));
  if(!$("stock").open) $("stock").showModal();
  try {
    const d=prepared||await get("ticker/"+encodeURIComponent(r.ticker)+"?lookback=60",true);
    if(request!==detailRequest||version!==snapshotId||selected!==r.ticker) return;
    const peak=Math.max(...d.realized_daily_vol_pct.filter(Number.isFinite),...d.st_gat_pred_daily_vol_pct.filter(Number.isFinite),0);
    box.replaceChildren(node("h2",pct(r.pred_daily_vol_pct)+" · "+date(data.target_date)),
      node("p","Khoảng ước tính 80% từ "+pct(r.pred_low_daily_vol_pct)+" đến "+pct(r.pred_high_daily_vol_pct)),
      node("p",d.exchange+" · Phiên gần nhất "+pct(r.last_realized_vol_pct)+" · Trung bình 20 phiên "+pct(r.ma20_vol_pct)),
      node("h3","Biến động 60 phiên gần nhất"),
      node("p","Nét liền xanh lục là thực tế. Nét đứt xanh lam là dự báo tính lại."),
      plot([d.realized_daily_vol_pct,d.st_gat_pred_daily_vol_pct]),
      node("p",date(d.dates[0])+" — "+date(d.dates.at(-1))+" · Đỉnh biểu đồ "+pct(peak)),
      node("h3","Tin liên quan"));
    for(const a of d.recent_news.slice(0,5)) {
      const link=node("a",a.title);
      try {const url=new URL(a.url);if(url.protocol==="https:"){link.href=url.href;link.target="_blank";link.rel="noopener noreferrer"}}catch{}
      box.append(node("p",a.source+" · "+date(a.trading_date)),link);
    }
    if(!d.recent_news.length) box.append(node("p","Chưa có tin liên quan."));
  } catch(e) {
    if(request!==detailRequest||version!==snapshotId||selected!==r.ticker)return;
    if(e.code==="snapshot_conflict"){
      setUpdateFlag(true,e.message);
      const btn=node("button","Đồng bộ hai tab","primary");
      btn.onclick=()=>syncAll(true).catch(()=>{});
      box.replaceChildren(node("p",e.message),btn);
    }else{
      box.textContent=e.message;
    }
  }
}
function display() {
  const list=data.forecasts;
  const sectors=[...new Set(list.map(m=>m.sector))].sort();
  $("date").textContent=date(data.target_date);
  $("when").textContent=(statusText[data.forecast_status]||"Dự báo trước phiên")+" · Giá đóng cửa ngày "+date(data.last_closed_date);
  const warnings=[];
  if(data.freshness?.is_stale) warnings.push("Dữ liệu giá chưa đến phiên gần nhất.");
  const errors=Object.keys(data.news_sync?.errors_by_source||{});
  const partial=errors.length>0||["unknown","unverified","partial"].includes(data.news_sync?.status);
  if(partial)warnings.push("Một số tin mới có thể chưa được cập nhật.");
  if(list.length<30) warnings.push("Chỉ có "+list.length+"/30 mã đủ dữ liệu dự báo.");
  showNotice(warnings.join(" "),!list.length);
  const avg=a=>a.length?a.reduce((n,r)=>n+r.pred_daily_vol_pct,0)/a.length:null;
  const k=data.kpis;
  $("summary").replaceChildren();
  for (const [title,value,hint] of [
    ["Biến động trung bình",pct(avg(list)),"Ước tính mức dao động trong phiên, không dự báo giá tăng hay giảm."],
    ["Cao hơn trung bình",list.filter(x=>x.pred_daily_vol_pct>x.ma20_vol_pct).length+" / "+list.length+" mã","So với 20 phiên của từng mã"],
    ["Biến động cao",k.high_risk_tickers+" mã",k.elevated_risk_tickers+" mã ở mức khá cao"],
    ["Có tin mới",k.fresh_news_tickers+" mã",partial?"Tin có thể chưa đầy đủ":"Đã ghi nhận trước phiên"]]) {
    const card=node("article");card.append(node("p",title),node("strong",value),node("p",hint));$("summary").append(card);
  }
  const previous=$("industry").value;
  $("industry").replaceChildren(new Option("Tất cả ngành",""));
  const groups=sectors.map(s=>[s,avg(list.filter(x=>x.sector===s))]).sort((a,b)=>b[1]-a[1]);
  $("groups").replaceChildren();
  for(const [s,n] of groups) {
    $("industry").add(new Option(s,s));
    const btn=node("button"),bar=node("i"),fill=node("span");
    fill.style.width=(100*n/(groups[0][1]||1))+"%";bar.append(fill);
    btn.append(node("b",pct(n)),s,bar);
    btn.onclick=()=>{$("industry").value=s; $("search").value="";render();$("industry").focus()};
    $("groups").append(btn);
  }
  if(sectors.includes(previous)) $("industry").value=previous;
  render();
}
function refreshReport(before,after){
  const previous=new Map(before.forecasts.map(r=>[r.ticker,r]));
  const current=new Set(after.forecasts.map(r=>r.ticker));
  const entered=after.forecasts.filter(r=>!previous.has(r.ticker)).length;
  const left=before.forecasts.filter(r=>!current.has(r.ticker)).length;
  const revised=after.forecasts.filter(r=>previous.has(r.ticker)&&previous.get(r.ticker).pred_daily_vol_pct!==r.pred_daily_vol_pct).length;
  const changes=[];
  if(before.target_date!==after.target_date)changes.push("phiên "+date(after.target_date));
  if(before.last_closed_date!==after.last_closed_date)changes.push("giá đến "+date(after.last_closed_date));
  if(before.forecast_status!==after.forecast_status)changes.push(statusText[after.forecast_status]||after.forecast_status);
  if(before.universe?.pool_version!==after.universe?.pool_version)changes.push("đã cập nhật rổ theo dõi");
  if(entered)changes.push("thêm "+entered+" mã");
  if(left)changes.push(left+" mã rời rổ");
  if(revised)changes.push(revised+" dự báo thay đổi");
  if(JSON.stringify(before.recent_news)!==JSON.stringify(after.recent_news))changes.push("tin liên quan đã cập nhật");
  if(!changes.length&&before.snapshot_id&&after.snapshot_id&&before.snapshot_id!==after.snapshot_id)changes.push("dữ liệu phiên đã cập nhật");
  return changes.length?"Đã đồng bộ hai tab · "+changes.join(" · "):"Đã đồng bộ hai tab. Rổ và dự báo "+current.size+" mã không đổi.";
}
async function prepareUpdate(){
  for(let attempt=0;attempt<2;attempt++){
    try{
      const next=await get("latest");
      if(!next.universe||!next.snapshot_id||!Array.isArray(next.forecasts)||!next.kpis||!next.target_date)
        throw Error("Chưa có bản tin đầy đủ cho phiên này.");
      const ticker=$("stock").open?selected:null;
      const match=ticker&&next.forecasts.find(r=>r.ticker===ticker);
      const [commit,detailData]=await Promise.all([
        frame.contentWindow?.__prepareReaderSnapshot?.(next),
        match&&fetchJson("/api/v1/radar/ticker/"+encodeURIComponent(ticker)+"?lookback=60&snapshot="+encodeURIComponent(next.snapshot_id))
      ]);
      return {next,commit,detailData,ticker};
    }catch(e){
      if(e.code!=="snapshot_conflict"||attempt)throw e;
    }
  }
}
function setSyncUi(busy){
  const btn=$("sync-all");
  btn.disabled=busy;
  btn.classList.toggle("syncing",busy);
  btn.setAttribute("aria-busy",String(busy));
  btn.setAttribute("aria-label",busy?"Đang đồng bộ…":"Đồng bộ");
  $("sync-bar-action").disabled=busy;
}
function syncAll(manual=false){
  if(syncPromise)return syncPromise;
  syncing=true;
  showSyncBar("");
  setSyncUi(true);
  const run=(async()=>{
    const before=data;
    try{
      const {next,commit,detailData,ticker}=await prepareUpdate();
      data=next;
      snapshotId=next.snapshot_id;
      setUpdateFlag(false);
      const deep=commit?.();
      display();
      if(selected&&$("stock").open){
        const match=data.forecasts.find(r=>r.ticker===selected);
        if(match)detail(match,ticker===selected?detailData:null);
        else $("stock").close();
      }
      const deepResult=await deep;
      if(deepResult&&deepResult.ok===false){
        setUpdateFlag(Boolean(deepResult.conflict));
        showSyncBar(deepResult.conflict?"Dữ liệu phiên vừa thay đổi trong lúc đồng bộ. Hãy nhấn Đồng bộ lại.":"Đã cập nhật Bản tin nhưng Phân tích sâu chưa tải xong. Hãy thử đồng bộ lại.",{tone:"warn",action:true,sticky:true});
      }else if(manual){
        showSyncBar(before?refreshReport(before,next):"Đã đồng bộ cả hai tab.",{tone:"good"});
      }else{
        showSyncBar("");
      }
      return {data,snapshotId};
    }catch(e){
      const message=e.code==="snapshot_conflict"?"Dữ liệu vừa thay đổi. Hãy đồng bộ lại.":
        e.code==="view_changed"?e.message:"Chưa thể đồng bộ cả hai tab.";
      if(e.code==="snapshot_conflict")setUpdateFlag(true,message);
      showSyncBar(message+(data?" Đang giữ phiên đã tải trước đó.":""),{tone:"error",action:!data||hasUpdate});
      if(!data)showNotice(message,true);
      throw e;
    }finally{
      syncing=false;
      syncPromise=null;
      setSyncUi(false);
    }
  })();
  syncPromise=run;
  return run;
}
async function checkForUpdate(){
  if(checkingHealth||syncing||document.hidden||!snapshotId)return;
  const checked=snapshotId;
  checkingHealth=true;
  try{
    const health=await fetchJson("/api/v1/health");
    if(!syncing&&checked===snapshotId&&health.snapshot_id&&health.snapshot_id!==snapshotId){
      setUpdateFlag(true,"Đã có dữ liệu phiên mới trên máy chủ. Nhấn Đồng bộ để cập nhật đồng nhất cả hai tab.");
    }
  }catch{
    // Không làm gián đoạn phiên đang xem khi kiểm tra nền lỗi mạng.
  }finally{
    checkingHealth=false;
  }
}

window.__readerBridge={
  statusText,
  getSnapshot:()=>({data,snapshotId,hasUpdate}),
  ensureSnapshot:async()=>{
    if(syncPromise)return syncPromise;
    if(data)return {data,snapshotId};
    return syncAll(false);
  },
  isAnalysisVisible:()=>activeTab==="analysis",
  notifyConflict:msg=>setUpdateFlag(true,msg),
  requestSync:()=>syncAll(true).catch(()=>{})
};

$("close").onclick=()=>$("stock").close();
$("stock").onclose=()=>{selected=null};
$("search").oninput=$("industry").onchange=render;
$("sort").onclick=()=>{
  desc=!desc;
  $("sort").parentElement.setAttribute("aria-sort",desc?"descending":"ascending");
  render();
};
$("sync-all").onclick=()=>{syncAll(true).catch(()=>{})};
$("sync-bar-action").onclick=()=>{syncAll(true).catch(()=>{})};
$("sync-bar-close").onclick=()=>{showSyncBar("")};

// Keep both views mounted on one shared snapshot.
function chooseTab(id,writeHistory=false){
  if(activeTab===id)return;
  activeTab=id;
  for(const name of panels){
    const tab=$(name+"-tab");
    tab.setAttribute("aria-selected",String(name===id));
    tab.tabIndex=name===id?0:-1;
    $(name).hidden=name!==id;
  }
  const deep=id==="analysis";
  if(writeHistory)history.pushState(null,"",deep?"/details":"/");
  document.title="VieVolatility · "+(deep?"Phân tích sâu":"Bản tin biến động");
  if(deep){
    if(frame.getAttribute("src")==="about:blank")frame.src="/static/index.html?panel=analysis";
    else requestAnimationFrame(()=>frame.contentWindow?.dispatchEvent(new Event("reader-visible")));
  }
}
for(const name of panels){
  const tab=$(name+"-tab");
  tab.onclick=()=>chooseTab(name,true);
  tab.onkeydown=e=>{
    if(!["ArrowRight","ArrowLeft","Home","End"].includes(e.key))return;
    e.preventDefault();
    const next=e.key==="Home"?"brief":e.key==="End"?"analysis":panels.find(p=>p!==name);
    chooseTab(next,true);
    $(next+"-tab").focus();
  };
}
const restoreTab=()=>chooseTab(location.pathname==="/details"?"analysis":"brief");
window.addEventListener("popstate",restoreTab);
syncAll(false).catch(()=>{});
restoreTab();
setInterval(checkForUpdate,60000);
document.addEventListener("visibilitychange",checkForUpdate);

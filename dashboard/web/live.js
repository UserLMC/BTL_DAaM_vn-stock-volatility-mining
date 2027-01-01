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
let data, desc=true, selected=null, noticeTimer, lastNotice="";
function showNotice(text,blocking=false){
  const box=$("notice");
  if(!blocking&&text===lastNotice)return;
  clearTimeout(noticeTimer);
  lastNotice=blocking?null:text;
  box.textContent=text;
  box.hidden=!text;
  if(text&&!blocking)noticeTimer=setTimeout(()=>{box.hidden=true},5000);
}
async function get(path) {
  const r=await fetch("/api/v1/radar/"+path,{cache:"no-store"});
  if (!r.ok) throw Error("Không tải được dữ liệu phiên này. Hãy thử làm mới.");
  return r.json();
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
    tr.insertCell().append(node("span",level[r.risk_regime],"badge "+r.risk_regime));
    tr.insertCell().textContent="›";
  }
}
async function detail(r) {
  selected=r.ticker;
  $("symbol").textContent=r.ticker+" · "+r.sector;
  const box=$("detail");
  box.replaceChildren(node("p","Đang tải dữ liệu…"));
  if(!$("stock").open) $("stock").showModal();
  try {
    const d=await get("ticker/"+encodeURIComponent(r.ticker)+"?lookback=60");
    if(selected!==r.ticker) return;
    box.replaceChildren(node("h2",pct(d.next_pred_daily_vol_pct)+" · "+date(d.next_trading_date)),
      node("p","Khoảng ước tính 80% từ "+pct(d.next_pred_low_pct)+" đến "+pct(d.next_pred_high_pct)),
      node("p",d.exchange+" · Phiên gần nhất "+pct(r.last_realized_vol_pct)+" · Trung bình 20 phiên "+pct(r.ma20_vol_pct)),
      node("h3","Biến động 60 phiên gần nhất"),
      node("p","Nét liền xanh lục là thực tế. Nét đứt xanh lam là dự báo tính lại."),
      plot([d.realized_daily_vol_pct,d.st_gat_pred_daily_vol_pct]),
      node("p",date(d.dates[0])+" — "+date(d.dates.at(-1))+" · Đỉnh biểu đồ "+pct(Math.max(...d.realized_daily_vol_pct,...d.st_gat_pred_daily_vol_pct))),
      node("h3","Tin liên quan"));
    for(const a of d.recent_news.slice(0,5)) {
      const link=node("a",a.title);
      try {const url=new URL(a.url);if(url.protocol==="https:"){link.href=url.href;link.target="_blank";link.rel="noopener noreferrer"}}catch{}
      box.append(node("p",a.source+" · "+date(a.trading_date)),link);
    }
    if(!d.recent_news.length) box.append(node("p","Chưa có tin liên quan."));
  } catch(e) {box.textContent=e.message}
}
function display() {
  const list=data.forecasts;
  const sectors=[...new Set(list.map(m=>m.sector))].sort();
  $("date").textContent=date(data.target_date);
  $("when").textContent=(statusText[data.forecast_status]||"Dự báo trước phiên")+" · Giá đóng cửa ngày "+date(data.last_closed_date);
  const warnings=[];
  if(data.freshness.is_stale) warnings.push("Dữ liệu giá chưa đến phiên gần nhất.");
  const errors=Object.keys(data.news_sync.errors_by_source||{});
  const partial=errors.length>0||["unknown","unverified","partial"].includes(data.news_sync.status);
  if(partial)warnings.push("Một số tin mới có thể chưa được cập nhật.");
  if(list.length<30) warnings.push("Chỉ có "+list.length+"/30 mã đủ dữ liệu dự báo.");
  showNotice(warnings.join(" "),!list.length);
  const avg=a=>a.length?a.reduce((n,r)=>n+r.pred_daily_vol_pct,0)/a.length:null;
  const k=data.kpis;
  $("summary").replaceChildren();
  for (const [title,value,hint] of [
    ["Biến động trung bình",pct(avg(list)),"Ước tính trong một phiên"],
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
  if(before.forecast_status!==after.forecast_status)changes.push(statusText[after.forecast_status]||after.forecast_status);
  if(entered)changes.push("thêm "+entered+" mã");
  if(left)changes.push(left+" mã rời rổ");
  if(revised)changes.push(revised+" dự báo thay đổi");
  if(JSON.stringify(before.recent_news)!==JSON.stringify(after.recent_news))changes.push("tin liên quan đã cập nhật");
  return changes.length?"Đã làm mới · "+changes.join(" · "):"Đã làm mới. Rổ và dự báo "+current.size+" mã không đổi.";
}
async function refresh(manual=false){
  if($("reload").disabled)return;
  $("reload").disabled=true;
  try{
    const next=await get("latest");
    if(!next.universe)throw Error("Chưa có bản tin cho phiên này.");
    const before=data;
    data=next;display();
    if(manual&&data.forecasts.length){
      const warnings=lastNotice;
      lastNotice=null;
      showNotice((before?refreshReport(before,next):"Đã tải bản tin.")+(warnings?" "+warnings:""));
      lastNotice=warnings;
    }
  }catch(e){showNotice(e.message+(data?" Đang hiển thị dữ liệu đã tải.":""),true)}
  finally{$("reload").disabled=false}
}
$("close").onclick=()=>$("stock").close();
$("stock").onclose=()=>{selected=null};
$("search").oninput=$("industry").onchange=render;
$("sort").onclick=()=>{desc=!desc;$("sort").textContent="Dự báo "+(desc?"↓":"↑");render()};
$("reload").onclick=()=>refresh(true);
// Keep both views mounted. The detailed charts load only on the first visit.
const panels=["brief","analysis"];
const frame=$("analysis-view");
let activeTab;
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
    else requestAnimationFrame(()=>frame.contentWindow.dispatchEvent(new Event("reader-visible")));
  }else refresh();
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
restoreTab();
setInterval(()=>{if(activeTab==="brief"&&!document.hidden&&!selected)refresh()},60000);

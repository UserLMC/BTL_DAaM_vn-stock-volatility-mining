"use strict";
const $=id=>document.getElementById(id);
const words={CORE:"Core",SATELLITE:"Satellite",RESERVE:"Dự phòng",REMOVE:"Loại khỏi rổ",PAUSE:"Tạm dừng",RESTORE:"Khôi phục xét chọn",ACTIVE:"Đủ điều kiện",WATCHLIST:"Theo dõi",DATA_GAP:"Thiếu giá",UNAVAILABLE:"Mất dữ liệu",REMOVED:"Đã hủy niêm yết",SUSPENDED:"Đình chỉ",EXCLUDED:"Đã loại",CURRENT:"Đang dùng",NEW:"Chưa kiểm tra",PROPOSED:"Đề xuất",REVIEW:"Cần xét ngành",WAIT:"Thiếu lịch sử / hoạt động",SOURCE_ERROR:"Lỗi nguồn",SUCCESS:"Thành công",FAILED:"Thất bại",RUNNING:"Đang chạy",PREPARING:"Đang chuẩn bị",TRAINING:"Đang huấn luyện",EVALUATING:"Đang hồi cứu",READY:"Chờ phê duyệt"};
const vn=x=>words[x]||x;
const day=x=>x.split("-").reverse().join("/");
const time=x=>new Date(x).toLocaleString("vi-VN",{timeZone:"Asia/Ho_Chi_Minh"});
const pct=n=>(100*n).toFixed(1).replace(".",",")+"%";
const make=(tag,text)=>{const e=document.createElement(tag);e.textContent=text;return e};
function button(text,fn){const b=make("button",text);b.onclick=fn;return b}
function row(id,...values){
  const r=$(id).insertRow();
  for(const value of values)r.insertCell().append(value??"—");
  return r;
}
const timers=new WeakMap();
function message(box,msg,blocking=false){
  clearTimeout(timers.get(box));
  box.textContent=msg;
  box.hidden=!msg;
  if(msg&&!blocking)timers.set(box,setTimeout(()=>{box.hidden=true;box.textContent=""},5000));
}
function note(msg,good=false,blocking=false){
  message($("admin-notice"),msg,blocking);
  $("admin-notice").classList.toggle("good",good);
}
let key="",state,sectors,page=0,selection={},editing,checking=false,busy=false;
async function request(path,body){
  let resp;
  try{
    resp=await fetch("/api/v1/"+path,{method:body?"POST":"GET",headers:{"X-Radar-Token":key,"Content-Type":"application/json"},cache:"no-store",body:body?JSON.stringify(body):undefined});
  }catch{
    throw Object.assign(Error("Mất kết nối máy chủ. Hãy kiểm tra API rồi thử lại."),{blocking:true});
  }
  const data=await resp.json().catch(()=>null);
  if(resp.status===401)throw Error("Mật khẩu quản lý chưa đúng.");
  if(!resp.ok||!data)throw Object.assign(Error(data?.detail && typeof data.detail==="string"?data.detail:"Không thể hoàn tất yêu cầu. Hãy thử lại."),{blocking:path==="admin/state"&&resp.status>=500});
  return data;
}
const admin=(path,body)=>request("admin/"+path,body);
const run=async f=>{try{await f()}catch(e){note(e.message,false,e.blocking)}};
function chooseTab(tab){
  for(const b of document.querySelectorAll("[data-tab]")){
    b.setAttribute("aria-selected",String(b.dataset.tab===tab));
    $(b.dataset.tab).hidden=b.dataset.tab!==tab;
  }
  const manual=$("manual");
  if(tab==="manual"&&!manual.dataset.loaded)run(async()=>{
    manual.textContent="Đang tải hướng dẫn…";
    try{
      const guide=await admin("guide");
      // Only the fixed, packaged HTML document is served by this protected endpoint.
      manual.innerHTML=guide.html;
      manual.dataset.loaded="true";
    }catch(error){
      manual.textContent="Chọn lại Hướng dẫn quản lý để thử lại.";
      throw error;
    }
  });
}
for(const b of document.querySelectorAll("[data-tab]"))b.onclick=()=>chooseTab(b.dataset.tab);
function renderMembers(){
  $("members").replaceChildren();
  const q=$("find").value.trim().toUpperCase(),s=$("sector").value,f=$("filter").value;
  for(const [tk,m] of Object.entries(state.universe.members).sort(([a],[b])=>a.localeCompare(b))){
    const off=state.excluded.includes(tk);
    if(!tk.includes(q)||(s&&m.sector!==s)||(f&&(f==="EXCLUDED"?!off:m.role!==f)))continue;
    const last=state.edits.find(e=>e.ticker===tk);
    const label=off?(last?.action==="PAUSE"?"Tạm dừng":"Đã loại"):vn(m.status);
    row("members",make("strong",tk),m.sector,vn(m.role),pct(m.coverage),pct(m.activity),label+(last?.effective>state.universe.target_date?" (chờ)":""),
      button(off?"Khôi phục":"Chỉnh sửa",()=>openEdit(tk,m,off)));
  }
  if(!$("members").rows.length)row("members","Không có mã phù hợp.").cells[0].colSpan=7;
}
function openEdit(tk,m,off){
  editing={ticker:tk,revision:state.universe.revision,target:state.universe.target_date,edit_id:state.edit_id};
  $("edit-title").textContent=tk+" · "+m.sector;
  $("edit-description").textContent="Hiệu lực từ "+day(state.effective)+". "+(off?"Mã sẽ được xét lại theo chất lượng dữ liệu và trạng thái chính thức.":"Mã bị loại sẽ ngừng tham gia rổ cho đến khi khôi phục. Dữ liệu lịch sử được giữ nguyên.");
  $("action").replaceChildren(...(off?["RESTORE"]:["PAUSE","REMOVE"]).map(v=>new Option(vn(v),v)));
  $("replace-label").hidden=off||m.role==="RESERVE";
  $("replacement").replaceChildren(new Option("Tự chọn theo thứ hạng",""));
  for(const [n,v] of Object.entries(state.universe.members)){
    if(v.sector===m.sector&&v.role==="RESERVE"&&v.status==="ACTIVE"&&!state.excluded.includes(n))
      $("replacement").add(new Option(n,n));
  }
  $("reason").value="";message($("edit-error"),"");
  $("editor").showModal();
}
$("cancel").onclick=()=>$("editor").close();
$("change").onsubmit=async e=>{
  e.preventDefault();$("apply").disabled=true;
  try{
    const r=await admin("edits",{...editing,action:$("action").value,replacement:$("replacement").value||null,reason:$("reason").value});
    $("editor").close();await reload();
    note("Đã ghi thay đổi cho "+editing.ticker+" từ phiên "+day(r.effective)+".",true);
  }catch(err){message($("edit-error"),err.message,err.blocking)}
  finally{$("apply").disabled=false}
};
function renderSelected(){
  $("chosen").replaceChildren();
  for(const [tk,sector] of Object.entries(selection)){
    $("chosen").append(button(tk+" · "+sector+" ×",()=>{delete selection[tk];renderMarket()}));
  }
  const size=Object.keys(state.universe.members).length, count=Object.keys(selection).length;
  $("impact").textContent="Đã chọn "+count+"/18 mã mới. Tập ứng viên dự kiến từ "+size+" lên "+(size+count)+" mã. Rổ dự báo vẫn tối đa 30 mã.";
  $("build").disabled=busy||checking||(!count&&!Object.keys(state.scan.exchange_changes||{}).length);
  $("recommended").disabled=busy||checking;
}
function renderMarket(){
  const scan=state.scan, q=$("query").value.toUpperCase().trim(), type=$("category").value;
  const all=(scan.items||[]).filter(r=>(r.ticker+" "+r.name).toUpperCase().includes(q)&&
    (!$("group").value||r.sector===$("group").value)&&(!type||(type==="NEW"?(!r.current&&r.sector):r.status===type)));
  const n=Math.max(1,Math.ceil(all.length/25));
  page=Math.max(0,Math.min(page,n-1));
  $("prev").disabled=!page;$("next").disabled=page===n-1;
  $("page").textContent=(page+1)+" / "+n;$("count").textContent=all.length+" kết quả";
  $("candidates").replaceChildren();
  for(const r of all.slice(25*page,25*page+25)){
    const select=document.createElement("select");
    select.setAttribute("aria-label","Ngành của "+r.ticker);
    select.add(new Option("Chọn ngành",""));
    for(const s of sectors)select.add(new Option(s,s));
    select.value=selection[r.ticker]||r.sector||"";
    const add=button(r.status==="WAIT"?"Kiểm tra lại":"Thêm",()=>run(async()=>{
      if(checking||busy)return;
      if(!select.value)return note("Cần chọn ngành cho "+r.ticker);
      if(Object.keys(selection).length>=18)return note("Mỗi bản thử nhận tối đa 18 mã mới.");
      const sector=select.value, store=state.store;
      add.textContent="Đang kiểm tra…";add.disabled=select.disabled=checking=true;renderSelected();
      try{
        const result=await admin("check",{ticker:r.ticker,sector});
        if(state.store!==store)return;
        const item=state.scan.items.find(i=>i.ticker===r.ticker);
        if(item)Object.assign(item,result.item);
        if(result.issues.length)return note("Chưa thêm "+r.ticker+" vì "+result.issues.join(", ")+".");
        selection[r.ticker]=sector;
        note("Đã thêm "+r.ticker+" vào danh sách thử. Rổ live chưa thay đổi.",true);
      }finally{checking=false;renderMarket()}
    }));
    add.disabled=checking||busy;
    const ql=r.quality;
    const detail=ql?(r.status==="ELIGIBLE"?"Đủ điều kiện":vn(r.status))+" · Phủ "+pct(ql.coverage)+" · Hoạt động "+pct(ql.activity)+" · "+ql.train_observed+" phiên huấn luyện"+(ql.last_valid?"":" · Thiếu giá cuối phiên"):vn(r.status);
    row("candidates",r.ticker,r.name,r.exchange,r.icbCode2,r.current?r.sector:select,detail,
      r.current?"—":selection[r.ticker]?button("Bỏ",()=>{delete selection[r.ticker];renderMarket()}):add);
  }
  renderSelected();
}
function renderJobs(){
  $("jobs").replaceChildren();$("edits").replaceChildren();
  for(const j of state.jobs)row("jobs",time(j.started_at),j.label||j.job_type,vn(j.status),j.message||j.error_text||"—");
  for(const [id,kinds] of [["scan-result",["market_scan","universe_scan"]],["sync-result",["catchup","post_market","eod_reverify"]]]){
    const last=state.jobs.find(j=>kinds.includes(j.job_type.replace(/^async_/,""))&&j.status==="SUCCESS"&&j.message);
    const box=$(id);
    box.hidden=!last;
    if(last)box.textContent=last.label+" · "+time(last.started_at)+" — "+last.message;
  }
  for(const e of state.edits)row("edits",time(e.created),day(e.effective),e.ticker,vn(e.action),e.replacement||"—",e.reason);
  if(!state.edits.length)row("edits","Chưa có thay đổi thủ công.").cells[0].colSpan=6;
}
async function reload(){
  const data=await admin("state");
  if(state?.store!==data.store)selection={};
  state=data;
  const {universe:u,scan:s,stage:t}=data;
  sectors=Object.keys(u.sector_health).sort();
  $("version").textContent=data.store+" · "+u.pool_version+" · Phiên "+day(u.target_date);
  $("effective").textContent=(data.sealed?"Đã chốt phiên hiện tại. ":"")+"Thay đổi có hiệu lực từ "+day(data.effective)+". Loại mã vẫn giữ lịch sử và có thể khôi phục.";
  $("stats").replaceChildren();
  const reserve=Object.values(u.sector_health).reduce((n,x)=>n+x.reserves,0);
  for(const [title,value,hint] of [["Mã đang dự báo",u.active.length,"Tối đa 5 mã mỗi ngành"],["Ứng viên mô hình",Object.keys(u.members).length,reserve+" dự phòng hợp lệ"],["Đã quét",s.items?.length??"—","Mã trên thị trường"],["Đề xuất bổ sung",s.proposed?.length??0,"Chưa áp dụng"]]){
    const card=make("article","");card.append(make("p",title),make("strong",value),make("p",hint));$("stats").append(card);
  }
  for(const id of ["sector","group"]){
    const old=$(id).value;
    $(id).replaceChildren(new Option("Tất cả ngành",""),...sectors.map(s=>new Option(s,s)));
    if(sectors.includes(old))$(id).value=old;
  }
  $("target").value=data.settings.target;$("automatic").checked=data.settings.auto_build;
  $("source").textContent=s.scanned?"Vietcap · "+time(s.scanned)+" · "+Object.entries(s.boards).map(([b,n])=>b+" "+n).join(" · ")+" · Đã kiểm tra lịch sử "+s.attempts+" mã trong lần quét":"Chưa quét danh mục.";
  $("alerts").textContent=[s.missing?.length?"Mất dấu trên nguồn (chưa loại) "+s.missing.join(", "):"",s.failures?.length?"Lỗi tải giá "+s.failures.join(", "):"",Object.keys(s.exchange_changes||{}).length?"Cập nhật sàn "+Object.keys(s.exchange_changes).join(", "):""].filter(Boolean).join(" · ");
  $("stage").textContent=t.version?t.version+" · "+vn(t.phase)+" · "+t.size+" mã · "+Object.keys(t.additions).join(", ")+(t.sessions?" · "+t.sessions+" phiên hồi cứu · QLIKE "+t.qlike:""):"Chưa có phiên bản thử.";
  if(t.phase==="FAILED")$("stage").textContent="Chưa có bản thử để kích hoạt. Rổ live giữ nguyên. Xem lần thử gần nhất trong Nhật ký.";
  $("activate").hidden=t.phase!=="READY";
  $("preview").hidden=t.phase!=="READY"||!t.preview;
  if(!$("preview").hidden){
    const entered=t.preview.active.filter(tk=>!u.active.includes(tk));
    const left=u.active.filter(tk=>!t.preview.active.includes(tk));
    const reserves=Object.keys(t.additions).filter(tk=>!t.preview.active.includes(tk));
    $("preview").textContent="Dự kiến phiên "+day(t.preview.target)+" · Vào rổ dự báo "+(entered.join(", ")||"0 mã")+" · Rời rổ dự báo "+(left.join(", ")||"0 mã")+" · Mã mới chưa vào rổ "+(reserves.join(", ")||"0 mã");
  }
  renderMembers();renderMarket();renderJobs();
  $("login").hidden=true;$("workspace").hidden=false;
}
$("login").onsubmit=e=>{e.preventDefault();key=$("key").value.trim();$("key").value="";note("");run(reload)};
$("logout").onclick=()=>{key="";location.reload()};
function changesSince(before,after){
  const changes=[];
  for(const [name,a,b] of [
    ["ứng viên",Object.keys(before.universe.members),Object.keys(after.universe.members)],
    ["mã dự báo",before.universe.active,after.universe.active],
    ["mã thị trường",(before.scan.items||[]).map(i=>i.ticker),(after.scan.items||[]).map(i=>i.ticker)],
    ["đề xuất",before.scan.proposed||[],after.scan.proposed||[]]
  ]){
    const old=new Set(a),now=new Set(b);
    const added=b.filter(t=>!old.has(t)).length,removed=a.filter(t=>!now.has(t)).length;
    if(added)changes.push("thêm "+added+" "+name);
    if(removed)changes.push("giảm "+removed+" "+name);
  }
  if(before.universe.target_date!==after.universe.target_date)changes.push("phiên "+day(after.universe.target_date));
  if(before.edit_id!==after.edit_id)changes.push("có chỉnh sửa rổ");
  if(before.stage.phase!==after.stage.phase&&after.stage.phase)changes.push("bản thử "+vn(after.stage.phase));
  if(JSON.stringify(before.settings)!==JSON.stringify(after.settings))changes.push("cài đặt đã đổi");
  return changes.length?changes.join(" · "):"Danh sách mã và đề xuất không đổi";
}
$("refresh").onclick=()=>run(async()=>{
  const before=state;
  await reload();
  note("Đã làm mới. "+changesSince(before,state)+".",true);
});
for(const id of ["find","sector","filter"])$(id).oninput=renderMembers;
for(const id of ["group","category","query"])$(id).oninput=()=>{page=0;renderMarket()};
$("prev").onclick=()=>{page--;renderMarket()};
$("next").onclick=()=>{page++;renderMarket()};
$("recommended").onclick=()=>{
  selection={};
  for(const i of state.scan.items||[])if(i.status==="PROPOSED")selection[i.ticker]=i.sector;
  renderMarket();
  if(!Object.keys(selection).length)note("Không có mã được đề xuất trong lần quét này.");
  else note("Đã chọn "+Object.keys(selection).length+" mã cho bản thử. Rổ live giữ nguyên.",true);
};
async function task(button,path,body={}){
  if(busy||checking)return note("Hãy đợi thao tác hiện tại hoàn tất.");
  busy=true;
  const label=button.textContent;
  const controls=Array.from(document.querySelectorAll("[data-job],#scan,#build,#activate"));
  controls.forEach(b=>b.disabled=true);
  button.textContent="Đang xử lý…";
  try{
    const job=await request(path,body);
    note(label+" đang chạy. Bạn có thể theo dõi trong Nhật ký.",true);
    await reload();
    let r;
    do{
      await new Promise(resolve=>setTimeout(resolve,2000));
      r=await request("jobs/"+job.job_id);
    }while(r.status==="RUNNING");
    await reload();
    note(label+" · "+(r.message||r.error_text||"Xem kết quả trong Nhật ký."),r.status==="SUCCESS");
  }finally{
    busy=false;
    button.textContent=label;
    controls.forEach(b=>b.disabled=false);
    renderMarket();
  }
}
const scanButton=$("scan"),buildButton=$("build");
scanButton.onclick=()=>run(()=>task(scanButton,"admin/tasks/scan"));
buildButton.onclick=()=>{if(confirm("Tạo phiên bản thử và huấn luyện trên máy chủ?"))run(()=>task(buildButton,"admin/tasks/build",{additions:selection}))};
$("activate").onclick=()=>{if(confirm(($("preview").hidden?"":$("preview").textContent+"\n")+"Chuyển API và bộ lập lịch sang "+state.stage.version+"?"))run(async()=>{const before=state;await admin("tasks/activate",{version:state.stage.version});await reload();note("Đã kích hoạt phiên bản mới. "+changesSince(before,state)+".",true)})};
$("settings").onsubmit=e=>{e.preventDefault();run(async()=>{await admin("settings",{target:Number($("target").value),auto_build:$("automatic").checked});await reload();note("Đã lưu cấu hình cho lần quét tới.",true)})};
for(const b of document.querySelectorAll("[data-job]"))b.onclick=()=>run(()=>task(b,"jobs/"+b.dataset.job+"?async_run=true"));

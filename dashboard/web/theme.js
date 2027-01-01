"use strict";
(() => {
  const root=document.documentElement;
  let saved;
  try { saved=localStorage.getItem("radar.theme"); } catch {}
  function apply(theme){
    root.dataset.theme=theme==="dark"?"dark":"light";
    const button=document.getElementById("reader-theme");
    if(!button)return;
    const dark=root.dataset.theme==="dark";
    button.title=dark?"Chuyển sang giao diện sáng":"Chuyển sang giao diện tối";
    button.setAttribute("aria-label",button.title);
    button.innerHTML='<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+
      (dark?'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>':'<path d="M21 13A9 9 0 0 1 11 3a9 9 0 1 0 10 10Z"/>')+'</svg>';
    const embedded=document.getElementById("analysis-view")?.contentWindow;
    embedded?.dispatchEvent(new CustomEvent("reader-theme",{detail:root.dataset.theme}));
  }
  apply(saved);
  document.addEventListener("DOMContentLoaded",()=>{
    apply(root.dataset.theme);
    document.getElementById("reader-theme")?.addEventListener("click",()=>{
      const next=root.dataset.theme==="dark"?"light":"dark";
      apply(next);
      try{localStorage.setItem("radar.theme",next)}catch{}
    });
  });
  window.addEventListener("storage",e=>{if(e.key==="radar.theme")apply(e.newValue)});
})();

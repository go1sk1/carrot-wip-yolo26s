// Runs only in the bundled dashboard, never in the Comma settings WebView.
(()=>{
  if(window.CarrotPhone)return;
  const $=id=>document.getElementById(id);
  const link=document.createElement('link');
  link.rel='stylesheet';link.href='/turnlab/assets/phone.css';document.head.append(link);
  const send=$('send'),box=document.createElement('section');
  box.id='transfer';box.hidden=true;box.setAttribute('aria-label','진단 로그 전송 상태');
  const node=(tag,id,parent=box)=>{
    const el=document.createElement(tag);el.id=id;parent.append(el);return el;
  };
  const row=node('div','transfer-row'),title=node('strong','transfer-title',row);
  title.setAttribute('role','status');
  const clock=node('span','transfer-time',row),track=node('div','transfer-track');
  track.setAttribute('role','progressbar');track.setAttribute('aria-label','서버 확인 진행률');
  const bar=node('div','transfer-bar',track),detail=node('div','transfer-detail');
  const ack=node('div','transfer-ack'),label=document.querySelector('.receipt-label');
  send.after(box);
  let timer,previous='';
  const duration=ms=>{
    const s=Math.floor(ms/1000);return Math.floor(s/60)+'분 '+String(s%60).padStart(2,'0')+'초';
  };
  window.CarrotPhone=p=>{
    if(p.updateNote)$('app-version').textContent='현재 v'+p.version+'  ·  '+p.updateNote;
    const t=p.transfer;
    if(!t)return;
    const done=t.phase==='done',paused=t.phase==='paused',busy=p.busy&&!done&&!paused&&t.phase!=='error';
    box.hidden=false;box.dataset.phase=t.phase;
    $('progress').hidden=p.progress===t.title;
    send.lastChild.textContent=busy?'전송 진행 중':paused?'이어서 전송':'진단 로그 전송';
    send.setAttribute('aria-busy',String(busy));
    label.textContent=done?'이번 접수번호':p.receipt?'이전 접수번호':'최근 접수번호';
    if(title.textContent!==t.title)title.textContent=t.title;
    const pct=done?100:t.total?Math.min(99,Math.floor(t.acked*100/t.total)):0;
    track.hidden=!busy&&!done&&!t.total;
    if(t.total||done)track.setAttribute('aria-valuenow',String(pct));else track.removeAttribute('aria-valuenow');
    bar.style.width=pct+'%';
    detail.textContent=t.detail;
    ack.textContent=done?'서버 접수 완료  ·  100%':(t.total?'서버 확인 '+t.acked+' / '+t.total+'묶음  ·  '+pct+'%':'')+
      (paused?(t.total?'  ·  ':'')+'미전송 기록 보관 중':'');
    ack.hidden=!ack.textContent;
    clearInterval(timer);
    const start=performance.now()-t.elapsed;
    const tick=()=>{clock.textContent=busy?duration(performance.now()-start)+' 경과':done?duration(t.elapsed)+' 소요':'';};
    tick();if(busy)timer=setInterval(tick,1000);
    if(!$('settings').hidden&&(!previous||previous==='paused'||previous==='error'||previous==='done')&&busy)
      requestAnimationFrame(()=>box.scrollIntoView({block:'nearest'}));
    previous=t.phase;
  };
})();

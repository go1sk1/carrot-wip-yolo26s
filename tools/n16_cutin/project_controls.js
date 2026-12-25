(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  let busy = false, checkpointId = null;
  async function action(body) {
    if (busy) return;
    busy = true;
    try {
      $('projectMessage').textContent = body.action === 'check' ? '선택 프로젝트 최신 버전 확인 중' : '요청 처리 중';
      const response = await fetch('/api/projects', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || '요청 실패');
      render(data);
    } catch (e) { $('projectMessage').textContent = e.message; }
    finally { busy = false; }
  }
  function render(s) {
    checkpointId = s.checkpoint?.id || null;
    $('projectCurrent').textContent = `현재 ${s.project} · 설치 ${s.installed || '확인 중'} · 최신 ${s.latest || '확인 전'}`;
    const running = ['queued','installing'].includes(s.job?.state);
    for (const id of ['selectYolo26s','selectYolop']) $(id).disabled = running || busy;
    $('saveCurrentState').disabled = !s.save_ready || ['queued','saving'].includes(s.save_job?.state);
    $('restoreSavedState').disabled = !s.checkpoint || !s.restore_ready;
    const save = s.save_job;
    $('projectMessage').textContent = s.job?.state === 'failed' ? s.job.error : running ? '프로젝트 설치 중 · 완료 후 화면이 전환됩니다.' : save?.state === 'saving' ? '두 기기의 현재상태 저장 중' : save?.state === 'complete' ? `현재상태 저장 완료 · ${save.checkpoint}` : save?.state === 'failed' ? save.error : s.check_error || '차량 상태 조건 확인 없이 실행합니다.';
    const yolop = s.project === 'yolop';
    document.body.classList.toggle('yolopSelected', yolop);
    let frame = $('yolopLive');
    if (yolop && !frame) {
      frame = document.createElement('iframe'); frame.id = 'yolopLive'; frame.title = 'YOLOP 일반·광각 인식과 주행 보조'; frame.src = '/yolop/';
      $('screen').before(frame);
    }
    if (frame) frame.hidden = !yolop;
    for (const id of ['screen','appliedPanel','trackPanel','strengthPanel']) if ($(id)) $(id).hidden = yolop;
  }
  async function poll() { try { const r=await fetch('/api/projects',{cache:'no-store'});if(r.ok&&!busy)render(await r.json()); } catch(e) {} finally { setTimeout(poll,2000); } }
  window.addEventListener('DOMContentLoaded', () => {
    $('projectCheck').onclick = () => action({action:'check'});
    $('selectYolo26s').onclick = () => action({action:'select',project:'yolo26s'});
    $('selectYolop').onclick = () => action({action:'select',project:'yolop'});
    $('saveCurrentState').onclick = () => action({action:'save'});
    $('restoreSavedState').onclick = () => action({action:'restore',checkpoint:checkpointId});
    poll();
  }, {once:true});
})();

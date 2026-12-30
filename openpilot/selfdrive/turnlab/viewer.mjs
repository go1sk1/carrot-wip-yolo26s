export const protocol='carrot-turnlab-view-v1';
const models={cd210:'CD210',scarab:'Scarab', 'k-model':'K-model'};
const reasons={live_disabled:'캐롯웹의 실시간 읽기가 꺼져 있어 경로를 기다립니다.',model:'주행모델의 새 경로를 기다립니다.',profile_missing:'등록된 v5 모델이 없습니다. 콤마의 설치 버전을 확인하세요.',not_internal:'지원 내장 주행모델을 사용 중일 때 표시합니다.',input_unavailable:'입력이 준비되지 않았습니다.',comparison_waiting:'현재 콤마 경로를 표시합니다. 같은 프레임의 v5 비교 결과를 기다립니다.',waiting:'같은 방향의 연속 근거를 확인하는 중입니다.',shadow:'보정 제안을 계산했습니다. 실제 목표 반영 여부는 별도로 확인합니다.',winding:'핸들을 더 감는 중이어서 회전률 감소를 보류했습니다.',weak_motion:'차량 움직임과 제안이 일치하지 않아 보류했습니다.',unwinding:'핸들 복귀 중에는 보정을 보류합니다.',release:'회전 후반 보정을 보류합니다.',agreement:'두 학습 경로의 근거가 충분히 일치하지 않습니다.',motion:'회전 움직임을 확인하고 있습니다.',reference:'예측 경로의 관측 범위가 부족합니다.',sync:'같은 시점의 입력을 기다립니다.',speed_or_indicator:'속도와 회전 방향 조건을 확인하고 있습니다.',invalid:'유효한 최신 입력을 기다립니다.'};

export function checked(snapshot,roundTrip=0){
  if(!snapshot||snapshot.protocol!==protocol||typeof snapshot.boot!=='string'||!snapshot.boot||
      !['native','proposal','applied'].includes(snapshot.state)||!Number.isFinite(roundTrip)||roundTrip<0||
      !Number.isInteger(snapshot.valid_for_ms)||snapshot.valid_for_ms<1||snapshot.valid_for_ms>300)return null;
  const d=snapshot.data,remaining=snapshot.valid_for_ms-roundTrip;
  if(!d||!Number.isInteger(d.frame)||d.frame<=0||!Number.isFinite(d.model_ns)||d.model_ns<=0||
      !models[d.source]||!Number.isFinite(d.peak_m)||Math.abs(d.peak_m)>.150001||
      ![-1,0,1].includes(d.proposal)||remaining<=0)return null;
  const valid=a=>Array.isArray(a)&&a.length===6&&a.every(p=>Array.isArray(p)&&p.length===2&&p.every(v=>Number.isFinite(v)&&Math.abs(v)<=150));
  if(!valid(d.native)||(d.proposed!==null&&!valid(d.proposed))||
      (snapshot.state!=='native'&&(!d.proposal||!d.proposed||d.peak_m*d.proposal<=0)))return null;
  // Older observers also supplied an exact copy of the native line on a hold.
  // Never paint that copy as a proposal, or mutate the journal's original data.
  if(snapshot.state==='native'){
    if(d.proposal||d.peak_m!==0)return null;
    if(d.proposed)snapshot={...snapshot,data:{...d,proposed:null}};
  }else if(!d.proposed.some(([x,y],i)=>x!==d.native[i][0]||y!==d.native[i][1]))return null;
  const confirmation=snapshot.applied_for_ms;
  const appliedRemaining=Number.isInteger(confirmation)&&confirmation>0&&confirmation<=100?
    Math.min(remaining,Math.max(0,confirmation-roundTrip)):0;
  const normalized=snapshot.state==='applied'&&appliedRemaining<=0?{...snapshot,state:'proposal'}:snapshot;
  return {snapshot:normalized,remaining,appliedRemaining};
}

// The blue line and measured instruments are observations. They may bridge a
// short radio gap, but never extend a proposal, control status or confirmation.
const RECENT_MS=550;
// A full native frame can arrive before its asynchronous paired result. Only
// complete that exact frame once. The native and wide timestamps may differ
// by up to 8 ms, and the comparison path is recorded to five decimals.
function completesFrame(old,s){
  const a=old.data,b=s.data;
  return old.state==='native'&&a.reason==='comparison_waiting'&&b.reason!=='comparison_waiting'&&
    a.frame===b.frame&&a.model_ns===b.model_ns&&a.source===b.source&&old.enabled===s.enabled&&
    (a.capture_ns===b.capture_ns||Math.abs(a.capture_ns-b.capture_ns)<=8e6)&&
    a.native.every((point,i)=>point.every((v,k)=>Math.abs(v-b.native[i][k])<=.000051));
}
export function comparisonLabel(d){
  if(d?.proposed)return 'V5 보정 제안 경로';
  switch(d?.reason){
    case 'road':return '보류 · 도로 정보 부족';
    case 'driver':return '보류 · 운전자 개입';
    case 'recent_override':return '보류 · 개입 직후';
    case 'lateral_inactive':return '보류 · 기본 조향 꺼짐';
    case 'waiting':return '보류 · 연속 확인 중';
    case 'agreement':return '보류 · 예측 불일치';
    case 'unwinding':case 'release':return '보류 · 핸들 복귀';
    case 'motion':case 'winding':case 'weak_motion':return '보류 · 회전 확인 중';
    case 'comparison_waiting':case undefined:return 'V5 비교 대기';
    default:return 'V5 보정 보류';
  }
}
function measurement(s){
  const v=s.vehicle;
  if(v!=null){
    const ttl=v.valid_for_ms??(s.fixture?100:0),stamp=v.stamp_ns??(s.fixture?s.data?.model_ns:0);
    if(Number.isInteger(ttl)&&ttl>0&&ttl<=100&&Number.isFinite(stamp)&&stamp>0&&
        Number.isFinite(v.speed_kph)&&Number.isFinite(v.steering_deg))return {v,stamp,age:100-ttl};
    return null;
  }
  // The independent, non-conflated reader can have a valid carState when
  // the snapshot's carState sample was unavailable. Never use actuator angles.
  const e=s.events,rows=e?.carState,d=s.data;
  if(e?.schema!==1||!Array.isArray(rows)||!rows.length||!Number.isFinite(e.at_ns)||
     !Number.isFinite(d?.capture_ns)||d.capture_ns<=0)return null;
  const r=rows[rows.length-1];
  if(!Array.isArray(r)||r.length!==17||r[14]!==true||!Number.isFinite(r[0])||
     r[0]<=0||r[0]>e.at_ns||!Number.isFinite(r[1])||!Number.isFinite(r[3]))return null;
  // Include server cache time, even if the event batch itself was cached.
  const asOf=d.capture_ns+(300-s.valid_for_ms)*1e6;
  const age=(Math.max(e.at_ns,asOf)-r[0])/1e6;
  if(Math.abs(asOf-e.at_ns)>300e6||age>=100||!Number.isFinite(r[1]*3.6))return null;
  return {v:{speed_kph:r[1]*3.6,steering_deg:r[3]},stamp:r[0],age};
}

export class Display {
  constructor(){this.reset();}
  reset(boot=''){
    this.boot=boot;this.path=this.meter=this.control=null;
    this.pathStamp=this.meterStamp=0;
    this.lastLoss=-Infinity;this.recovery=0;
  }
  updateMeter(m,start){
    if(!m||m.stamp<=this.meterStamp)return;
    this.meterStamp=m.stamp;
    this.meter={speed_kph:m.v.speed_kph,steering_deg:m.v.steering_deg,
                liveUntil:start+300-m.age,until:start+RECENT_MS-m.age};
  }
  // Fresh disengagement and driver intervention are useful between models.
  // Only a new, matched model can establish positive control.
  observeControl(m,start,full=false){
    if(!m||typeof m.v.lat_active!=='boolean'||typeof m.v.override!=='boolean'){
      this.control=null;return;
    }
    const ttl=m.v.control_valid_for_ms===undefined?100-m.age:m.v.control_valid_for_ms;
    if(!Number.isInteger(ttl)||ttl<=0||ttl>100){this.control=null;return;}
    const active=m.v.lat_active&&!m.v.override;
    const until=Math.min(start+ttl,this.meter.liveUntil-200);
    if(active&&!full){
      if(this.control?.active)this.control.until=Math.min(this.control.until,until);
      else this.control=null;
      return;
    }
    if(!active){
      this.lastLoss=-Infinity;this.recovery=0;
      if(this.path)this.path.cancelled=m.v.override?'driver':'lateral_inactive';
    }
    this.control={v:m.v,active,until:active?Math.min(until,this.path.liveUntil):until};
  }
  receive(s,elapsed,now){
    if(!s||s.protocol!==protocol||typeof s.boot!=='string'||!s.boot||
       !Number.isFinite(elapsed)||elapsed<0)return this.reset();
    if(s.boot!==this.boot)this.reset(s.boot);
    const start=now-elapsed;
    // A congested link can leave only a few ms of a positive confirmation
    // before its deadline. Drop it immediately. After repeated gaps require
    // continuity over four model periods before showing positive status again.
    // This never delays a new reading, disengagement or driver intervention.
    if(this.control?.active&&now>=this.control.until){
      if(now-this.lastLoss<1000)this.recovery=4;
      this.lastLoss=now;
      this.control=null;
    }
    if(s.state==='instruments'){
      // Intervening carState messages cannot add time to a model/control
      // deadline. A newer disengagement or override can still end it early.
      const m=s.vehicle&&!s.data?measurement(s):null;
      if(m&&m.stamp<this.meterStamp)return;
      this.updateMeter(m,start);
      this.observeControl(m,start);
      return;
    }
    const waiting=s.state==='waiting'&&!s.data&&['model','input_unavailable','expired'].includes(s.reason);
    const value=checked(s);
    if(!value&&!waiting)return this.reset(s.boot);
    const continuous=this.control?.active===true;
    this.control=null;
    const m=measurement(s);
    const newer=value&&s.data.model_ns>this.pathStamp;
    const matched=value&&this.path&&!this.path.cancelled&&now<this.path.liveUntil&&
      (!m||m.stamp>=this.meterStamp)&&completesFrame(this.path.snapshot,s);
    if(newer){
      this.pathStamp=s.data.model_ns;
      const liveUntil=start+value.remaining;
      this.path={snapshot:value.snapshot,liveUntil,until:liveUntil+RECENT_MS-300,
                 appliedUntil:start+value.appliedRemaining};
    }else if(matched){
      this.path.snapshot=value.snapshot;
      this.path.liveUntil=Math.min(this.path.liveUntil,start+value.remaining);
      this.path.appliedUntil=Math.min(this.path.liveUntil,start+value.appliedRemaining);
    }else if(this.path&&(waiting||s.data.model_ns<this.pathStamp||s.state!==this.path.snapshot.state)){
      this.path.liveUntil=Math.min(now,this.path.liveUntil);
    }
    if(!m||m.stamp<this.meterStamp)return;
    this.updateMeter(m,start);
    // A raw diagnostic row supplies only the two measured numbers.
    if(m.v===s.vehicle)this.observeControl(m,start,newer||matched);
    if(this.recovery){
      this.recovery=continuous&&this.control?.active&&now<this.control.until?this.recovery-1:4;
    }
  }
  at(now){
    const path=this.path,live=now<path?.liveUntil;
    const sample=now<this.meter?.until?this.meter:null;
    const source=now<path?.until?path.snapshot:null;
    const vehicle=now<this.control?.until&&(!this.control.active||(live&&!this.recovery))?this.control.v:null;
    const applied=!path?.cancelled&&vehicle?.lat_active&&!vehicle.override&&source.enabled===true&&
      now<path.appliedUntil&&source.state==='applied';
    const state=!live||path.cancelled?'native':source.state==='applied'&&!applied?'proposal':source.state;
    const data=!source?null:!live?{source:source.data.source,native:source.data.native}:
      path.cancelled?{...source.data,proposed:null,proposal:0,peak_m:0,reason:path.cancelled}:source.data;
    const next=Math.min(...[path?.until,path?.liveUntil,applied?path.appliedUntil:0,
      vehicle?this.control.until:0,sample?.liveUntil,sample?.until].filter(t=>t>now));
    return {data,state,enabled:!!source?.enabled,vehicle,sample,recent:!!data&&!live,next};
  }
}

export function projection(paths,width,height,limit=0,previous=0){
  const all=[[0,0],...paths.flat()].filter(p=>!limit||p[0]<=limit);
  const far=Math.max(...all.map(p=>p[0]));
  // Keep the same grid near a 5 m boundary until there is 1 m of headroom.
  const auto=Math.max(6,Math.ceil(far/5)*5);
  const forward=limit||(previous===auto+5&&far>auto-1?previous:auto);
  const lo=Math.min(-2,...all.map(p=>p[1]))-1,hi=Math.max(2,...all.map(p=>p[1]))+1;
  const scale=Math.max(.01,Math.min((width-96)/(hi-lo),(height-70)/forward));
  const cx=width/2-(hi+lo)/2*scale,bottom=height-36;
  return {scale,forward,point:([x,y])=>[cx+y*scale,bottom-x*scale],cx,bottom};
}

export function wheelMode(snapshot){
  const v=snapshot?.vehicle;
  if(!v?.lat_active || v.override || !Number.isFinite(v.steering_deg))return 'idle';
  return snapshot.state==='applied' && snapshot.enabled===true?'applied':'native';
}

export function status(snapshot){
  if(snapshot.sample&&!snapshot.vehicle)return ['실측값 표시','조향 상태 확인 중'];
  const mode=wheelMode(snapshot);
  if(mode==='applied')return ['조향보조 작동 중','조향목표 반영 확인'];
  if(snapshot.vehicle?.override)return ['운전자 개입','보정 보류'];
  if(mode==='idle')return ['조향 대기',snapshot.vehicle?'횡제어 비활성':'차량 신호 확인 중'];
  if(snapshot.state==='proposal')return ['콤마 조향','보정 제안 · 반영 미확인'];
  return ['콤마 조향','기본 주행모델 조향'];
}

if(typeof document!=='undefined'){
  const $=id=>document.getElementById(id),canvas=$('paths'),ctx=canvas.getContext('2d');
  const local=location.origin==='https://viewer.invalid';
  const display=new Display();
  let timer=0,expireTimer=0,request=null,paused=false,autoRange=0;
  let pref={},failure='',generation=0,lastGeometry='';
  let drawnNative,drawnProposal,canvasBox;
  const icon=document.querySelector('.wheel');
  function label(id,text){const node=$(id);if(node.textContent!==text)node.textContent=text;}
  function draw(resize=true){
    if($('dashboard').hidden)return;
    // Reading layout after updating the digits forces a second grid layout.
    // The observer refreshes the box when the plot or viewport actually moves.
    if(resize||!canvasBox)canvasBox=canvas.getBoundingClientRect();
    const rect=canvasBox;
    if(!rect.width||!rect.height)return;
    const ratio=Math.min(window.devicePixelRatio||1,2,1600/rect.width);
    const width=Math.max(1,Math.round(rect.width*ratio)),height=Math.max(1,Math.round(rect.height*ratio));
    const {data:d}=display.at(performance.now());
    drawnNative=d?.native;drawnProposal=d?.proposed;
    const geometry=JSON.stringify([width,height,$('range').value,d?.native,d?.proposed]);
    if(lastGeometry===geometry)return;
    lastGeometry=geometry;
    if(canvas.width!==width)canvas.width=width;
    if(canvas.height!==height)canvas.height=height;
    ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,rect.width,rect.height);
    if(!d){autoRange=0;return;}
    const paths=[d.native,...(d.proposed?[d.proposed]:[])],limit=Number($('range').value);
    const p=projection(paths,rect.width,rect.height,limit,autoRange),step=p.forward>24?5:2;
    autoRange=limit?0:p.forward;
    ctx.save();ctx.beginPath();ctx.rect(24,1,rect.width-48,rect.height-20);ctx.clip();
    ctx.font=rect.height>500?'15px system-ui':'11px system-ui';ctx.fillStyle='#7893a6';ctx.lineWidth=1;
    for(let x=0;x<=p.forward;x+=step){const y=p.point([x,0])[1];ctx.strokeStyle='#203647';ctx.beginPath();ctx.moveTo(24,y);ctx.lineTo(rect.width-24,y);ctx.stroke();if(x)ctx.fillText(`${x} m`,30,y-5);}
    for(let y=-150;y<=150;y+=2){const x=p.point([0,y])[0];if(x<24||x>rect.width-24)continue;ctx.strokeStyle=y===0?'#36566b':'#172e40';ctx.beginPath();ctx.moveTo(x,10);ctx.lineTo(x,p.bottom);ctx.stroke();}
    function line(points,color,dash,width){ctx.beginPath();const start=p.point([0,0]);ctx.moveTo(...start);for(const point of points)ctx.lineTo(...p.point(point));ctx.strokeStyle=color;ctx.lineWidth=width;ctx.lineJoin='round';ctx.lineCap='round';ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);}
    line(d.native,'#5bc4ff',[],6);if(d.proposed)line(d.proposed,'#ffad52',[9,7],3.5);
    ctx.fillStyle='#d8e8f3';ctx.beginPath();ctx.moveTo(p.cx,p.bottom-12);ctx.lineTo(p.cx-6,p.bottom+3);ctx.lineTo(p.cx+6,p.bottom+3);ctx.closePath();ctx.fill();ctx.restore();
    ctx.fillStyle='#8aa4b6';ctx.font=rect.height>500?'15px system-ui':'11px system-ui';ctx.fillText('차량',p.cx+12,p.bottom+10);
  }

  function wheel(current,now){
    const v=current.sample;
    const [title,detail]=status(current);
    label('stage',title);label('reason',detail);
    const mode=wheelMode(current);
    if($('vehicle').dataset.mode!==mode)$('vehicle').dataset.mode=mode;
    const delayed=v&&now>=v.liveUntil;
    label('speed-label',delayed?'최근 속도':'현재 속도');
    label('angle-label',delayed?'최근 핸들각':'실측 핸들각');
    label('speed',v?v.speed_kph.toFixed(1):'—');
    label('steering',v?v.steering_deg.toFixed(1):'—');
    const rotation='rotate('+(Number.isFinite(v?.steering_deg)?-v.steering_deg:0)+'deg)';
    if(icon.style.transform!==rotation)icon.style.transform=rotation;
  }
  function clear(message='최신 경로 대기 중',detail='수신이 지연되면 이전 경로를 지웁니다.'){
    display.reset();render(message,detail);
  }
  function render(message='최신 경로 대기 중',detail='수신이 지연되면 이전 경로를 지웁니다.'){
    const now=performance.now(),current=display.at(now),d=current.data;
    clearTimeout(expireTimer);
    if(Number.isFinite(current.next))expireTimer=setTimeout(()=>render(message,detail),Math.ceil(current.next-now));
    if($('empty').hidden!==!!d)$('empty').hidden=!!d;
    if(!d){$('empty').querySelector('strong').textContent=message;$('empty').querySelector('p').textContent=detail;}
    wheel(current,now);
    label('shift',d?.proposed?(100*d.peak_m).toFixed(1):'—');
    label('comparison',comparisonLabel(d));
    $('proposal-mark').hidden=!d?.proposed;
    label('frame',current.recent?'최근 콤마 경로 · 수신 지연':d?models[d.source]+' · 보조 v5  ｜  같은 시점 · 실제 비율':'같은 시점 · 실제 비율');
    label('direction',d?.direction_inferred?'방향지시등 없이 회전 판정':
        d?.indicator===1?'우측 방향지시등':d?.indicator===-1?'좌측 방향지시등':'회전 판정 대기');
    if(drawnNative!==d?.native||drawnProposal!==d?.proposed)draw(false);
  }
  function settings(show){
    $('dashboard').hidden=show;$('settings').hidden=!show;$('back').hidden=!show;$('link').hidden=show;
    window.scrollTo(0,0);requestAnimationFrame(draw);
  }
  function action(name,value=''){
    if(local)location.href='/app/'+name+'?v='+encodeURIComponent(value);
  }
  function update(p){
    if(pref.ip!==p.ip){
      if(document.activeElement!==$('ip'))$('ip').value=p.ip||'';
      if(pref.connected){generation++;request?.abort();clear();}
    }
    pref=p;failure=p.connection||'';
    if(p.version)$('app-version').textContent='현재 v'+p.version+'  ·  GitHub에서 새 버전 확인';
    for(const id of ['auto','remember','collect'])$(id).setAttribute('aria-checked',String(!!p[id]));
    $('scan-note').textContent=failure||'콤마와 같은 Wi-Fi·휴대폰 핫스팟을 사용합니다.';
    $('progress').textContent=p.progress||'';
    $('send').disabled=!!p.busy;
    $('copy').disabled=!p.receipt;
    $('receipt').textContent=p.receipt||'—';
    $('receipt-note').textContent=p.received||'아직 접수된 로그가 없습니다.';
    $('history').textContent='';
    for(const item of p.history||[]){
      const b=document.createElement('button');b.className='copy';b.textContent=item;
      b.onclick=()=>action('copy',item.slice(0,6));$('history').append(b);
    }
    if(p.openSettings)settings(true);
    if(p.home)settings(false);
    if(!p.connected){
      $('connection').textContent=p.searching?'콤마 검색 중':'연결 대기';$('link').classList.remove('live');
      clear('콤마 연결 대기',failure||'설정에서 콤마를 찾을 수 있습니다.');
    }
  }
  $('back').onclick=()=>settings(false);
  $('preferences').onclick=()=>settings(true);
  $('carrot').onclick=()=>{if(local)action('carrot');else location.href='/#/settings';};
  if(!local){$('preferences').hidden=true;document.querySelector('.right').classList.add('browser');}
  for(const id of ['find','send','copy','export','auto','remember','collect','models','appupdate'])$(id).onclick=()=>action(id);
  $('manual').onclick=()=>action('manual',$('ip').value.trim());
  $('ip').onkeydown=e=>{if(e.key==='Enter')$('manual').click();};
  function accept(s,elapsed,more=false){
    if(document.hidden||paused||s?.protocol!==protocol)return;
    display.receive(s,elapsed,performance.now());
    // Android already submits at vsync. Apply the whole batch in order and
    // paint once without waiting for a second animation frame in WebView.
    if(more)return;
    label('connection',s.fixture?'모의 입력 · 화면 시험':'콤마 연결됨');
    if(!$('link').classList.contains('live'))$('link').classList.add('live');
    label('profile',s.fixture?'모의 데이터':!s.boot?'연결 확인 중':s.reason==='profile_missing'?'v5 설치 확인 필요':s.enabled?'v5 · 조향보조 설정 켜짐':'v5 · 관찰 모드');
    render('주행 경로 대기 중',reasons[s.reason]||'유효한 최신 경로를 기다립니다.');
  }
  function push(snapshot,elapsed,posted,more){
    if(!local||!pref.connected)return;
    const queued=Date.now()-posted;
    if(queued<0||!Number.isFinite(queued))return clear();
    accept(snapshot,elapsed+queued,more);
  }
  async function poll(){
    if(local||document.hidden||paused||request)return;
    request=new AbortController();const began=performance.now(),epoch=generation;
    const abort=setTimeout(()=>request?.abort(),4200);let delay=50;
    try{
      const response=await fetch('/api/turnlab/state',{cache:'no-store',signal:request.signal,credentials:'same-origin'});
      if(!response.ok)throw Error('http');const snapshot=await response.json();
      if(epoch!==generation||document.hidden||paused)return;
      if(snapshot.protocol!==protocol)throw Error('protocol');
      accept(snapshot,performance.now()-began);
    }catch(error){
      if(epoch!==generation)return;
      $('connection').textContent=pref.searching?'콤마 검색 중':'연결 대기';$('link').classList.remove('live');$('profile').textContent='v5';
      clear('콤마 연결 대기',failure||'같은 Wi-Fi·핫스팟 연결과 콤마의 현재 주소를 확인하세요.');delay=500;
    }finally{clearTimeout(abort);request=null;if(!document.hidden&&!paused)timer=setTimeout(poll,Math.max(0,delay-(performance.now()-began)));}
  }
  $('range').addEventListener('change',draw);new ResizeObserver(draw).observe(canvas.parentElement);
  function pause(){paused=true;generation++;clearTimeout(timer);request?.abort();clear();}
  function resume(){paused=false;clearTimeout(timer);poll();}
  document.addEventListener('visibilitychange',()=>document.hidden?pause():resume());
  window.addEventListener('offline',()=>{request?.abort();clear('네트워크 연결 대기');});
  window.CarrotTurnLab={pause,resume,update,push,back(){if($('settings').hidden)return false;settings(false);return true;}};
  if(local)action('ready');
  poll();
}

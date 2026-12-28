export const protocol='carrot-turnlab-view-v1';
const models={cd210:'CD210',scarab:'Scarab', 'k-model':'K-model'};
const reasons={live_disabled:'캐롯웹의 실시간 읽기가 꺼져 있어 경로를 기다립니다.',model:'주행모델의 새 경로를 기다립니다.',profile_missing:'등록된 v5 모델이 없습니다. 콤마의 설치 버전을 확인하세요.',not_internal:'지원 내장 주행모델을 사용 중일 때 표시합니다.',input_unavailable:'입력이 준비되지 않았습니다.',comparison_waiting:'현재 콤마 경로를 표시합니다. 같은 프레임의 v5 비교 결과를 기다립니다.',waiting:'같은 방향의 연속 근거를 확인하는 중입니다.',shadow:'보정 제안을 계산했습니다. 실제 목표 반영 여부는 별도로 확인합니다.',winding:'핸들을 더 감는 중이어서 회전률 감소를 보류했습니다.',weak_motion:'차량 움직임과 제안이 일치하지 않아 보류했습니다.',unwinding:'핸들 복귀 중에는 보정을 보류합니다.',release:'회전 후반 보정을 보류합니다.',agreement:'두 학습 경로의 근거가 충분히 일치하지 않습니다.',motion:'회전 움직임을 확인하고 있습니다.',reference:'예측 경로의 관측 범위가 부족합니다.',sync:'같은 시점의 입력을 기다립니다.',speed_or_indicator:'기존 속도·방향지시등 조건을 확인하고 있습니다.',invalid:'유효한 최신 입력을 기다립니다.'};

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
  const appliedRemaining=Math.min(remaining,Math.max(0,(snapshot.applied_for_ms||0)-roundTrip));
  const normalized=snapshot.state==='applied'&&appliedRemaining<=0?{...snapshot,state:'proposal'}:snapshot;
  return {snapshot:normalized,remaining,appliedRemaining};
}

export function projection(paths,width,height,limit=0){
  const all=[[0,0],...paths.flat()].filter(p=>!limit||p[0]<=limit);
  const forward=limit||Math.max(6,Math.ceil(Math.max(...all.map(p=>p[0]))/5)*5);
  const lo=Math.min(-2,...all.map(p=>p[1]))-1,hi=Math.max(2,...all.map(p=>p[1]))+1;
  const scale=Math.max(.01,Math.min((width-96)/(hi-lo),(height-70)/forward));
  const cx=width/2-(hi+lo)/2*scale,bottom=height-36;
  return {scale,forward,point:([x,y])=>[cx+y*scale,bottom-x*scale],cx,bottom};
}

export function status(snapshot){
  if(snapshot.vehicle?.override)return ['운전자 개입 · 보정 보류','현재 운전자 입력을 우선합니다.'];
  if(snapshot.state==='applied')return ['조향목표 반영','현재 프레임의 발행된 제어 상태에서 보정 반영을 확인했습니다.'];
  if(snapshot.state==='proposal')return ['보정 제안 · 반영 미확인',reasons[snapshot.reason]||'제안 경로를 표시하며 실제 반영은 확인되지 않았습니다.'];
  return [snapshot.data?.proposed?'두 경로 동일 · 보정 없음':'콤마 경로 · 비교 대기',reasons[snapshot.reason]||'현재는 v5 보정량이 없습니다.'];
}

if(typeof document!=='undefined'){
  const $=id=>document.getElementById(id),canvas=$('paths'),ctx=canvas.getContext('2d');
  let current=null,expiry=0,lastStamp=0,lastBoot='',timer=0,expireTimer=0,appliedTimer=0,request=null,paused=false;
  function draw(){
    const rect=canvas.getBoundingClientRect(),ratio=Math.min(window.devicePixelRatio||1,2);
    canvas.width=Math.max(1,Math.round(rect.width*ratio));canvas.height=Math.max(1,Math.round(rect.height*ratio));
    ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,rect.width,rect.height);
    if(!current||performance.now()>=expiry)return;
    const d=current.data,paths=[d.native,...(d.proposed?[d.proposed]:[])],limit=Number($('range').value);
    const p=projection(paths,rect.width,rect.height,limit),step=p.forward>24?5:2;
    ctx.save();ctx.beginPath();ctx.rect(24,10,rect.width-48,rect.height-30);ctx.clip();
    ctx.font='11px system-ui';ctx.fillStyle='#7893a6';ctx.lineWidth=1;
    for(let x=0;x<=p.forward;x+=step){const y=p.point([x,0])[1];ctx.strokeStyle='#203647';ctx.beginPath();ctx.moveTo(24,y);ctx.lineTo(rect.width-24,y);ctx.stroke();if(x)ctx.fillText(`${x} m`,30,y-5);}
    for(let y=-150;y<=150;y+=2){const x=p.point([0,y])[0];if(x<24||x>rect.width-24)continue;ctx.strokeStyle=y===0?'#36566b':'#172e40';ctx.beginPath();ctx.moveTo(x,10);ctx.lineTo(x,p.bottom);ctx.stroke();}
    function line(points,color,dash,width){ctx.beginPath();const start=p.point([0,0]);ctx.moveTo(...start);for(const point of points)ctx.lineTo(...p.point(point));ctx.strokeStyle=color;ctx.lineWidth=width;ctx.lineJoin='round';ctx.lineCap='round';ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);}
    line(d.native,'#64c8ff',[],5);if(d.proposed)line(d.proposed,'#ffb65c',[8,7],2.8);
    ctx.fillStyle='#d8e8f3';ctx.beginPath();ctx.moveTo(p.cx,p.bottom-12);ctx.lineTo(p.cx-6,p.bottom+3);ctx.lineTo(p.cx+6,p.bottom+3);ctx.closePath();ctx.fill();ctx.restore();
    ctx.fillStyle='#8aa4b6';ctx.font='11px system-ui';ctx.fillText('차량',p.cx+12,p.bottom+10);
  }
  function clear(message='최신 경로 대기 중',detail='수신이 지연되면 이전 경로를 지웁니다.'){
    current=null;expiry=0;clearTimeout(expireTimer);clearTimeout(appliedTimer);$('empty').hidden=false;$('empty').querySelector('strong').textContent=message;$('empty').querySelector('p').textContent=detail;
    $('stage').textContent='반영 확인 대기';$('reason').textContent=detail;document.querySelector('.status-card').dataset.stage='waiting';
    for(const id of ['speed','steering','shift'])$(id).textContent='—';$('frame').textContent='현재 프레임 없음';draw();
  }
  function render(snapshot,remaining,appliedRemaining){
    if(snapshot.boot!==lastBoot){lastBoot=snapshot.boot;lastStamp=0;clear();}
    if(snapshot.data.model_ns<lastStamp)return;
    lastStamp=snapshot.data.model_ns;current=snapshot;expiry=performance.now()+remaining;
    clearTimeout(expireTimer);expireTimer=setTimeout(()=>clear(),Math.ceil(remaining));
    $('empty').hidden=true;const [title,detail]=status(snapshot);$('stage').textContent=title;$('reason').textContent=detail;
    document.querySelector('.status-card').dataset.stage=snapshot.state;$('model').textContent=models[snapshot.data.source];
    clearTimeout(appliedTimer);
    if(snapshot.state==='applied')appliedTimer=setTimeout(()=>{
      if(current!==snapshot)return;
      current={...snapshot,state:'proposal'};const [title,detail]=status(current);
      $('stage').textContent=title;$('reason').textContent=detail;
      document.querySelector('.status-card').dataset.stage='proposal';
    },Math.max(0,Math.ceil(appliedRemaining)));
    const vehicle=snapshot.vehicle;$('speed').textContent=Number.isFinite(vehicle?.speed_kph)?vehicle.speed_kph.toFixed(1):'—';
    $('steering').textContent=Number.isFinite(vehicle?.steering_deg)?vehicle.steering_deg.toFixed(1):'—';
    $('shift').textContent=snapshot.data.proposed?(100*snapshot.data.peak_m).toFixed(1):'—';
    $('frame').textContent=`#${snapshot.data.frame} · 촬영 ${snapshot.age_ms} ms 전 · 0.5–3초 예측`;
    draw();
  }
  async function poll(){
    if(document.hidden||paused||request)return;
    request=new AbortController();const began=performance.now();const abort=setTimeout(()=>request?.abort(),3500);let delay=50;
    try{
      const response=await fetch('/api/turnlab/state',{cache:'no-store',signal:request.signal,credentials:'same-origin'});
      if(!response.ok)throw Error('http');const snapshot=await response.json();
      if(snapshot.protocol!==protocol)throw Error('protocol');
      $('connection').textContent=snapshot.fixture?'모의 입력 · 화면 시험':'콤마 직접 연결';$('connection').classList.add('live');
      $('profile').textContent=!snapshot.boot?'보조 설정 확인 중':snapshot.reason==='profile_missing'?'v5 설치 확인 필요':snapshot.enabled?'등록된 개인 v5 · 원래 보정량 유지':'관찰 모드 · 조향 보조 설정 비활성';
      const value=checked(snapshot,performance.now()-began);
      if(value)render(value.snapshot,value.remaining,value.appliedRemaining);
      else clear('주행 경로 대기 중',reasons[snapshot.reason]||'유효한 최신 경로를 기다립니다.');
    }catch(error){
      $('connection').textContent='연결 복구 중';$('connection').classList.remove('live');clear('콤마 연결 대기','같은 Wi-Fi·핫스팟 연결과 콤마의 현재 주소를 확인하세요.');delay=1000;
    }finally{clearTimeout(abort);request=null;if(!document.hidden&&!paused)timer=setTimeout(poll,Math.max(0,delay-(performance.now()-began)));}
  }
  $('range').addEventListener('change',draw);new ResizeObserver(draw).observe(canvas.parentElement);
  document.addEventListener('visibilitychange',()=>{clearTimeout(timer);request?.abort();clear();if(!document.hidden)setTimeout(poll,0);});
  window.addEventListener('offline',()=>{request?.abort();clear('네트워크 연결 대기');});poll();
  window.CarrotTurnLab={pause(){paused=true;clearTimeout(timer);request?.abort();clear();},resume(){paused=false;clearTimeout(timer);poll();}};
}

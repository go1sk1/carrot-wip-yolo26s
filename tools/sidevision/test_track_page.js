const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'wifi_view.html'),'utf8'),version=html.match(/const UI_VERSION='([^']+)'/)[1];
const elements=new Map(),posts=[],storage=new Map(),checks=[];
for(const [,id] of html.matchAll(/id="([^"]+)"/g)){
 const paint={clearRect(){},drawImage(){},strokeRect(){},save(){},restore(){},scale(){},fillRect(){},fillText(){},measureText(){return{width:8}}};
 elements.set(id,{id,hidden:true,disabled:false,checked:false,textContent:'',dataset:{},style:{},listeners:{},
  classList:{toggle(){},contains(){return false}},addEventListener(k,f){this.listeners[k]=f},setAttribute(key,v){this[key]=v},getContext(){return paint},
  replaceChildren(){},focus(){},querySelectorAll(){return[]},getClientRects(){return[{}]}});
}
let disconnected=false,ignoreDriverTurn=false;
let track={supported:true,connected:true,paired:false,armed:false,error:'',expires_in_s:0,control_request:false};
let update={installed:version,available:false};
const ctx={document:{getElementById:id=>{assert(elements.has(id),id);return elements.get(id)},createElement:()=>({}),addEventListener(){}},
 performance:{now:()=>100},AbortController,AbortSignal,URL,Image:class{async decode(){}},console,
 location:{href:'http://192.168.55.55:8787/',hash:'',replace(){},assign(){}},history:{},
 localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},
 sessionStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)},
 setInterval(){},setTimeout(){},clearTimeout(){},confirm:()=>true,
 fetch:async(url,options={})=>{
  if(url.startsWith('/api/frame'))return new Promise(()=>{});
  if(disconnected)throw Error('disconnected');
  if(options.method==='POST'){
   const data=JSON.parse(options.body);posts.push({url,data});assert.equal(url,'/api/track');
   if(data.action==='pair')track={...track,paired:true,armed:false};
   if(data.action==='arm')track={...track,armed:true,manual_session:true,expires_in_s:null};
   if(data.action==='disarm')track={...track,armed:false,control_request:false};
   if(data.action==='driver_turn'&&!ignoreDriverTurn)track={...track,driver_turn:{...track.driver_turn,enabled:data.enabled}};
   if(data.action==='strength')track={...track,strength:{...track.strength,saved:data.levels}};
  }
  const data=url==='/api/track'?track:url==='/api/update'?update:url==='/api/cutin-observer'?{enabled:false}:{};
  return{ok:true,json:async()=>({...data})};
 }};
vm.createContext(ctx);vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],ctx);
const run=s=>vm.runInContext(s,ctx),e=id=>elements.get(id),check=s=>checks.push(s);
(async()=>{
 const panel=html.match(/<section id="trackPanel"[^>]*>([\s\S]*?)<\/section>/)[1];
 const order=['automaticUpdates','automaticDetail','trackPair','trackArm','trackStop','trackAction'];
 let last=-1;
 for(const id of order){
  const tag='id="'+id+'"';
  assert.equal(html.split(tag).length,2,id);
  const at=panel.indexOf(tag);assert(at>last,id+' order');last=at;
 }
 check('connection, start, stop and response follow the auto-update switch in track assist');
 await run('trackStatus()');assert.equal(posts.length,0);assert(e('trackArm').disabled);assert(!e('trackPair').disabled);
 assert.match(e('trackBadge').textContent,/꺼짐/);check('page startup cannot pair or arm');
 track.automatic={enabled:true,phase:'pairing'};
 await run('trackStatus()');assert.match(e('trackStatus').textContent,/자동 연결/);assert.doesNotMatch(e('trackStatus').textContent,/누르세요/);
 track.paired=true;track.automatic.phase='waiting_stationary_disengaged';
 await run('trackStatus()');assert.equal(e('trackPair').textContent,'콤마 연결됨');assert(e('trackPair').disabled);
 assert.match(e('trackStatus').textContent,/자동 시작 대기/);assert.equal(posts.length,0);
 track.automatic.phase='paused';await run('trackStatus()');assert.match(e('trackStatus').textContent,/일시중지/);
 const savedFetch=ctx.fetch;
 ctx.fetch=async()=>({ok:false,json:async()=>({error:'차량 신호가 없습니다.'})});
 await run("trackAction('arm')");ctx.fetch=savedFetch;
 assert.equal(e('trackAction').textContent,'트랙 보조 시작 실패 · 차량 신호가 없습니다.');
 assert.equal(e('trackPair').textContent,'콤마 연결됨');assert(e('trackPair').disabled);
 track.paired=false;delete track.automatic;await run('trackStatus()');
 assert.equal(e('trackPair').textContent,'콤마 연결');assert(!e('trackPair').disabled);
 check('restored pairing and failed starts are distinct and pairing stays manual when automatic is off');
 await run("trackAction('pair')");assert.deepEqual(posts,[{url:'/api/track',data:{action:'pair'}}]);
 assert.equal(track.armed,false);assert(!e('trackArm').disabled);assert.match(e('trackAction').textContent,/아직 시작하지/);check('pairing does not start a session');
 await run("trackAction('arm')");assert.deepEqual(posts.at(-1),{url:'/api/track',data:{action:'arm'}});
 assert.match(e('trackBadge').textContent,/보조 세션/);assert.doesNotMatch(e('trackBadge').textContent,/보정 요청 중/);
 assert.match(e('trackStatus').textContent,/수동 종료까지.*요청 대기/);assert.doesNotMatch(e('trackStatus').textContent,/초 남음/);
 check('manual session has no countdown and remains distinct from a correction request');
 const appView={schema:'sidevision-control-application-v1',available:true,armed:true,session_id:'epoch'};
 for(const key of ['lateral','longitudinal']){
  const scope=key==='lateral'?'lateral_target_after_curvature_limit':'longitudinal_target';
  appView[key]={fresh:true,age_ms:12,sample:{formatVersion:1,valid:true,sessionId:'epoch',scope,nativeValue:0,finalValue:0,deltaValue:0,
   requested:false,applied:false,requestReason:'selfdrive_inactive',reason:'native_control_inactive'}};
 }
 const current=track;
 track={...track,session_id:'epoch',application:appView};
 const counts={accepted:19,late:1,rejected:0,skipped:0,unconfirmed:0};
 appView.input={fresh:true,age_ms:20,accepted:false,reason:'stale_or_future_source',ingress_age_ms:191.758,check_age_ms:197.827,source_age_ms:203.645,recent:counts};
 await run('trackStatus()');
 assert.equal(e('appliedState').textContent,'YOLO 보정 대기 · 주행보조 꺼짐');
 assert.equal(e('appliedInput').dataset.warning,'yes');assert.match(e('appliedInput').textContent,/검사 후.*폐기.*수락 19.*지연 1/);
 appView.input={fresh:true,age_ms:10,accepted:true,reason:'source_path_waiting',source_age_ms:120,recent:counts};
 await run('trackStatus()');
 assert.equal(e('appliedState').textContent,'YOLO 보정 대기 · 주행보조 꺼짐');
 assert.equal(e('appliedInput').dataset.warning,'no');assert.match(e('appliedInput').textContent,/전방 경로 대기.*지연 1/);
 run('trackReceivedAt=-1450;renderTrack()');
 assert.doesNotMatch(e('appliedInput').textContent,/지연 1|수락 19|전방 경로 대기|수신 정상/);
 assert.doesNotMatch(e('appliedState').textContent,/주행보조 꺼짐/);
 track=current;
 check('JS-49 live status stays independent of frame outcomes and both expire on delayed polls');
 const running=track;
 track={...track,session_held:true,connected:false,armed:false,paired:false,automatic:{enabled:true,phase:'status_timeout'}};
 await run('trackStatus()');
 assert.match(e('trackBadge').textContent,/보정 일시중지/);assert.doesNotMatch(e('trackBadge').textContent,/꺼짐|반영 중/);
 assert.match(e('trackStatus').textContent,/세션 유지 대기/);assert.match(e('trackAutoStatus').textContent,/같은 세션/);
 assert(!e('trackStop').disabled);assert(e('trackArm').disabled&&e('trackPair').disabled);
 assert(e('targetNotice').hidden);assert.equal(posts.length,2);
 track=running;await run('trackStatus()');assert.match(e('trackStatus').textContent,/수동 종료까지/);
 check('a held session never claims correction and remains stoppable without an automatic POST');
 track={...track,control_request:true,lateral_request:true,longitudinal_request:true};await run('trackStatus()');
 assert.match(e('trackBadge').textContent,/보정 요청 중/);assert.match(e('trackStatus').textContent,/조향·감속/);check('fresh comma request status labels both axes');
 run("hasImage=true;networkConnected=true;lastImageAt=100;lastFrameKey='camera:123'");
 assert(e('targetNotice').hidden);
 run("cutinEnabled=true;recognitionUntil=1000;overlayRecord={arrived:100,age:0,frame:{session:'camera',received:3,cutin_observation:{session:'camera',stage:'approach',observed_s:3}}};renderTargetNotice(100)");
 assert.equal(e('targetNotice').textContent,'끼어들기 접근');assert.equal(e('targetNotice').dataset.kind,'approach');
 run("renderTargetNotice(650)");assert(e('targetNotice').hidden);
 run("overlayRecord.frame.cutin_observation={session:'camera',confirmed_s:3};renderTargetNotice(101)");
 assert.equal(e('targetNotice').textContent,'끼어들기 감지');
 run("cutinEnabled=false;overlayRecord=null;renderTargetNotice(102)");
 check('yellow approach expires at 550 ms and is replaced by confirmed entry in the same badge');
 const application={schema:'sidevision-control-application-v1',available:true,armed:true,session_id:'epoch'};
 track={...track,session_id:'epoch',application};
 for(const label of ['좌회전 보정','우회전 보정','YOLO 조향·감속 반영','YOLO 조향·가속 반영','YOLO 조향 반영','YOLO 가속 반영','YOLO 감속 반영','YOLO 조향·가속 완화 반영','끼어들기 감지','끼어들기 감속','커브 가속 완화','YOLO 조향·커브 가속 완화']){
  application.notice={session_id:'epoch',label,age_ms:2350};await run('trackStatus()');
  assert.equal(e('targetNotice').textContent,label);assert(e('objectTitle').hidden);
  assert.equal(e('targetNotice').dataset.kind,label==='끼어들기 감지'?'detection':'applied');
  run('renderTargetNotice(750)');assert(e('targetNotice').hidden);assert(!e('objectTitle').hidden);
 }
 application.notice.session_id='wrong';await run('trackStatus()');assert(e('targetNotice').hidden);
 run("cutinEnabled=true;recognitionUntil=550;overlayRecord={arrived:100,age:0,frame:{session:'camera',cutin_observation:{session:'camera',confirmed_s:12}}};renderTargetNotice(100)");
 assert.equal(e('targetNotice').textContent,'끼어들기 감지');
 application.notice={session_id:'epoch',label:'YOLO 조향 반영',age_ms:150};
 await run('trackStatus()');assert.equal(e('targetNotice').textContent,'YOLO 조향 반영');assert(!e('cutinNotice').hidden);
 application.notice={session_id:'epoch',label:'좌회전 보정',age_ms:2700,speed_label:'커브 가속 완화',speed_age_ms:50};
 await run('trackStatus()');assert.equal(e('targetNotice').textContent,'좌회전 보정');assert(!e('cutinNotice').hidden);
 assert.equal(e('speedNotice').textContent,'커브 가속 완화');assert(!e('speedNotice').hidden);
 run('renderTargetNotice(401)');assert.equal(e('targetNotice').textContent,'커브 가속 완화');assert(e('speedNotice').hidden);
 application.notice={session_id:'epoch',label:'우회전 보정',age_ms:100,speed_label:'끼어들기 감속',speed_age_ms:2700};
 await run('trackStatus()');assert.equal(e('targetNotice').textContent,'우회전 보정');assert(e('cutinNotice').hidden);
 assert.equal(e('speedNotice').textContent,'끼어들기 감속');assert(!e('speedNotice').hidden);
 run('renderTargetNotice(401)');assert.equal(e('targetNotice').textContent,'우회전 보정');assert(e('speedNotice').hidden);
 application.notice={session_id:'epoch',label:'커브 가속 완화',age_ms:150};await run('trackStatus()');
 assert.equal(e('targetNotice').textContent,'커브 가속 완화');assert(!e('cutinNotice').hidden);
 application.notice.label='끼어들기 감속';await run('trackStatus()');
 assert.equal(e('targetNotice').textContent,'끼어들기 감속');assert(e('cutinNotice').hidden);
 check('cut-in slowing replaces a duplicate detection while curve easing remains independent');
 run("cutinEnabled=false;overlayRecord=null");
 application.notice={session_id:'epoch',label:'커브 가속 완화',age_ms:2500,cutin_age_ms:20};
 await run('trackStatus()');assert(!e('cutinNotice').hidden);
 run('renderTargetNotice(601)');assert.equal(e('targetNotice').textContent,'끼어들기 감지');assert(e('cutinNotice').hidden);
 application.notice=null;await run('trackStatus()');
 run("cutinEnabled=true;recognitionUntil=550;overlayRecord={arrived:100,age:20,frame:{received:15,session:'camera',cutin_observation:{session:'camera',confirmed_s:14}}};renderTargetNotice(100)");
 assert.equal(run('detectedUntil'),2080);assert(!e('targetNotice').hidden);
 check('independent detections and actual changes stay visible together without renewing delayed confirmations');
 run("lastFrameKey='new:1';renderTargetNotice(200)");assert(e('targetNotice').hidden);
 check('confirmed changes use the object pane only, expire and never cross sessions');
 await run("trackAction('disarm')");assert.deepEqual(posts.at(-1),{url:'/api/track',data:{action:'disarm'}});
 assert.match(e('trackBadge').textContent,/꺼짐/);check('stop is an explicit fixed command');
 disconnected=true;await run('trackStatus()');assert(e('trackArm').disabled);assert.match(e('trackBadge').textContent,/연결 확인 중/);
 assert.doesNotMatch(e('trackBadge').textContent,/꺼짐|보조 세션|반영 중/);check('lost status cannot confirm a session is on or off');
 assert.equal(posts.length,3);
 assert(!html.includes('Bearer '));check('browser never receives a pairing key or token header');
 disconnected=false;
 const basic={steering:0,curve:0,cutin:0},choice={steering:1,curve:-1,cutin:0},binding='1'.repeat(16);
 track={...track,armed:true,strength:{saved:basic,session:basic,binding,editable:true}};
 await run('trackStatus()');
 const press=async id=>await e(id).listeners.click();
 assert(e('strengthSave').disabled);assert.equal(e('strength-cutin-1')['aria-pressed'],'true');
 await press('strength-steering-2');await press('strength-curve-0');await run('trackStatus()');
 assert.equal(e('strength-steering-2')['aria-pressed'],'true');assert.equal(e('strength-cutin-1')['aria-pressed'],'true');
 assert.equal(posts.length,3);assert(!e('strengthSave').disabled);
 await press('strengthSave');
 assert.deepEqual(posts.at(-1).data,{action:'strength',binding,expected:basic,levels:choice});
 assert.match(e('strengthStored').textContent,/조향 강.*커브 감속 약/);
 assert.match(e('strengthSession').textContent,/조향 기본.*커브 감속 기본/);
 assert(e('strengthSave').disabled);check('independent strength values survive refresh and saved levels do not relabel the active session');
 track.strength={...track.strength,session:choice,editable:false};await run('trackStatus()');
 assert.match(e('strengthSession').textContent,/조향 강/);
 assert(e('strength-cutin-0').disabled&&e('strengthReset').disabled);
 await press('strength-cutin-0');await press('strengthSave');assert.equal(posts.length,4);
 track.strength.editable=true;await run('trackStatus()');await press('strengthReset');assert.equal(posts.length,4);
 await press('strengthSave');assert.deepEqual(posts.at(-1).data.levels,basic);
 await press('strength-cutin-2');track.strength.saved=choice;await run('trackStatus()');
 assert(e('strengthSave').disabled);assert.match(e('strengthFeedback').textContent,/최신값/);
 track.strength=null;await run('trackStatus()');assert(e('strength-steering-2').disabled);
 check('verified parked edit, explicit restore, conflict refresh and legacy peer lock');
 const extended={...basic,entry:true,sensitivity:0,side_percent:25};
 track.strength={saved:extended,session:extended,entry_supported:true,binding,editable:true};await run('trackStatus()');
 assert(e('cutinEnabled').checked);assert.equal(e('sideValue').textContent,'25%');
 assert.match(e('senseHint').textContent,/일반 차량 알림 35% 이상 · 감속 판단 50% 이상/);
 const entry=e('cutinEnabled'),slider=e('sidePercent');
 const adjust=n=>slider.listeners.input({target:{value:String(n)}});
 adjust(24);adjust(101);assert(e('sideSave').disabled);
 adjust(41);await press('strength-sensitivity-2');await run('trackStatus()');
 assert.equal(e('sideValue').textContent,'41%');assert.match(e('senseHint').textContent,/알림 25% 이상 · 감속 판단 50% 이상/);
 await entry.listeners.change({target:{checked:false}});
 assert(slider.disabled&&e('strength-cutin-0').disabled&&!e('strength-curve-0').disabled);
 const expected={...extended,side_percent:41,sensitivity:1,entry:false};
 await press('sideSave');assert.deepEqual(posts.at(-1).data,{action:'strength',binding,expected:extended,levels:expected});
 assert.equal(run('cutinEnabled'),true);assert.match(e('strengthBadge').textContent,/다음 시작/);
 track.strength.session=expected;track.strength.editable=false;await run('trackStatus()');
 assert.equal(run('cutinEnabled'),false);assert(entry.disabled&&slider.disabled);
 track.strength.editable=true;await run('trackStatus()');await press('strengthReset');await press('strengthSave');
 assert.deepEqual(posts.at(-1).data.levels,extended);
 check('one native switch, separate ordinary sensitivity and side slider save atomically with frozen current session');
 const box=e('driverTurn'),change=async on=>{box.checked=on;await box.listeners.change()};
 assert(box.disabled&&box.indeterminate);
 const beforeToggle=posts.length;
 track={...track,paired:true,connected:true,session_held:false,driver_turn:{binding,editable:true,enabled:true}};
 await run('trackStatus()');assert(box.checked&&!box.disabled&&!box.indeterminate);
 await change(false);assert(!box.checked&&!box.disabled);
 assert.deepEqual(posts.at(-1).data,{action:'driver_turn',binding,expected:true,enabled:false});
 await run('trackStatus()');assert(!box.checked);assert.match(e('driverTurnStatus').textContent,/꺼짐/);
 track.driver_turn.editable=false;await run('trackStatus()');assert(box.disabled);
 await change(true);assert(!box.checked);assert.equal(posts.length,beforeToggle+1);
 track.driver_turn.editable=true;await run('trackStatus()');ignoreDriverTurn=true;
 await change(true);assert(!box.checked);assert.match(e('driverTurnStatus').textContent,/실패/);
 ignoreDriverTurn=false;await change(true);assert(box.checked);assert.match(e('driverTurnStatus').textContent,/켜짐/);
 assert.equal(posts.length,beforeToggle+3);
 assert(posts.slice(beforeToggle).every(p=>p.data.action==='driver_turn'));
 track.connected=false;await run('trackStatus()');assert(box.disabled&&box.indeterminate);
 check('driver turn checkbox defaults on, confirms both directions and cannot change session state');

 update={installed:version,available:false,last_result:{state:'complete',version,time:200},
  operation:{action:'update',state:'failed',time:100,error_code:'verification_failed',error:'old verification failure'},
  check:{checked_at:100,error:'old verification failure'}};
 await run('updateStatus()');assert.equal(e('updateActionStatus').dataset.state,'complete');
 assert.doesNotMatch(e('updateDetail').textContent,/old verification failure/);check('verified later success supersedes a stale failure notice');
 update.operation={...update.operation,time:300,error:'new verification failure'};
 update.check={checked_at:300,error:'new verification failure'};
 await run('updateStatus()');assert.equal(e('updateActionStatus').dataset.state,'failed');
 assert.match(e('updateDetail').textContent,/new verification failure/);check('a newer verification failure stays visible');
 assert.match(html,/별도의 속도 상한/);assert.match(html,/보조 세션 시간은 녹화 시간과 별개/);
 check('page explains session duration and absence of an added speed cap');
 console.log(JSON.stringify({passed:true,cases:checks.length,checks,real_device:false}));
})().catch(e=>{console.error(e);process.exitCode=1});

const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'wifi_view.html'),'utf8'),version=html.match(/const UI_VERSION='([^']+)'/)[1];
const elements=new Map(),posts=[],storage=new Map(),checks=[];
for(const [,id] of html.matchAll(/id="([^"]+)"/g)){
 const paint={clearRect(){},drawImage(){},strokeRect(){},save(){},restore(){},scale(){},fillRect(){},fillText(){},measureText(){return{width:8}}};
 elements.set(id,{id,hidden:true,disabled:false,checked:false,textContent:'',dataset:{},style:{},listeners:{},
  classList:{toggle(){},contains(){return false}},addEventListener(k,f){this.listeners[k]=f},setAttribute(key,v){this[key]=v},getContext(){return paint},
  replaceChildren(){},focus(){},querySelectorAll(){return[]},getClientRects(){return[{}]}});
}
let disconnected=false,clock=100,delayRead=null,compact=false;
let track={supported:true,connected:true,paired:false,armed:false,error:'',expires_in_s:0,control_request:false};
let update={installed:version,available:false};
const ctx={document:{getElementById:id=>{assert(elements.has(id),id);return elements.get(id)},createElement:()=>({}),addEventListener(){}},
 performance:{now:()=>clock},AbortController,AbortSignal,URL,Image:class{async decode(){}},console,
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
   if(data.action==='strength')track={...track,strength:{...track.strength,saved:data.levels}};
  }
  const data=url==='/api/track'?track:url==='/api/update'?update:url==='/api/cutin-observer'?{enabled:false}:{};
  if(url==='/api/track'&&options.method!=='POST'){
   compact=options.headers?.['X-Viewer-Display']==='1';
   if(delayRead)await delayRead;
  }
  return{ok:true,json:async()=>({...data})};
 }};
vm.createContext(ctx);vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],ctx);
const run=s=>vm.runInContext(s,ctx),e=id=>elements.get(id),check=s=>checks.push(s);
(async()=>{
 await run('trackStatus()');assert.equal(posts.length,0);assert(e('trackArm').disabled);assert(!e('trackPair').disabled);
 assert.match(e('trackBadge').textContent,/꺼짐/);check('page startup cannot pair or arm');
 await run("trackAction('pair')");assert.deepEqual(posts,[{url:'/api/track',data:{action:'pair'}}]);
 assert.equal(track.armed,false);assert(!e('trackArm').disabled);assert.match(e('trackAction').textContent,/아직 시작하지/);check('pairing does not start a session');
 await run("trackAction('arm')");assert.deepEqual(posts.at(-1),{url:'/api/track',data:{action:'arm'}});
 assert.match(e('trackBadge').textContent,/보조 세션/);assert.doesNotMatch(e('trackBadge').textContent,/보정 요청 중/);
 assert.match(e('trackStatus').textContent,/수동 종료까지.*요청 대기/);assert.doesNotMatch(e('trackStatus').textContent,/초 남음/);
 check('manual session has no countdown and remains distinct from a correction request');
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
 const application={schema:'sidevision-control-application-v1',available:true,armed:true,session_id:'epoch'};
 track={...track,session_id:'epoch',application};
 for(const label of ['YOLO 조향·감속 반영','YOLO 조향·가속 반영','YOLO 조향 반영','YOLO 가속 반영','YOLO 감속 반영','YOLO 조향·가속 완화 반영','끼어들기 감지','끼어들기 감속 반영']){
  application.notice={session_id:'epoch',label,age_ms:2350};await run('trackStatus()');
  assert.equal(e('targetNotice').textContent,label);assert(e('objectTitle').hidden);
  assert.equal(e('targetNotice').dataset.kind,label==='끼어들기 감지'?'detection':'applied');
  run('renderTargetNotice(750)');assert(e('targetNotice').hidden);assert(!e('objectTitle').hidden);
 }
 application.notice.session_id='wrong';await run('trackStatus()');assert(e('targetNotice').hidden);
 run("cutinEnabled=true;recognitionUntil=550;overlayRecord={arrived:100,age:0,frame:{session:'camera',cutin_observation:{session:'camera',confirmed_s:12}}};renderTargetNotice(100)");
 assert.equal(e('targetNotice').textContent,'끼어들기 감지');
 run("lastFrameKey='new:1';renderTargetNotice(200)");assert(e('targetNotice').hidden);
 check('confirmed changes use the object pane only, expire and never cross sessions');
 const applied={...application,notice:{session_id:'epoch',label:'YOLO 조향 반영',age_ms:1},
  lateral:{fresh:true,age_ms:20,sample:{formatVersion:1,scope:'lateral_target_after_curvature_limit',
   valid:true,applied:true,requested:true,nativeValue:.01,finalValue:.011,deltaValue:.001}},
  vehicle:{fresh:true,age_ms:20,steeringAngleDeg:1.6,aEgo:-.369}};
 const live={...track,application:applied,control_request:false};
 track=live;await run('trackStatus()');
 clock+=730;run('renderTrack()');assert.match(e('trackBadge').textContent,/반영 중/);
 clock+=1;run('renderTrack()');assert.doesNotMatch(e('trackBadge').textContent,/반영 중/);
 assert.match(e('appliedLateral').textContent,/750ms/);assert.doesNotMatch(e('appliedResponse').textContent,/1\.6/);
 check('expired controller readings explain the 750ms cutoff and never persist as live values');
 clock+=780;run('renderTrack()');assert.match(e('trackBadge').textContent,/연결 확인 중/);
 assert(!e('trackStop').disabled);assert(e('trackArm').disabled);
 check('a stalled status read cannot keep the previous session live');
 run('lastImageAt=performance.now()');
 track={...live,session_held:true};await run('trackStatus()');
 assert(e('targetNotice').hidden);assert.match(e('appliedState').textContent,/일시중지/);
 assert.equal(e('appliedPanel').dataset.mode,'waiting');
 track={...live,session_id:'next'};await run('trackStatus()');
 assert.doesNotMatch(e('trackBadge').textContent,/반영 중/);assert(e('targetNotice').hidden);
 track={...live,connected:false};await run('trackStatus()');
 assert.match(e('trackBadge').textContent,/연결 확인 중/);assert.doesNotMatch(e('appliedState').textContent,/반영 중/);
 track={...live,armed:false};await run('trackStatus()');
 assert.match(e('trackBadge').textContent,/연결 확인 중/);assert.equal(e('appliedPanel').dataset.mode,'waiting');
 check('held, disconnected or mismatched sessions suppress old application data and notices');
 track=live;await run('trackStatus()');disconnected=true;
 await run('Promise.all([trackStatus(),trackStatus()])');
 assert(!e('trackStop').disabled);assert(e('trackArm').disabled);assert(e('targetNotice').hidden);
 assert.match(e('trackBadge').textContent,/연결 확인 중/);assert.equal(posts.length,2);disconnected=false;
 check('a failed shared read preserves the explicit stop option without sending a command');
 track={...live,application:{...application,input:{age_ms:1,fresh:true,accepted:true,reason:'source_path_waiting',
  source_age_ms:159,source_path:{ready:false,forward_points:3,last_x_m:1.2}}}};
 await run('trackStatus()');assert.match(e('appliedState').textContent,/전방 경로 대기.*3점.*1\.2m/);
 assert.match(e('appliedInput').textContent,/159ms/);assert(compact);
 check('compact viewer status keeps accepted input and native path readiness distinct');
 let release;delayRead=new Promise(resolve=>{release=resolve});
 const previous=run('trackStatus()');
 track={...track,application:{...application,armed:false,session_id:null,input:{reason:'session_not_armed'}}};
 await run("trackAction('disarm')");assert.deepEqual(posts.at(-1),{url:'/api/track',data:{action:'disarm'}});
 release();delayRead=null;await previous;
 assert.match(e('trackBadge').textContent,/꺼짐/);assert.match(e('appliedState').textContent,/꺼짐/);
 check('a status request sent before stop cannot overwrite the newer command response');
 track={...track,application:{...applied,armed:false,session_id:null,lateral:null,notice:null}};
 await run('trackStatus()');assert.match(e('appliedResponse').textContent,/1\.6/);
 clock+=731;run('renderTrack()');
 assert.match(e('appliedState').textContent,/꺼짐/);assert.match(e('appliedResponse').textContent,/750ms/);
 check('confirmed off stays visible across vehicle telemetry expiry');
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

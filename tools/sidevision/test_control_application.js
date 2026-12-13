const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const ctx={};vm.createContext(ctx);vm.runInContext(fs.readFileSync(path.join(__dirname,'control_application.js'),'utf8'),ctx);
const view=ctx.SidevisionApplication.view,checks=[];const check=s=>checks.push(s);
const sample=axis=>({formatVersion:1,scope:axis==='lateral'?'lateral_target_after_curvature_limit':'longitudinal_target',valid:true,applied:true,requested:true,nativeValue:axis==='lateral'?.01:.2,finalValue:axis==='lateral'?.0101:-.1,deltaValue:axis==='lateral'?.0001:-.3,lateralAccelerationDelta:.04,reason:'applied_to_control_target',sessionId:'a',summarySessionId:'a',observedSeconds:10,appliedSeconds:2,peakAbsDelta:axis==='lateral'?.0001:.3});
const data=()=>({schema:'sidevision-control-application-v1',available:true,lateral:{fresh:true,age_ms:10,sample:sample('lateral')},longitudinal:{fresh:true,age_ms:10,sample:sample('longitudinal')},vehicle:{fresh:true,age_ms:10,steeringAngleDeg:2,aEgo:-.2}});
for(const label of ['좌회전 보정','우회전 보정']){
 const app={...data(),armed:true,session_id:'s',notice:{label,age_ms:2300,session_id:'s'}};
 assert(view(app,{recorded:true}).lateral.startsWith(label));
 assert(view(app).lateral.startsWith(label));
 assert(!view(app,{elapsed_ms:700}).lateral.includes(label));
 app.notice.session_id='previous';assert(!view(app).lateral.includes(label));
}
check('only applied turn notices in the same session label live and recorded steering');
let v=view(data());assert(v.active);assert.match(v.lateral,/0.0001000/);assert.match(v.longitudinal,/추가 감속 0.300/);assert.match(v.totals,/20.0%/);assert.match(v.response,/2.0°/);check('confirmed target delta, timing, maxima and measured vehicle response');
v=view(data(),{elapsed_ms:800});assert(!v.active);assert.match(v.lateral,/확인 대기/);assert.doesNotMatch(v.lateral,/Δ 0/);check('stale display never pretends zero or active intervention');
v=view(null);assert(!v.active);assert.match(v.totals,/확인 대기/);check('missing telemetry is unknown');
let d=data();d.lateral.sample.applied=false;d.lateral.sample.finalValue=d.lateral.sample.nativeValue;d.lateral.sample.deltaValue=0;d.longitudinal.sample.applied=false;d.longitudinal.sample.finalValue=d.longitudinal.sample.nativeValue;d.longitudinal.sample.deltaValue=0;
v=view(d);assert(!v.active);assert.equal(v.mode,'requested');assert.match(v.longitudinal,/추가 감속 0.000/);check('a requested correction with no consumer delta stays inactive');
d=data();d.lateral.sample.deltaValue=.03;d.longitudinal.fresh=false;v=view(d);assert(!v.active);assert.match(v.lateral,/확인 대기/);check('inconsistent target arithmetic is rejected');
const off=data();off.armed=false;off.input={reason:'session_not_armed',fresh:false};
for(const axis of ['lateral','longitudinal'])Object.assign(off[axis].sample,{applied:false,requested:false,reason:'session_not_armed',deltaValue:0,finalValue:off[axis].sample.nativeValue});
const fresh=view(off),delayed=view(off,{elapsed_ms:800});
assert.match(fresh.state,/트랙 보조 꺼짐/);assert.equal(fresh.state,delayed.state);assert.equal(fresh.totals,delayed.totals);
assert.match(fresh.response,/조향각/);assert.match(delayed.response,/수신 대기/);
assert.match(delayed.lateral,/확인 대기/);assert.match(delayed.longitudinal,/확인 대기/);assert(!delayed.active);
assert.doesNotMatch(view(off,{elapsed_ms:1600}).state,/꺼짐/);
assert.doesNotMatch(view({...off,available:false}).state,/꺼짐/);
assert.doesNotMatch(view({...off,input:{reason:'status_timeout'}}).state,/꺼짐/);
assert.doesNotMatch(view(off,{recorded:true}).state,/꺼짐/);
assert.doesNotMatch(view({...off,armed:true}).state,/꺼짐/);
check('explicitly off heading survives telemetry jitter without retaining readings, crossing sessions or altering replay');
v=view(null,{recorded:true});assert.match(v.state,/수치가 없는 과거 기록/);check('historical observation clips do not invent control application');
v=view(data(),{recorded:true,elapsed_ms:999999});assert(v.active);assert.match(v.state,/기록 시점/);check('recorded values use recorded freshness, not the playback wall clock');
d=data();for(const axis of ['lateral','longitudinal']){d[axis].sample.applied=false;d[axis].sample.requested=false;d[axis].sample.finalValue=d[axis].sample.nativeValue;d[axis].sample.deltaValue=0;d[axis].sample.reason='observation_unavailable'}
d.input={fresh:true,age_ms:10,accepted:false,reason:'stale_or_future_source',source_age_ms:245};v=view(d);assert(!v.active);assert.match(v.state,/시간 초과.*폐기/);assert.match(v.input,/245ms/);assert.match(v.input,/200ms/);assert.doesNotMatch(v.lateral,/not_configured/);check('late input reports actual camera age and discarded frame');
for(const age of [-1,200,null])assert.match(view({...d,input:{...d.input,source_age_ms:age}}).state,/입력 거절/);
v=view({...d,input:{fresh:true,age_ms:4,accepted:false,reason:'predicted_late',estimated_arrival_ms:207.1,transport:'websocket',round_trip_ms:0}});
assert(!v.active);assert.match(v.state,/전송 보류/);assert.match(v.input,/예상 207.1ms.*전송 생략/);assert.doesNotMatch(v.input,/수신 정상|왕복/);check('a predicted miss is never presented as an actual receipt');
for(const reason of ['calibration_unavailable','invalid_calibration','unknown_camera_intrinsics','invalid_detection_box','new_native_reason']){d.input.reason=reason;v=view(d);assert.match(v.state,/입력 거절/);assert.doesNotMatch(v.state,/인식 결과 확인 필요/);assert.doesNotMatch(v.input,/인식 결과 확인 대기/)}check('native rejection reasons remain visible including future codes');
v=view({...d,input:{fresh:true,age_ms:0,accepted:false,reason:'stale_or_future_source',ingress_age_ms:195.831,check_age_ms:200.691,source_age_ms:209.842}});
assert.match(v.state,/시간 초과.*폐기/);assert.match(v.input,/수신 195.8ms.*검사 200.7ms/);assert.doesNotMatch(v.input,/210ms/);check('rejection cleanup does not inflate camera age at ingress or check');
d.input={fresh:true,age_ms:10,accepted:true,reason:'source_path_waiting',source_age_ms:120};v=view(d);assert.equal(v.state,'YOLO 입력 수신 정상 · 원본 전방 경로 대기');assert(!v.active);assert.doesNotMatch(v.state,/입력 거절/);assert.match(v.input,/120ms/);check('received stationary observations explicitly wait for a native forward path without claiming control');
d.input.accepted=false;d.input.reason='source_path_unavailable';v=view(d);assert.match(v.state,/입력 거절/);check('malformed path rejection remains visible');
d.input={fresh:true,age_ms:10,accepted:false,reason:'response_timeout',transport:'websocket',round_trip_ms:201};
v=view(d);assert.match(v.state,/응답 미확인/);assert.match(v.input,/USB 전용 대기 201ms/);assert.doesNotMatch(v.input,/촬영/);check('missing receipt is not a camera-age rejection');
d.input={...d.input,accepted:true,reason:'receiving',source_age_ms:102,round_trip_ms:2};
v=view(d);assert.match(v.input,/수신 102ms/);assert.match(v.input,/USB 전용 왕복 2ms/);assert.match(v.input,/허용 200ms/);check('separate camera and transport timing');
v=view(d,{elapsed_ms:1600});assert.doesNotMatch(v.input,/245ms/);assert.doesNotMatch(v.state,/입력 거절/);check('expired transport diagnostics do not imply a current rejection');
d=data();d.input={fresh:true,age_ms:10,accepted:true,reason:'receiving',source_age_ms:120};v=view(d);assert(v.active);assert.match(v.input,/120ms/);check('input receipt is distinct from confirmed controller contribution');
const waiting=data();waiting.armed=true;waiting.session_id='a';waiting.input={fresh:true,age_ms:10,accepted:true,reason:'receiving',source_age_ms:130};
for(const axis of ['lateral','longitudinal'])Object.assign(waiting[axis].sample,{applied:false,requested:false,reason:'native_control_inactive',requestReason:'selfdrive_inactive',deltaValue:0,finalValue:waiting[axis].sample.nativeValue});
assert.equal(view(waiting).state,'YOLO 보정 대기 · 주행보조 꺼짐');
assert.match(view(waiting).input,/수락/);assert(!view(waiting).active);
assert.doesNotMatch(view(waiting,{elapsed_ms:800}).state,/주행보조 꺼짐/);
assert.doesNotMatch(view({...waiting,session_id:'new'}).state,/주행보조 꺼짐/);
waiting.lateral.sample.requestReason='driver_override';
assert.doesNotMatch(view(waiting).state,/주행보조 꺼짐/);
waiting.longitudinal.sample.requestReason='driver_override';
assert.equal(view(waiting).state,'YOLO 보정 대기 · 운전자 개입');
check('fresh matching controller samples distinguish model gates from USB acceptance');
const parked=data();
parked.armed=true;parked.session_id='a';
for(const axis of ['lateral','longitudinal'])Object.assign(parked[axis].sample,{applied:false,requested:false,reason:'native_control_inactive',requestReason:'selfdrive_inactive',deltaValue:0,finalValue:parked[axis].sample.nativeValue});
const okInput={fresh:true,age_ms:12,accepted:true,reason:'source_path_waiting',source_age_ms:190.41,ingress_age_ms:182.02,check_age_ms:190.41,
 recent:{accepted:19,late:1,rejected:0,skipped:0,unconfirmed:0}};
const lateInput={...okInput,accepted:false,reason:'stale_or_future_source',source_age_ms:203.645,ingress_age_ms:191.758,check_age_ms:197.827};
for(const [input,label] of [[okInput,/전방 경로 대기/],[lateInput,/검사 후.*폐기/],
 [{...lateInput,check_age_ms:200.655},/검사 시.*폐기/],[{...lateInput,ingress_age_ms:200,check_age_ms:200},/도착 시.*폐기/]]){
 const r=view({...parked,input});
 assert.equal(r.state,'YOLO 보정 대기 · 주행보조 꺼짐');assert.equal(r.active,false);
 assert.match(r.input,/최근 20.*수락 19.*지연 1/);assert.match(r.input,label);
 assert.doesNotMatch(r.input,/수신 정상|시각 불일치|203.6ms/);
 assert.equal(r.inputWarning,!input.accepted);
}
check('one delayed exposure cannot overwrite the inactive controller state or be mistaken for lost USB');
for(const reason of ['response_timeout','invalid_detection_box','predicted_late','new_native_reason']){
 const input={fresh:true,age_ms:10,accepted:false,reason};
 const r=view({...parked,input});
 assert.equal(r.state,'YOLO 보정 대기 · 주행보조 꺼짐');
 assert.match(r.input,/응답 시간 초과|거절|전송 생략/);assert(r.inputWarning);
}
const live={...parked,input:okInput};
for(const [reason,label] of [['visual_path_centered',/조향 불필요/],['stale_or_future_observation',/인식 유효시간/],['observation_unavailable',/인식 결과 수신 대기/]]){
 for(const key of ['lateral','longitudinal'])Object.assign(live[key].sample,{reason,requestReason:reason});
 assert.match(view(live).state,label);assert(!view(live).active);
}
for(const key of ['lateral','longitudinal'])Object.assign(live[key].sample,{requested:true,reason:'stale_request'});
assert.match(view(live).state,/요청.*유효시간 경과/);assert(!view(live).active);
for(const key of ['lateral','longitudinal'])Object.assign(live[key].sample,{requested:false,reason:'no_request',requestReason:'no_request'});
assert.equal(view(live).state,'YOLO 기본 목표 유지 · 보정 요청 없음');
assert.equal(view({...live,input:lateInput}).state,view(live).state);
assert.match(view({...live,input:lateInput}).input,/^검사 후.*폐기/);
assert.doesNotMatch(view(live,{elapsed_ms:1500}).input,/수락|지연 1|전방 경로 대기|수신 정상/);
assert.doesNotMatch(view({...live,input:{...okInput,reason:'receiving'}},{elapsed_ms:1500}).input,/수신 정상/);
assert.doesNotMatch(view({...live,input:{...okInput,age_ms:-1}}).input,/최근 20/);
assert.match(view({...live,lateral:null,longitudinal:null,input:lateInput},{recorded:true}).state,/기록 시점.*거절/);
assert(view({...data(),armed:true,session_id:'a',input:lateInput}).active);
check('controller reasons, real failures, stale telemetry and historical playback are distinct');
const html=fs.readFileSync(path.join(__dirname,'wifi_view.html'),'utf8');assert(html.includes('id="appliedPanel"'));assert(html.includes('/api/track/applications.csv'));assert(html.includes('제어 목표 보정 반영 중'));assert(!fs.readFileSync(path.join(__dirname,'control_application.js'),'utf8').includes('fetch('));check('visible panel and CSV link have no command client');
for(const name of ['wifi_view.html','replay.html']){const page=fs.readFileSync(path.join(__dirname,name),'utf8');const embedded=page.split('/* BEGIN CONTROL APPLICATION JS */')[1].split('/* END CONTROL APPLICATION JS */')[0].trim();assert.equal(embedded,fs.readFileSync(path.join(__dirname,'control_application.js'),'utf8').trim())}check('both shipped signed HTML pages contain the tested display helper');
assert(!/id="trialPanel"[^>]*overflow:auto/.test(html));assert(html.includes('id="storageNotice"'));assert(fs.readFileSync(path.join(__dirname,'replay.html'),'utf8').includes('id="deleteClip"'));check('record panel expands and storage notice/deletion controls are present');
console.log(JSON.stringify({passed:true,cases:checks.length,checks,real_device:false}));

// Actual published-page script regression tests; no device or browser requests.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'wifi_view.html'),'utf8'),version=html.match(/const UI_VERSION='([^']+)'/)[1];
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1],elements=new Map(),storage=new Map(),checks=[];
const record=(name)=>checks.push(name);
const drawing=()=>({clears:0,draws:0,strokes:0,clearRect(){this.clears++},drawImage(){this.draws++},strokeRect(){this.strokes++},save(){},restore(){},scale(){},fillRect(){},fillText(){},measureText(t){return{width:t.length*10}}});
for(const [,id] of html.matchAll(/id="([^"]+)"/g)){
 const tag=html.match(new RegExp('<[^>]*id="'+id+'"[^>]*>'))[0];
 const classes=new Set(),paint=drawing();elements.set(id,{id,hidden:/\shidden\b/.test(tag),disabled:/\sdisabled\b/.test(tag),textContent:'',style:{},checked:/\schecked\b/.test(tag),children:[],listeners:{},dataset:{},attributes:{},width:0,height:0,
  classList:{toggle(name,value){if(value)classes.add(name);else classes.delete(name)},contains:name=>classes.has(name)},
  setAttribute(k,v){this.attributes[k]=v},addEventListener(e,fn){this.listeners[e]=fn},getContext(){return paint},
  replaceChildren(...children){this.children=children},focus(){context.document.activeElement=this},
  querySelectorAll(){return [...elements.values()].filter(e=>['closeSettings','saveDiagnostic'].includes(e.id))},getClientRects(){return[{}]}});
}
let clock=100,decodeAdvance=0,decodeFailure=false,setup={supported:true,complete:false,busy:false,boot_id:'boot-a'},
 update={installed:version,available:false,check:{error:null}},requests=[],offline=false,redirects=[],documentListeners={};
const context={document:{getElementById:id=>{assert(elements.has(id),id);return elements.get(id)},createElement:()=>({}),addEventListener:(e,fn)=>documentListeners[e]=fn},
 performance:{now:()=>clock},AbortController,AbortSignal,URL,
 Image:class{async decode(){clock+=decodeAdvance;if(decodeFailure)throw Error('bad test image')}},
 localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},
 sessionStorage:{removeItem:k=>storage.delete(k),getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},
 location:{hash:'',href:'http://127.0.0.1:18878/',replace:url=>redirects.push(url)},history:{},setInterval(){},setTimeout(){},clearTimeout(){},console,confirm:()=>true,
 fetch:async(url,options={})=>{
  if(url.startsWith('/api/frame'))return new Promise(()=>{});
  if(offline)throw Error('network test disconnect');
  if(options.method==='POST'){requests.push({url,data:JSON.parse(options.body)});return{ok:true,json:async()=>({accepted:true})}}
  return{ok:true,json:async()=>url==='/api/setup'?setup:update};
 }};
vm.createContext(context);vm.runInContext(script,context);
const e=id=>elements.get(id),run=s=>vm.runInContext(s,context);
function frame(index,age=20,detections=[{box:[10,20,300,200],label:'car',confidence:.9}]){
 return{state:'receiving',fresh:true,age_ms:age,frame:{session:'a',index,width:1280,height:720,jpeg:'synthetic',detections,processing_ms:20}};
}
async function show(data){context.frameData=data;context.arrival=clock;await run('(async()=>{await draw(frameData,generation,arrival);await drawRecognition(frameData,generation,arrival)})()')}
(async()=>{
 const track=html.match(/<section id="trackPanel"[^>]*>([\s\S]*?)<\/section>/)[1];
 for(const id of ['showRoad','showLane','showScreenDetails','automaticUpdates']){
  assert.equal(html.split('id="'+id+'"').length,2,id+' must be unique');
  assert(track.includes('id="'+id+'"'),id+' belongs to track assist');
  assert.equal(typeof e(id).listeners.change,'function');
 }
 for(const id of ['showRoad','showLane']){
  const input=e(id);
  for(const enabled of [false,true]){
   input.checked=enabled;input.listeners.change();
   assert.equal(storage.get('jetson-'+id),String(enabled));
  }
 }
 assert.deepEqual(requests,[]);
 record('display and update settings stay inside track assist and display switches stay local');
 const strength=html.match(/<section id="strengthPanel"[^>]*>([\s\S]*?)<\/section>/)[1];
 assert.deepEqual(Array.from(strength.matchAll(/<b>([^<]+)<\/b>/g),m=>m[1]),
   ['커브 조향','커브 감속','끼어들기 감지','끼어들기 감지 민감도','끼어들기 감속 강도']);
 assert.equal(html.split('id="cutinEnabled"').length,2);
 assert.match(strength,/id="cutinEnabled".*aria-describedby="cutinStatus"/);
 assert.match(strength,/끼어들기 접근.*끼어들기 감지.*끼어들기 감속/);
 const diagnostics=html.match(/<details id="diagnosticPanel"[^>]*>([\s\S]*?)<\/details>/)[1];
 assert.match(diagnostics,/측면 끼어들기 감지 민감도/);
 assert.match(diagnostics,/type="range" id="sidePercent" min="25" max="100" step="1" value="25"/);
 assert(!strength.includes('id="sidePercent"'));
 assert(!html.includes('끼어들기 관찰'));
 assert.equal(e('jetsonHeaderVersion').textContent,'젯슨 v'+version);
 await run('updateStatus()');assert.equal(e('updateTitle').textContent,'최신 버전입니다');
 update.check.error='업데이트 서버 응답 시간 초과';await run('updateStatus()');assert.notEqual(e('updateTitle').textContent,'최신 버전입니다');assert.match(e('updateDetail').textContent,/응답 시간 초과/);
 update.check.error=null;record('installed header version and verified latest status distinguish check errors');
 const fetchBeforeStorage=context.fetch;
 let disk={low_space:true,free_bytes:4170000000,notice:{reason:'low_space_blocked',deleted_records:0,released_bytes:0},waiting:'복사 중인 기록은 건너뜁니다.'};
 context.fetch=async()=>({ok:true,json:async()=>disk});
 await run('storageStatus()');assert(!e('storageNotice').hidden);assert.match(e('storageNoticeDetail').textContent,/4.17GB.*복사 중/);
 let finishStale;const delayed=new Promise(resolve=>{finishStale=resolve});
 context.fetch=async()=>({ok:true,json:()=>delayed});
 const oldResponse=run('storageStatus()'),previous=disk;
 disk={low_space:false,free_bytes:4710000000,notice:null,last_action:previous.notice};
 context.fetch=async()=>({ok:true,json:async()=>disk});
 await run('storageStatus()');finishStale(previous);await oldResponse;
 assert(e('storageNotice').hidden);assert.equal(e('storageNoticeDetail').textContent,'');
 assert.match(e('storagePolicyState').textContent,/4.71GB/);
 disk.notice={reason:'low_space'};await run('storageStatus()');assert(e('storageNotice').hidden);
 disk.error='확인 실패';await run('storageStatus()');assert(!e('storageNotice').hidden);assert.match(e('storageNoticeDetail').textContent,/확인 실패/);
 disk.error='';disk.notice={reason:'manual',deleted_records:1,released_bytes:100};await run('storageStatus()');
 assert(!e('storageNotice').hidden);assert.match(e('storageNoticeTitle').textContent,/선택한/);
 disk.notice=null;await run('storageStatus()');assert(e('storageNotice').hidden);
 disk.usb_backup_active=true;await run('storageStatus()');
 assert(!e('usbBackup').hidden&&e('statusBar').classList.contains('usbRunning'));
 assert.match(html,/id="usbBackup"[^>]*hidden>USB 백업 진행중/);
 context.fetch=async()=>({ok:false});await run('storageStatus()');assert(e('usbBackup').hidden);
 context.fetch=async()=>({ok:true,json:async()=>({...disk,usb_backup_active:false})});
 await run('storageStatus()');assert(e('usbBackup').hidden&&!e('statusBar').classList.contains('usbRunning'));
 record('USB work badge follows active transfer only and clears on status loss');
 assert(!html.includes('id="loopRecording"')&&!html.includes('id="deleteOldest"'));
 assert.match(html,/순환 녹화는 항상 켜져 있습니다/);
 const usbPosts=[],oldHidden=e('management').hidden;
 e('management').hidden=false;
 let usbJob={state:'idle'};
 context.fetch=async(url,opts={})=>{
  if(opts.method==='POST'){
   usbPosts.push([url,JSON.parse(opts.body)]);usbJob={state:'running',started:true};
   return {ok:true,json:async()=>usbJob};
  }
  return {ok:true,json:async()=>({backup:usbJob,policy:{delete_after_usb:true}})};
 };
 await run('storageStatus()');await run('storageStatus()');
 assert(!e('startUsbBackup').disabled);assert.equal(usbPosts.length,0);
 await e('startUsbBackup').listeners.click();await e('startUsbBackup').listeners.click();
 assert.deepEqual(usbPosts,[['/api/usb-backup',{action:'start'}]]);
 assert(e('startUsbBackup').disabled);
 for(const state of ['park_required','no_usb','partial','failed','complete']){
  usbJob={state,copied:2};await run('storageStatus()');
  assert(!e('startUsbBackup').disabled);assert(e('usbBackupState').textContent);
 }
 assert.match(e('usbBackupState').textContent,/백업 완료.*2개/);
 assert.equal(usbPosts.length,1);e('management').hidden=oldHidden;
 record('Only an explicit click starts one manual USB backup, with no automatic retry');
 const growthRequests=[];
 e('management').hidden=false;
 const prevUsbHidden=e('usbBackup').hidden;
 e('usbBackup').hidden=true;
 let growthCase='ready';
 context.fetch=async(url,opts={})=>{
  if(url==='/api/storage/expand'){
   const body=JSON.parse(opts.body);growthRequests.push(body);
   return {ok:true,json:async()=>({state:body.action==='expand'?'complete':growthCase,free:214e9,current:17e9,target:230e9,ticket:'one-use'})};
  }
  return {ok:true,json:async()=>({backup:{state:'idle'},policy:{},usb_backup_active:false})};
 };
 await run('storageStatus()');
 assert.deepEqual(growthRequests,[]);
 await e('checkStorageGrowth').listeners.click();
 assert.deepEqual(growthRequests,[{action:'check'}]);assert(!e('growthConfirm').hidden);
 assert(e('growStorage').disabled);assert.match(e('growthStatus').textContent,/17.00GB.*230.00GB/);
 await e('growStorage').listeners.click();assert.equal(growthRequests.length,1);
 e('growthConsent').checked=true;e('growthConsent').listeners.change();assert(!e('growStorage').disabled);
 e('cancelGrowth').listeners.click();assert(e('growthConfirm').hidden);assert(e('growStorage').disabled);
 await e('checkStorageGrowth').listeners.click();
 e('growthConsent').checked=true;e('growthConsent').listeners.change();
 await Promise.all([e('growStorage').listeners.click(),e('growStorage').listeners.click()]);
 assert.deepEqual(growthRequests.filter(r=>r.action==='expand'),[{action:'expand',confirm:'expand-data',ticket:'one-use'}]);
 assert.match(e('growthStatus').textContent,/확장 완료.*214.00GB/);assert(e('growthConfirm').hidden);
 growthCase='full';await e('checkStorageGrowth').listeners.click();
 assert(e('growthConfirm').hidden);assert.match(e('growthStatus').textContent,/이미 최대/);
 e('management').hidden=oldHidden;e('usbBackup').hidden=prevUsbHidden;
 record('Manual SSD preview, consent, cancel, single submission and fully expanded state');
 const originalTimeout=context.setTimeout;
 const gitInfo={branch:'example',head:'a'.repeat(40),target:'b'.repeat(40),behind:2},gitCalls=[];
 const gitDialog=e('commaGitDialog'),prompts=[],answers=[],rid='c'.repeat(32);
 let mismatched=false,declined=false;
 e('management').hidden=false;
 gitDialog.close=value=>{gitDialog.open=false;gitDialog.returnValue=value;gitDialog.onclose()};
 gitDialog.showModal=()=>{
  gitDialog.open=true;
  prompts.push([e('commaGitTitle').textContent,e('commaGitNo').textContent,e('commaGitYes').textContent]);
  assert(e('commaGitPull').disabled);
  const choice=answers.shift();
  if(choice==='escape')gitDialog.close(gitDialog.returnValue);
  else if(choice==='settings')run('setManagement(false)');
  else gitDialog.close(choice==='yes'?e('commaGitYes').value:'cancel');
 };
 context.setTimeout=fn=>fn();
 context.fetch=async(url,o={})=>{
  const b=o.body?JSON.parse(o.body):null;gitCalls.push(b?.action||url);
  if(b?.action==='pull')assert.deepEqual(b.expected,gitInfo);
  if(b?.action==='reboot'){
   assert.equal(url,'/api/comma-git');
   assert.deepEqual(b,{action:'reboot',request_id:rid,confirm:'yes'});
   return {ok:!declined,json:async()=>declined?{error:'정차 필요'}:{reboot_requested:true}};
  }
  return {ok:true,json:async()=>b?.action==='pull'?{request_id:rid}:url.includes('?request_id=')?{state:'verified',branch:'example',head:mismatched?gitInfo.head:gitInfo.target}:gitInfo};
 };
 const clickGit=async(...choices)=>{answers.push(...choices);await e('commaGitPull').onclick();assert.equal(answers.length,0)};
 await run('commaGit()');assert.match(e('commaGitState').textContent,/새 커밋 2개/);assert.equal(prompts.length,0);
 await clickGit('no');assert(!gitCalls.includes('pull'));
 mismatched=true;await clickGit('yes');assert.match(e('commaGitState').textContent,/결과가 다릅니다/);
 assert.equal(prompts.length,2);mismatched=false;
 for(const choice of ['no','escape','settings']){
  await clickGit('yes',choice);
  assert.deepEqual(prompts.at(-1),['재부팅하시겠습니까?','아니요','예']);
  assert.match(e('commaGitState').textContent,/깃풀 완료.*다음 콤마 재부팅/);
  assert(!gitCalls.includes('reboot'));e('management').hidden=false;
 }
 await clickGit('yes','yes');
 assert.match(e('commaGitState').textContent,/콤마에 재부팅을 요청/);
 assert.equal(gitCalls.filter(x=>x==='reboot').length,1);
 declined=true;await clickGit('yes','yes');
 assert.match(e('commaGitState').textContent,/깃풀 완료.*정차 필요/);assert(!run('powerBusy()'));
 assert.equal(gitCalls.filter(x=>x==='reboot').length,2);
 const previousPrompts=prompts.length;
 gitInfo.behind=0;gitInfo.head=gitInfo.target;await clickGit();
 assert.match(e('commaGitState').textContent,/최신 상태/);assert(!e('commaGitPull').disabled);
 context.fetch=async()=>({ok:false,json:async()=>({error:'차량 상태 확인 실패'})});
 await clickGit();assert.match(e('commaGitState').textContent,/차량 상태 확인 실패/);
 assert.equal(prompts.length,previousPrompts);
 e('management').hidden=oldHidden;context.setTimeout=originalTimeout;
 record('Only a verified manual pull and a separate Yes request one comma reboot; No, Escape and close leave it running');
 context.fetch=fetchBeforeStorage;
 record('recovered storage drops stale warning and late responses, preserves errors and recent confirmations');
 context.navigator={userAgent:'Android CarrotWeb/1'};
 e('openCarrotWeb').onclick();assert.equal(context.location.href,'/__carrot_web_open');
 context.location.href='http://127.0.0.1:18878/';context.navigator.userAgent='old app';
 e('openCarrotWeb').onclick();assert.equal(context.location.href,'http://127.0.0.1:18878/');
 assert(e('carrotWebHint').textContent.includes('0.1.11'));
 assert(html.indexOf('id="carrotWebPanel"')<html.indexOf('id="updates"'));record('Carrot Web top button and native capability gate');
 await run('setupStatus()');assert.equal(requests.length,0);assert.equal(redirects.length,0);record('read-only page startup');
 assert.equal(e('canvas').hidden,true);record('initial waiting before any frame');
 await show(frame(1));assert.equal(e('canvas').hidden,false);assert.equal(e('overlay').hidden,false);assert.equal(e('empty').hidden,true);
 assert.equal(e('canvas').width,960);assert.equal(e('canvas').height,540);assert.equal(e('overlay').width,960);record('raw image and scaled detections on separate layers');
 assert.equal(e('canvas').getContext().strokes,0);record('detection boxes never painted into retained raw image');
 const firstDraws=e('canvas').getContext().draws;
 clock+=400;await show(frame(1,420));assert.equal(e('canvas').getContext().draws,firstDraws);record('same frame avoids redundant decoding');
 clock+=400;run('renderContinuity()');assert.equal(e('overlay').style.opacity,'0');assert.equal(e('canvas').hidden,false);assert.equal(e('state').textContent,'실시간 영상');assert.equal(e('holdNotice').hidden,true);record('750ms detection expiry keeps video and stable short-gap status');
 await show(frame(1,0));assert.equal(e('overlay').style.opacity,'0');record('repeated frame cannot rejuvenate old detections');
 await show({fresh:false,state:'receiving',reason:'new result waiting'});assert.equal(e('canvas').hidden,false);assert.equal(e('empty').hidden,true);assert.equal(e('state').textContent,'실시간 영상');record('backend stale response does not blank video');
 clock+=900;run('renderContinuity()');assert.equal(e('holdNotice').hidden,false);assert.match(e('holdNotice').textContent,/마지막 영상/);assert.equal(e('canvas').hidden,false);record('long gap explicitly labels held image');
 await show(frame(2));assert.equal(e('holdNotice').hidden,true);assert.equal(e('overlay').hidden,false);record('new frame resumes without waiting-page flash');
 clock+=800;run("networkConnected=false;blank('재연결 중','network test')");assert.equal(e('canvas').hidden,false);assert.equal(e('overlay').style.opacity,'0');assert.match(e('holdNotice').textContent,/재연결/);record('network outage keeps last image but expires boxes');
 run('networkConnected=true');await show(frame(3,10,[]));assert.equal(e('objects').children.length,0);record('zero objects leaves clean image');
 decodeAdvance=900;await show(frame(4));decodeAdvance=0;assert.equal(e('overlay').style.opacity,'0');assert.equal(e('canvas').hidden,false);record('slow image decode cannot display stale detections');
 const sessionFrame=frame(1);sessionFrame.frame.session='b';await show(sessionFrame);assert.equal(e('overlay').hidden,false);record('new session index resets safely');
 for(let i=0;i<20;i++){clock+=500;await show(frame(10+i));clock+=400;await show({fresh:false,state:'receiving'});assert.equal(e('canvas').hidden,false);assert.equal(e('empty').hidden,true);assert.equal(e('state').textContent,'실시간 영상')}
 assert.equal(e('canvas').getContext().clears,0);record('20 alternating receiving/stale cycles never clear base video');
 await run('toggleFullscreen()');assert(e('viewerShell').classList.contains('theater'));assert.equal(e('fullscreen').textContent,'전체 화면 닫기');record('unsupported fullscreen uses viewport fallback');
 await run('toggleFullscreen()');assert(!e('viewerShell').classList.contains('theater'));record('fallback exit restores fitted layout');
 e('viewerShell').requestFullscreen=async()=>{throw Error('denied in embedded browser')};await run('toggleFullscreen()');assert(e('viewerShell').classList.contains('theater'));record('rejected native request keeps usable fallback');
 documentListeners.keydown({key:'Escape',preventDefault(){}});assert(!e('viewerShell').classList.contains('theater'));record('Escape exits fallback');
 e('viewerShell').requestFullscreen=async()=>{context.document.fullscreenElement=e('viewerShell');documentListeners.fullscreenchange()};
 context.document.exitFullscreen=async()=>{context.document.fullscreenElement=null;documentListeners.fullscreenchange()};
 await run('toggleFullscreen()');assert(e('viewerShell').classList.contains('theater'));await run('toggleFullscreen()');assert(!e('viewerShell').classList.contains('theater'));record('native fullscreen enter and exit');
 run('setManagement(true)');assert(!e('management').hidden);assert.equal(context.document.activeElement.id,'closeSettings');
 documentListeners.keydown({key:'Escape',preventDefault(){}});assert(e('management').hidden);assert.equal(context.document.activeElement.id,'openSettings');record('settings drawer focus and Escape');
 setup={supported:true,complete:true,reboot_required:false,manager_update_required:false,busy:false,boot_id:'boot-a'};await run('setupStatus()');assert(e('setupPanel').hidden);assert(!e('rebootDevice').disabled);record('reboot remains available after setup');
 setup.manager_update_required=true;await run('setupStatus()');assert(!e('setupPanel').hidden);assert.equal(e('installSetup').textContent,'설정 업데이트');record('manager upgrade controls preserved');
 update.progress={action:'update',state:'running',phase:'download',label:'다운로드',percent:42,elapsed_s:5,remaining_s:10,estimated_total_s:15,estimate_basis:'measured_rate'};
 await run('updateStatus()');assert.match(e('progressPercent').textContent,/42%/);assert.match(e('progressElapsed').textContent,/5초/);
 clock+=4000;run('renderProgress()');assert.match(e('progressElapsed').textContent,/9초/);assert.match(e('progressRemaining').textContent,/6초/);record('progress and times preserved');
 offline=true;await run('updateStatus()');assert.match(e('progressNote').textContent,/재연결/);assert.equal(e('updateMeter').value,42);offline=false;record('disconnected progress never advances percent');
 update.progress={...update.progress,action:'setup',state:'failed',label:'중단됨',percent:20,error:'차량 상태 확인 실패',remaining_s:null};await run('updateStatus()');
 assert.equal(e('updateMeter').value,20);assert.match(e('progressLabel').textContent,/관리자 설정/);assert.equal(e('progressTotal').textContent,'');assert.equal(e('updateTitle').textContent,'최신 버전입니다');record('failed manager setup separated from installed app state');
 update.restart_required=true;update.resident={running_revision:'2026.12.11.4',message:'정차·주행보조 해제 후 젯슨 재부팅'};await run('updateStatus()');assert.match(e('updateTitle').textContent,/인식 서비스 적용 대기/);assert(!e('updateNotice').hidden);assert.match(e('updateDetail').textContent,/2026.12.11.4/);assert.match(e('updateDetail').textContent,/재부팅/);update.restart_required=false;record('latest selected version does not hide old resident runtime');

 update.progress={...update.progress,state:'complete',percent:100,elapsed_s:12};await run('updateStatus()');clock+=10000;run('renderProgress()');assert.equal(e('updateMeter').value,100);assert.match(e('progressElapsed').textContent,/12초/);record('completed duration does not grow');
 update.progress=null;await run('updateStatus()');assert(e('updateProgress').hidden);record('removed progress record clears old card');
 update.restart_required=true;await run('updateStatus()');assert.match(e('jetsonHeaderVersion').textContent,/인식 구버전/);assert.match(e('jetsonHeaderVersion').title,/2026.12.11.4/);
 update.restart_required=false;await run('updateStatus()');assert.doesNotMatch(e('jetsonHeaderVersion').textContent,/구버전/);record('visible runtime mismatch clears only after matching status');
 context.confirm=()=>false;await run("setupAction('reboot')");assert.equal(requests.length,0);record('reboot cancellation sends nothing');
 context.confirm=()=>true;await run("setupAction('reboot')");assert.deepEqual(requests,[{url:'/api/setup',data:{action:'reboot'}}]);assert(storage.has('jetson-reboot'));assert(e('rebootDevice').disabled);record('reboot explicit confirmation and pending state preserved');
 setup.boot_id='boot-b';await run('setupStatus()');assert.match(e('deviceStatus').textContent,/재부팅 완료/);assert(!storage.has('jetson-reboot'));record('reboot completion detected');
 run(`checkPageVersion('bad',false);checkPageVersion('${version}',false);checkPageVersion('2099.12.31.1',true)`);assert.equal(redirects.length,0);record('no reload on same invalid or busy version');
 run("checkPageVersion('2099.12.31.1',false);checkPageVersion('2099.12.31.1',false)");assert.equal(redirects.length,1);assert.match(redirects[0],/ui=2099.12.31.1/);record('completed future update refreshes UI exactly once');

 update.operation={action:'update',state:'failed',time:100,error_code:'stale_vehicle_state',error:'carControl 수신 중단'};
 await run('updateStatus()');assert.match(e('updateActionStatus').textContent,/carControl 수신 중단/);assert.equal(e('updateActionStatus').dataset.state,'failed');record('old manager operation failure visibly reported even without progress');
 update.operation={action:'check',state:'complete',time:101};await run('updateStatus()');clock+=3000;await run('updateStatus()');assert.match(e('updateActionStatus').textContent,/carControl 수신 중단/);record('metadata polling and successful version check cannot erase update failure');
 await run("updateAction('update')");assert.match(e('updateActionStatus').textContent,/요청 접수/);record('button immediately acknowledges accepted update request');
 update.operation={action:'update',state:'running',time:102};await run('updateStatus()');assert.equal(e('updateActionStatus').dataset.state,'running');record('new worker operation replaces prior failure');
 update.operation={action:'update',state:'complete',time:103};await run('updateStatus()');assert.match(e('updateActionStatus').textContent,/작업 완료/);record('completed mutation explicitly confirmed');
 offline=true;await run("updateAction('update')");offline=false;await run('updateStatus()');assert.match(e('updateActionStatus').textContent,/요청 실패/);record('POST network failure persists through subsequent GET status');
 update.operation={action:'rollback',state:'failed',time:104,error:'정차 확인 실패'};await run('updateStatus()');assert.match(e('updateActionStatus').textContent,/이전 버전 복구 중단/);record('rollback failures remain visibly distinct');
 await run('updateStatus()');assert.match(e('maintenanceRule').textContent,/설정 업데이트/);record('older stable manager is not falsely labelled with new admission rule');
 update.activation_policy='offroad_or_verified_zero_speed_or_park_disengaged';await run('updateStatus()');assert.match(e('maintenanceRule').textContent,/정차 기준: 속도 0 또는 P단/);record('installed new manager advertises the active rule');
 update.perception_updates_supported=true;update.perception={version:'learn-1'};await run('updateStatus()');assert.match(e('perceptionUpdateDetail').textContent,/learn-1/);assert.match(e('perceptionUpdateDetail').textContent,/같은 업데이트/);record('perception learning version appears in the existing update panel');
 update.perception_updates_supported=false;await run('updateStatus()');assert.match(e('perceptionUpdateDetail').textContent,/관리자 설정/);record('legacy manager never claims model update support');

 update.deferred_install_supported=true;update.available=true;await run('updateStatus()');
 assert.match(e('applyUpdate').textContent,/수동 업데이트/);assert.match(e('maintenanceRule').textContent,/P단/);
 update.queued={manual:true,version:'v2'};update.operation={action:'update',state:'waiting_vehicle',time:105,error:'주차 대기'};
 await run('updateStatus()');assert.match(e('updateTitle').textContent,/파일 설치 완료.*예약 전/);
 assert(!e('repairManager').hidden);assert.match(e('maintenanceRule').textContent,/설정 업데이트/);
 const n=requests.length;context.confirm=()=>false;await e('repairManager').listeners.click();assert.equal(requests.length,n);
 context.confirm=()=>true;await e('repairManager').listeners.click();assert.deepEqual(requests.pop(),{url:'/api/setup',data:{action:'install'}});
 setup.manager_update_required=false;await run('setupStatus()');await run('updateStatus()');
 assert.match(html,/<div id="updateButtons"><button id="checkUpdate".*?<button id="repairManager".*?<button id="rollbackUpdate"/);
 assert(!e('repairManager').hidden&&!e('repairManager').disabled);
 await e('repairManager').listeners.click();assert.equal(requests.length,n);assert.match(e('managerResult').textContent,/최신/);
 offline=true;await run('updateStatus()');await e('repairManager').listeners.click();
 assert(!e('repairManager').hidden);assert.match(e('managerResult').textContent,/연결/);assert.equal(requests.length,n);
 offline=false;setup.reboot_required=true;await e('repairManager').listeners.click();
 assert.match(e('managerResult').textContent,/재부팅/);assert.equal(requests.length,n);
 setup.reboot_required=false;await run('setupStatus()');
 record('settings update button stays between version check and restore; a stale status never submits');
 record('a queued legacy folder is not a boot reservation, signed manager setup needs confirmation');
 assert(e('applyUpdate').hidden);assert.match(e('updateDetail').textContent,/v2/);
 update.queued={paused:true,manual:false,version:'v2'};await run('updateStatus()');
 assert(!e('applyUpdate').hidden);assert.match(e('updateTitle').textContent,/일시 정지/);
 update.activation_policy='install-now-activate-next-boot-v1';update.queued={version:'v2',installed:true,manual:false};
 update.version='v2';update.installed='v1';update.operation={action:'update',state:'waiting_reboot',time:106};
 await run('updateStatus()');assert.match(e('updateTitle').textContent,/설치 완료.*다음 젯슨 부팅/);
 assert.match(e('updateDetail').textContent,/v1.*v2/);assert(e('applyUpdate').hidden);assert.equal(e('updateNotice').textContent,'재부팅 대기');
 update.park_reboot_supported=true;update.park_reboot={phase:'waiting',message:'주행보조 해제 대기',viewer:false};
 await run('updateStatus()');assert.match(e('updateTitle').textContent,/설치 완료.*P단/);assert.match(e('maintenanceRule').textContent,/5초/);
 assert.match(e('updateDetail').textContent,/v1.*v2/);assert.equal(e('updateNotice').textContent,'P단 대기');
 update.manager_version='2026.12.15.mobile18';
 delete update.park_reboot;await run('updateStatus()');
 assert.match(e('maintenanceRule').textContent,/오프로드.*5초.*젯슨 전체가 자동 재부팅/);
 update.park_reboot={phase:'waiting',message:'오프로드 또는 P단 대기',offroad_supported:true};
 await run('updateStatus()');assert.match(e('updateTitle').textContent,/P단 또는 콤마 오프로드/);
 assert.match(e('maintenanceRule').textContent,/오프로드.*5초/);assert(e('rebootUpdate').hidden);
 update.park_reboot={phase:'notice',message:'콤마 오프로드 확인 중',mode:'offroad',offroad_supported:true};
 await run('updateStatus()');assert.match(e('updateTitle').textContent,/오프로드 확인 중/);
 assert.equal(e('updateNotice').textContent,'재부팅 예정');assert(e('rebootUpdate').hidden);
 assert.match(e('maintenanceRule').textContent,/젯슨 전체가 자동 재부팅/);
 record('Offroad countdown for a full Jetson reboot after a verified installation');
 update.manager_version='2026.12.15.mobile17';
 update.park_reboot={phase:'waiting',reason:'park_offroad',message:'콤마 오프로드',manual_available:true};
 await run('updateStatus()');assert.match(e('managerDetail').textContent,/mobile17.*예약됨/);
 assert.match(e('updateTitle').textContent,/재부팅 후 적용/);assert(!e('rebootUpdate').hidden&&!e('rebootUpdate').disabled);
 assert.match(e('updateDetail').textContent,/오프로드/);assert(!e('updateTitle').textContent.includes('P단'));
 context.confirm=()=>false;await e('rebootUpdate').listeners.click();assert.equal(requests.length,n);
 context.confirm=()=>true;await e('rebootUpdate').listeners.click();assert.deepEqual(requests.pop(),{url:'/api/setup',data:{action:'reboot'}});
 setup.boot_id='boot-c';await run('setupStatus()');
 update.park_reboot={phase:'waiting',reason:'assistance_engaged',message:'조향 제어 작동 중',manual_available:false};
 await run('updateStatus()');assert(e('rebootUpdate').hidden);assert.match(e('updateDetail').textContent,/조향/);
 record('offroad shows a confirmed manual path, assistance blocks it');
 update.park_reboot={phase:'waiting',message:'주행보조 해제 대기',viewer:false};
 const slot=update.queued;delete update.queued;update.park_reboot.viewer=true;
 await run('updateStatus()');assert.match(e('updateTitle').textContent,/안드로이드.*P단/);
 for(const [phase,label] of [['notice','재부팅 예정'],['usb','백업 대기'],['failed','재부팅 보류']]){
  update.park_reboot.phase=phase;update.park_reboot.message='test '+phase;
  await run('updateStatus()');assert.equal(e('updateTitle').textContent,'test '+phase);assert.equal(e('updateNotice').textContent,label);
 }
 record('P-only reboot states for installed Jetson or standalone Android releases');
 update.queued=slot;delete update.park_reboot;delete update.park_reboot_supported;
 update.queued.paused=true;await run('updateStatus()');assert(!e('applyUpdate').hidden);assert.match(e('updateTitle').textContent,/보류/);
 delete update.activation_policy;delete update.queued;delete update.deferred_install_supported;record('download, queued, and disabled auto-install are distinct');
 await show(frame(100,10,[{box:[10,20,300,200],label:'car',confidence:.91}]));
 assert.match(e('screenDetail').textContent,/영상 준비/);assert.match(e('screenObjects').textContent,/car 91%/);record('video details mirror the actual fresh frame');
 clock+=800;run('renderContinuity()');assert.match(e('screenDecision').textContent,/인식 결과 대기/);assert.equal(e('screenObjects').textContent,'');record('video detail labels expire with stale boxes');
 e('showScreenDetails').checked=false;e('showScreenDetails').listeners.change();assert(e('screenDetails').hidden);assert.equal(storage.get('jetson-show-details'),'false');
 e('showScreenDetails').checked=true;e('showScreenDetails').listeners.change();assert(!e('screenDetails').hidden);record('video details toggle persists without changing frame');
 update.automatic={supported:true,enabled:true,message:'다운로드 완료 · 정차 확인 대기'};await run('updateStatus()');assert(e('automaticUpdates').checked);assert.match(e('automaticDetail').textContent,/정차/);
 e('automaticUpdates').checked=false;await e('automaticUpdates').listeners.change();assert.deepEqual(requests.at(-1),{url:'/api/update',data:{action:'automatic',enabled:false}});record('automatic updates can be disabled by explicit settings request');
 const beforeCutin=requests.length;
 for(const checked of [true,false])await e('cutinEnabled').listeners.change({target:{checked}});
 assert.deepEqual(requests.slice(beforeCutin),[true,false].map(enabled=>({url:'/api/cutin-observer',data:{enabled}})));
 offline=true;await run('cutinRequest()');assert(!e('cutinError').hidden);
 offline=false;await run('cutinRequest()');assert(e('cutinError').hidden);
 record('cut-in display has stable help, separate error recovery and no track control requests');
 const canvasDraws=e('canvas').getContext().draws;run('syncScreenDetails()');assert.equal(e('canvas').getContext().draws,canvasDraws);record('text changes do not redraw retained image');
 clock+=100;await show(frame(100));const imageAt=run('lastImageAt'),draws=e('canvas').getContext().draws;
 clock+=100;await show({fresh:true,unchanged:true,server_wait_ms:200});
 assert.equal(run('lastImageAt'),imageAt);assert.equal(e('canvas').getContext().draws,draws);record('unchanged heartbeat neither redraws nor rejuvenates image');
 assert.match(e('timing').textContent,/수신 후 약/);assert.doesNotMatch(e('timing').textContent,/Infinity|NaN/);record('display age explicitly starts at Jetson receipt');
 context.frameData=frame(101);context.frameData.frame.receive_to_result_ms=170;context.frameData.transfer_ms=12;context.arrival=clock;
 await run('(async()=>{await draw(frameData,generation,arrival);await drawRecognition(frameData,generation,arrival)})()');assert.match(e('decision').textContent,/수신→결과 170ms/);assert.match(e('detail').textContent,/통신 약 12ms/);assert.match(e('detail').textContent,/촬영→수신 미측정/);record('processing and display transfer are distinguished from camera capture latency');
 const overlayStrokes=e('overlay').getContext().strokes;
 for(let n=0;n<5;n++){
  clock+=60;context.frameData=frame('video-'+n,20);context.arrival=clock;
  await run('draw(frameData,generation,arrival)');
 }
 assert.equal(e('overlay').getContext().strokes,overlayStrokes);
 assert.match(e('screenObjects').textContent,/car 90%/);
 record('faster video does not repaint or clear unchanged recognition layers');
 const next=frame('video-6');next.frame.session='new-camera';context.frameData=next;
 await run('draw(frameData,generation,arrival)');
 assert.equal(e('screenObjects').textContent,'');assert.equal(e('overlay').style.opacity,'0');
 context.frameData=frame(120);await run('drawRecognition(frameData,generation,arrival)');
 assert.equal(e('screenObjects').textContent,'');assert.equal(run('overlayRecord'),null);
 const late=frame(121,620);late.frame.session='new-camera';context.frameData=late;context.arrival=clock;
 await run('drawRecognition(frameData,generation,arrival)');assert.match(e('screenObjects').textContent,/car 90%/);
 clock+=130;run('renderContinuity()');assert.equal(e('screenObjects').textContent,'');
 assert.equal(e('canvas').hidden,false);assert.equal(e('overlay').style.opacity,'0');
 record('session changes discard delayed detections and display expires at 750ms from receipt, not decode');
 update.completion={stage:'manager_required',message:'관리자 준비 필요 · USB 연결 확인 대기'};update.available=true;
 update.operation={action:'update',state:'pending_completion',error:update.completion.message};
 await run('updateStatus()');assert(!e('applyUpdate').disabled);assert.match(e('updateTitle').textContent,/관리자 준비 필요/);assert.match(e('updateActionStatus').textContent,/USB 연결 확인/);record('old manager hold shows the cause and allows a corrective app update');
 update.completion={stage:'comma_pending',request_id:'chain-a',message:'콤마 Git Pull 명령 전송 대기'};
 update.operation={action:'update',state:'pending_completion',error:'콤마 Git Pull 명령 전송 대기'};
 await run('updateStatus()');assert.equal(e('updateCompletionNotice').hidden,true);assert(e('applyUpdate').disabled);assert(e('rebootDevice').disabled);assert.match(e('updateTitle').textContent,/필수 업데이트/);record('mandatory pull blocks bypass and cannot display completion');
 update.completion.stage='reboot_notice';await run('updateStatus()');assert.equal(e('updateCompletionNotice').hidden,false);assert.equal(e('completionTitle').textContent,'재부팅합니다.');assert(e('completionClose').hidden);assert.match(e('completionDetail').textContent,/명령을 전송했습니다/);assert.doesNotMatch(e('completionDetail').textContent,/콤마 업데이트가 완료/);record('before reboot notice reports command delivery without claiming Git success');
 offline=true;await run('updateStatus()');assert.equal(e('completionTitle').textContent,'재부팅합니다.');assert.equal(e('updateCompletionNotice').hidden,false);offline=false;record('disconnect retains pending reboot notification');
 update.completion.stage='waiting';update.completion.message='차량 정차 대기';await run('updateStatus()');assert(e('updateCompletionNotice').hidden);assert(!e('finishUpdate').hidden);record('movement withdraws reboot notice and offers guarded retry');
 update.completion.stage='verifying_boot';await run('updateStatus()');assert.equal(e('completionTitle').textContent,'재부팅합니다.');assert(e('completionClose').hidden);record('boot verification is not a completion notice');
 update.completion.stage='complete';update.operation={action:'update',state:'complete',time:200};await run('updateStatus()');assert.equal(e('completionTitle').textContent,'재부팅을 완료했습니다');assert(!e('completionClose').hidden);record('verified completion shows exact requested message');
 e('completionClose').listeners.click();await run('updateStatus()');assert(e('updateCompletionNotice').hidden);record('acknowledged completion does not reopen on polling');
 update.completion.request_id='chain-b';await run('updateStatus()');assert(!e('updateCompletionNotice').hidden);record('a later completed update gets its own notification');
 update.video_connection={packets_received:0,road:{usb_supported:true,source:'usb_road',usb_frames:52,usb_attempts:1,
   rtp_frames:0,sender_at_stall:{recv_calls:1,encoded_frames:0,rtp_sent:0}}};
 await run('diagnosticStatus()');assert.match(e('diagnosticText').textContent,/USB 도로 카메라/);
 assert.match(e('diagnosticText').textContent,/USB 수신 52프레임/);
 assert.match(e('diagnosticText').textContent,/송신기에 H.264 프레임이 도착하지/);
 Object.assign(update.video_connection.road.sender_at_stall,{encoded_frames:4,rtp_sent:10});
 await run('diagnosticStatus()');assert.match(e('diagnosticText').textContent,/젯슨 수신량이 0/);
 update.video_connection.packets_received=10;
 await run('diagnosticStatus()');assert.match(e('diagnosticText').textContent,/표시할 프레임이 없/);
 record('recovery path distinguishes missing encoder data, missing RTP and undecoded video');
 update.resident={enabled:true,control_cadence:{limit_fps:20,reason:'camera',measured_fps:19.7}};
 await run('diagnosticStatus()');
 assert.match(e('diagnosticText').textContent,/YOLO 인식 19.7fps · 상한 20fps · 트랙 보조/);
 update.resident.control_cadence={limit_fps:10,reason:'busy',measured_fps:9.8};
 await run('diagnosticStatus()');
 assert.match(e('diagnosticText').textContent,/YOLO 인식 9.8fps · 상한 10fps · 처리 지연으로 일시 조절/);
 update.resident.control_cadence={balanced:true,limit_fps:12,reason:'balanced',measured_fps:11.8,gpu_avg_pct:68,gpu_wait_ms:6.4};
 update.track={camera_cadence:{accepted_hz:9.7,max_accepted_gap_ms:150}};
 update.signal_cadence={ready:true,completed:12,deferred:1};
 await run('diagnosticStatus()');
 assert.match(e('diagnosticText').textContent,/11.8fps · 목표 12fps · 균형 우선/);
 assert.match(e('diagnosticText').textContent,/GPU 2초 평균 68% · GPU 대기 6.4ms/);
 assert.match(e('diagnosticText').textContent,/콤마 수락 9.7fps · 최장 수락 간격 150ms/);
 assert.match(e('diagnosticText').textContent,/신호등 최대 4fps · 표시용 분석 12건 · 보류 1건/);
 Object.assign(update.resident.control_cadence,{limit_fps:16,reason:'headroom'});
 await run('diagnosticStatus()');
 assert.match(e('diagnosticText').textContent,/목표 16fps · 인식 빈도 우선/);
 record('Adaptive target, actual result frequency, admission and preview counters remain distinct');
 delete update.track;delete update.signal_cadence;
 delete update.resident;
 record('YOLO completed FPS and temporary load limit are distinct');
 const road=update.video_connection.road;
 Object.assign(road,{primary:'usb_road',source:'usb_road',sender_at_connect:{encoded_frames:0},usb_returns:1,fallback_count:2});
 await run('diagnosticStatus()');
 assert.match(e('diagnosticText').textContent,/USB 도로 카메라 \(기본\)/);
 assert.match(e('diagnosticText').textContent,/예비 전환 2회 · USB 복귀 1회/);
 assert.match(e('diagnosticText').textContent,/예비 영상이 아직/);
 road.source='webrtc';road.rtp_frames=20;
 await run('diagnosticStatus()');
 assert.match(e('diagnosticText').textContent,/WebRTC \(예비\)/);
 assert(!e('diagnosticText').textContent.includes('예비 영상이 아직'));
 record('USB primary, WebRTC standby and return counters');
 run('paneWidth=300;paneHeight=210;globalThis.devicePixelRatio=1.5');
 const stamp=frame(991);stamp.delivery={sent_fps:19.8,window:6};
 stamp.frame.source_fps=20;stamp.frame.preview_fps=20;
 context.sample=stamp;clock+=400;
 run('receiveVideo(sample,performance.now()-50,false);receiveVideo(sample,performance.now(),true)');
 await show(stamp);
 for(const id of ['canvas','roadCanvas','overlay','roadOverlay']){
  assert.equal(e(id).width,480);assert.equal(e(id).height,270);
 }
 assert.match(e('screenDetail').textContent,/입력 20.0fps.*전송 19.8fps.*뷰어 수신 20.0fps/);
 assert.match(e('delivery').textContent,/디코딩.*그리기.*480×270.*6장.*교체 1장/);
 record('two fitted panes and overlays align with separate input, send, receive, replace and draw diagnostics');
 run('paneWidth=900;paneHeight=800');
 await show(frame(992));assert.equal(e('canvas').width,960);
 run('for(let i=0;i<4;i++)renderCost(50)');
 await show(frame(993));assert.equal(e('canvas').width,640);assert.equal(e('roadOverlay').width,640);
 run('for(let i=0;i<100;i++)renderCost(15)');
 await show(frame(994));assert.equal(e('canvas').width,960);
 clock+=1600;run('renderContinuity()');assert.equal(e('delivery').textContent,'영상 수신 대기 중');
 record('sustained viewer load reduces work, recovery restores native detail and stale statistics expire');
 assert(track.includes('id="trafficSignalEnabled" checked'));
 assert.equal(e('trafficSignalEnabled').checked,true);
 const originalFetch=context.fetch;
 let signalPayload={state:'candidate',kind:'green',session:'a',index:90,age_ms:25,box:[.35,.42,.2,.12],score:.81,jpeg:'fake'};
 context.fetch=async(url,opts)=>{
  assert.equal(url,'/api/traffic-signal');assert.equal(opts.headers['X-Viewer-Signal'],'1');
  return {ok:true,json:async()=>signalPayload};
 };
 await show(frame(995));await run('signalPoll()');
 const signalCheckView=(kind,empty,score='점수 —')=>{
  assert(!e('signalPanel').hidden);assert(!e('signalZoom').hidden);
  assert.equal(e('signalCanvas').hidden,empty);assert.equal(e('signalBlank').hidden,!empty);
  assert.equal(e('signalPanel').dataset.kind,kind);assert.equal(e('signalScore').textContent,score);
 };
 signalCheckView('green',false,'점수 0.810');
 assert.equal(e('signalCanvas').getContext().strokes,1);
 signalPayload.state='uncertain';await run('signalPoll()');signalCheckView('',false);
 signalPayload.state='empty';await run('signalPoll()');signalCheckView('',true);
 signalPayload.state='candidate';signalPayload.kind='red';await run('signalPoll()');signalCheckView('red',false,'점수 0.810');
 clock+=760;run('signalCheck()');signalCheckView('',true);
 await show(frame(996));signalPayload.session='b';await run('signalPoll()');signalCheckView('',true);
 signalPayload.session='a';signalPayload.age_ms=760;await run('signalPoll()');signalCheckView('',true);
 signalPayload.age_ms=0;
 let resumeSignal;
 context.fetch=()=>new Promise(resolve=>{resumeSignal=resolve});
 const pendingSignal=run('signalPoll()');
 e('trafficSignalEnabled').checked=false;e('trafficSignalEnabled').listeners.change();
 resumeSignal({ok:true,json:async()=>signalPayload});await pendingSignal;signalCheckView('',true);
 assert.equal(e('signalState').textContent,'꺼짐');assert.equal(storage.get('jetson-traffic-signal'),'false');
 context.fetch=originalFetch;
 record('fixed signal slot, lamp and zoom expiry, conflict and stale session handling, local opt-out cancels pending results');
 const result={passed:true,checks:checks.length,cases:checks,real_device:false};console.log(result);
})().catch(error=>{console.error(error);process.exitCode=1});

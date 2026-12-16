const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'wifi_view.html'),'utf8'),version=html.match(/const UI_VERSION='([^']+)'/)[1];
const elements=new Map(),posts=[],storage=new Map(),checks=[];
for(const [,id] of html.matchAll(/id="([^"]+)"/g)){
 const paint={clearRect(){},drawImage(){},strokeRect(){},save(){},restore(){},scale(){},fillRect(){},fillText(){},measureText(){return{width:8}}};
 elements.set(id,{id,hidden:true,disabled:false,checked:false,textContent:'',dataset:{},style:{},listeners:{},value:'',
  classList:{toggle(){},contains(){return false}},addEventListener(k,f){this.listeners[k]=f},setAttribute(){},getContext(){return paint},
  replaceChildren(...children){this.children=children},focus(){},querySelectorAll(){return[]},getClientRects(){return[{}]}});
}
let offline=false,confirm=true,reject=false;
const models=Object.entries({'comma-internal':'콤마 내장','cd210-research':'CD210',n16:'N16 Nav',
 'flip-flop':'Flip Flop','light-speed':'Light speed','light-speed-2':'Light speed 2'}).map(([id,name])=>({id,name}));
let model={ok:true,models,mode:'comma-local-yolo-v1',effective_name:'콤마 내장',selected_name:'콤마 내장',read_only:true,local_running:false,vehicle_mode:'offroad',jetson_prepared:true,paired:true};
const ctx={document:{getElementById:id=>{assert(elements.has(id),id);return elements.get(id)},createElement:()=>({}),addEventListener(){}},
 performance:{now:()=>100},AbortController,AbortSignal,URL,Image:class{async decode(){}},console,
 location:{href:'http://192.168.55.55:8787/',hash:'',replace(){},assign(){}},history:{},
 localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},
 sessionStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)},
 setInterval(){},setTimeout(){},clearTimeout(){},confirm:()=>confirm,
 fetch:async(url,options={})=>{
  if(url.startsWith('/api/frame'))return new Promise(()=>{});
  if(offline)throw Error('USB 연결 끊김');
  if(options.method==='POST'){
   assert.equal(url,'/api/driving-model');
   const body=JSON.parse(options.body);posts.push(body);
   assert.equal(body.expected,model.selection_revision);
   if(reject)return{ok:false,json:async()=>({ok:false,error:'정차 필요'})};
   if(body.action==='install'){
    model.springbok_ready=true;
    return {ok:true,json:async()=>({ok:true,installed:'springbok'})};
   }
   if(body.action==='reboot')return{ok:true,json:async()=>({ok:true,reboot_requested:true})};
   Object.assign(model,{selected:body.model,selected_name:models.find(m=>m.id===body.model).name,
    selection_revision:model.selection_revision+'x',reboot_required:body.model!==model.effective});
  }
  const data=url==='/api/driving-model'?model:url==='/api/update'?{installed:version,available:false}:{};
  return{ok:true,json:async()=>({...data})};
 }};
vm.createContext(ctx);vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],ctx);
const run=s=>vm.runInContext(s,ctx),e=id=>elements.get(id);
(async()=>{
 await new Promise(resolve=>setImmediate(resolve));
 const status=()=>e('drivingModelStatus').textContent;
 function header(current,next=''){
  assert.equal(e('drivingModelHeader').textContent,'주행모델 '+current);
  assert.equal(e('nextDrivingModel').hidden,!next);
  assert.equal(e('nextDrivingModel').textContent,next?'재부팅 후 '+next:'');
  assert.equal(e('jetsonHeaderVersion').textContent,'젯슨 v'+version);
 }
 header('콤마 내장');
 assert.match(status(),/정차 대기.*준비 완료.*연결됨/);
 assert(e('drivingModelSelect').disabled&&e('saveDrivingModel').disabled&&e('applyDrivingModel').hidden&&e('applyDrivingModel').disabled);
 model.local_running=true;model.paired=false;
 await run('drivingModelStatus()');assert.match(status(),/실행 중.*연결 대기/);
 model.selected_name='N16 Nav';model.reboot_required=true;
 await run('drivingModelStatus()');header('콤마 내장','N16 Nav');
 model.mode='jetson-driving-v1';model.effective_name='N16 Nav';model.external_active=false;model.reboot_required=false;
 await run('drivingModelStatus()');assert.match(status(),/N16 Nav 대기.*콤마 내장 실행 중/);
 header('N16 Nav (내장 사용 중)');
 model.external_active=true;model.reboot_required=true;model.selected_name='Light speed 2';
 await run('drivingModelStatus()');assert.match(status(),/N16 Nav 실행 중.*변경 예약됨/);
 header('N16 Nav','Light speed 2');
 offline=true;await run('drivingModelStatus()');header('확인 불가');
 offline=false;model.local_running=false;model.external_active=false;model.reboot_required=false;
 model.effective_name=model.selected_name;
 await run('drivingModelStatus()');header('Light speed 2');
 model.selected_name='콤마 내장';model.reboot_required=true;
 await run('drivingModelStatus()');header('Light speed 2','콤마 내장');
 model.mode='legacy';await run('drivingModelStatus()');assert.match(status(),/업데이트/);
 header('확인 불가');
 offline=true;await run('drivingModelStatus()');assert.match(status(),/미확인.*USB 연결 끊김/);
 assert.deepEqual(posts,[]);
 offline=false;
 Object.assign(model,{mode:'comma-local-yolo-v1',effective:'comma-internal',effective_name:'콤마 내장',
  selected:'comma-internal',selected_name:'콤마 내장',selection_revision:'a',read_only:false,reboot_required:false});
 const select=e('drivingModelSelect'),save=e('saveDrivingModel'),action=e('drivingModelAction');
 const apply=e('applyDrivingModel'),ok=e('confirmModelReboot'),cancel=e('cancelModelReboot'),prompt=e('modelRebootConfirm');
 const choose=key=>{select.value=key;select.listeners.change()};
 const update=()=>run('drivingModelStatus()');
 await update();
 assert.equal(select.children.length,6);
 model.models=[...models,{id:'scarab',name:'Scarab'}];
 await update();
 assert.equal(select.children.length,7);
 model.models.push({id:'springbok',name:'Springbok'});
 await update();assert.equal(select.children.length,8);
 choose('springbok');assert.equal(save.textContent,'Springbok 설치');
 assert.match(e('drivingModelRule').textContent,/831MB/);
 const meter=e('modelInstallMeter'),box=e('modelInstallProgress'),stage=e('modelInstallStage');
 assert(box.hidden);
 reject=true;await save.listeners.click();reject=false;
 assert(box.hidden&&!save.disabled);assert.match(action.textContent,/정차/);assert.equal(posts.pop().action,'install');
 const progress={model:'springbok',stage:'model',received:415531107,total:831062214};
 // A reloaded page can follow an active installation without posting again.
 model.busy=true;model.install_progress=progress;select.value='comma-internal';
 await update();assert(!box.hidden&&select.disabled&&save.disabled);
 assert.equal(select.value,'springbok');assert.equal(meter.value,50);
 model.busy=false;model.install_progress=null;await update();assert(box.hidden&&!save.disabled);
 assert.match(action.textContent,/완료되지 않/);
 const normalFetch=ctx.fetch,normalTimer=ctx.setTimeout;
 let finish,nextPoll,late;
 ctx.setTimeout=fn=>{nextPoll=fn};
 ctx.fetch=async(url,opts={})=>{
  if(opts.method==='POST')await new Promise(resolve=>{finish=resolve});
  if(url==='/api/driving-model?progress=1'){
   assert.equal(opts.cache,'no-store');
   if(offline)throw Error('offline');
   return {ok:true,json:async()=>({install_progress:{...progress}})};
  }
  return normalFetch(url,opts);
 };
 const installing=save.listeners.click();
 assert(!box.hidden&&save.disabled&&select.disabled);assert.equal(meter.value,0);
 assert.match(stage.textContent,/준비/);await save.listeners.click();
 await nextPoll();assert.equal(meter.value,50);assert.equal(e('modelInstallPercent').textContent,'50%');
 assert.equal(e('modelInstallSize').textContent,'415 / 831 MB');assert.match(stage.textContent,/다운로드/);
 offline=true;await nextPoll();offline=false;
 assert.equal(meter.value,50);assert.match(stage.textContent,/다시 확인/);
 progress.stage='verify';progress.received=progress.total;
 await nextPoll();assert.equal(meter.value,99);assert.match(stage.textContent,/검증/);
 progress.stage='register';
 await nextPoll();assert.equal(meter.value,99);assert.match(stage.textContent,/등록/);
 ctx.fetch=()=>new Promise(resolve=>{late=()=>resolve({ok:true,json:async()=>({install_progress:progress})})});
 const delayed=nextPoll();ctx.fetch=normalFetch;ctx.setTimeout=normalTimer;
 finish();await installing;late();await delayed;
 assert(!box.hidden);assert.equal(meter.value,100);assert.match(stage.textContent,/완료/);
 assert.equal(posts.length,1);assert.equal(posts.pop().action,'install');
 assert.equal(select.value,'springbok');assert.equal(save.textContent,'모델 선택 저장');
 assert.equal(model.selected,'comma-internal');assert(apply.hidden);
 choose('scarab');
 assert(box.hidden);
 assert.match(action.textContent,/내비게이션 경로 입력/);
 Object.assign(model,{effective:'scarab',effective_name:'Scarab',selected:'scarab',selected_name:'Scarab',selection_revision:'scarab-boot'});
 await update();header('Scarab');assert.match(status(),/콤마 Scarab/);
 Object.assign(model,{effective:'comma-internal',effective_name:'콤마 내장',selected:'comma-internal',selected_name:'콤마 내장',selection_revision:'a'});
 await update();
 assert.equal(select.value,'comma-internal');assert(!select.disabled&&save.disabled);
 choose('n16');await update();assert.equal(select.value,'n16');assert(!save.disabled);
 assert.deepEqual(posts,[]);
 const baseFetch=ctx.fetch;let release;
 ctx.fetch=async(url,opts={})=>{
  if(url!=='/api/driving-model'||opts.method==='POST')return baseFetch(url,opts);
  const old={...model};
  return new Promise(resolve=>{release=()=>resolve({ok:true,json:async()=>old})});
 };
 const poll=update();
 ctx.fetch=baseFetch;
 const first=save.listeners.click();assert(save.disabled&&select.disabled);
 await save.listeners.click();await first;release();await poll;
 assert.deepEqual(posts,[{action:'select',model:'n16',expected:'a'}]);
 assert.equal(select.value,'n16');assert(save.disabled);header('콤마 내장','N16 Nav');
 assert.match(action.textContent,/저장했습니다/);
 assert(!apply.hidden&&apply.disabled);assert.match(e('drivingModelRule').textContent,/Git Pull/);
 model.reboot_supported=true;await update();assert(!apply.disabled);
 await apply.listeners.click();assert(!prompt.hidden&&!ok.disabled);assert.match(e('modelRebootPrompt').textContent,/N16 Nav.*콤마.*젯슨.*3초/);
 cancel.listeners.click();assert(prompt.hidden&&ok.disabled);await ok.listeners.click();assert.equal(posts.length,1);
 apply.listeners.click();choose('flip-flop');assert(prompt.hidden&&ok.disabled&&apply.disabled);
 choose('n16');apply.listeners.click();model.read_only=true;model.reason='주행보조를 해제하세요.';
 await update();assert(select.disabled&&save.disabled);assert.equal(select.value,'n16');
 assert(apply.disabled&&prompt.hidden&&ok.disabled);await ok.listeners.click();
 assert.match(action.textContent,/주행보조/);await save.listeners.click();assert.equal(posts.length,1);
 model.read_only=false;await update();
 for(const state of ['setupBusy','updateBusy','completionPending','powerRequestBusy']){
  run(state+'=true');apply.listeners.click();assert(prompt.hidden&&apply.disabled);
  run(state+'=false');
 }
 e('usbBackup').hidden=false;apply.listeners.click();assert(prompt.hidden&&apply.disabled);
 e('usbBackup').hidden=true;apply.listeners.click();assert(!prompt.hidden);
 run('setManagement(false)');assert(prompt.hidden&&ok.disabled);
 apply.listeners.click();assert(!prompt.hidden);
 model.selected='light-speed';model.selected_name='Light speed';model.selection_revision='c';
 await update();assert.equal(select.value,'light-speed');assert(save.disabled&&prompt.hidden&&ok.disabled);
 choose('flip-flop');reject=true;await save.listeners.click();
 assert.equal(select.value,'light-speed');assert.match(action.textContent,/정차/);assert(save.disabled);
 reject=false;choose('comma-internal');await save.listeners.click();
 assert.match(action.textContent,/예약을 취소/);header('콤마 내장');
 choose('n16');offline=true;await update();assert(select.disabled&&save.disabled);
 offline=false;await update();assert.equal(select.value,'comma-internal');assert(save.disabled);
 assert.equal(posts.length,3);
 assert(posts.every(p=>p.action==='select'));
 assert(apply.hidden&&apply.disabled);
 choose('n16');await save.listeners.click();
 assert(!apply.hidden&&!apply.disabled);const expected=model.selection_revision;
 apply.listeners.click();reject=true;await ok.listeners.click();
 assert.match(action.textContent,/정차/);assert.equal(posts.length,5);
 assert(prompt.hidden&&ok.disabled);reject=false;await update();await ok.listeners.click();assert.equal(posts.length,5);
 apply.listeners.click();
 const request=ok.listeners.click();assert(ok.disabled&&apply.disabled&&select.disabled&&save.disabled);
 await ok.listeners.click();await request;
 assert.equal(posts.length,6);
 assert.deepEqual(posts[5],{action:'reboot',model:'n16',expected,confirm:'both'});
 assert.match(action.textContent,/두 기기에 재부팅을 요청/);assert(ok.disabled&&apply.disabled);
 assert(!html.includes('cpuTrialStart')&&!html.includes('/api/cpu-trial'));
 run("showVehicleProcessor({device:'cpu',measured_fps:11.8,limit_fps:12})");
 assert.match(e('vehicleProcessor').textContent,/YOLO26n.*CPU 4스레드.*512×320.*11.8fps.*12fps/);
 run("showVehicleProcessor({device:'gpu',fallback:'ImportError'})");
 assert.match(e('vehicleProcessor').textContent,/YOLO26s.*GPU.*CPU 준비 실패/);
 run("showVehicleProcessor(null)");
 assert.doesNotMatch(e('vehicleProcessor').textContent,/YOLO26s|YOLO26n/);
 console.log(JSON.stringify({passed:true,checks:['CPU live backend','headers','pending','fallback','USB loss','legacy status','legacy choices, Scarab and separate Springbok installation',
  'install progress, reconnect, verification and late response','preserve draft','explicit save only','late poll','duplicate tap','vehicle gate','Carrot Web change',
  'rejected save','cancel pending','reconnect','no automatic reboot','older comma','cancel','update and USB locks','edited model invalidates confirmation','two-device confirmation','no retry'],real_device:false}));
})().catch(e=>{console.error(e);process.exitCode=1});

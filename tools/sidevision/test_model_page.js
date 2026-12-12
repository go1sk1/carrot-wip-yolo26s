const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'wifi_view.html'),'utf8'),version=html.match(/const UI_VERSION='([^']+)'/)[1];
const elements=new Map(),posts=[],storage=new Map(),checks=[];
for(const [,id] of html.matchAll(/id="([^"]+)"/g)){
 const paint={clearRect(){},drawImage(){},strokeRect(){},save(){},restore(){},scale(){},fillRect(){},fillText(){},measureText(){return{width:8}}};
 elements.set(id,{id,hidden:true,disabled:false,checked:false,textContent:'',dataset:{},style:{},listeners:{},value:'',
  classList:{toggle(){},contains(){return false}},addEventListener(k,f){this.listeners[k]=f},setAttribute(){},getContext(){return paint},
  replaceChildren(...children){this.children=children},focus(){},querySelectorAll(){return[]},getClientRects(){return[{}]}});
}
let offline=false,confirm=true,fail=false,deferStatus=false;
const pendingStatus=[];
let model={eligible:true,boot_id:'comma-a',jetson_boot_id:'jetson-a',selected:'cd210-research',effective:'cd210-research',
 models:[['cd210-research','CD210'],['n16','N16 Nav'],['flip-flop','Flip Flop'],['light-speed','Light speed'],['light-speed-2','Light speed 2']].map(([id,name])=>({id,name,noo:id==='n16'})),
 compatibility:{runtime_model:'cd210-research'},jetlink:{active:true,fresh:true,state:'ready'}};
const ctx={document:{getElementById:id=>{assert(elements.has(id),id);return elements.get(id)},createElement:()=>({}),addEventListener(){}},
 performance:{now:()=>100},AbortController,AbortSignal,URL,Image:class{async decode(){}},console,
 location:{href:'http://192.168.55.55:8787/',hash:'',replace(){},assign(){}},history:{},
 localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},
 sessionStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)},
 setInterval(){},setTimeout(){},clearTimeout(){},confirm:()=>confirm,
 fetch:async(url,options={})=>{
  if(url.startsWith('/api/frame'))return new Promise(()=>{});
  if(offline)throw Error('USB 연결 끊김');
  if(url==='/api/driving-model'&&options.method!=='POST'&&deferStatus){
   const old=structuredClone(model);
   return new Promise(resolve=>pendingStatus.push(()=>resolve({ok:true,json:async()=>old})));
  }
  if(options.method==='POST'){
   const data=JSON.parse(options.body);posts.push({url,data});assert.equal(url,'/api/driving-model');
   if(fail)return{ok:false,json:async()=>({error:'주행보조 해제 필요'})};
   if(data.action==='select')model={...model,selected:data.model};
   if(data.action==='reboot')model={...model,busy:true};
  }
  const data=url==='/api/driving-model'?model:url==='/api/update'?{installed:version,available:false}:{};
  return{ok:true,json:async()=>({...data})};
 }};
vm.createContext(ctx);vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],ctx);
const run=s=>vm.runInContext(s,ctx),e=id=>elements.get(id);
(async()=>{
 await run('drivingModelStatus()');assert.equal(posts.length,0);assert.equal(e('drivingModelSelect').children.length,5);assert.equal(e('drivingModelSelect').value,'cd210-research');checks.push('startup preserves CD210 and sends no mutation');
 deferStatus=true;const staleStatus=run('drivingModelStatus()');deferStatus=false;
 e('drivingModelSelect').value='n16';e('drivingModelSelect').listeners.change();assert.equal(e('saveDrivingModel').disabled,false);assert.equal(e('applyDrivingModel').disabled,true);
 await run("drivingModelAction('select')");assert.equal(posts.length,1);assert.equal(model.selected,'n16');assert.equal(model.effective,'cd210-research');assert.match(e('drivingModelStatus').textContent,/실행 중: CD210.*다음 부팅: N16/);checks.push('pending selection never claims live replacement');
 pendingStatus.shift()();await staleStatus;assert.equal(e('drivingModelSelect').value,'n16');assert.match(e('drivingModelStatus').textContent,/다음 부팅: N16/);checks.push('late pre-save status cannot roll a confirmed selection back');
 confirm=false;await run("drivingModelAction('reboot')");assert.equal(posts.length,1);checks.push('cancelled restart sends nothing');
 model.eligible=false;await run('drivingModelStatus()');assert(e('applyDrivingModel').disabled);assert(e('drivingModelSelect').disabled);checks.push('motion or engagement disables controls');
 model.eligible=true;confirm=true;await run('drivingModelStatus()');fail=true;await run("drivingModelAction('reboot')");assert.match(e('drivingModelAction').textContent,/주행보조 해제 필요/);assert(!model.busy);checks.push('server rejection never claims successful restart');
 fail=false;await run("drivingModelAction('reboot')");assert.equal(posts.at(-1).data.action,'reboot');assert(e('applyDrivingModel').disabled);const count=posts.length;await run("drivingModelAction('reboot')");assert.equal(posts.length,count);checks.push('explicit restart sends expected boot and excludes duplicate taps');
 offline=true;await run('drivingModelStatus()');assert(e('saveDrivingModel').disabled);assert(e('applyDrivingModel').disabled);checks.push('disconnect revokes cached eligibility');
 offline=false;model={...model,busy:false,boot_id:'comma-b',jetson_boot_id:'jetson-b',effective:'n16',compatibility:{runtime_model:'n16'},
  last_reboot:{model:'n16',state:'comma_reboot_requested',boot_id:'jetson-a',comma_boot_id:'comma-a'}};
 await run('drivingModelStatus()');assert.match(e('drivingModelAction').textContent,/양쪽 재부팅과 선택 모델 준비/);checks.push('completion requires changed boot identities and ready inference');
 model.jetlink={active:false,fresh:true,state:'updating',reason:'Jetson 설치본 불일치',update_error:'release_identity'};
 await run('drivingModelStatus()');assert.match(e('drivingModelAction').textContent,/정차.*복구/);
 model.operation={state:'recovering',model:'n16'};await run('drivingModelStatus()');assert.match(e('drivingModelAction').textContent,/백업.*재시도/);
 assert.doesNotMatch(e('drivingModelStatus').textContent,/준비 완료/);checks.push('failed preload and recovery never claim active inference');
 model.jetlink={active:false,fresh:false,state:'loading',reason:'엔진 준비 중'};await run('drivingModelStatus()');assert.match(e('drivingModelStatus').textContent,/이번 부팅 선택: N16.*엔진 준비 중/);checks.push('engine preparation is separate from running state');
 fail=true;e('drivingModelSelect').value='flip-flop';e('drivingModelSelect').listeners.change();await run("drivingModelAction('select')");assert.equal(e('drivingModelSelect').value,'n16');assert.match(e('drivingModelAction').textContent,/주행보조 해제 필요/);checks.push('failed save restores the actual persisted selection');
 console.log(JSON.stringify({passed:true,cases:checks.length,checks,real_device:false}));
})().catch(error=>{console.error(error);process.exitCode=1});

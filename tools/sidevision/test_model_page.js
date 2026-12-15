const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'wifi_view.html'),'utf8'),version=html.match(/const UI_VERSION='([^']+)'/)[1];
const elements=new Map(),posts=[],storage=new Map(),checks=[];
for(const [,id] of html.matchAll(/id="([^"]+)"/g)){
 const paint={clearRect(){},drawImage(){},strokeRect(){},save(){},restore(){},scale(){},fillRect(){},fillText(){},measureText(){return{width:8}}};
 elements.set(id,{id,hidden:true,disabled:false,checked:false,textContent:'',dataset:{},style:{},listeners:{},value:'',
  classList:{toggle(){},contains(){return false}},addEventListener(k,f){this.listeners[k]=f},setAttribute(){},getContext(){return paint},
  replaceChildren(...children){this.children=children},focus(){},querySelectorAll(){return[]},getClientRects(){return[{}]}});
}
let offline=false,confirm=true;
let model={ok:true,mode:'comma-local-yolo-v1',effective_name:'콤마 내장',selected_name:'콤마 내장',read_only:true,local_running:false,vehicle_mode:'offroad',jetson_prepared:true,paired:true};
const ctx={document:{getElementById:id=>{assert(elements.has(id),id);return elements.get(id)},createElement:()=>({}),addEventListener(){}},
 performance:{now:()=>100},AbortController,AbortSignal,URL,Image:class{async decode(){}},console,
 location:{href:'http://192.168.55.55:8787/',hash:'',replace(){},assign(){}},history:{},
 localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},
 sessionStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)},
 setInterval(){},setTimeout(){},clearTimeout(){},confirm:()=>confirm,
 fetch:async(url,options={})=>{
  if(url.startsWith('/api/frame'))return new Promise(()=>{});
  if(offline)throw Error('USB 연결 끊김');
  if(options.method==='POST')posts.push(url);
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
 assert(!elements.has('drivingModelSelect')&&!elements.has('applyDrivingModel'));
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
 console.log(JSON.stringify({passed:true,cases:11,real_device:false}));
})().catch(e=>{console.error(e);process.exitCode=1});

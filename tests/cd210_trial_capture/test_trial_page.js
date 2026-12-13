const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
let root=__dirname;while(!fs.existsSync(path.join(root,'app-source/tools/sidevision/wifi_view.html'))&&!fs.existsSync(path.join(root,'tools/sidevision/wifi_view.html'))){const up=path.dirname(root);if(up===root)throw Error('source root missing');root=up}const source=fs.existsSync(path.join(root,'app-source'))?path.join(root,'app-source'):root,html=fs.readFileSync(path.join(source,'tools/sidevision/wifi_view.html'),'utf8');
const pageVersion=html.match(/const UI_VERSION='([^']+)'/)[1];
const elements=new Map(),storage=new Map(),checks=[],posts=[],navigations=[];
const drawing=()=>({clearRect(){},drawImage(){},strokeRect(){},save(){},restore(){},scale(){},fillRect(){},fillText(){},measureText(t){return{width:t.length*8}}});
for(const [,id] of html.matchAll(/id="([^"]+)"/g)){
 const tag=html.match(new RegExp('<[^>]*id="'+id+'"[^>]*>'))[0],classes=new Set();
 elements.set(id,{id,hidden:/\shidden\b/.test(tag),disabled:/\sdisabled\b/.test(tag),textContent:'',children:[],dataset:{},attributes:{},listeners:{},
 classList:{toggle(n,v){if(v)classes.add(n);else classes.delete(n)},contains:n=>classes.has(n)},
 addEventListener(k,f){this.listeners[k]=f},setAttribute(k,v){this.attributes[k]=v},getContext:drawing,replaceChildren(){},focus(){},querySelectorAll(){return[]},getClientRects(){return[{}]}});
}
let setup={supported:true,complete:true,busy:false,boot_id:'boot-a'},network={schema:'sidevision-viewer-network-v1',port:8787,fresh:true,vpn:['100.122.133.85'],wifi:['10.145.202.115']};
let disconnected=false,accept=true,postHandler=null;
const context={document:{getElementById:id=>{assert(elements.has(id),id);return elements.get(id)},addEventListener(){},createElement:()=>({})},
 performance:{now:()=>100},AbortController,AbortSignal,URL,Image:class{async decode(){}},
 sessionStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)},
 location:{href:'http://100.122.133.85:8787/',hash:'',replace:u=>navigations.push(u),assign:u=>navigations.push(u)},
 setInterval(){},setTimeout(){},clearTimeout(){},confirm:()=>accept,console,
 fetch:async(url,options={})=>{
  if(url.startsWith('/api/frame'))return new Promise(()=>{});
  if(disconnected)throw Error('network unavailable');
  if(options.method==='POST'){posts.push({url,data:JSON.parse(options.body)});return postHandler?postHandler():{ok:true,json:async()=>({accepted:true})}}
  return {ok:true,json:async()=>url==='/api/setup'?setup:url==='/api/network'?network:{installed:pageVersion,available:false}};
 }};
vm.createContext(context);vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
const run=s=>vm.runInContext(s,context),e=id=>elements.get(id),check=name=>checks.push(name);
(async()=>{
 await run('setupStatus()');await run('networkStatus()');assert.equal(posts.length,0);assert.equal(navigations.length,0);check('page read-only startup');
 assert(e('useVpn').disabled);assert(!e('useWifi').disabled);assert.match(e('networkStatus').textContent,/Tailscale VPN/);check('VPN current route and available Wi-Fi target');
 await run("switchNetwork('wifi')");assert.equal(navigations.pop(),'http://10.145.202.115:8787/?ui='+pageVersion);assert.equal(posts.length,0);check('switch changes URL only');
 network.wifi=['172.29.77.188'];await run("switchNetwork('wifi')");assert.match(navigations.pop(),/172.29.77.188:8787/);check('switch refreshes DHCP address before navigation');
 for(const ip of ['javascript:alert(1)','8.8.8.8','127.0.0.1','10.1.2.3@evil.invalid','10.1.2.999','010.1.2.3']){
  network.wifi=[ip];await run("switchNetwork('wifi')");assert.equal(navigations.length,0);
 }check('malformed and external targets rejected');
 network.wifi=['10.145.202.115'];network.fresh=false;await run("switchNetwork('wifi')");assert.equal(navigations.length,0);await run('networkStatus()');assert.match(e('networkStatus').textContent,/확인하지 못했습니다/);check('stale target rejected and error persists across refresh');
 network.fresh=true;disconnected=true;await run("switchNetwork('wifi')");assert.equal(navigations.length,0);assert(e('useWifi').disabled);disconnected=false;check('failed address refresh cannot use old IP');
 accept=false;await run("setupAction('shutdown')");assert.equal(posts.length,0);check('shutdown cancel sends no action');
 accept=true;let release;postHandler=()=>new Promise(resolve=>{release=resolve});
 const first=run("setupAction('shutdown')");await run("setupAction('reboot')");assert.equal(posts.length,1);assert(e('shutdownDevice').disabled);assert(e('rebootDevice').disabled);
 release({ok:true,json:async()=>({accepted:true})});await first;postHandler=null;check('double taps do not request conflicting power actions');
 assert.equal(posts[0].data.action,'shutdown');assert(storage.has('jetson-shutdown'));assert.match(e('deviceStatus').textContent,/종료 요청/);check('accepted poweroff remains a request, not false completion');
 disconnected=true;await run('setupStatus()');run('renderReboot()');assert(storage.has('jetson-shutdown'));assert.match(e('deviceStatus').textContent,/확정할 수는 없습니다/);disconnected=false;check('lost network never proves shutdown completion');
 setup.operation={action:'shutdown',state:'failed',error:'주행보조 해제 필요'};await run('setupStatus()');assert(!storage.has('jetson-shutdown'));assert.match(e('deviceStatus').textContent,/주행보조 해제 필요/);assert(!e('shutdownDevice').disabled);check('blocked poweroff remains visible and clears pending state');
 setup.operation=null;await run("setupAction('shutdown')");setup.boot_id='boot-b';await run('setupStatus()');assert(!storage.has('jetson-shutdown'));assert.match(e('deviceStatus').textContent,/새로 부팅/);check('new boot clears previous shutdown request without claiming observed poweroff');
 await run("setupAction('reboot')");assert(storage.has('jetson-reboot'));setup.boot_id='boot-c';await run('setupStatus()');assert(!storage.has('jetson-reboot'));assert.match(e('deviceStatus').textContent,/재부팅 완료/);check('existing reboot path preserved');
 setup.busy=true;await run('setupStatus()');const count=posts.length;await run("setupAction('shutdown')");assert.equal(posts.length,count);check('setup busy prevents power action');

 run('renderTrial(undefined)');assert.match(e('trialState').textContent,/시험 기록 꺼짐/);check('no opt-in is clearly disabled');
 run('renderTrial({enabled:true,model_selection_confirmed:false,last_reason:"camera_waiting"})');assert.match(e('trialState').textContent,/대기/);assert.doesNotMatch(e('trialState').textContent,/기록 중/);check('offroad waiting never claims recording');
 run('renderTrial({enabled:true,model_selection_confirmed:true,last_reason:"exact_cd210_observation",frames_with_exact_context:42,recorder:{saved:2,state:"ready"}})');assert.match(e('trialState').textContent,/시험 기록 중/);assert.match(e('trialCount').textContent,/42.*저장 2건/);check('baseline control and actual saved count are distinct');
 run('renderTrial({enabled:true,model_selection_confirmed:true,last_reason:"context_stale_or_future",recorder:{saved:0,state:"write_failed"}})');assert.match(e('trialState').textContent,/context_stale_or_future/);assert.match(e('trialCount').textContent,/write_failed/);check('context and write failures remain visible');
 for(const name of ['N16 Nav','Flip Flop','Light speed','Light speed 2']){
  run(`renderTrial({enabled:true,model_selection_confirmed:true,driving_model:{name:"${name}"},last_reason:"exact_driving_model_observation",frames_with_exact_context:10})`);
  assert(e('trialState').textContent.includes(name));assert.match(e('trialState').textContent,/시험 기록 중/);
 }check('exact observations identify each active driving model');
 assert.match(html,/\.sheetContent\{[^}]*overflow:auto/);
 assert.match(html,/<div class="sheetContent">[\s\S]*?<section[^>]*id="trialPanel"/);
 assert.match(html,/\.panel p\{[^}]*overflow-wrap:anywhere/);check('model diagnostics wrap inside the scrollable settings sheet');
 const beforeNav=navigations.length;run("checkPageVersion('2026.12.04.20')");assert.equal(navigations.length,beforeNav+1);
 context.location.href=navigations.pop();run('reloading=false');run("checkPageVersion('2026.12.04.20')");assert.equal(navigations.length,beforeNav);check('reused UI version reloads once without loop');
 const result={passed:true,cases:checks.length,checks,real_power_actions:0};if(fs.existsSync(path.join(root,'verification')))fs.writeFileSync(path.join(root,'verification/page-tests.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
})().catch(e=>{console.error(e);process.exitCode=1});

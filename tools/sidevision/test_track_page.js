const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'wifi_view.html'),'utf8'),version=html.match(/const UI_VERSION='([^']+)'/)[1];
const elements=new Map(),posts=[],storage=new Map(),checks=[];
for(const [,id] of html.matchAll(/id="([^"]+)"/g)){
 const paint={clearRect(){},drawImage(){},strokeRect(){},save(){},restore(){},scale(){},fillRect(){},fillText(){},measureText(){return{width:8}}};
 elements.set(id,{id,hidden:true,disabled:false,checked:false,textContent:'',dataset:{},style:{},listeners:{},
  classList:{toggle(){},contains(){return false}},addEventListener(k,f){this.listeners[k]=f},setAttribute(){},getContext(){return paint},
  replaceChildren(){},focus(){},querySelectorAll(){return[]},getClientRects(){return[{}]}});
}
let disconnected=false;
let track={supported:true,connected:true,paired:false,armed:false,error:'',expires_in_s:0,control_request:false};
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
   if(data.action==='arm')track={...track,armed:true,expires_in_s:600};
   if(data.action==='disarm')track={...track,armed:false,control_request:false};
  }
  const data=url==='/api/track'?track:url==='/api/update'?{installed:version,available:false}:url==='/api/cutin-observer'?{enabled:false}:{};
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
 assert.match(e('trackBadge').textContent,/시험 세션/);assert.doesNotMatch(e('trackBadge').textContent,/보정 요청 중/);
 assert.match(e('trackStatus').textContent,/600초.*요청 대기/);check('armed session is distinguished from a correction request');
 track={...track,control_request:true,lateral_request:true,longitudinal_request:true};await run('trackStatus()');
 assert.match(e('trackBadge').textContent,/보정 요청 중/);assert.match(e('trackStatus').textContent,/조향·감속/);check('fresh comma request status labels both axes');
 await run("trackAction('disarm')");assert.deepEqual(posts.at(-1),{url:'/api/track',data:{action:'disarm'}});
 assert.match(e('trackBadge').textContent,/꺼짐/);check('stop is an explicit fixed command');
 disconnected=true;await run('trackStatus()');assert(e('trackArm').disabled);assert.match(e('trackBadge').textContent,/꺼짐/);check('lost status cannot claim an active session');
 assert.equal(posts.length,3);assert(!html.includes('Bearer '));check('browser never receives a pairing key or token header');
 console.log(JSON.stringify({passed:true,cases:checks.length,checks,real_device:false}));
})().catch(e=>{console.error(e);process.exitCode=1});

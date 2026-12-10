// Exercise the shipped script against delayed reads and deletes, without device requests.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'replay.html'),'utf8'),elements=new Map(),pending=new Map(),posts=[],checks=[];
const paint={drawImage(){},strokeRect(){},fillText(){}};
for(const [,id] of html.matchAll(/id="([^"]+)"/g))elements.set(id,{id,disabled:true,value:'',textContent:'',dataset:{},getContext:()=>paint});
let confirmResult=true,prompt='';
const ctx={document:{getElementById:id=>elements.get(id)},URLSearchParams,Date,Number,Math,console,
 Image:class{async decode(){}},clearTimeout(){},setTimeout(){},history:{replaceState(){}},location:{search:'',reload(){}},
 confirm:text=>{prompt=text;return confirmResult},
 fetch:(url,options={})=>{
  if(url==='/api/replay')return new Promise(()=>{});
  if(options.method==='POST'){posts.push(JSON.parse(options.body));return new Promise(resolve=>pending.set('delete',resolve))}
  const name=new URLSearchParams(url.split('?')[1]).get('name');return new Promise(resolve=>pending.set(name,resolve));
 }};
vm.createContext(ctx);vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],ctx);
const run=code=>vm.runInContext(code,ctx),el=id=>elements.get(id);
const record=name=>({name,archive_sha256:'a'.repeat(64),recorded:true,vehicle_control_enabled:false,created_utc:'2026-12-11T00:00:00Z',
 frames:[{width:10,height:10,has_masks:false,detections:[],native:{available:false},assessment:{},offset_s:0,frame_id:1}]});
const answer=(name,data=record(name),ok=true)=>pending.get(name)({ok,json:async()=>data});
(async()=>{
 el('clips').value='a.zip';const a=run('load("a.zip")');assert(el('deleteClip').disabled);assert.equal(run('clip'),null);
 el('clips').value='b.zip';const b=run('load("b.zip")');answer('b.zip');await b;assert(!el('deleteClip').disabled);
 answer('a.zip');await a;assert.equal(run('clip.name'),'b.zip');checks.push('latest selection wins and loading disables deletion');
 el('clips').value='c.zip';const c=run('load("c.zip")');answer('c.zip',{error:'missing'},false);await c;
 assert.equal(run('clip'),null);assert(el('deleteClip').disabled);assert.match(el('error').textContent,/missing/);checks.push('failed selection cannot delete a previous clip');
 el('clips').value='b.zip';const again=run('load("b.zip")');answer('b.zip');await again;
 confirmResult=false;await el('deleteClip').onclick();assert.equal(posts.length,0);assert(prompt.includes('b.zip'));checks.push('confirmation identifies the exact record and cancellation sends nothing');
 confirmResult=true;const deleting=el('deleteClip').onclick();await el('deleteClip').onclick();assert.equal(posts.length,1);
 assert.equal(posts[0].name,'b.zip');assert.equal(posts[0].archive_sha256,'a'.repeat(64));assert(el('clips').disabled);assert(el('deleteClip').disabled);
 answer('delete',{error:'record busy'},false);await deleting;assert(!el('clips').disabled);assert(!el('deleteClip').disabled);assert.match(el('error').textContent,/record busy/);checks.push('one delete request locks selection and server rejection restores the same record');
 console.log(JSON.stringify({passed:true,cases:checks.length,checks,real_device:false}));
})().catch(error=>{console.error(error);process.exitCode=1});

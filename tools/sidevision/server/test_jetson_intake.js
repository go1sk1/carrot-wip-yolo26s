const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const source=fs.readFileSync(path.join(__dirname,'JetsonDiagnostics.gs'),'utf8');
function setup(){
 const state={props:{JETSON_GITHUB_TOKEN:'SERVER_ONLY'},files:{},issues:[],puts:0,posts:0,lostIssue:false,lostFile:false,reject:false};
 const digest=(kind,bytes)=>Array.from(crypto.createHash(kind).update(Buffer.from(bytes)).digest());
 const context={console,URL,Date,PropertiesService:{getScriptProperties:()=>({getProperty:k=>state.props[k]??null,
  getProperties:()=>({...state.props}),setProperty:(k,v)=>state.props[k]=v,setProperties:v=>Object.assign(state.props,v),deleteProperty:k=>delete state.props[k]})},
 LockService:{getScriptLock:()=>({tryLock:()=>true,releaseLock(){}})},
 Utilities:{DigestAlgorithm:{SHA_1:'sha1',SHA_256:'sha256'},newBlob:x=>({getBytes:()=>Array.from(Buffer.from(x))}),computeDigest:digest,base64Encode:x=>Buffer.from(x).toString('base64')},
 hash_:s=>crypto.createHash('sha256').update(s).digest('hex'),
 UrlFetchApp:{fetch:(url,o)=>{
  assert.ok(o.headers.Authorization==='Bearer SERVER_ONLY');assert.equal(o.followRedirects,false);
  const part=new URL(url).pathname.split('/repos/')[1];const suffix=part.slice(part.indexOf('/',part.indexOf('/')+1));
  let code=200,value={};const payload=o.payload&&JSON.parse(o.payload);
  if(suffix.startsWith('/contents/')){
   if(o.method==='get'){value=state.files[suffix];if(!value)code=404;}
   else {state.puts++;const raw=Buffer.from(payload.content,'base64');value={sha:crypto.createHash('sha1').update(Buffer.concat([Buffer.from('blob '+raw.length+'\0'),raw])).digest('hex'),html_url:'https://github.com/'+part.split('/').slice(0,2).join('/')+'/blob/main/'+suffix.slice(10)};state.files[suffix]=value;value={content:value};code=201;if(state.lostFile){state.lostFile=false;throw Error('lost file response')}}
  }else if(o.method==='post'&&suffix==='/issues'){
   state.posts++;if(state.reject){state.reject=false;code=403;}else{value={...payload,number:100+state.posts};state.issues.push(value);code=201;if(state.lostIssue){state.lostIssue=false;throw Error('lost issue response')}}
  }else if(suffix==='/issues')value=state.issues;
  else throw Error('Unexpected API '+suffix);
  return {getResponseCode:()=>code,getContentText:()=>JSON.stringify(value)};
 }}};
 vm.createContext(context);vm.runInContext(source,context);
 return {state,post:e=>context.jd12Post_(e)};
}
function envelope(id='a'.repeat(32)){
 const report={schema:'sidevision-github-diagnostics-v1',request_id:id,created_utc:'2026-12-11T00:00:00+00:00',diagnostics:{wait_code:'gpu_window_wait'},driving_model_trials:{records:[]}};
 const report_json=JSON.stringify(report);return {schema:12,id:crypto.createHash('sha256').update(report_json).digest('hex'),report_json};
}
let checks=0;
{
 const f=setup(),e=envelope(),a=f.post(e);assert.equal(a.ok,true);assert.equal(a.receipt,'JS-101');assert.equal(a.number,101);
 assert.equal(f.post(e).number,101);assert.equal(f.state.posts,1);assert.equal(f.state.puts,1);assert.ok(!JSON.stringify(a).includes('SERVER_ONLY'));checks++;
}
for(const lost of ['lostFile','lostIssue']){
 const f=setup();f.state[lost]=true;assert.equal(f.post(envelope()).ok,false);const a=f.post(envelope());assert.equal(a.ok,true);assert.equal(f.state.posts,1);assert.equal(f.state.puts,1);checks++;
}
{
 const f=setup();f.state.reject=true;assert.equal(f.post(envelope()).ok,false);assert.equal(f.post(envelope()).ok,true);assert.equal(f.state.puts,1);checks++;
}
{
 const f=setup();f.state.lostIssue=true;f.post(envelope());f.state.issues=[];
 assert.equal(f.post(envelope()).code,'RECEIPT_PENDING');assert.equal(f.state.posts,1);checks++;
}
{
 const f=setup();const e=envelope();e.id='0'.repeat(64);assert.equal(f.post(e).code,'INVALID_REPORT');assert.equal(f.state.puts,0);checks++;
}
{
 const f=setup(),e=envelope();e.report_json=e.report_json.replace('gpu_window_wait','github_pat_123456789012345');e.id=crypto.createHash('sha256').update(e.report_json).digest('hex');assert.equal(f.post(e).code,'INVALID_REPORT');checks++;
}
{
 const f=setup();f.post(envelope());const e=envelope();e.report_json=e.report_json.replace('gpu_window_wait','changed');e.id=crypto.createHash('sha256').update(e.report_json).digest('hex');assert.equal(f.post(e).code,'FILE_MISMATCH');assert.equal(f.state.posts,1);checks++;
}
{
 const f=setup(),e=envelope();e.report_json=e.report_json.replace('2026-12-11T00:00:00+00:00','../../2026-12-11');e.id=crypto.createHash('sha256').update(e.report_json).digest('hex');assert.equal(f.post(e).code,'INVALID_REPORT');checks++;
}
console.log(JSON.stringify({passed:true,checks,server_only_authentication:true}));

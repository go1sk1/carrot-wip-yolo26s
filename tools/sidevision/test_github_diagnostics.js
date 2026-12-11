const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(path.join(__dirname,'wifi_view.html'),'utf8');
const code=html.slice(html.indexOf('let reportState=null'),html.indexOf('reportStatus();setInterval'));
const elements={};let calls=[],reply={configured:true,state:'failed',request_id:'a'.repeat(32),error:'retry'};
const $=id=>elements[id]??=( {hidden:false,disabled:false,textContent:'',addEventListener:(event,fn)=>elements[id].click=fn} );
const context={$,console,Array,Uint8Array,crypto:require('node:crypto').webcrypto,AbortSignal,
 fetch:async(url,options)=>{calls.push({url,options});return {ok:true,json:async()=>reply}}};
vm.createContext(context);vm.runInContext(code,context);
vm.runInContext('renderReport({configured:false})',context);
assert.equal($('submitDiagnostic').disabled,true);
vm.runInContext('renderReport({configured:true,busy:true})',context);
assert.equal($('submitDiagnostic').disabled,true);
vm.runInContext('renderReport({configured:true,state:"complete",number:98,request_id:"abc"})',context);
assert.equal($('reportStatus').textContent,'접수 완료 · 접수번호 #98');
assert.equal($('reportIssue').href,'https://github.com/go1sk1/carrot-wip-yolo26s/issues/98');
assert.equal($('reportFile').hidden,false);
(async()=>{
 vm.runInContext('renderReport({configured:true,state:"failed",request_id:"'+'a'.repeat(32)+'"})',context);
 await $('submitDiagnostic').click();
 assert.equal(JSON.parse(calls[0].options.body).request_id,'a'.repeat(32));
 assert.equal(calls[0].options.method,'POST');
 assert.equal($('reportIssue').hidden,true);
 assert.equal($('submitDiagnostic').disabled,false);
 const secret='TEST_BROWSER_ONLY_TOKEN';$('reportToken').value=secret;
 let result=null;const directCalls=[];
 context.renderReport=d=>result=d;
 context.fetch=async(url,options={})=>{
  directCalls.push({url,options});let d;
  if(url==='/api/diagnostic-report/payload')d={request_id:'a'.repeat(32),path:'diagnostic-reports/test.json',content:'e30=',git_sha:'blob-sha',sha256:'sha256'};
  else if(url.endsWith('/claim'))d={claimed:true};
  else if(url.endsWith('/finish'))d={state:'complete',number:99};
  else if(url.endsWith('/contents/diagnostic-reports/test.json'))d={sha:'blob-sha',html_url:'https://github.com/go1sk1/carrot-wip-yolo26s/blob/main/test.json'};
  else if(url.endsWith('/issues'))d={number:99};
  else d={};
  return {ok:true,json:async()=>d};
 };
 vm.runInContext(html.slice(html.indexOf('async function uploadReportFromBrowser'),html.indexOf('let reportState=null')),context);
 await context.uploadReportFromBrowser();
 assert.equal(result.number,99);assert.equal($('reportToken').value,'');
 for(const call of directCalls){
  if(call.url.startsWith('/'))assert.ok(!JSON.stringify(call.options).includes(secret));
  else{assert.ok(call.url.startsWith('https://api.github.com/repos/go1sk1/carrot-wip-yolo26s'));assert.equal(call.options.headers.Authorization,'Bearer '+secret)}
 }
 console.log('GitHub diagnostic UI: configuration, progress, receipt link, same-request retry PASS');
})().catch(error=>{console.error(error);process.exitCode=1});

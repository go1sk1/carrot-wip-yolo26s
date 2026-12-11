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
 console.log('GitHub diagnostic UI: configuration, progress, receipt link, same-request retry PASS');
})().catch(error=>{console.error(error);process.exitCode=1});

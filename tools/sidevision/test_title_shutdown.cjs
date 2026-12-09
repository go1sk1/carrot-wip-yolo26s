// Standalone fixture used to verify the guarded title action; no hardware calls.
const assert=require('node:assert/strict');
const els=new Proxy({}, {get:(o,k)=>o[k]??(o[k]={hidden:true})});
const $=id=>els[id];
let setupBusy=false,updateBusy=false,powerRequestBusy=false,lastSetup={boot_id:'fixture'},shutdownPending=null,rebootPending=null;
let approved=false,calls=0,posted,confirmations=0,backendReject=false;
const powerBusy=()=>powerRequestBusy||Boolean(shutdownPending);
const renderPowerButtons=()=>{},renderReboot=()=>{},setupStatus=async()=>{};
const confirm=message=>{confirmations++;assert.match(message,/종료하시겠습니까/);return approved};
const sessionStorage={setItem(){}};
const fetch=async (path,opts)=>{calls++;assert.equal(path,'/api/setup');assert.equal(opts.method,'POST');posted=JSON.parse(opts.body);return backendReject?{ok:false,json:async()=>({error:'정차 상태 확인 필요'})}:{ok:true,json:async()=>({})};};
function showTitleShutdownStatus(message){const status=$('titleShutdownStatus');status.textContent=message;status.hidden=!message}
async function setupAction(action, fromTitle=false){
 if(setupBusy||updateBusy||powerBusy()||(fromTitle&&!lastSetup?.boot_id))return;
 const message=action==='reboot'?'주차하고 주행보조를 해제했나요? 젯슨을 재부팅하면 연결이 잠시 끊깁니다.':
  action==='shutdown'?'종료하시겠습니까? 정차·주행보조 해제 상태를 확인한 뒤 종료합니다. 영상과 원격 접속이 끊기며, 다시 켜려면 기기 전원을 직접 켜야 합니다.':
  '주차하고 주행보조를 해제했나요? 최초 설정을 설치합니다. 완료될 때까지 젯슨 전원을 유지해 주세요.';
 if(!confirm(message))return;
 if(fromTitle)showTitleShutdownStatus('젯슨 종료 요청을 확인하고 있습니다.');
 powerRequestBusy=true;renderPowerButtons();
 $('setupDetail').textContent='요청을 확인하고 있습니다.';
 try{
  const response=await fetch('/api/setup',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({action}),signal:AbortSignal.timeout(10000)});
  const data=await response.json();if(!response.ok||data.error)throw Error(data.error||'요청 실패');
  if(action==='reboot'){
   rebootPending={boot:lastSetup?.boot_id,at:Date.now()};try{sessionStorage.setItem('jetson-reboot',JSON.stringify(rebootPending))}catch{}
   $('rebootDevice').disabled=true;renderReboot();
  }
  if(action==='shutdown'){
   shutdownPending={boot:lastSetup?.boot_id,at:Date.now()};try{sessionStorage.setItem('jetson-shutdown',JSON.stringify(shutdownPending))}catch{}
   renderReboot();
   if(fromTitle)showTitleShutdownStatus('종료 요청을 보냈어요. 젯슨 전원 상태를 확인해 주세요.');
  }
  await setupStatus();
 }catch(error){if(fromTitle)showTitleShutdownStatus(error.message+' · 전원 상태를 확인해 주세요.');if(['reboot','shutdown'].includes(action))$('deviceStatus').textContent=error.message+' · 응답이 끊겼다면 기기 상태를 먼저 확인해 주세요.';else $('setupDetail').textContent=error.message}
 finally{powerRequestBusy=false;renderPowerButtons()}
}

(async()=>{await setupAction('shutdown',true);assert.equal(calls,0);assert.equal(confirmations,1);
lastSetup=null;approved=true;await setupAction('shutdown',true);assert.equal(confirmations,1);
lastSetup={boot_id:'fixture'};backendReject=true;await setupAction('shutdown',true);assert.equal(calls,1);assert.match(els.titleShutdownStatus.textContent,/정차/);assert.equal(shutdownPending,null);
backendReject=false;await setupAction('shutdown',true);assert.equal(calls,2);assert.deepEqual(posted,{action:'shutdown'});assert.ok(shutdownPending);
await setupAction('shutdown',true);assert.equal(calls,2);assert.equal(confirmations,3);
console.log('5 cases passed: cancel, missing state, server refusal, confirmed POST, duplicate prevented.');
})().catch(e=>{console.error(e);process.exitCode=1});
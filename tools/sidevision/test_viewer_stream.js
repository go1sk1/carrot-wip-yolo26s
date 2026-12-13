const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const source=fs.readFileSync(path.join(__dirname,'viewer_stream.js'),'utf8');
const html=fs.readFileSync(path.join(__dirname,'wifi_view.html'),'utf8');
assert.equal(html.split('/* BEGIN PREVIEW STREAM JS */')[1].split('/* END PREVIEW STREAM JS */')[0].trim(),source.trim());
let clock=1000,fallbacks=0,timer,socket;
class FakeSocket{
 constructor(){socket=this;this.readyState=1;this.sent=[]}
 send(raw){this.sent.push(JSON.parse(raw))}
 close(){this.readyState=3}
}
const context={ArrayBuffer,DataView,TextDecoder,Uint8Array,Blob,URL,JSON,Number,WebSocket:FakeSocket,
 location:{href:'http://127.0.0.1:8787/'},performance:{now:()=>clock},setInterval:f=>(timer=f,1),clearInterval(){}};
vm.createContext(context);vm.runInContext(source,context);
function packet(sequence,sent=5000+clock-1000){
 const value={type:'frame',sequence,sent_ms:sent,age_ms:10,fresh:true,frame:{session:'one',index:sequence,width:960,height:540}};
 const json=Buffer.from(JSON.stringify(value)),buf=new ArrayBuffer(4+json.length+4);
 new DataView(buf).setUint32(0,json.length);new Uint8Array(buf,4,json.length).set(json);new Uint8Array(buf,4+json.length).set([1,2,3,4]);return buf;
}
const tick=()=>new Promise(resolve=>setImmediate(resolve));
async function main(){
 const checks=['signed page embeds the tested stream helper'];
 assert.throws(()=>context.SidevisionStream.unpack(new ArrayBuffer(3)));
 const parsed=context.SidevisionStream.unpack(packet(1));assert.equal(parsed.frame.jpeg_blob.size,4);checks.push('bounded binary JPEG parser');
 let unblock,active=true;const drawn=[],current=[];
 const stop=context.SidevisionStream.connect('video',{isCurrent:()=>active,frame:async(v,arrived,valid)=>{drawn.push(v);current.push(valid);if(v.sequence===1)await new Promise(r=>unblock=r)},fallback:()=>fallbacks++});
 socket.onopen();assert.deepEqual(socket.sent,[{ping:1000}]);
 clock=1020;socket.onmessage({data:JSON.stringify({type:'clock',echo:1000,server_ms:5000})});
 socket.onmessage({data:packet(1)});socket.onmessage({data:packet(2)});socket.onmessage({data:packet(3)});
 assert.deepEqual(drawn.map(v=>v.sequence),[1]);assert(socket.sent.some(v=>v.ack===2));checks.push('slow decode keeps only newest pending frame and acknowledges replaced image');
 unblock();await tick();assert.deepEqual(drawn.map(v=>v.sequence),[1,3]);assert(socket.sent.some(v=>v.ack===1));assert(socket.sent.some(v=>v.ack===3));checks.push('decode order stays monotonic with a bounded queue');
 assert.equal(drawn[0].age_ms,10);clock=1120;socket.onmessage({data:packet(4,5050)});await tick();
 assert.equal(drawn.at(-1).transfer_ms,71);assert.equal(drawn.at(-1).age_ms,81); // includes 1 ms drift guard
 clock=1920;socket.onmessage({data:packet(5,5050)});await tick();assert.equal(drawn.at(-1).age_ms,881);
 checks.push('different browser/server clocks count delayed delivery and preserve 750ms overlay expiry');
 // A later sync spends 300ms on the outbound leg. A subsequent frame
 // spends 91ms in transit, not 391ms. A real 391ms delay must still count.
 clock=3000;timer();assert.equal(socket.sent.at(-1).ping,3000);
 clock=3350;socket.onmessage({data:JSON.stringify({type:'clock',echo:3000,server_ms:7300})});
 clock=3450;socket.onmessage({data:packet(6,7359)});await tick();
 assert.equal(drawn.at(-1).transfer_ms,94);
 clock=3900;socket.onmessage({data:packet(7,7509)});await tick();assert.equal(drawn.at(-1).transfer_ms,394);
 clock=9500;socket.onmessage({data:packet(8,13480)});await tick();
 assert.equal(drawn.at(-1).sequence,7);assert(socket.sent.some(v=>v.ack===8));
 checks.push('a slow clock ping cannot add its delay to later frames, real delays count and old clocks expire');
 const estimate=context.SidevisionStream.transferClock();
 assert.equal(estimate.http({sampled_ms:5020},1000,1040),40);
 assert.equal(estimate.http({sampled_ms:5560},1250,1650),111);
 assert.equal(estimate.http({sampled_ms:5710},1700,2110),410);
 assert.equal(estimate.http({sampled_ms:20400,server_wait_ms:200},2200,2450),50);
 assert.equal(estimate.http({server_wait_ms:200},2550,2850),100);
 assert.equal(estimate.http({sampled_ms:10},11000,11400),400);
 checks.push('HTTP bounds include inbound and parse time, subtract only server waits and reset across clock jumps');
 stop();assert.equal(fallbacks,0);assert.equal(current[0](),false);checks.push('intentional generation stop never starts fallback and invalidates pending drawing');
 assert(socket.sent.every(msg=>!('fb' in msg)));
 const arrivals=[];
 clock=11000;
 const close=context.SidevisionStream.connect('video',{
  receive:(v,at,dropped)=>arrivals.push([v.sequence,at,dropped]),
  frame:async v=>{if(v.sequence===1)await new Promise(r=>unblock=r)},fallback:()=>fallbacks++});
 socket.onopen();clock+=10;
 socket.onmessage({data:JSON.stringify({type:'clock',echo:11000,server_ms:15000,video_feedback:1})});
 socket.onmessage({data:packet(1,15000)});
 clock+=50;socket.onmessage({data:packet(2,15030)});
 clock+=50;socket.onmessage({data:packet(3,15090)});
 assert.deepEqual(arrivals,[[1,11010,false],[2,11060,false],[3,11110,true]]);
 assert.deepEqual(socket.sent.at(-1),{ack:2,fb:[20,50]});
 clock+=25;unblock();await tick();
 assert.deepEqual(socket.sent.slice(-2),[{ack:1,fb:[0,125]},{ack:3,fb:[10,25]}]);
 checks.push('negotiated video ACKs distinguish path growth, replacements and phone work using independent clocks');
 close();
 const stopOverlays=context.SidevisionStream.connect('overlays',{frame:async()=>{},fallback:()=>fallbacks++});
 socket.onopen();socket.onmessage({data:JSON.stringify({type:'clock',echo:clock,server_ms:clock,video_feedback:1})});
 socket.onmessage({data:packet(1,clock)});await tick();
 assert.deepEqual(socket.sent.at(-1),{ack:1});stopOverlays();
 checks.push('old server and recognition channel retain simple acknowledgements');
 context.SidevisionStream.connect('video',{frame:async()=>{},fallback:()=>fallbacks++});socket.onopen();socket.onerror();socket.onclose();assert.equal(fallbacks,1);checks.push('network failure starts HTTP fallback once');
 context.SidevisionStream.connect('video',{frame:async()=>{},fallback:()=>fallbacks++});clock+=5000;timer();assert.equal(fallbacks,2);checks.push('silent stream timeout falls back without freezing UI');
 delete context.WebSocket;context.SidevisionStream.connect('video',{frame:async()=>{},fallback:()=>fallbacks++});assert.equal(fallbacks,3);checks.push('older browser keeps HTTP compatibility');
 console.log(JSON.stringify({passed:true,checks:checks.length,cases:checks,real_device:false}));
}
main().catch(e=>{console.error(e);process.exitCode=1});

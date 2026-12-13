/* Latest-only read-only preview. At most one decode and one pending frame. */
(function(root){
 'use strict';
 function unpack(buffer){
  if(!(buffer instanceof ArrayBuffer)||buffer.byteLength<5||buffer.byteLength>2359300)throw Error('Invalid preview packet');
  const size=new DataView(buffer).getUint32(0);
  if(size<2||size>262144||size+4>buffer.byteLength)throw Error('Invalid preview header');
  const value=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,4,size)));
  if(value.type!=='frame'||!Number.isInteger(value.sequence)||value.sequence<1||!Number.isFinite(value.sent_ms)||!Number.isFinite(value.age_ms))throw Error('Invalid preview metadata');
  if(!value.fresh||!value.frame||typeof value.frame.session!=='string'||!Number.isInteger(value.frame.width)||!Number.isInteger(value.frame.height)||value.frame.width<1||value.frame.width>2048||value.frame.height<1||value.frame.height>1536)throw Error('Invalid preview frame');
  const jpeg=new Uint8Array(buffer,4+size);
  if(jpeg.byteLength)value.frame.jpeg_blob=new Blob([jpeg],{type:'image/jpeg'});
  return value;
 }
 // Each reply bounds server time minus client time from above. A single
 // queued outbound ping must not inflate every subsequent frame's age.
 function transferClock(){
  let samples=[];
  const upper=(s,t)=>s.offset+Math.ceil((t-s.at)/1000); // allow drift between probes
  function observe(start,arrival,server){
   if(!Number.isFinite(server)||arrival<start)return;
   samples=samples.filter(s=>arrival>=s.at&&arrival-s.at<=6000&&upper(s,arrival)>=server-arrival);
   samples.push({at:arrival,offset:server-start});
   if(samples.length>8)samples.shift();
  }
  function delay(stamp,arrival){
   const recent=samples.filter(s=>arrival>=s.at&&arrival-s.at<=6000);
   if(!recent.length||!Number.isFinite(stamp))return null;
   const ms=arrival+Math.min(...recent.map(s=>upper(s,arrival)))-stamp;
   return ms>=0?ms:null;
  }
  function http(data,start,arrival){
   const wait=Math.min(arrival-start,Math.max(0,data.server_wait_ms||0));
   observe(start+wait,arrival,data.sampled_ms);
   return delay(data.sampled_ms,arrival)??(arrival-start-wait);
  }
  return {observe,delay,http};
 }
 function connect(mode,{frame,receive=()=>{},status=()=>{},fallback,now=()=>performance.now(),isCurrent=()=>true}){
  if(typeof root.WebSocket!=='function'){fallback();return ()=>{}}
  const url=new URL('/api/preview-stream?mode='+mode+'&view=display',root.location.href);url.protocol=url.protocol==='https:'?'wss:':'ws:';
  let socket;
  try{socket=new root.WebSocket(url)}catch{fallback();return ()=>{}}
  socket.binaryType='arraybuffer';
  const clock=transferClock();
  let stopped=false,finished=false,busy=false,pending=null,lastMessage=now(),lastPing=0;
  let feedback=false,session=null,floor=Infinity,floorAt=0;
  function ack(item){
   if(finished||socket.readyState!==1)return;
   const reply={ack:item.value.sequence};
   if(feedback&&Number.isFinite(item.extra)){
    const bound=ms=>Math.min(59999,Math.max(0,Math.round(ms)));
    reply.fb=[bound(item.extra),bound(now()-item.arrived)];
   }
   socket.send(JSON.stringify(reply));
  }
  function excess(value,arrived){
   // Differences cancel the two monotonic clocks' unrelated origins. Allow
   // slow drift, but never interpret a late return ACK as a queued JPEG.
   const offset=arrived-value.sent_ms;
   if(session!==value.frame.session||arrived-floorAt>4000){
    session=value.frame.session;floor=offset;
   }
   floor=Math.min(offset,floor+Math.max(0,arrived-floorAt)*.001);
   floorAt=arrived;
   return offset-floor;
  }
  function finish(){if(finished)return;finished=true;pending=null;clearInterval(timer);socket.close();if(!stopped&&isCurrent())fallback()}
  async function drain(){
   if(busy)return;busy=true;
   try{
    while(pending&&!finished&&isCurrent()){
     const item=pending;pending=null;
     try{await frame(item.value,item.arrived,()=>!finished&&isCurrent())}finally{ack(item)}
    }
   }catch{finish()}finally{busy=false}
  }
  function ping(){lastPing=now();socket.send(JSON.stringify({ping:lastPing}))}
  socket.onopen=ping;
  socket.onmessage=event=>{
   if(finished||!isCurrent()){stopped=true;finish();return}
   const arrived=now();lastMessage=arrived;
   try{
    if(typeof event.data==='string'){
     const value=JSON.parse(event.data);
     if(value.type==='clock'&&value.echo===lastPing&&Number.isFinite(value.server_ms)){
      feedback=mode==='video'&&value.video_feedback===1;
      clock.observe(value.echo,arrived,value.server_ms);
     }else if(value.type==='status')status(value);
     return;
    }
    const value=unpack(event.data);
    value.transfer_ms=clock.delay(value.sent_ms,arrived);
    if(value.transfer_ms===null){ack({value});return}
    value.age_ms=Math.max(0,value.age_ms)+value.transfer_ms;
    receive(value,arrived,Boolean(pending));
    if(pending)ack(pending);
    pending={value,arrived,extra:feedback?excess(value,arrived):null};void drain();
   }catch{finish()}
  };
  socket.onerror=finish;socket.onclose=finish;
  const timer=setInterval(()=>{
   if(!isCurrent()){stopped=true;finish();return}
   if(now()-lastMessage>4000){finish();return}
   if(socket.readyState===1&&now()-lastPing>=2000)ping();
  },500);
  return ()=>{stopped=true;finish()};
 }
 root.SidevisionStream={unpack,connect,transferClock};
})(globalThis);

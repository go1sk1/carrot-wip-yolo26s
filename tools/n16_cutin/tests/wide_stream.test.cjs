// Run against the full archived viewer after the Jetson server adapts it.
const test = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const vm = require('node:vm');
const html = process.env.N16_VIEWER_HTML;

function stream(t, mode = 'video') {
  const src = readFileSync(html, 'utf8').split('/* BEGIN PREVIEW STREAM JS */')[1].split('/* END PREVIEW STREAM JS */')[0];
  let now = 10, ws;
  const sent = [], frames = [];
  class Socket {
    constructor() { ws = this; this.readyState = 1; }
    send(s) { sent.push(JSON.parse(s)); }
    close() { this.readyState = 3; }
  }
  const env = {ArrayBuffer, TextDecoder, URL, Blob, setInterval, clearInterval, WebSocket:Socket,
               location:{href:'http://127.0.0.1:8787/'}};
  vm.runInNewContext(src, env);
  const stop = env.SidevisionStream.connect(mode, {
    now:()=>now, frame:v=>frames.push([v.sequence,v.age_ms]), fallback:()=>assert.fail('unexpected fallback')
  });
  t.after(stop);
  const clock = (arrival, server_ms, echo = sent.filter(s=>'ping' in s).at(-1).ping) => {
    now=arrival;
    ws.onmessage({data:JSON.stringify({type:'clock',echo,server_ms})});
  };
  const image = async (sequence, arrival, sent_ms, age_ms=5) => {
    now=arrival;
    const header=Buffer.from(JSON.stringify({type:'frame',fresh:true,sequence,sent_ms,age_ms,
      frame:{session:'car',width:640,height:400,index:sequence}}));
    const data=new ArrayBuffer(header.length+4);
    new DataView(data).setUint32(0,header.length);
    new Uint8Array(data,4).set(header);
    ws.onmessage({data});
    await Promise.resolve();
  };
  ws.onopen();
  clock(12,1011);
  return {clock,image,frames,sent};
}

test('a clock discontinuity rechecks the latest wide image and includes time spent waiting',
  {skip:!html && 'requires N16_VIEWER_HTML'}, async t => {
    const s=stream(t);
    await s.image(1,60,1059);
    await s.image(2,110,1154);
    assert.equal(s.frames.length,1);
    assert.equal(s.sent.at(-1).ping,110);
    s.clock(114,1157,10); // old reply
    assert.equal(s.frames.length,1);
    s.clock(116,1157);
    await Promise.resolve();
    assert.deepEqual(s.frames,[[1,8],[2,14]]);
    assert.deepEqual(s.sent.filter(x=>x.ack).map(x=>x.ack),[1,2]);
  });

test('rechecking a delayed overlay cannot revive a superseded, expired or future result',
  {skip:!html && 'requires N16_VIEWER_HTML'}, async t => {
    const s=stream(t,'overlays');
    await s.image(1,110,1154);
    await s.image(2,160,1204);
    assert.equal(s.sent.filter(x=>x.ping).length,2);
    s.clock(163,1207);
    await Promise.resolve();
    assert.deepEqual(s.frames.map(x=>x[0]),[2]);
    await s.image(3,260,1400,190);
    s.clock(270,1404);
    await s.image(4,410,1700);
    s.clock(511,1799);
    await s.image(5,610,2200);
    s.clock(616,2180);
    assert.deepEqual(s.frames.map(x=>x[0]),[2]);
    assert.deepEqual(s.sent.filter(x=>x.ack).map(x=>x.ack),[1,2,3,4,5]);
  });

function reconnectFixture(mode) {
  const src = readFileSync(html,'utf8').split('/* BEGIN PREVIEW STREAM JS */')[1].split('/* END PREVIEW STREAM JS */')[0];
  const pulls=[], paints=[], sockets=[], outgoing=[], timers=new Map(), document={hidden:false};
  let now=0, key=null;
  class Socket {
    constructor(url){this.readyState=1;sockets.push(this);assert.equal(url.searchParams.get('mode'),mode)}
    close(){this.readyState=3}
    send(text){outgoing.push(JSON.parse(text))}
  }
  const env={ArrayBuffer, TextDecoder, URL, Blob, document, WebSocket:Socket,
    performance:{now:()=>now},location:{href:'http://127.0.0.1:8787/'},
    setInterval:()=>0,clearInterval:()=>{},setTimeout:(fn,ms)=>{timers.set(fn,ms);return fn},clearTimeout:id=>timers.delete(id)};
  vm.runInNewContext(src,env);
  const index=id=>mode==='video'?'video-'+id:id;
  const stop=env.SidevisionStream.resume(mode,{last:()=>key,recent:()=>true,isCurrent:()=>true,fallback:active=>pulls.push(active),
    frame:(v,_,active)=>{assert.ok(active());paints.push(v.frame.source_frame_id)}});
  const next=delay=>{
    assert.equal(timers.size,1);
    const [[fn,ms]]=timers;
    assert.equal(ms,delay);timers.delete(fn);now+=ms;fn();
  };
  function clock(){
    const ws=sockets.at(-1);
    ws.onopen();
    const echo=outgoing.at(-1).ping;
    ws.onmessage({data:JSON.stringify({type:'clock',echo,server_ms:now})});
    ws.onmessage({data:JSON.stringify({type:'status'})});
  }
  async function send(id,age_ms=12,session='car'){
    now+=50;
    const header=Buffer.from(JSON.stringify({type:'frame',fresh:true,sent_ms:now,sequence:id+1,age_ms,
      frame:{session,index:index(id),source_frame_id:id,jpeg:mode==='video'?'AA==':null,width:640,height:400}}));
    const data=new ArrayBuffer(header.length+4);
    new DataView(data).setUint32(0,header.length);
    new Uint8Array(data,4).set(header);
    sockets.at(-1).onmessage({data});
    await Promise.resolve();
  }
  return {sockets,document,timers,pulls,paints,next,clock,send,stop,after:id=>{key='car:'+index(id)}};
}

for(const mode of ['video','overlays']){
  test('recover '+mode+' only after a fresh forward packet, retire all late HTTP work',
    {skip:!html&&'requires N16_VIEWER_HTML'},async t=>{
      const s=reconnectFixture(mode);
      t.after(s.stop);
      s.clock();
      await s.send(0);
      assert.deepEqual(s.paints,[0]);
      assert.equal(s.pulls.length,0);
      s.sockets[0].onclose();
      s.sockets[0].onerror(); // one fallback for both events
      assert.equal(s.pulls.length,1);
      const first=s.pulls[0];
      assert.equal(first(),true);
      s.next(500);
      s.clock();
      s.after(17);
      assert.equal(first(),true);
      await s.send(16);
      await s.send(18,245);
      await s.send(18,12,'old');
      assert.deepEqual(s.paints,[0]);
      assert.equal(first(),true);
      await s.send(19);
      assert.deepEqual(s.paints,[0,19]);
      assert.equal(first(),false);
      s.sockets[1].onclose();
      assert.equal(s.pulls.length,2);
      s.next(1000);
      s.sockets[2].onclose();
      assert.equal(s.pulls.length,2);
      s.next(2000);
      s.clock();
      assert.equal(first(),false);
      assert.equal(s.pulls[1](),true);
      await s.send(21);
      assert.equal(s.pulls[1](),false);
      assert.deepEqual(s.paints,[0,19,21]);
      s.stop();
      assert.equal(s.sockets.at(-1).readyState,3);
      assert.equal(s.timers.size,0);
    });
}
test('wide probes back off, pause in the background and stop without more HTTP readers',
  {skip:!html&&'requires N16_VIEWER_HTML'},async t=>{
    const s=reconnectFixture('video');
    t.after(s.stop);
    s.sockets[0].onclose();
    s.document.hidden=true;
    s.next(500);
    s.next(1000);
    assert.equal(s.sockets.length,1);
    s.document.hidden=false;
    for(const delay of [1000,1000,2000,4000,8000,8000]){
      s.next(delay);
      s.sockets.at(-1).onclose();
    }
    assert.equal(s.pulls.length,1);
    s.stop();
    assert.equal(s.timers.size,0);
    assert.equal(s.pulls[0](),false);
  });

test('a silent live wide channel falls back before the long idle limit',
  {skip:!html&&'requires N16_VIEWER_HTML'},async()=>{
    const src=readFileSync(html,'utf8').split('/* BEGIN PREVIEW STREAM JS */')[1].split('/* END PREVIEW STREAM JS */')[0];
    for(const mode of ['video','overlays','road']){
      for(const reason of ['live','initial','short','hidden','status','busy','old','answered','hidden_late','session','idle']){
        let now=0, socket, check, echo, pulls=0, release;
        class FakeSocket {
          constructor(){socket=this;this.readyState=1}
          close(){this.readyState=3}
          send(s){const p=JSON.parse(s);if('ping'in p)echo=p.ping}
        }
        const document={hidden:false};
        const env={ArrayBuffer,TextDecoder,Blob,URL,WebSocket:FakeSocket,document,
          location:{href:'http://127.0.0.1:8787/'},setInterval:f=>{check=f;return f},clearInterval:()=>{}};
        vm.runInNewContext(src,env);
        const close=env.SidevisionStream.connect(mode,{now:()=>now,fallback:()=>{pulls++},
          frame:v=>{if(reason==='busy'&&v.sequence===3)return new Promise(r=>{release=r})}});
        socket.onopen();
        socket.onmessage({data:JSON.stringify({type:'clock',echo,server_ms:now})});
        const n=reason==='initial'?0:reason==='short'?2:3;
        for(let i=1;i<=n;i++){
          now+=50;
          const frame={index:'video-'+i,session:reason==='session'&&i===3?'b':'a',source_frame_id:i,jpeg:'AA==',width:640,height:400};
          if(mode==='road')frame.road_video={frame:i,capture_ns:i*50000000,jpeg:'AA=='};
          const hdr=Buffer.from(JSON.stringify({type:'frame',sequence:i,frame,sent_ms:now,fresh:true,age_ms:reason==='old'?250:8}));
          const data=new ArrayBuffer(4+hdr.length);
          new DataView(data).setUint32(0,hdr.length);
          new Uint8Array(data,4).set(hdr);
          socket.onmessage({data});
          await Promise.resolve();await Promise.resolve();
        }
        assert.equal(pulls,0);
        if(reason==='hidden')document.hidden=true;
        const initial=echo;
        now+=300;check();
        assert.equal(echo,initial);
        now+=50;check();
        const trial=['live','status','answered','hidden_late','idle'].includes(reason)&&mode!=='road';
        assert.equal(echo,trial?now:initial,mode+' '+reason+' probe');
        if(reason==='hidden_late')document.hidden=true;
        if(reason==='answered'||reason==='idle'){
          socket.onmessage({data:JSON.stringify({type:'clock',echo,server_ms:now})});
        }
        if(reason==='status')socket.onmessage({data:JSON.stringify({type:'status',state:'receiving'})});
        now+=249;check();
        assert.equal(pulls,0);
        now+=1;check();
        const early=reason==='live'&&mode!=='road';
        assert.equal(pulls,early?1:0,mode+' '+reason);
        assert.equal(socket.readyState,early?3:1);
        if(reason==='idle'){
          const prev=echo;
          now+=750;check();assert.equal(echo,prev);
        }
        if(reason==='hidden_late'){
          document.hidden=false;
          now+=750;check();assert.equal(pulls,0);
        }
        now+=4100;check();check();
        assert.equal(pulls,1);
        if(release)release();
        close();await Promise.resolve();
      }
    }
  });

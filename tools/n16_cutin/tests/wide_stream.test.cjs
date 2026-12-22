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

test('only a continuing wide peer can initiate a faster retry without a road witness',
  {skip:!html&&'requires N16_VIEWER_HTML'},async()=>{
    const src=readFileSync(html,'utf8').split('/* BEGIN PREVIEW STREAM JS */')[1].split('/* END PREVIEW STREAM JS */')[0];
    for(const mode of ['video','overlays']){
      for(const cause of ['silent','reply','status','busy','new_session','stale','duplicate','skip',
                          'hidden','buffered','slow_clock','missing_id','cancelled','short','late',
                          'road','ping_error','hidden_late','same_id','resumed','late_clock']){
        let now=1000,resolve;
        const timers=new Set(),later=new Map(),sockets=[],drops=[],readers=[];
        class Socket{
          constructor(){sockets.push(this);this.readyState=1;this.pings=[]}
          send(text){
            const p=JSON.parse(text);
            if('ping'in p){
              if(cause==='ping_error'&&this===sockets[0]&&this.pings.length)throw Error('quiet channel');
              this.pings.push(p.ping);
            }
          }
          close(){this.readyState=3}
        }
        const document={hidden:false};
        const env={ArrayBuffer,TextDecoder,Blob,URL,WebSocket:Socket,document,performance:{now:()=>now},
          setTimeout:(f,ms)=>{later.set(f,ms);return f},clearTimeout:f=>later.delete(f),
          location:{href:'http://127.0.0.1:8787/'},setInterval:f=>{timers.add(f);return f},clearInterval:f=>timers.delete(f)};
        vm.runInNewContext(src,env);
        const peer=cause==='road'?'road':mode==='video'?'overlays':'video';
        const stop=[mode,peer].map((m,i)=>!i&&cause==='late'?env.SidevisionStream.resume(m,{
          last:()=>null,recent:()=>true,isCurrent:()=>true,frame:()=>{},
          fallback:active=>{drops.push(m);readers.push(active)}
        }):env.SidevisionStream.connect(m,{now:()=>now,
          fallback:()=>drops.push(m),frame:v=>{
            if(!i&&cause==='busy'&&v.sequence===3)return new Promise(r=>{resolve=r});
          }}));
        function ack(s){s.onmessage({data:JSON.stringify({type:'clock',echo:s.pings.at(-1),server_ms:now})})}
        for(const s of sockets)s.onopen();
        if(cause==='slow_clock')now+=91;
        for(const s of sockets)ack(s);
        async function push(which,n){
          const frame={index:'video-'+n,session:which&&cause==='new_session'?'b':'a',
            source_frame_id:which&&cause==='duplicate'?3:which&&cause==='same_id'&&n>6?6:n,
            jpeg:'AA==',width:640,height:400};
          if(cause==='missing_id')delete frame.source_frame_id;
          if(cause==='road'&&which)frame.road_video={frame:n,capture_ns:n*50000000,jpeg:'AA=='};
          const hdr=Buffer.from(JSON.stringify({type:'frame',sequence:n,frame,sent_ms:now,
            fresh:true,age_ms:which&&cause==='stale'?175:7}));
          const data=new ArrayBuffer(4+hdr.length);
          new DataView(data).setUint32(0,hdr.length);
          new Uint8Array(data,4).set(hdr);
          sockets[which].onmessage({data});
          await Promise.resolve();await Promise.resolve();
        }
        if(cause==='late_clock')now+=4100;
        for(let id=1;id<=3;id++){
          now+=50;
          if(id!==1||cause!=='short')await push(0,id);
          await push(1,id);
        }
        const quiet=sockets[0];
        if(cause==='cancelled')stop[0]();
        if(cause==='buffered')quiet.bufferedAmount=96;
        if(cause==='hidden')document.hidden=true;
        const last=now;
        now+=50;await push(1,4);
        now+=50;await push(1,cause==='skip'?8:5);
        assert.equal(quiet.pings.length,1);
        now+=30;await push(1,6);
        const expected=['silent','reply','status','hidden_late','late','resumed','same_id'].includes(cause);
        assert.equal(quiet.pings.length,expected?2:1,mode+' '+cause);
        if(cause==='reply')ack(quiet);
        if(cause==='status')quiet.onmessage({data:JSON.stringify({type:'status',state:'waiting'})});
        if(cause==='resumed')await push(0,6);
        if(cause==='hidden_late')document.hidden=true;
        now=last+249;await push(1,8);
        assert.deepEqual(drops,[]);
        now=last+250;await push(1,9);
        assert.deepEqual(drops,['silent','late'].includes(cause)?[mode]:[],mode+' '+cause);
        assert.equal(sockets[1].readyState,1);
        assert.equal(sockets[1].pings.length,1);
        if(cause==='late'){
          quiet.onmessage({data:'{}'});
          assert.equal(later.size,1);
          const [[reopen,delay]]=later;
          assert.equal(delay,80);
          assert.equal(readers[0](),true);
          now+=delay;later.delete(reopen);reopen();
          assert.equal(sockets.length,3);
          sockets[2].onerror({type:'error'});
          assert.equal(later.size,1);
          assert.equal([...later.values()][0],1000);
          assert.equal(readers.length,1);
          assert.equal(readers[0](),true);
        }
        if(resolve)resolve();
        stop[0]();stop[1]();await Promise.resolve();
        assert.equal(timers.size+later.size,0);
        if(readers.length)assert.equal(readers[0](),false);
      }
    }
  });

test('only fresh road photos from the same session can confirm two quiet wide sockets',
  {skip:!html&&'requires N16_VIEWER_HTML'},async()=>{
    const src=readFileSync(html,'utf8').split('/* BEGIN PREVIEW STREAM JS */')[1].split('/* END PREVIEW STREAM JS */')[0];
    for(const scenario of ['both','video_ok','overlay_ok','status','session','old','duplicate',
                           'marks','wrong_id','no_image','hidden','blocked','cancel',
                           'video_later','overlay_later','staggered_reply','staggered_data','staggered_cancel']){
      let t=100;
      const clients=[],closed=[];
      const document={hidden:false};
      class Socket {
        constructor(){clients.push(this);this.readyState=1;this.pings=[]}
        send(s){const p=JSON.parse(s);if('ping'in p)this.pings.push(p.ping)}
        close(){this.readyState=3}
      }
      const env={ArrayBuffer,TextDecoder,Blob,URL,WebSocket:Socket,document,
        location:{href:'http://127.0.0.1:8787/'},setInterval:()=>1,clearInterval:()=>{}};
      vm.runInNewContext(src,env);
      const reply=s=>s.onmessage({data:JSON.stringify({type:'clock',echo:s.pings.at(-1),server_ms:t})});
      const stop=['video','overlays','road'].map(mode=>env.SidevisionStream.connect(mode,{
        now:()=>t,frame:()=>{},fallback:soon=>{assert.equal(soon,true);closed.push(mode)}
      }));
      for(const s of clients){s.onopen();reply(s)}
      async function issue(k,id){
        const frame={session:'car',index:id,source_frame_id:id,width:640,height:400};
        let age_ms=7;
        if(k===2){
          frame.road_video={frame:id,capture_ns:id*5e7,jpeg:'AA=='};
          if(scenario==='session')frame.session='prior';
          if(scenario==='old')age_ms=140;
          if(scenario==='marks')frame.marks_only=true;
          if(scenario==='wrong_id')frame.road_video.frame--;
          if(scenario==='no_image')delete frame.road_video.jpeg;
        }
        const header=Buffer.from(JSON.stringify({type:'frame',sequence:id+1,frame,sent_ms:t,fresh:true,age_ms}));
        const data=new ArrayBuffer(4+header.length);
        new DataView(data).setUint32(0,header.length);new Uint8Array(data,4).set(header);
        clients[k].onmessage({data});await Promise.resolve();await Promise.resolve();
      }
      for(let n=1;n<=3;n++){
        t+=50;for(let j=0;j<3;j++)await issue(j,n);
      }
      if(scenario==='hidden')document.hidden=true;
      if(scenario==='cancel')stop[0]();
      if(scenario==='blocked')for(const s of clients)s.bufferedAmount=24;
      const staggered=scenario.endsWith('_later')||scenario.startsWith('staggered_');
      const later=scenario==='overlay_later'?1:0;
      if(staggered){t+=50;await issue(later,4);t+=110}
      else t+=160;
      await issue(2,6);
      assert.deepEqual(clients.map(s=>s.pings.length),[1,1,1]);
      t+=40;await issue(2,7);
      if(scenario==='overlay_ok')reply(clients[1]);
      if(scenario==='video_ok')reply(clients[0]);
      if(scenario==='status')for(const s of clients)s.onmessage({data:'{"type":"status"}'});
      if(staggered){t+=50;await issue(2,8);t+=60}
      else t+=110;
      await issue(2,8);
      assert.deepEqual(closed,[]);
      t+=35;await issue(2,scenario==='duplicate'?8:9);
      const expected={both:['video','overlays'],video_ok:['overlays'],overlay_ok:['video']};
      if(staggered){
        const winner=later?'video':'overlays',other=later?'overlays':'video';
        assert.deepEqual(closed,[winner]);
        assert.equal(clients[later].pings.length,2);
        if(scenario==='staggered_reply')reply(clients[later]);
        if(scenario==='staggered_data')await issue(later,9);
        if(scenario==='staggered_cancel')stop[later]();
        t+=55;await issue(2,10);
        assert.deepEqual(closed,scenario.endsWith('_later')?[winner,other]:[winner],scenario);
      }else assert.deepEqual(closed,expected[scenario]||[],scenario);
      assert.equal(clients[2].readyState,1);
      assert.equal(clients[2].pings.length,1);
      stop.forEach(f=>f());
    }
  });

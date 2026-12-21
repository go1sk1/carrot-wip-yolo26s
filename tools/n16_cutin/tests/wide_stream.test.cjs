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

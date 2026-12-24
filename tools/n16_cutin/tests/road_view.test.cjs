// Desktop only. Run with node --test, Playwright and a local Chromium browser.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {chromium} = require('playwright');

test('USB detection, session wait, camera rejection and recovery use different hints', async t => {
  const browser = await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(() => browser.close());
  const page = await browser.newPage({offline:true});
  await page.setContent('<div id="empty"><b id="emptyTitle"></b><span id="emptyDetail"></span></div>' +
    '<button id="trackArm"></button><button id="trackStop"></button><input id="trackAutomatic">' +
    '<div id="roadPane"><canvas id="roadCanvas" hidden></canvas><span id="overlayAge"></span></div>');
  await page.evaluate(() => {
    window.next = {};
    window.fetch = async url => url === '/api/n16-cutin/status' ? {ok:true,json:async()=>window.next} : new Promise(()=>{});
  });
  await page.addScriptTag({path:path.join(__dirname,'..','status.js')});
  const expectHint = async (stage, usb_network, consecutive_failures, text, connected=false) => {
    await page.evaluate(value=>{ window.next=value; }, {comma_connected:connected,connection:{stage,usb_network,consecutive_failures}});
    await page.waitForFunction(text=>document.getElementById('emptyDetail').textContent.includes(text),text,{timeout:3000});
  };
  await expectHint('session_wait','waiting',5,'USB 장치 인식 대기');
  await expectHint('session_wait','configured',5,'USB 네트워크 인식 · Jetlink 인증 정보 대기');
  await expectHint('response_format','configured',5,'모델 불일치');
  await expectHint('timeout','configured',1,'두 기기가 연결되면');
  await expectHint('timeout','configured',5,'응답 시간 초과');
  await expectHint('session_wait','waiting',6,'새 광각 영상',true);
  assert.equal(await page.locator('#emptyTitle').textContent(),'콤마 카메라 영상 대기');
});

test('road detections and short predictions share the wide dash style and expire independently', async t => {
  const browser = await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(() => browser.close());
  const page = await browser.newPage({offline:true});
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.setContent(`
    <button id="trackArm"></button><button id="trackStop"></button><input id="trackAutomatic">
    <div id="roadPane"><canvas id="roadCanvas" hidden></canvas>
    <canvas id="roadOverlay" hidden></canvas><span id="overlayAge"></span></div>`);
  await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
  await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
  await page.evaluate(() => { window.fetch = () => new Promise(() => {}); });
  await page.addScriptTag({path:path.join(__dirname,'..','status.js')});
  const measured={box:[60,80,160,154],label:'승용차',confidence:.91};
  const predicted={box:[66,80,166,154],estimated:true,age_frames:1,age_ms:50};
  const draw = (frame, data, session='s') => page.evaluate(async ({frame,data,session})=>{
    const canvas=document.createElement('canvas');
    canvas.width=384;canvas.height=240;
    const jpeg=canvas.toDataURL('image/jpeg').split(',')[1];
    await window.n16RoadVideo({session,source_frame_id:frame,road_video:{frame,jpeg,capture_ns:frame*5e7},
                               road_display:data},0);
  },{frame,data,session});
  const pixels = () => page.evaluate(()=>{
    const c=roadOverlay.getContext('2d');
    return [0,1,2,3,4,5,6,7,8,9,10,11,12].map(i=>c.getImageData(66+i,80,1,1).data[3]);
  });
  const real={mode:'vehicles',frame:1,age_ms:0,tracked:true,detections:[measured]};
  await draw(1,real);
  assert.ok((await pixels()).every(alpha=>alpha>180));
  await page.clock.runFor(50);
  await draw(2,{...real,age_ms:50,projection:{frame:2,detections:[predicted]}});
  const matches = () => page.evaluate(d=>{
    const wide=document.createElement('canvas');
    wide.width=384;wide.height=240;
    const c=wide.getContext('2d');
    window.n16PaintCutinBox(c,d,384);
    return wide.toDataURL()===roadOverlay.toDataURL();
  },predicted);
  assert.ok(await matches());
  assert.ok((await pixels()).includes(0));
  await page.clock.runFor(50);
  await draw(3,{...real,age_ms:100,projection:{frame:3,detections:[{...predicted,age_frames:2,age_ms:100}]}});
  assert.ok(await matches());
  await page.clock.runFor(61);
  await page.evaluate(()=>window.n16RepaintRoad());
  assert.ok((await pixels()).every(alpha=>!alpha));
  await draw(5,{...real,frame:5});
  assert.ok((await pixels()).every(alpha=>alpha>180));
  // The paired recognition can also arrive over the original wide stream.
  await draw(6,null);
  await page.evaluate(d=>window.n16Road({session:'s',source_frame_id:6,
    road_view:{frame:6,mode:'dual',tracked:true,detections:[{...d,cutin_state:'confirmed',confidence:.99}]}
  },0),predicted);
  assert.ok(await matches());
  await draw(7,null);
  assert.ok((await pixels()).every(alpha=>!alpha));
  await draw(8,{...real,frame:8,detections:[{...predicted,age_frames:4}]});
  assert.ok((await pixels()).every(alpha=>!alpha));
  await draw(9,{...real,frame:9,detections:[{...predicted,age_ms:161}]});
  assert.ok((await pixels()).every(alpha=>!alpha));
  await draw(10,{...real,frame:10,detections:[predicted]});
  await draw(1,null,'other');
  assert.ok((await pixels()).every(alpha=>!alpha));
  assert.deepEqual(errors,[]);
});

test('road-only gaps preserve the last lane and eligible label on separate, bounded clocks', async t => {
  const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(()=>browser.close());
  const page=await browser.newPage({offline:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.setContent('<button id="trackArm"></button><button id="trackStop"></button><input id="trackAutomatic">'+
    '<input id="showLane" type="checkbox" checked><canvas id="roadCanvas" hidden></canvas>'+
    '<canvas id="roadOverlay" hidden></canvas><span id="overlayAge"></span>');
  await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
  await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
  await page.evaluate(()=>{window.fetch=()=>new Promise(()=>{});});
  await page.addScriptTag({path:path.join(__dirname,'..','status.js')});
  const measured={box:[60,80,160,154],label:'승용차',confidence:.91};
  const virtual_lane={width_m:3.2,range_m:30,lines:[[[100,270],[150,219],[180,180]],[[345,270],[270,219],[220,180]]]};
  const marks={mode:'dual',frame:1,capture_ns:5e7,age_ms:0,tracked:true,detections:[measured],virtual_lane};
  const draw=(id,data,context=['model',true,false,1])=>page.evaluate(async ({id,data,context})=>{
    const raw=document.createElement('canvas');raw.width=384;raw.height=240;
    const jpeg_blob=await new Promise(resolve=>raw.toBlob(resolve,'image/jpeg'));
    await window.n16RoadVideo({session:'s',source_frame_id:id,road_context:context,jpeg_blob,
      road_video:{frame:id,capture_ns:id*5e7},road_display:data},0);
  },{id,data,context});
  const state=()=>page.evaluate(()=>{
    const ctx=roadOverlay.getContext('2d'), pixel=(x,y)=>ctx.getImageData(x,y,1,1).data[3]>0;
    // Sample the middle of the caption, which can move away from the box's left edge.
    return [pixel(200,180),pixel(110,66),pixel(72,80),pixel(180,195)];
  });
  await draw(1,marks);
  assert.deepEqual(await state(),[true,true,true,false]);
  await page.clock.runFor(50);
  await draw(2,{...marks,age_ms:50,projection:{frame:2,recent:[0],detections:[]}});
  assert.deepEqual(await state(),[true,true,true,false]);
  await page.clock.runFor(41);
  assert.deepEqual(await state(),[true,false,false,false]);
  await page.clock.runFor(9);
  const cpu={mode:'vehicles',frame:3,capture_ns:15e7,cpu:true,age_ms:0,tracked:true,detections:[measured]};
  await draw(3,cpu);
  assert.deepEqual(await state(),[true,true,true,false]);
  assert.match(await page.textContent('#overlayAge'),/차선 2프레임 전/);
  await page.clock.runFor(141);
  assert.deepEqual(await state(),[false,true,true,false]);
  await draw(6,{...marks,frame:6,capture_ns:30e7,lanes_pixels:[[[180,210],[180,190],[180,170]],[[221,210],[221,190],[221,170]]]});
  assert.deepEqual(await state(),[false,true,true,true]);
  await page.clock.runFor(50);
  await draw(7,null);
  assert.deepEqual(await state(),[false,false,false,true]);
  await draw(8,null,null);
  assert.deepEqual(await state(),[false,false,false,false]);
  await draw(9,{...marks,frame:9,capture_ns:45e7});
  await page.clock.runFor(200);
  const projected={...measured,estimated:true,between:true,age_frames:4,age_ms:200};
  await draw(13,{...marks,frame:9,capture_ns:45e7,age_ms:200,projection:{frame:13,detections:[projected]}});
  assert.deepEqual(await state(),[true,true,true,false]);
  await page.clock.runFor(41);
  assert.deepEqual(await state(),[false,false,false,false]);
  assert.deepEqual(errors,[]);
});

test('a private HTTP viewer sends just its root for same-origin draw samples under no-referrer', async t => {
  const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL||undefined});
  t.after(()=>browser.close());
  const page=await browser.newPage();
  const base='http://viewer.test:8787', calls=[], other=[], errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/*',async route=>{
    const request=route.request(), url=new URL(request.url());
    if(url.origin!==base){
      other.push(url.origin);
      return route.abort();
    }
    if(request.isNavigationRequest()){
      return route.fulfill({status:200,contentType:'text/html',headers:{'Referrer-Policy':'no-referrer'},
        body:'<button id="trackArm"></button><button id="trackStop"></button><input id="trackAutomatic">'+
          '<div id="roadPane"><canvas id="roadCanvas" hidden></canvas><canvas id="roadOverlay" hidden></canvas></div>'});
    }
    if(url.pathname==='/api/n16-cutin/status'){
      const headers=await request.allHeaders();
      calls.push(headers);
      if(headers['x-n16-cadence']){
        return route.fulfill({status:302,headers:{Location:'http://different.invalid/view'},body:''});
      }
      return route.fulfill({status:200,json:{road_stream:true}});
    }
    return route.fulfill({status:204,body:''});
  });
  await page.goto(base+'/private/path?test=omit#omit');
  const first=page.waitForResponse(base+'/api/n16-cutin/status');
  await page.addScriptTag({path:path.join(__dirname,'..','status.js')});
  await first;
  assert.equal(calls[0]['x-n16-view'],'pair');
  assert.equal(calls[0]['x-n16-cadence'],undefined);
  assert.equal(calls[0].referer,undefined);
  const refusal=page.waitForEvent('requestfailed',r=>r.url()===base+'/api/n16-cutin/status');
  await page.evaluate(()=>{
    const frame={session:'b'.repeat(32),source_frame_id:109,width:640,height:400,detections:[]};
    n16Wide.image(frame);
    const result={frame,age:8,arrived:performance.now()};
    n16Wide.result(result);
    n16Wide.select(result,()=>{});
  });
  await refusal;
  const sampled=calls.find(h=>h['x-n16-cadence']);
  assert.ok(sampled);
  assert.equal(sampled.referer,base+'/');
  assert.equal(sampled['x-n16-view'],'pair');
  assert.equal(JSON.parse(sampled['x-n16-cadence'])[3][0],109);
  assert.deepEqual(other,[]);
  assert.deepEqual(errors,[]);
});

test('the page reports distinct video and same-frame recognition clocks only on existing visible status reads', async t => {
  const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL||undefined});
  t.after(()=>browser.close());
  const page=await browser.newPage({offline:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.setContent('<button id="trackArm"></button><button id="trackStop"></button><input id="trackAutomatic">'+
    '<div id="roadPane"><canvas id="roadCanvas" hidden></canvas><canvas id="roadOverlay" hidden></canvas></div>');
  await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
  await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
  await page.evaluate(()=>{
    window.sent=[];
    window.fetch=async(url,opts)=>{
      if(url==='/api/n16-cutin/status')sent.push(opts.headers);
      return {ok:false};
    };
    const c=document.createElement('canvas');c.width=384;c.height=240;
    const jpeg=c.toDataURL('image/jpeg').split(',')[1];
    window.present=async(id,found=true)=>{
      const session='a'.repeat(32), capture_ns=id*5e7;
      const frame={session,source_frame_id:id,width:640,height:400,detections:[]};
      n16Wide.image(frame);
      if(found){
        const result={frame,age:10,arrived:performance.now()};
        n16Wide.result(result);
        n16Wide.select(result,()=>{});
        n16Wide.select(result,()=>{});
      }
      await n16RoadVideo({session,source_frame_id:id,road_context:null,
        road_video:{frame:id,capture_ns,jpeg},road_display:found?
          {frame:id,capture_ns,mode:'vehicles',tracked:true,age_ms:0,detections:[]}:null},10);
      n16RepaintRoad();
    };
  });
  await page.addScriptTag({path:path.join(__dirname,'..','status.js')});
  await page.evaluate(()=>present(41));
  await page.clock.runFor(50);
  await page.evaluate(()=>present(42,false));
  await page.clock.runFor(120);
  await page.evaluate(()=>present(43));
  await page.clock.runFor(40);
  const samples=await page.evaluate(()=>sent);
  assert.deepEqual(samples[0],{'X-N16-View':'pair'});
  const header=samples.at(-1)['X-N16-Cadence'];
  assert.ok(header.length<=384);
  const [suffix,group,clock,...rows]=JSON.parse(header);
  assert.equal(suffix,0xaaaaaaaa);
  assert.ok(Number.isInteger(group)&&clock>0);
  assert.deepEqual(rows.map(([id,at,n,gaps,peak])=>[id,n,gaps,peak]),[
    [43,3,1,120],[43,2,1,170],[43,3,1,120],[43,2,1,170]]);
  await page.evaluate(()=>{
    Object.defineProperty(document,'hidden',{configurable:true,value:true});
    document.dispatchEvent(new Event('visibilitychange'));
  });
  await page.clock.runFor(110);
  assert.deepEqual(await page.evaluate(()=>sent.at(-1)),{});
  await page.evaluate(()=>{
    delete document.hidden;
    document.dispatchEvent(new Event('visibilitychange'));
  });
  await page.clock.runFor(110);
  assert.deepEqual(await page.evaluate(()=>sent.at(-1)),{'X-N16-View':'pair'});
  assert.deepEqual(errors,[]);
});

test('independent road video and delayed marks present together without an empty canvas between exposures', async t => {
  const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL||undefined});
  t.after(()=>browser.close());
  const page=await browser.newPage({offline:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.setContent('<button id="trackArm"></button><button id="trackStop"></button><input id="trackAutomatic">'+
    '<input id="showLane" type="checkbox" checked><div id="roadPane"><canvas id="roadCanvas" hidden></canvas>'+
    '<canvas id="roadOverlay" hidden></canvas><span id="overlayAge"></span></div>');
  await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
  await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
  await page.evaluate(()=>{
    window.fetch=url=>url.endsWith('/status')?Promise.resolve(Response.json({road_stream:true})):new Promise(()=>{});
    const c=document.createElement('canvas');
    c.width=384;c.height=240;
    window.marks=id=>({frame:id,capture_ns:id*5e7,tracked:true,age_ms:0,mode:'dual',
      lanes_pixels:[[[181,170],[181,190],[181,210]],[[220,170],[220,190],[220,210]]],
      detections:[{box:[20,80,120,154],label:'승용차',confidence:.91}]});
    window.shot=async(id,color,ready=false,session='s',age=0)=>{
      const ctx=c.getContext('2d');
      ctx.fillStyle=color;ctx.fillRect(0,0,384,240);
      const jpeg=c.toDataURL('image/jpeg').split(',')[1];
      return window.n16RoadVideo({session,source_frame_id:id,road_context:null,
        road_video:{frame:id,capture_ns:id*5e7,jpeg},road_display:ready?marks(id):null},age);
    };
    window.late=(id,extra={})=>window.n16RoadVideo({session:'s',source_frame_id:id,road_context:null,
      marks_only:true,capture_ns:id*5e7,road_display:marks(id),...extra},24);
    window.snapshot=()=>{
      const ctx=roadOverlay.getContext('2d'), pixel=(x,y)=>ctx.getImageData(x,y,1,1).data[3]>0;
      return [roadCanvas.getContext('2d').getImageData(1,1,1,1).data[0]>200,
        !roadOverlay.hidden&&pixel(181,190),!roadOverlay.hidden&&pixel(60,80)];
    };
  });
  await page.addScriptTag({path:path.join(__dirname,'..','status.js')});
  const state=()=>page.evaluate(()=>snapshot());
  await page.evaluate(()=>shot(1,'red',true));
  await page.clock.runFor(50);
  await page.evaluate(()=>shot(2,'blue'));
  await page.clock.runFor(24);
  for(const change of [{capture_ns:9},{session:'wrong'},{source_frame_id:3}]){
    await page.evaluate(ch=>late(2,ch),change);
    assert.deepEqual(await state(),[true,true,true]);
  }
  await page.evaluate(()=>late(2,{road_display:{...marks(2),capture_ns:9}}));
  assert.deepEqual(await state(),[true,true,true]);
  await page.evaluate(()=>late(2));
  assert.deepEqual(await state(),[false,true,true]);
  await page.clock.runFor(26);
  await page.evaluate(()=>shot(3,'red'));
  await page.clock.runFor(20);
  await page.evaluate(()=>n16Road({session:'s',source_frame_id:3,road_view:marks(3)},20));
  assert.deepEqual(await state(),[true,true,true]);
  await page.clock.runFor(30);
  // A missing result must not stall the feed. Charge all transfer time.
  await page.evaluate(()=>shot(4,'blue',false,'s',15));
  await page.clock.runFor(24);
  assert.deepEqual(await state(),[true,true,true]);
  await page.clock.runFor(2);
  assert.deepEqual(await state(),[false,false,false]);
  await page.evaluate(()=>late(4));
  assert.deepEqual(await state(),[false,true,true]);
  await page.clock.runFor(200);
  assert.deepEqual(await state(),[false,false,false]);
  await page.clock.runFor(110);
  assert.match(await page.textContent('#overlayAge'),/멈춤/);
  await page.evaluate(()=>shot(5,'red'));
  await page.evaluate(()=>shot(1,'blue',true,'next'));
  await page.clock.runFor(45);
  assert.deepEqual(await state(),[false,true,true]);
  await page.evaluate(()=>shot(2,'red',false,'next'));
  await page.evaluate(()=>n16ClearRoad());
  await page.clock.runFor(45);
  assert.equal(await page.evaluate(()=>roadCanvas.hidden&&roadOverlay.hidden),true);
  // A late parked detection is valid on the staged picture only.
  // Wrong captures cannot replace it and the next image has no projection.
  await page.evaluate(()=>shot(6,'red',false,'s',10));
  await page.clock.runFor(11);
  await page.evaluate(()=>late(6,{road_display:{...marks(6),capture_ns:undefined,mode:'vehicles',lanes_pixels:[]}}));
  assert.equal(await page.evaluate(()=>roadCanvas.hidden),true);
  await page.evaluate(()=>late(6,{road_display:{...marks(6),mode:'vehicles',lanes_pixels:[]}}));
  assert.deepEqual(await state(),[true,false,true]);
  await page.clock.runFor(35);
  await page.evaluate(()=>shot(7,'blue'));
  await page.clock.runFor(41);
  assert.deepEqual(await state(),[false,false,false]);
  await page.evaluate(()=>late(6));
  assert.deepEqual(await state(),[false,false,false]);
  await page.evaluate(()=>n16ClearRoad());
  // A CPU-only result can arrive between the new JPEG and its deadline.
  await page.evaluate(()=>shot(8,'blue'));
  await page.clock.runFor(16);
  await page.evaluate(()=>late(8,{road_context:['model',true,false,1],
    road_display:{...marks(7),cpu:true,mode:'vehicles',age_ms:50,lanes_pixels:[]}}));
  await page.clock.runFor(25);
  assert.deepEqual(await state(),[false,false,true]);
  await page.evaluate(()=>late(8));
  assert.deepEqual(await state(),[false,true,true]);
  // HTTP can supply the JPEG just as the new socket sends that same
  // exposure with its boxes. Keep the original pixels and both deadlines.
  await page.evaluate(()=>{n16ClearRoad();return shot(9,'red')});
  await page.clock.runFor(15);
  await page.evaluate(()=>shot(9,'blue',true,'s',8));
  assert.deepEqual(await state(),[true,true,true]);
  await page.clock.runFor(226);
  assert.deepEqual(await state(),[true,false,false]);
  await page.evaluate(()=>shot(9,'blue',true,'s',0));
  assert.deepEqual(await state(),[true,false,false]);
  await page.clock.runFor(110);
  assert.match(await page.textContent('#overlayAge'),/멈춤/);
  await page.evaluate(()=>shot(10,'blue'));
  await page.clock.runFor(45);
  assert.deepEqual(await state(),[false,false,false]);
  await page.evaluate(async()=>{
    const c=document.createElement('canvas');c.width=384;c.height=240;
    const jpeg=c.toDataURL('image/jpeg').split(',')[1];
    const r={frame:10,capture_ns:10*5e7,jpeg};
    const data={session:'s',source_frame_id:10,road_context:null,road_video:r,road_display:marks(10)};
    await n16RoadVideo({...data,road_video:{...r,capture_ns:r.capture_ns+1}},5);
    await n16RoadVideo({...data,road_display:{...marks(10),capture_ns:r.capture_ns+1}},5);
    await n16RoadVideo({...data,road_display:marks(9)},5);
    await n16RoadVideo(data,240);
    await n16RoadVideo(data,5,()=>false);
  });
  assert.deepEqual(await state(),[false,false,false]);
  await page.evaluate(()=>shot(10,'red',true,'s',35));
  assert.deepEqual(await state(),[false,true,true]);
  await page.clock.runFor(196);
  assert.deepEqual(await state(),[false,false,false]);
  assert.deepEqual(errors,[]);
});

test('late recognition draws on its exact exposure once without extending either timer', async t => {
  const browser = await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(() => browser.close());
  const page = await browser.newPage({offline:true});
  await page.setContent('<button id="trackArm"></button><button id="trackStop"></button><input id="trackAutomatic">'+
    '<canvas id="roadCanvas" hidden></canvas><canvas id="roadOverlay" hidden></canvas><span id="overlayAge"></span>');
  await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
  await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
  await page.evaluate(()=>{window.fetch=()=>new Promise(()=>{});});
  await page.addScriptTag({path:path.join(__dirname,'..','status.js')});
  await page.evaluate(async ()=>{
    const c=document.createElement('canvas');c.width=384;c.height=240;
    const jpeg=c.toDataURL('image/jpeg').split(',')[1];
    await window.n16RoadVideo({session:'a',source_frame_id:5,road_video:{frame:5,capture_ns:123,jpeg}},0);
  });
  const deliver=(change={},age=35)=>page.evaluate(async ({change,age})=>{
    await window.n16RoadVideo({session:'a',source_frame_id:5,marks_only:true,capture_ns:123,
      road_display:{mode:'vehicles',frame:5,age_ms:0,tracked:true,
        detections:[{box:[60,80,160,154],label:'승용차',confidence:.91}]},...change},age);
    return !roadOverlay.hidden && roadOverlay.getContext('2d').getImageData(86,80,1,1).data[3]>180;
  },{change,age});
  await page.clock.runFor(35);
  for(const change of [{capture_ns:122},{session:'b'},{source_frame_id:4},{source_frame_id:6}]){
    assert.equal(await deliver(change),false);
  }
  assert.equal(await deliver({},241),false);
  const behind={mode:'vehicles',cpu:true,frame:4,capture_ns:73,age_ms:50,tracked:true,
    detections:[{box:[60,80,160,154],label:'승용차',confidence:.91}]};
  assert.equal(await deliver({road_display:{...behind,cpu:false}}),false);
  assert.equal(await deliver({road_display:{...behind,frame:3}}),false);
  assert.equal(await deliver({road_display:{...behind,capture_ns:124}}),false);
  assert.equal(await deliver({road_display:behind}),true);
  assert.match(await page.textContent('#overlayAge'),/CPU 표시 전용 · 1프레임 전/);
  assert.equal(await deliver({road_display:{mode:'vehicles',frame:5,age_ms:0,tracked:true,cpu:true,
    detections:[{box:[60,80,160,154],label:'승용차',confidence:.91}]}}),true);
  assert.match(await page.textContent('#overlayAge'),/CPU 표시 전용/);
  await page.clock.runFor(160);
  assert.equal(await deliver({},195),true);
  await page.clock.runFor(46);
  assert.equal(await page.evaluate(()=>roadOverlay.hidden),true);
  await page.clock.runFor(110);
  assert.equal(await deliver(),false);
  assert.match(await page.textContent('#overlayAge'),/멈춤/);
});

test('a gap can hold the last road image, never stale marks or another session', async t => {
  const browser = await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(() => browser.close());
  const page = await browser.newPage({offline:true});
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.setContent(`
    <button id="trackArm"></button><button id="trackStop"></button>
    <input id="trackAutomatic">
    <div id="roadPane"><canvas id="roadCanvas" hidden></canvas>
    <canvas id="roadOverlay" hidden></canvas><span id="overlayAge"></span></div>`);
  await page.clock.install({time: new Date('2026-01-01T00:00:00Z')});
  await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
  await page.evaluate(() => { window.fetch = () => new Promise(() => {}); });
  await page.addScriptTag({path:path.join(__dirname,'..','status.js')});
  const frame = (id, age=0, session='s') => page.evaluate(async ({id,age,session}) => {
    const c = document.createElement('canvas');
    c.width=384; c.height=240;
    const jpeg=c.toDataURL('image/jpeg').split(',')[1];
    await window.n16RoadVideo({session,source_frame_id:id,road_video:{frame:id,jpeg}},age);
  },{id,age,session});
  const marks = () => page.evaluate(() => window.n16Road({
    session:'s',source_frame_id:1,road_view:{frame:1,detections:[]}
  },0));
  const state = () => page.evaluate(() => [
    !document.getElementById('roadCanvas').hidden,
    !document.getElementById('roadOverlay').hidden,
    document.getElementById('overlayAge').hasAttribute('data-held')
  ]);

  await frame(1);
  await marks();
  assert.deepEqual(await state(),[true,true,false]);
  await page.clock.runFor(241);
  assert.deepEqual(await state(),[true,false,false]);
  await page.clock.runFor(110);
  await marks();
  await page.evaluate(() => window.n16ClearRoadMarks());
  assert.deepEqual(await state(),[true,false,true]);
  assert.match(await page.textContent('#overlayAge'),/멈춤/);
  await page.clock.runFor(149);
  await frame(11,100);
  assert.deepEqual(await state(),[true,false,false]);
  await page.clock.runFor(251);
  assert.deepEqual(await state(),[true,false,true]);
  await frame(10); // Out of order.
  await frame(12,300); // Too old on arrival.
  await page.clock.runFor(1148);
  assert.deepEqual(await state(),[true,false,true]);
  await page.clock.runFor(2);
  assert.deepEqual(await state(),[false,false,false]);

  await frame(42);
  await page.clock.runFor(401);
  await page.evaluate(() => window.n16RoadVideo({session:'next',source_frame_id:1},0));
  assert.deepEqual(await state(),[false,false,false]);
  await frame(2,0,'next');
  assert.deepEqual(await state(),[true,false,false]);
  await page.evaluate(async () => {
    const c=document.createElement('canvas'); c.width=384; c.height=240;
    const jpeg=c.toDataURL('image/jpeg').split(',')[1];
    const road_video={frame:4,jpeg,capture_ns:500000000};
    const road_display={frame:3,age_ms:50,mode:'vehicles',detections:[{box:[50,50,140,130],label:'차량',confidence:.88}]};
    const data={session:'next',source_frame_id:5,road_video,road_display};
    await window.n16RoadVideo(data,30);
    if(!document.getElementById('roadOverlay').hidden)throw Error('unmarked mismatch');
    road_video.independent=true;
    await window.n16RoadVideo(data,30);
  });
  assert.deepEqual(await state(),[true,true,false]);
  assert.match(await page.textContent('#overlayAge'),/표시 전용.*1프레임 전/);
  await page.clock.runFor(161);
  assert.deepEqual(await state(),[true,false,false]);
  assert.deepEqual(errors,[]);
});

test('the road-only cursor advances without wide video or a wide WebSocket', async t => {
  const browser = await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(() => browser.close());
  const page = await browser.newPage({offline:true});
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.setContent(`
    <button id="trackArm"></button><button id="trackStop"></button>
    <input id="trackAutomatic">
    <div id="roadPane"><canvas id="roadCanvas" hidden></canvas>
    <canvas id="roadOverlay" hidden></canvas><span id="overlayAge"></span></div>`);
  // The assertions below synchronously read GPU pixels between two mock
  // replies. Keep that host-side readback outside the live poll timeout.
  await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
  await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
  await page.evaluate(() => {
    window.reads=[];
    window.fetch=(url,options)=>{
      if(url==='/api/n16-cutin/status')return Promise.resolve(Response.json({road_stream:true,road_connected:true}));
      if(!url.startsWith('/api/n16-cutin/road?'))return new Promise(()=>{});
      window.reads.push([decodeURIComponent(url.split('after=')[1]),options.headers['X-N16-View']]);
      const start=performance.now();
      return new Promise(resolve=>{
        window.sendRoad=(id,color)=>{
          const c=document.createElement('canvas');
          c.width=384;c.height=240;
          const ctx=c.getContext('2d');
          ctx.fillStyle=color;ctx.fillRect(0,0,384,240);
          const jpeg=c.toDataURL('image/jpeg').split(',')[1];
          resolve(Response.json({cursor:'s:'+id,age_ms:0,wait_ms:performance.now()-start,frame:{
            session:'s',source_frame_id:id,road_video:{frame:id,jpeg},
            road_display:{frame:id,mode:'vehicles',age_ms:0,detections:[]}
          }}));
        };
      });
    };
  });
  await page.addScriptTag({path:path.join(__dirname,'..','status.js')});
  const ready=async n=>{
    const limit=Date.now()+3000;
    while(Date.now()<limit){
      await page.clock.runFor(1);
      if(await page.evaluate(count=>reads.length===count,n))return;
    }
    assert.fail('road request '+n+' did not arrive');
  };
  await ready(1);
  await page.evaluate(()=>sendRoad(701,'red'));
  await ready(2);
  assert.equal(await page.evaluate(()=>roadCanvas.getContext('2d').getImageData(1,1,1,1).data[0]>235),true);
  await page.evaluate(()=>sendRoad(717,'blue'));
  await ready(3);
  assert.deepEqual(await page.evaluate(async()=>{
    await window.n16RoadVideo({session:'late-wide',source_frame_id:1},0);
    window.n16ClearRoadMarks();
    return [reads,roadCanvas.hidden,roadOverlay.hidden,roadCanvas.getContext('2d').getImageData(1,1,1,1).data[2]>235];
  }),[[['','pair'],['s:701','pair'],['s:717','pair']],false,false,true]);
  assert.deepEqual(errors,[]);
});


test('one transport retry keeps only an existing live road socket and never extends its deadline', async t => {
  const browser = await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(() => browser.close());
  const page = await browser.newPage({offline:true});
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.setContent([
    '<button id="trackArm"></button><button id="trackStop"></button><input id="trackAutomatic">',
    '<div id="roadPane"><canvas id="roadCanvas" hidden></canvas>',
    '<canvas id="roadOverlay" hidden></canvas><span id="overlayAge"></span></div>'
  ].join(''));
  await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
  await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
  await page.evaluate(() => {
    window.calls=[];
    window.next={road_stream:false,comma_connected:false,road_retry:true};
    window.fetch=async url=>{
      if(url==='/api/n16-cutin/status')return {ok:true,json:async()=>window.next};
      if(url.startsWith('/api/n16-cutin/road?'))calls.push('http');
      return new Promise(()=>{});
    };
    window.SidevisionStream={connect(name,handler){
      calls.push(name);
      window.socket=handler;
      return ()=>calls.push('stop');
    }};
    window.sendRoad=async (id,color)=>{
      const c=document.createElement('canvas');
      c.width=384;c.height=240;
      const ctx=c.getContext('2d');
      ctx.fillStyle=color;ctx.fillRect(0,0,384,240);
      const jpeg=c.toDataURL('image/jpeg').split(',')[1];
      await socket.frame({cursor:'s:'+id,age_ms:0,frame:{
        session:'s',source_frame_id:id,road_video:{frame:id,jpeg}
      }},performance.now(),socket.isCurrent);
    };
  });
  await page.addScriptTag({path:path.join(__dirname,'..','status.js')});
  const check=()=>page.evaluate(()=>calls);
  const live={road_stream:true,comma_connected:true};
  const retry={road_stream:false,comma_connected:false,road_retry:true};
  const advance=async (status,ms=100)=>{
    await page.evaluate(value=>{window.next=value},status);
    await page.clock.runFor(ms);
  };
  assert.deepEqual(await check(),[]);
  await advance(live);
  await page.evaluate(()=>sendRoad(101,'red'));
  await advance(retry);
  assert.deepEqual(await check(),['road']);
  await page.evaluate(()=>sendRoad(102,'blue'));
  assert.equal(await page.evaluate(()=>roadCanvas.getContext('2d').getImageData(1,1,1,1).data[2]>235),true);
  await advance(live);
  await advance(retry);
  await page.clock.runFor(11);
  assert.deepEqual(await check(),['road','stop']);
  await advance(retry);
  assert.deepEqual(await check(),['road','stop']);
  await advance(live);
  await page.evaluate(()=>sendRoad(103,'red'));
  await advance(retry);
  await advance(retry);
  assert.deepEqual(await check(),['road','stop','road','stop']);
  await advance(live);
  await page.evaluate(()=>sendRoad(104,'red'));
  await advance({road_stream:false,comma_connected:true});
  assert.deepEqual(await check(),['road','stop','road','stop','road','stop']);
  await advance(live);
  await advance(retry); // new socket hasn't delivered a JPEG
  assert.deepEqual((await check()).slice(6),['road','stop']);
  await advance(live);
  await page.evaluate(()=>sendRoad(105,'red'));
  await advance(retry);
  await page.evaluate(()=>{
    for(const value of [true,false]){
      Object.defineProperty(document,'hidden',{configurable:true,value});
      document.dispatchEvent(new Event('visibilitychange'));
    }
  });
  await page.clock.runFor(1500);
  assert.deepEqual((await check()).slice(8),['road','stop']);
  assert.equal(await page.evaluate(()=>roadCanvas.hidden&&roadOverlay.hidden),true);
  assert.deepEqual(errors,[]);
});

test('live road retries at most twice in HTTP gaps, deferring while pictures advance', async t => {
  const browser = await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(() => browser.close());
  const errors = [];
  for(const scenario of ['empty','picture','cold']){
    const page = await browser.newPage({offline:true});
    page.on('pageerror', e => errors.push(e.message));
    await page.setContent([
      '<button id="trackArm"></button><button id="trackStop"></button><input id="trackAutomatic">',
      '<div id="roadPane"><canvas id="roadCanvas" hidden></canvas>',
      '<canvas id="roadOverlay" hidden></canvas><span id="overlayAge"></span></div>'
    ].join(''));
    await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
    await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
    await page.evaluate(scenario=>{
      const c=document.createElement('canvas');
      c.width=384;c.height=240;
      const jpeg=c.toDataURL('image/jpeg').split(',')[1];
      window.video=id=>({cursor:'s:'+id,age_ms:0,wait_ms:0,frame:{
        session:'s',source_frame_id:id,road_video:{frame:id,jpeg,capture_ns:id*5e7},road_context:null
      }});
      window.opened=[];
      window.stops=window.http=0;
      window.SidevisionStream={connect(name,handler){
        opened.push(performance.now());
        window.socket=handler;
        return ()=>stops++;
      }};
      window.fetch=async url=>{
        if(url==='/api/n16-cutin/status')return {ok:true,json:async()=>({road_stream:true})};
        if(!url.startsWith('/api/n16-cutin/road?'))return new Promise(()=>{});
        ++http;
        // A duplicate or a marks-only answer cannot defer a retry.
        // One real picture postpones the probe but cannot mask a later outage.
        if(http===1&&scenario==='picture')await new Promise(resolve=>setTimeout(resolve,120));
        if(http===1&&scenario!=='cold')return {ok:true,json:async()=>video(scenario==='picture'?2:1)};
        if(http===2)return {ok:true,json:async()=>({cursor:'s:1:done',age_ms:0,wait_ms:0,frame:{
          session:'s',source_frame_id:1,marks_only:true,capture_ns:5e7,
          road_display:{frame:1,mode:'vehicles',age_ms:0,capture_ns:5e7,detections:[]}
        }})};
        await new Promise(resolve=>setTimeout(resolve,40));
        return {ok:true,status:204};
      };
    },scenario);
    await page.addScriptTag({path:path.join(__dirname,'..','status.js')});
    await page.clock.runFor(1);
    if(scenario!=='cold')await page.evaluate(()=>socket.frame(video(1),performance.now(),socket.isCurrent));
    await page.clock.runFor(280);
    const deadline=Date.now()+3000;
    while(await page.evaluate(()=>http<3)){
      assert.ok(Date.now()<deadline,'HTTP fallback stalled');
      await page.clock.runFor(1);
    }
    const sockets=()=>page.evaluate(()=>opened.length);
    assert.equal(await sockets(),1);
    await page.clock.runFor(245);
    assert.equal(await sockets(),scenario==='empty'?2:1);
    await page.clock.runFor(1550);
    assert.equal(await sockets(),scenario==='cold'?1:3);
    assert.equal(await page.evaluate(()=>roadCanvas.hidden&&roadOverlay.hidden),true);
    assert.equal(await page.evaluate(()=>stops===opened.length),true);
    await page.clock.runFor(2600);
    assert.equal(await sockets(),scenario==='cold'?1:3);
    await page.clock.runFor(2200);
    assert.equal(await sockets(),scenario==='cold'?2:4);
    await page.close();
  }
  assert.deepEqual(errors,[]);
});

test('only a full 30 m virtual path gets an end marker and showLane hides both boundaries', async t => {
  const browser = await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(() => browser.close());
  const page = await browser.newPage({offline:true});
  await page.setContent(`<button id="trackArm"></button><button id="trackStop"></button><input id="trackAutomatic">
    <input id="showLane" type="checkbox" checked><canvas id="test" width="640" height="240"></canvas>`);
  await page.evaluate(() => {window.fetch=()=>new Promise(()=>{});});
  await page.addScriptTag({path:path.join(__dirname,'..','status.js')});
  const checks = await page.evaluate(() => {
    const c=document.getElementById('test').getContext('2d');
    const lines=[[[100,300],[190,218],[200,190]],[[320,300],[230,218],[220,190]]];
    const paint=(range_m,points=lines)=>{
      c.clearRect(0,0,640,240);
      window.n16PaintVirtual(c,{range_m,lines:points,width_m:3.2},640,240);
      return [200,210,240].map(x=>c.getImageData(x,190,1,1).data[3]>0);
    };
    const results=[paint(30),paint(28),paint(31),paint(30,[[],[]])];
    document.getElementById('showLane').checked=false;
    return [...results,paint(30)];
  });
  assert.deepEqual(checks,[[true,true,true],[true,false,false],...[1,2,3].map(()=>[false,false,false])]);
});

async function roadSocketPage(browser,errors,scenario){
  const page=await browser.newPage({offline:true});
  page.on('pageerror',e=>errors.push(e.message));
  await page.setContent('<button id="trackArm"></button><button id="trackStop"></button><input id="trackAutomatic">'+
    '<canvas id="roadCanvas" hidden></canvas><canvas id="roadOverlay" hidden></canvas><span id="overlayAge"></span>');
  await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
  await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
  await page.evaluate(scenario=>{
    const c=document.createElement('canvas');
    c.width=384;c.height=240;
    const jpeg=c.toDataURL('image/jpeg').split(',')[1];
    window.video=(id,session='s')=>({cursor:session+':'+id,age_ms:0,wait_ms:0,frame:{
      session,source_frame_id:id,road_video:{frame:id,jpeg,capture_ns:id*5e7},road_context:[null,false]
    }});
    window.link={comma_connected:true,road_stream:true,video_connected:scenario==='warm',road_connected:false};
    window.opened=window.stopped=window.draws=0;
    window.requests=[];
    const ctx=roadCanvas.getContext('2d',{alpha:false}),draw=ctx.drawImage.bind(ctx);
    ctx.drawImage=(...args)=>{draws++;draw(...args)};
    window.SidevisionStream={connect(name,listener){
      opened++;
      window.socket=listener;
      return ()=>stopped++;
    }};
    window.deliver=async(id,age=0)=>{
      const data=video(id);data.age_ms=age;
      socket.receive(data,performance.now(),false);
      await socket.frame(data,performance.now(),socket.isCurrent);
    };
    window.fetch=async(url,{signal})=>{
      if(url==='/api/n16-cutin/status')return {ok:true,json:async()=>link};
      if(!url.startsWith('/api/n16-cutin/road?'))return new Promise(()=>{});
      return new Promise((resolve,reject)=>{
        requests.push({url,signal,send:data=>resolve({ok:true,json:async()=>data})});
        signal.addEventListener('abort',()=>reject(new Error('cancelled')));
      });
    };
  },scenario);
  await page.addScriptTag({path:path.join(__dirname,'..','status.js')});
  return page;
}

async function waitRoadDraw(page,count){
  const deadline=Date.now()+3000;
  while(await page.evaluate(()=>draws)<count){
    assert.ok(Date.now()<deadline,'HTTP picture stalled');
  }
}

test('cold camera keeps only the initial road socket alongside bounded HTTP startup', async t => {
  const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(()=>browser.close());
  const errors=[];
  for(const scenario of ['socket','http','empty','hide','disable','warm']){
    const page=await roadSocketPage(browser,errors,scenario);
    const state=()=>page.evaluate(()=>[opened,stopped,requests.length,draws]);
    await page.clock.runFor(249);
    assert.deepEqual(await state(),[1,0,0,0]);
    await page.clock.runFor(1);
    assert.deepEqual(await state(),[1,scenario==='warm'?1:0,1,0]);
    if(scenario==='socket'){
      await page.clock.runFor(50);
      await page.evaluate(()=>deliver(3));
      assert.equal(await page.evaluate(()=>requests[0].signal.aborted),true);
      await page.evaluate(()=>requests[0].send(video(90,'old')));
      await page.clock.runFor(209);
      assert.deepEqual(await state(),[1,0,1,1]);
      await page.clock.runFor(1);
      assert.deepEqual(await state(),[1,1,2,1]);
      assert.equal(await page.evaluate(()=>requests[1].url.endsWith('after=s%3A3')),true);
    }else if(scenario==='http'){
      await page.evaluate(()=>requests[0].send(video(1)));
      const deadline=Date.now()+3000;
      while(await page.evaluate(()=>draws===0)){
        assert.ok(Date.now()<deadline,'HTTP picture stalled during cold start');
        await page.clock.runFor(1);
      }
      await page.evaluate(()=>deliver(1));
      await page.clock.runFor(50);
      await page.evaluate(()=>deliver(2));
      assert.equal(await page.evaluate(()=>draws),2);
      assert.equal(await page.evaluate(()=>stopped),0);
    }else if(scenario==='empty'){
      await page.clock.runFor(3249);
      assert.equal(await page.evaluate(()=>stopped),0);
      await page.clock.runFor(1);
      assert.equal(await page.evaluate(()=>stopped),1);
      await page.clock.runFor(1749);
      assert.equal(await page.evaluate(()=>opened),1);
      await page.clock.runFor(850);
      assert.equal(await page.evaluate(()=>opened),2);
    }else if(scenario==='hide'||scenario==='disable'){
      await page.evaluate(hide=>{
        if(hide){
          Object.defineProperty(document,'hidden',{value:true,configurable:true});
          document.dispatchEvent(new Event('visibilitychange'));
        }else link.road_stream=false;
      },scenario==='hide');
      await page.clock.runFor(200);
      assert.equal(await page.evaluate(()=>requests[0].signal.aborted),true);
      assert.deepEqual(await state(),[1,1,1,0]);
    }
    await page.close();
  }
  assert.deepEqual(errors,[]);
});

test('a live road decode gets only its remaining time alongside HTTP', async t => {
  const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(()=>browser.close());
  const errors=[];
  for(const scenario of ['decode','expired','deadline','http','previous','hide']){
    const page=await roadSocketPage(browser,errors,'warm');
    await page.clock.runFor(1);
    await page.evaluate(()=>deliver(1));
    await page.clock.runFor(35);
    await page.evaluate(scenario=>{
      const proto=HTMLImageElement.prototype, real=proto.decode;
      proto.decode=async function(){
        proto.decode=real;
        const wait=new Promise(resolve=>{window.finish=resolve});
        await real.call(this);
        await wait;
      };
      window.pending=deliver(2,scenario==='expired'?155:71);
    },scenario);
    const state=()=>page.evaluate(()=>[opened,stopped,requests.length,draws]);
    await page.clock.runFor(174);
    assert.deepEqual(await state(),[1,0,0,1]);
    await page.clock.runFor(1);
    assert.deepEqual(await state(),[1,0,1,1]);
    if(scenario==='hide'){
      await page.evaluate(()=>{
        Object.defineProperty(document,'hidden',{value:true,configurable:true});
        document.dispatchEvent(new Event('visibilitychange'));
      });
    }else if(scenario==='http'||scenario==='previous'){
      await page.evaluate(scenario=>requests[0].send(video(3,scenario==='http'?'s':'old')),scenario);
      if(scenario==='http')await waitRoadDraw(page,2);
    }
    const timeout=scenario==='expired'?20:90;
    const limit=scenario==='deadline'||scenario==='expired';
    await page.clock.runFor(limit?timeout:50);
    await page.evaluate(async()=>{finish();await pending});
    if(scenario==='hide'){
      assert.deepEqual(await state(),[1,1,1,1]);
      assert.equal(await page.evaluate(()=>roadCanvas.hidden&&requests[0].signal.aborted),true);
    }else if(limit){
      assert.equal(await page.evaluate(()=>stopped===1&&draws===1),true);
    }else if(scenario==='http'){
      assert.equal(await page.evaluate(()=>draws),2);
      await page.clock.runFor(50);
      assert.equal(await page.evaluate(()=>stopped),1);
    }else{
      assert.equal(await page.evaluate(()=>draws===2&&stopped===0),true);
      assert.equal(await page.evaluate(()=>requests.at(-1).signal.aborted),true);
      await page.evaluate(()=>deliver(3));
      await page.clock.runFor(209);
      assert.equal(await page.evaluate(()=>draws===3&&stopped===0),true);
      await page.clock.runFor(1);
      assert.equal(await page.evaluate(()=>stopped===1&&requests.at(-1).url.endsWith('after=s%3A3')),true);
    }
    await page.close();
  }
  assert.deepEqual(errors,[]);
});

test('a skipping road fallback can spend one early probe without pausing HTTP', async t => {
  const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(()=>browser.close());
  const errors=[];
  for(const scenario of ['continuous','skip','failed','twice']){
    const page=await roadSocketPage(browser,errors,'warm');
    await page.clock.runFor(1);
    await page.evaluate(()=>deliver(1));
    await page.clock.runFor(210);
    assert.deepEqual(await page.evaluate(()=>[opened,stopped,requests.length]),[1,1,1]);
    let id=1;
    for(let i=0;i<(scenario==='failed'?23:12);i++){
      if(i<9)assert.equal(await page.evaluate(()=>opened),1);
      id+=scenario==='continuous'||(scenario==='twice'&&i>=2)?1:3;
      await page.evaluate(id=>requests.at(-1).send(video(id)),id);
      await waitRoadDraw(page,i+2);
      await page.clock.runFor(100);
      assert.equal(await page.evaluate(()=>requests.at(-1).signal.aborted),false);
      if(i===8&&scenario==='skip'){
        assert.deepEqual(await page.evaluate(()=>[opened,stopped]),[2,1]);
        await page.evaluate(id=>deliver(id+1),id);
        assert.equal(await page.evaluate(()=>requests.at(-1).signal.aborted),true);
        await page.evaluate(()=>requests.at(-1).send(video(90,'old')));
        await page.clock.runFor(210);
        assert.equal(await page.evaluate(()=>draws),11);
        assert.equal(await page.evaluate(id=>requests.at(-1).url.endsWith('after=s%3A'+(id+1)),id),true);
        break;
      }
    }
    if(scenario==='failed')assert.deepEqual(await page.evaluate(()=>[opened,stopped,draws]),[2,2,24]);
    if(scenario==='continuous'||scenario==='twice')assert.equal(await page.evaluate(()=>opened),1);
    await page.close();
  }
  assert.deepEqual(errors,[]);
});

test('the periodic road socket retry does not leave a 250 ms gap in healthy HTTP video', async t => {
  const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(()=>browser.close());
  const errors=[];
  const page=await roadSocketPage(browser,errors,'warm');
  await page.clock.runFor(251);
  assert.deepEqual(await page.evaluate(()=>[opened,stopped,requests.length]),[1,1,1]);
  for(let id=1;id<=52;id++){
    await page.evaluate(id=>requests.at(-1).send(video(id)),id);
    await waitRoadDraw(page,id);
    await page.clock.runFor(100);
    assert.equal(await page.evaluate(()=>requests.at(-1).signal.aborted),false);
    assert.equal(await page.evaluate(()=>requests.length),id+1);
  }
  assert.deepEqual(await page.evaluate(()=>[opened,draws]),[2,52]);
  await page.evaluate(()=>deliver(53));
  assert.equal(await page.evaluate(()=>requests.at(-1).signal.aborted),true);
  assert.deepEqual(errors,[]);
});

test('only a fresh road image two frames ahead can release a slow socket decode', async t => {
  const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(()=>browser.close());
  const errors=[];
  const page=await roadSocketPage(browser,errors,'warm');
  await page.clock.runFor(1);
  await page.evaluate(async()=>{
    await deliver(1);
    window.block=(id,age=0)=>{
      const proto=HTMLImageElement.prototype, real=proto.decode;
      const task={};
      proto.decode=async function(){
        proto.decode=real;
        const gate=new Promise(resolve=>{task.release=resolve});
        await real.call(this);
        await gate;
      };
      const draw=window.n16RoadVideo;
      window.n16RoadVideo=(...args)=>{
        window.n16RoadVideo=draw;
        task.image=draw(...args);
        return task.image;
      };
      deliver(id,age).then(()=>{task.done=true});
      return task;
    };
    window.sendNext=(...args)=>socket.receive(video(...args),performance.now(),true);
    window.first=block(2);
  });
  await page.clock.runFor(79);
  await page.evaluate(()=>socket.receive({...video(4),age_ms:149},performance.now(),true));
  assert.equal(await page.evaluate(()=>!!first.done),false);
  await page.clock.runFor(1);
  await page.evaluate(()=>{
    sendNext(3);
    sendNext(4,'old');
    const previous=video(4);
    previous.frame.road_video.capture_ns=50;
    socket.receive(previous,performance.now(),true);
    socket.receive({...video(4),age_ms:150},performance.now(),true);
    const invalid=video(4);
    invalid.frame.road_video.jpeg='';
    socket.receive(invalid,performance.now(),true);
  });
  assert.equal(await page.evaluate(()=>!!first.done),false);
  await page.evaluate(()=>sendNext(5));
  assert.equal(await page.evaluate(()=>first.done),true);
  // Returning to the socket's drain loop does not authorize a late paint.
  await page.evaluate(async()=>{first.release();await first.image});
  assert.equal(await page.evaluate(()=>draws),1);
  await page.evaluate(async()=>{await deliver(5);window.second=block(6)});
  await page.clock.runFor(100);
  await page.evaluate(()=>sendNext(8));
  assert.equal(await page.evaluate(()=>second.done),true);
  await page.evaluate(async()=>{await deliver(8);window.third=block(9)});
  await page.clock.runFor(100);
  await page.evaluate(()=>sendNext(11));
  assert.equal(await page.evaluate(()=>!!third.done),false);
  await page.evaluate(async()=>{second.release();await second.image});
  // The third decode began while the second was retiring. It can only be
  // passed after that one actually finished and a fresh JPEG arrived.
  assert.equal(await page.evaluate(()=>!!third.done),false);
  await page.evaluate(()=>sendNext(12));
  assert.equal(await page.evaluate(()=>third.done),true);
  await page.evaluate(async()=>{
    await deliver(12);
    third.release();await third.image;
  });
  assert.deepEqual(await page.evaluate(()=>[opened,stopped,requests.length,draws]),[1,0,0,4]);
  // If there are no further packets, the pending JPEG is still eligible
  // at 80 ms. Its own marks may replace the queued metadata.
  await page.evaluate(()=>{window.fourth=block(13)});
  await page.clock.runFor(53);
  await page.evaluate(()=>{
    sendNext(15);
    const update=video(15);
    update.frame={session:'s',source_frame_id:15,marks_only:true,capture_ns:15*5e7};
    socket.receive(update,performance.now(),true);
  });
  await page.clock.runFor(26);
  assert.equal(await page.evaluate(()=>!!fourth.done),false);
  await page.clock.runFor(1);
  assert.equal(await page.evaluate(()=>fourth.done),true);
  await page.evaluate(async()=>{
    await deliver(15);
    fourth.release();await fourth.image;
    window.fifth=block(16);
  });
  // An unrelated marks packet replaced the pending picture. Its old
  // timeout must not authorize a jump to a JPEG that is no longer there.
  await page.clock.runFor(55);
  await page.evaluate(()=>{
    sendNext(18);
    socket.receive({frame:{session:'x',source_frame_id:19,marks_only:true}},performance.now(),true);
  });
  await page.clock.runFor(30);
  assert.equal(await page.evaluate(()=>!!fifth.done),false);
  await page.evaluate(async()=>{fifth.release();await fifth.image});
  assert.deepEqual(await page.evaluate(()=>[opened,stopped,requests.length,draws]),[1,0,0,6]);
  // When many images take longer than 80 ms, continually giving way to
  // a newer one can starve the canvas. Let one image make progress even
  // when the first cancelled decode has already settled.
  await page.evaluate(()=>{window.sixth=block(17)});
  await page.clock.runFor(80);
  await page.evaluate(()=>sendNext(19));
  assert.equal(await page.evaluate(()=>!!sixth.done),true);
  await page.evaluate(async()=>{
    sixth.release();await sixth.image;
    window.seventh=block(19);
  });
  await page.clock.runFor(80);
  await page.evaluate(()=>sendNext(21));
  assert.equal(await page.evaluate(()=>!!seventh.done),false);
  await page.clock.runFor(30);
  await page.evaluate(async()=>{seventh.release();await seventh.image});
  assert.deepEqual(await page.evaluate(()=>[opened,stopped,requests.length,draws]),[1,0,0,7]);
  await page.evaluate(()=>{window.eighth=block(21)});
  await page.clock.runFor(80);
  await page.evaluate(()=>sendNext(23));
  assert.equal(await page.evaluate(()=>!!eighth.done),true);
  await page.evaluate(async()=>{
    await deliver(23);
    eighth.release();await eighth.image;
  });
  assert.deepEqual(await page.evaluate(()=>[opened,stopped,requests.length,draws]),[1,0,0,8]);
  // During sustained slow decoding the previous exposure may still
  // finish first. Do not drop both images, or move the cursor back.
  await page.evaluate(()=>{window.ninth=block(24)});
  await page.clock.runFor(80);
  await page.evaluate(()=>sendNext(26));
  assert.equal(await page.evaluate(()=>!!ninth.done),true);
  await page.evaluate(()=>{window.tenth=block(26)});
  await page.clock.runFor(25);
  await page.evaluate(async()=>{ninth.release();await ninth.image});
  assert.deepEqual(await page.evaluate(()=>[opened,stopped,requests.length,draws]),[1,0,0,9]);
  await page.clock.runFor(55);
  await page.evaluate(()=>sendNext(28));
  assert.equal(await page.evaluate(()=>!!tenth.done),true);
  await page.evaluate(()=>{window.eleventh=block(28)});
  await page.clock.runFor(35);
  // More than 210 ms since exposure 23. Exposure 24 kept playback live.
  assert.deepEqual(await page.evaluate(()=>[opened,stopped,requests.length,draws]),[1,0,0,9]);
  await page.evaluate(async()=>{eleventh.release();await eleventh.image;tenth.release();await tenth.image});
  assert.deepEqual(await page.evaluate(()=>[opened,stopped,requests.length,draws]),[1,0,0,10]);
  // A still useful image can arrive just before the 210 ms watchdog.
  // The previous frame may not be redrawn after its successor.
  await page.evaluate(()=>{window.twelfth=block(29)});
  await page.clock.runFor(80);
  await page.evaluate(()=>sendNext(31));
  assert.equal(await page.evaluate(()=>!!twelfth.done),true);
  await page.evaluate(()=>{window.thirteenth=block(31)});
  await page.clock.runFor(120);
  await page.evaluate(async()=>{twelfth.release();await twelfth.image});
  assert.equal(await page.evaluate(()=>draws),11);
  await page.clock.runFor(15);
  assert.deepEqual(await page.evaluate(()=>[stopped,requests.length]),[0,0]);
  await page.evaluate(async()=>{thirteenth.release();await thirteenth.image});
  // Include the existing transfer time, even if the timer itself is short.
  await page.evaluate(()=>{window.fourteenth=block(32,160)});
  await page.clock.runFor(80);
  await page.evaluate(()=>sendNext(34));
  assert.equal(await page.evaluate(()=>!!fourteenth.done),true);
  await page.evaluate(()=>{window.fifteenth=block(34)});
  await page.clock.runFor(60);
  await page.evaluate(async()=>{fourteenth.release();await fourteenth.image});
  assert.equal(await page.evaluate(()=>draws),12);
  await page.evaluate(async()=>{fifteenth.release();await fifteenth.image});
  // HTTP is still started at 210 ms. Only a fresh, advancing result
  // on the same stream can win the remaining race.
  await page.evaluate(()=>{window.racing=block(35)});
  await page.clock.runFor(90);
  await page.evaluate(()=>sendNext(37));
  await page.evaluate(()=>{window.afterRace=block(37)});
  await page.clock.runFor(135);
  assert.deepEqual(await page.evaluate(()=>[stopped,requests.length,draws]),[0,1,13]);
  await page.evaluate(async()=>{racing.release();await racing.image});
  assert.deepEqual(await page.evaluate(()=>[stopped,requests.length,draws]),[0,1,14]);
  await page.clock.runFor(80);
  await page.evaluate(async()=>{afterRace.release();await afterRace.image});
  assert.deepEqual(await page.evaluate(()=>[stopped,requests.length,draws]),[0,1,15]);
  await page.clock.runFor(210);
  assert.deepEqual(await page.evaluate(()=>[opened,stopped,requests.length,draws]),[1,1,2,15]);
  assert.equal(await page.evaluate(()=>requests[1].url.endsWith('after=s%3A37')),true);
  assert.deepEqual(errors,[]);
});

test('one exact road result paints one set of labels on its JPEG', async t => {
  const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(()=>browser.close());
  const errors=[];
  const page=await roadSocketPage(browser,errors,'warm');
  await page.clock.runFor(1);
  const counts=await page.evaluate(async()=>{
    const ctx=roadOverlay.getContext('2d');
    const labels=[],boxes=[];
    const label=ctx.fillText.bind(ctx),box=ctx.strokeRect.bind(ctx);
    ctx.fillText=(s,...args)=>{labels.push(s);label(s,...args)};
    ctx.strokeRect=(...args)=>{boxes.push(args);box(...args)};
    const data=video(11);
    const marks=data.frame.road_display={mode:'vehicles',tracked:true,frame:11,
      capture_ns:data.frame.road_video.capture_ns,age_ms:0,detections:[
        {label:'차량',box:[50,45,105,87],confidence:.94}
      ]};
    socket.receive(data,performance.now(),false);
    await socket.frame(data,performance.now(),socket.isCurrent);
    window.n16Road({session:'s',source_frame_id:11,road_view:marks},0);
    return {labels,boxes,draws,visible:!roadOverlay.hidden};
  });
  assert.deepEqual(counts,{labels:['차량 94%'],boxes:[[50,45,55,42]],draws:1,visible:true});
  await page.clock.runFor(210);
  assert.equal(await page.evaluate(()=>!roadOverlay.hidden),true);
  await page.clock.runFor(30);
  assert.equal(await page.evaluate(()=>roadOverlay.hidden&&!roadCanvas.hidden),true);
  assert.deepEqual(errors,[]);
});

test('wide crop and road camera keep adjacent vehicle labels separate without changing boxes', async t => {
  const browser = await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(() => browser.close());
  const page = await browser.newPage({offline:true});
  await page.setContent('<div id="roadPane"><canvas id="roadCanvas" hidden></canvas>'+
    '<canvas id="roadOverlay" hidden></canvas><span id="overlayAge"></span></div>');
  await page.evaluate(() => { window.fetch=()=>new Promise(()=>{}); });
  await page.addScriptTag({path:path.join(__dirname,'..','status.js')});
  const result=await page.evaluate(async () => {
    function record(ctx) {
      const out={labels:[],boxes:[],text:[]};
      for(const [method,key] of [['fillRect','labels'],['strokeRect','boxes'],['fillText','text']]){
        const original=ctx[method].bind(ctx);
        ctx[method]=(...args)=>{out[key].push(args);return original(...args)};
      }
      return out;
    }
    const detections=[
      {box:[100,174,146,194],label:'트럭',confidence:.49},
      {box:[126,181,179,203],label:'승용차',confidence:.77,cutin_state:'approach'},
      {box:[165,183,188,201],label:'승용차',confidence:.43,cutin_state:'confirmed'},
      {box:[530,49,639,239],label:'버스',confidence:.82},
      {box:[290,162,340,199],estimated:true},
      {box:[180,16,240,44],label:'승용차',confidence:.75}
    ];
    const canvas=document.createElement('canvas');
    canvas.width=640;canvas.height=192;
    const ctx=canvas.getContext('2d'), wide=record(ctx);
    ctx.translate(0,-48);
    const marker=[145,123,200,147];
    const input=JSON.stringify(detections);
    window.n16PaintWideDetections(ctx,{width:640,detections},48,240,marker);
    const road=record(document.getElementById('roadOverlay').getContext('2d'));
    const jpeg=document.createElement('canvas');
    jpeg.width=384;jpeg.height=240;
    await window.n16RoadVideo({session:'s',source_frame_id:11,
      road_video:{frame:11,jpeg:jpeg.toDataURL('image/jpeg').split(',')[1],capture_ns:550000000},
      road_display:{frame:11,mode:'vehicles',tracked:true,age_ms:0,detections:[
        {box:[55,86,125,174],confidence:.92,label:'승용차'},
        {box:[110,88,177,167],confidence:.89,label:'트럭'},
        {box:[320,3,383,196],confidence:.86,label:'버스'}
      ]}},0);
    return {wide,road,unchanged:input===JSON.stringify(detections)};
  });
  assert.ok(result.unchanged);
  assert.deepEqual(result.wide.boxes,[[100,174,46,20],[126,181,53,22],[165,183,23,18],[530,49,109,190],[290,162,50,37]]);
  assert.deepEqual(result.road.boxes,[[55,86,70,88],[110,88,67,79],[320,3,63,193]]);
  assert.deepEqual(result.wide.text.map(x=>x[0]).sort(),['트럭 49%','승용차 77%','승용차 43%','버스 82%'].sort());
  assert.deepEqual(result.road.text.map(x=>x[0]).sort(),['승용차 92%','트럭 89%','버스 86%'].sort());
  for(const [view,width,top] of [[result.wide,640,48],[result.road,384,0]]){
    const rects=view.labels.slice();
    if(top)rects.push([145,123,55,24]);
    rects.forEach(([x,y,w,h],i)=>{
      assert.ok(x>=0 && x+w<=width && y>=top && y+h<=240);
      for(const [a,b,u,v] of rects.slice(0,i))assert.ok(a>=x+w || a+u<=x || b>=y+h || b+v<=y);
    });
  }
});

test('native road websocket pairs an overtaking JPEG and late model without blanking the visible path', async t=>{
  const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL||undefined});
  t.after(()=>browser.close());
  const errors=[];
  const page=await roadSocketPage(browser,errors,'warm');
  await page.clock.runFor(1);
  await page.evaluate(()=>{
    window.pair=async(id,previous=false)=>{
      const data=video(id), f=data.frame;
      f.road_context=['live',false,false,1];
      if(previous){
        f.capture_ns=f.road_video.capture_ns;
        delete f.road_video;
        f.marks_only=true;
        f.previous_native={mode:'display',native_only:true,tracked:true,frame:id-1,capture_ns:(id-1)*5e7,
          age_ms:50, detections:[], path_pixels:[[190,200],[190,145]], native_lead_m:20+id-1};
      }
      socket.receive(data,performance.now(),false);
      await socket.frame(data,performance.now(),socket.isCurrent);
      return [draws,overlayAge.textContent,roadOverlay.getContext('2d').getImageData(190,160,1,1).data[3]];
    };
  });
  await page.evaluate(()=>pair(1));
  for(let id=2;id<=12;id++){
    await page.clock.runFor(id===2?50:44);
    const [visible,label,alpha]=await page.evaluate(i=>pair(i),id);
    if(id>=4){
      assert.equal(visible,id-2);
      assert.ok(label.includes((18+id)+'.0 m')&&alpha>0);
    }
    await page.clock.runFor(6);
    const [count,text,opacity]=await page.evaluate(i=>pair(i,true),id);
    assert.equal(count,id-1);
    assert.ok(text.includes((19+id)+'.0 m')&&opacity>0);
  }
  await page.clock.runFor(80);
  assert.equal(await page.evaluate(()=>draws),12);
  assert.equal(await page.evaluate(()=>roadOverlay.getContext('2d').getImageData(190,160,1,1).data[3]),0);
  assert.deepEqual(errors,[]);
});

test('native road marker is paired on a live ordinary exposure and never follows a newer picture', async t=>{
  const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL||undefined});
  t.after(()=>browser.close());
  const errors=[];
  const page=await roadSocketPage(browser,errors,'warm');
  await page.clock.runFor(1);
  await page.evaluate(()=>{
    const modelContext=['native-model',false,false,1];
    window.nativeMarks=id=>({frame:id,capture_ns:id*5e7,age_ms:0,mode:'display',native_only:true,
      tracked:true,native_lead_m:22.4,native_lead_point:[210,160],detections:[]});
    window.nativeVideo=(id,marks=false)=>{
      const f=video(id).frame;
      f.road_context=modelContext;
      if(marks)f.road_display=nativeMarks(id);
      return window.n16RoadVideo(f,10);
    };
    window.nativeLate=(id,shift=0)=>window.n16RoadVideo({
      session:'s',source_frame_id:id,capture_ns:id*5e7,road_context:modelContext,
      marks_only:true,road_display:{...nativeMarks(id),capture_ns:id*5e7+shift}
    },0);
    window.markerVisible=()=>roadOverlay.getContext('2d').getImageData(209,159,3,3).data.some((v,i)=>i%4===3&&v>0);
  });
  await page.evaluate(()=>nativeVideo(1,true));
  assert.equal(await page.evaluate(()=>draws),1);
  assert.equal(await page.evaluate(()=>markerVisible()),true);
  await page.clock.runFor(50);
  await page.evaluate(()=>nativeVideo(2));
  assert.equal(await page.evaluate(()=>draws),1);
  await page.clock.runFor(19);
  await page.evaluate(()=>nativeLate(2));
  assert.equal(await page.evaluate(()=>draws),2);
  assert.equal(await page.evaluate(()=>markerVisible()),true);
  await page.clock.runFor(31);
  await page.evaluate(()=>nativeVideo(3));
  await page.clock.runFor(40);
  assert.equal(await page.evaluate(()=>draws),3);
  assert.equal(await page.evaluate(()=>markerVisible()),false);
  assert.match(await page.locator('#overlayAge').textContent(),/최근 앞차 추정/);
  await page.clock.runFor(10);
  await page.evaluate(()=>nativeVideo(4));
  await page.clock.runFor(10);
  await page.evaluate(()=>nativeLate(4,1));
  assert.equal(await page.evaluate(()=>draws),3);
  await page.clock.runFor(30);
  assert.equal(await page.evaluate(()=>draws),4);
  assert.equal(await page.evaluate(()=>markerVisible()),false);
  assert.deepEqual(errors,[]);
});

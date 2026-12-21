// Set N16_VIEWER_HTML to the HTML served by viewer.py at /, without live data.
// Only local assets and mocked responses are used. Run with node --test.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {chromium} = require('playwright');

const html = process.env.N16_VIEWER_HTML;
test('link and update polling keep the strength editor and address card stationary',
  {skip: !html && 'requires N16_VIEWER_HTML'}, async t => {
    const browser = await chromium.launch({channel: process.env.CHROMIUM_CHANNEL || undefined});
    t.after(() => browser.close());
    const page = await browser.newPage({isMobile:true, hasTouch:true, locale:'ko-KR'});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/*', route => {
      const url = new URL(route.request().url()).pathname;
      if (url === '/') return route.fulfill({path:html});
      if (/^\/n16-cutin\/(status\.(js|css)|vpn\.js)$/.test(url))
        return route.fulfill({path:path.join(__dirname, '..', path.basename(url))});
      return route.abort();
    });
    await page.addInitScript(() => {
      // Advance each asynchronous renderer separately so an intermediate
      // frame with the archived text cannot be hidden by the next response.
      window.pending = {};
      window.fetch = (url, options) => new Promise(resolve => {
        pending[url] = {options, reply: data => resolve({ok:true, json:async () => data})};
      });
      window.WebSocket = class { close() {} addEventListener() {} };
    });
    await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
    await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
    await page.goto('http://127.0.0.1:8787/');
    await page.evaluate(() => {
      $('openSettings').click();
      const levels = {steering:0, curve:0, cutin:0, entry:true, sensitivity:0, side_percent:25};
      window.link = connected => ({
        connected, paired:connected, supported:true, automatic:{enabled:false, editable:connected},
        strength:{binding:'test', saved:levels, session:levels, editable:connected, entry_supported:true}
      });
      window.info = connected => ({
        comma_connected:connected, strength_limits:connected, live_settings:connected, engine_running:true,
        dual_supported:connected, dual_editable:connected, dual_binding:'test', pair_entry_supported:true
      });
      window.update = ready => ({
        n16_component:true, installed:UI_VERSION, native_installed:UI_VERSION, check:{},
        perception_updates_supported:true, perception:{version:'YOLO26s FP16'}, restore_ready:ready,
        checkpoint:{id:'test',version:UI_VERSION,comma:'11223344',saved:1797586868}
      });
      window.modelData = connected => ({
        ok:true, mode:'comma-local-yolo-v1', effective_name:'N16', selected:'n16', effective:'n16',
        models:[{id:'n16',name:'N16'}], selection_revision:'rev', read_only:false, n16_cutin:info(connected)
      });
      pending['/api/driving-model'].reply(modelData(false));
      pending['/api/update'].reply(update(false));
      pending['/api/track'].reply(link(false));
      pending['/api/n16-cutin/status'].reply(info(false));
      window.positions = () => {
        const sheet = document.querySelector('.sheetContent');
        return ['trackAutomatic','strength-cutin-1','strengthSave','networkPanel'].map(id =>
          $(id).getBoundingClientRect().top + sheet.scrollTop);
      };
    });
    for (const width of [320,360,390,460,540,640,920,1280]) {
      await page.setViewportSize({width,height:width < 500 ? 840 : 510});
      const before = await page.evaluate(() => {
        $('strengthSave').scrollIntoView({block:'center'});
        return positions();
      });
      for (const up of [true, false, true]) {
        await page.clock.runFor(110);
        const frames = await page.evaluate(async connected => {
          const frames = [];
          pending['/api/track'].reply(link(connected));
          await trackPolling;
          frames.push(positions());
          const request = updateStatus();
          pending['/api/update'].reply(update(connected));
          await request;
          frames.push(positions());
          const model = drivingModelStatus();
          pending['/api/driving-model'].reply(modelData(connected));
          await model;
          frames.push(positions());
          pending['/api/n16-cutin/status'].reply(info(connected));
          return frames;
        },up);
        frames.push(await page.evaluate(() => positions()));
        for (const frame of frames) assert.deepEqual(frame, before, 'poll at width ' + width);
        assert.equal(await page.locator('#strength-cutin-1').isDisabled(), !up);
        assert.match(await page.locator('#cutinStrengthHint').innerText(), up ? /감속 목표/ : /연결 확인/);
      }
      const edited = await page.evaluate(() => {
        $('strength-cutin-2').click();
        const changed = positions();
        $('strengthSave').click();
        const packet = JSON.parse(pending['/api/track'].options.body);
        const response = link(true);
        response.strength.saved = response.strength.session = packet.levels;
        pending['/api/track'].reply(response);
        return {changed, packet};
      });
      assert.equal(edited.packet.action, 'strength');
      assert.equal(edited.packet.levels.cutin, 1);
      assert.deepEqual(edited.changed, before);
      assert.deepEqual(await page.evaluate(() => positions()), before);
      assert.match(await page.locator('#strengthStored').innerText(), /강/);
    }
    for (const name of ['N16 Nav', 'Scarab', 'CD210', 'Springbok', 'Springbok + Parallax']) {
      const message = await page.evaluate(model => {
        window.n16RenderModel({...info(true), driving_model:model, state:'observing'});
        return $('drivingModelStatus').textContent;
      },name);
      assert.ok(message.includes(name + ' 추론 중'));
      assert.match(message, /YOLO26s 준비 완료/);
      assert.doesNotMatch(message, /미사용/);
    }
    const mismatch = await page.evaluate(() => {
      window.n16RenderModel({...info(true), state:'wrong_model'});
      return $('drivingModelStatus').textContent;
    });
    assert.match(mismatch, /호스트 확인 필요/);
    assert.doesNotMatch(mismatch, /준비 완료/);
    assert.deepEqual(errors, []);
  });

test('radar badge distinguishes receipt, match, correction and recent planner use even with details hidden',
  {skip: !html && 'requires N16_VIEWER_HTML'}, async t => {
    const browser = await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
    t.after(()=>browser.close());
    const page=await browser.newPage({isMobile:true,hasTouch:true,locale:'ko-KR'});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.route('**/*',route=>{
      const url=new URL(route.request().url()).pathname;
      if(url==='/')return route.fulfill({path:html});
      if(/^\/n16-cutin\/(status\.(js|css)|vpn\.js)$/.test(url))
        return route.fulfill({path:path.join(__dirname,'..',path.basename(url))});
      return route.abort();
    });
    await page.addInitScript(()=>{
      window.fetch=url=>new Promise(resolve=>{
        if(url==='/api/n16-cutin/status')window.respond=radar=>resolve(Response.json({
          comma_connected:true,phase:'running',label:'YOLO26s 감지 중',radar
        }));
      });
      window.WebSocket=class{close(){} addEventListener(){}};
    });
    await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
    await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
    await page.goto('http://127.0.0.1:8787/');
    const sample={age_ms:22,received_frames:41,matches:5,corrections:1};
    const send=async(value,label)=>{
      await page.evaluate(r=>respond(r),{...sample,...value});
      await page.clock.runFor(105);
      assert.equal(await page.textContent('#n16Radar'),'레이더 '+label);
    };
    await send({stage:'receiving'},'수신');
    await send({stage:'matched'},'차량 일치');
    await send({stage:'corrected'},'보정');
    assert.match(await page.textContent('#n16RadarTotals'),/차량 일치 5회 · 보정 1회/);
    await send({stage:'matched',age_ms:351},'대기');
    await send({stage:'receiving',recent_plan:{age_ms:1500,reason:'radar_gap_hold'}},'수신');
    await send({stage:'receiving',recent_plan:{age_ms:170,reason:'radar_gap_hold',applied:false}},'최근 판단 반영');
    assert.match(await page.textContent('#n16RadarTotals'),/감속 보류/);
    for(const [width,height] of [[1280,480],[960,320],[780,360],[560,360],[390,840],[320,610]]){
      await page.setViewportSize({width,height});
      for(const details of [true,false]){
        const fits=await page.evaluate(visible=>{
          $('showScreenDetails').checked=visible;showScreenDetails();
          const pane=$('roadPane').getBoundingClientRect(),badge=$('n16Radar').getBoundingClientRect();
          const title=$('roadPane').querySelector('.paneTitle').getBoundingClientRect();
          return badge.width>0&&badge.left>=pane.left&&badge.right<=pane.right&&badge.bottom<=pane.bottom&&
            (badge.right<=title.left||badge.top>=title.bottom);
        },details);
        assert.ok(fits,'badge must fit at '+width+' with details '+details);
      }
    }
    await page.clock.runFor(401);
    assert.equal(await page.textContent('#n16Radar'),'레이더 대기');
    assert.deepEqual(errors,[]);
  });

// Exercise the archived viewer's two video transports with the same visible
// landmarks. The detection coordinates still refer to the full wide JPEG.
test('wide crop excludes sky and dashboard, translates overlays and preserves road video',
  {skip: !html && 'requires N16_VIEWER_HTML'}, async t => {
    const browser = await chromium.launch({channel: process.env.CHROMIUM_CHANNEL || undefined});
    t.after(() => browser.close());
    const page = await browser.newPage({viewport:{width:1400,height:820}});
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.route('**/*', route => {
      const url = new URL(route.request().url()).pathname;
      if (url === '/') return route.fulfill({path:html});
      if (/^\/n16-cutin\/(status\.(js|css)|vpn\.js)$/.test(url))
        return route.fulfill({path:path.join(__dirname, '..', path.basename(url))});
      return route.abort();
    });
    await page.addInitScript(() => {
      window.fetch = () => new Promise(()=>{});
      window.WebSocket = class { close() {} addEventListener() {} };
    });
    await page.goto('http://127.0.0.1:8787/');
    const results = await page.evaluate(async () => {
      const results=[];
      const fixedRoad = [roadCanvas.width,roadCanvas.height];
      let index=0;
      for (const [width,height] of [[640,400],[384,240]]) {
        const raw=document.createElement('canvas');
        raw.width=width; raw.height=height;
        const p=raw.getContext('2d');
        p.fillStyle='green'; p.fillRect(0,0,width,height);
        const top=height===400?48:29, rows=height===400?192:115;
        p.fillStyle='blue'; p.fillRect(0,0,width,top);
        p.fillStyle='red'; p.fillRect(0,height*.6,width,height*.4);
        const blob=await new Promise(resolve=>raw.toBlob(resolve,'image/jpeg',1));
        for (const useBlob of [false,true]) {
          const frame={width,height,session:'a',index:++index,
            detections:[{box:[width*.25,top+rows*.25,width*.5,top+rows*.75],label:'car',confidence:.9},
                        {box:[10,0,60,top-1],label:'sky',confidence:.9},
                        {box:[10,height*.61,60,height*.7],label:'hidden',confidence:.9}]};
          if (useBlob) frame.jpeg_blob=blob;
          else frame.jpeg=raw.toDataURL('image/jpeg',1).split(',')[1];
          await draw({frame,fresh:true,age_ms:0},generation,performance.now());
          const virtual_lane={width_m:3.2,range_m:30,lines:[.68,.76].map(fraction=>
            [1.1,.95,.82].map(y=>[width*fraction,top+rows*y]))};
          frame.native_comparison={virtual_lane};
          overlayRecord={frame,age:0,arrived:performance.now()}; recognitionUntil=performance.now()+1000; paintOverlays();
          const marker=boxes.getImageData(canvas.width*.72,canvas.height*.82,1,1).data;
          const firstRow=ctx.getImageData(50,3,1,1).data;
          const lastRow=ctx.getImageData(50,canvas.height-4,1,1).data;
          const pixel=boxes.getImageData(canvas.width*.375,canvas.height*.75,1,1).data;
          const hidden=boxes.getImageData(15,canvas.height-10,1,1).data;
          results.push([canvas.height,Math.round(canvas.width*rows/width),overlay.width===canvas.width,
            firstRow[1]>firstRow[2],boxes.getImageData(15,4,1,1).data[3]===0,
            overlay.height===canvas.height,lastRow[1]>lastRow[0],pixel[3]>0,hidden[3]===0,
            marker[2]>marker[0]&&marker[3]>0,
            fixedRoad[0]===roadCanvas.width && fixedRoad[1]===roadCanvas.height]);
        }
      }
      return results;
    });
    assert.equal(results.length,4);
    for(const [height,expected,...checks] of results) {
      assert.equal(height,expected);
      assert.ok(checks.every(Boolean), JSON.stringify(results));
    }
    assert.deepEqual(errors,[]);
  });

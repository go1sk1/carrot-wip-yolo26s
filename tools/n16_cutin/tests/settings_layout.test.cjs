// Set N16_VIEWER_HTML to the HTML served by viewer.py at /, without live data.
// Only local assets and mocked responses are used. Run with node --test.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {chromium} = require('playwright');

const html = process.env.N16_VIEWER_HTML;
test('settings keep their layout and the NOO model picker preserves, saves and cancels a next-boot choice',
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
    const versions = await page.evaluate(() => {
      const detail = fields => {
        window.n16RenderUpdate({...update(true), ...fields});
        return $('updateDetail').textContent;
      };
      return [UI_VERSION, detail({}), detail({available:true,native_latest:'2099.01.01.01'}),
              detail({native_installed:'previous'}),detail({check:{error:'채널 연결 오류'}})];
    });
    const installed = '젯슨 뷰어·감지기 '+versions[0];
    assert.equal(versions[1], installed);
    assert.equal(versions[2], installed+' · 새 버전 2099.01.01.01');
    assert.equal(versions[3], '젯슨 뷰어 '+versions[0]+' · 감지기 previous');
    assert.equal(versions[4], installed+' · 채널 연결 오류');
    const picker = await page.evaluate(async () => {
      const key = 'springbock-noo-v8', name = 'Springbock NOO v8';
      const models = [{id:'n16',name:'N16 Nav'},{id:key,name},{id:'scarab',name:'Scarab'}];
      const title = k => models.find(m => m.id === k).name;
      let active = key, selected = key, revision=1, locked=false;
      const snapshot = () => ({...modelData(true), mode:'jetson-driving-v1', effective:active, selected,
        effective_name:title(active), selected_name:title(selected), models, selection_revision:String(revision).repeat(64),
        read_only:locked, reboot_required:selected!==active, reboot_supported:false, reason:locked?'주행보조를 해제하세요.':''});
      const writes = [];
      const otherFetch = window.fetch;
      window.fetch = async (url, options) => {
        if(url!=='/api/driving-model')return otherFetch(url, options);
        if(options.method==='POST'){
          const body=JSON.parse(options.body);
          if(locked||body.expected!==snapshot().selection_revision||body.action!=='select')throw Error('invalid save');
          writes.push(body.model);
          selected=body.model;
          revision++;
        }
        return {ok:true,json:async()=>snapshot()};
      };
      const dropdown=$('drivingModelSelect'), save=$('saveDrivingModel');
      const choose=id=>{dropdown.value=id;dropdown.dispatchEvent(new Event('change'));};
      const read=()=>({header:$('drivingModelHeader').textContent, rule:$('drivingModelRule').textContent,
        summary:$('drivingModelSummary').textContent, choice:dropdown.value, locked:dropdown.disabled,
        save:!save.disabled, direct:!$('applyDrivingModel').hidden, notice:!$('nooNotice').hidden});
      await drivingModelStatus();
      const first=read();
      choose('n16');
      models.unshift({id:'light-speed',name:'Light speed'});
      await drivingModelStatus();
      const draft=read();
      await saveDrivingModel();
      const saved=read();
      choose(key);
      const cancel=read();
      await saveDrivingModel();
      const restored=read();
      active=selected='n16'; revision++;
      await drivingModelStatus();
      choose(key);
      const warning=read();
      $('nooAccept').click();
      const checked=read();
      choose('scarab');choose(key);
      const reset=read();
      $('nooAccept').click();
      await saveDrivingModel();
      const queued=read();
      choose('scarab');
      selected='n16'; revision++;
      await drivingModelStatus();
      const external=read();
      active=selected=key; revision++; locked=true;
      await drivingModelStatus();
      const moving=read();
      locked=false;
      await drivingModelStatus();
      return {first,draft,saved,cancel,restored,warning,checked,reset,queued,external,moving,unlocked:read(),writes};
    });
    assert.match(picker.first.header, /Springbock NOO v8/);
    assert.equal(picker.first.locked, false);
    assert.equal(picker.first.save, false);
    assert.equal(picker.first.notice, false);
    assert.doesNotMatch(picker.first.rule, /당근웹/);
    assert.equal(picker.draft.choice, 'n16');
    assert.equal(picker.draft.save, true);
    assert.match(picker.saved.summary, /현재 Springbock NOO v8.*재부팅 후 N16 Nav/);
    assert.equal(picker.saved.direct, false);
    assert.match(picker.saved.rule, /콤마와 젯슨/);
    assert.equal(picker.cancel.notice, false);
    assert.equal(picker.cancel.save, true);
    assert.doesNotMatch(picker.restored.summary, /재부팅 후/);
    assert.equal(picker.warning.notice, true);
    assert.equal(picker.warning.save, false);
    assert.equal(picker.checked.save, true);
    assert.equal(picker.reset.save, false);
    assert.match(picker.queued.summary, /현재 N16 Nav.*재부팅 후 Springbock NOO v8/);
    assert.equal(picker.queued.direct, false);
    assert.equal(picker.external.choice, 'n16');
    assert.equal(picker.moving.locked, true);
    assert.equal(picker.moving.save, false);
    assert.equal(picker.unlocked.locked, false);
    assert.deepEqual(picker.writes, ['n16','springbock-noo-v8','springbock-noo-v8']);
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

test('wide overlays never jump ahead of JPEG decode and WebView keeps the original JPEG bytes',
  {skip: !html && 'requires N16_VIEWER_HTML'}, async t => {
    const browser = await chromium.launch({channel: process.env.CHROMIUM_CHANNEL || undefined});
    t.after(() => browser.close());
    const page = await browser.newPage({viewport:{width:1280,height:480}});
    const errors = [];
    page.on('pageerror',error=>errors.push(error.message));
    await page.route('**/*', route => {
      const url = new URL(route.request().url()).pathname;
      if (url === '/') return route.fulfill({path:html});
      if (/^\/n16-cutin\/(status\.(js|css)|vpn\.js)$/.test(url))
        return route.fulfill({path:path.join(__dirname,'..',path.basename(url))});
      return route.abort();
    });
    await page.addInitScript(() => {
      window.fetch = () => new Promise(()=>{});
      window.WebSocket = class { close() {} addEventListener() {} };
    });
    await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
    await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
    await page.goto('http://127.0.0.1:8787/');
    const paths=await page.evaluate(async()=>{
      function packet(bytes,road,mode=road?'road':'video'){
        const frame=road?{session:'a',width:384,height:240,road_video:{frame:1,capture_ns:22}}:
          {session:'a',width:640,height:400};
        const header=new TextEncoder().encode(JSON.stringify({type:'frame',frame,sequence:1,sent_ms:0,age_ms:0,fresh:true}));
        const data=new Uint8Array(4+header.length+bytes.length);
        new DataView(data.buffer).setUint32(0,header.length);
        data.set(header,4);
        data.set(bytes,4+header.length);
        return SidevisionStream.unpack(data.buffer,mode).frame;
      }
      const bytes=Uint8Array.from({length:20480},(_,i)=>i&255);
      const desktop=packet(bytes,false);
      document.documentElement.classList.add('carrotNativeApp');
      const wide=packet(bytes,false),road=packet(bytes,true);
      const expected=btoa(String.fromCharCode(...bytes));
      const raw=window.rawWide=document.createElement('canvas');
      raw.width=640;raw.height=400;
      const jpeg=raw.toDataURL('image/jpeg').split(',')[1];
      const blob=Uint8Array.from(atob(jpeg),x=>x.charCodeAt(0));
      const unpacked=packet(blob,false);
      window.present=async(id,session='a')=>{
        const frame={...unpacked,session,index:'video-'+id,source_frame_id:id};
        await draw({frame,fresh:true,age_ms:0},generation,performance.now());
      };
      window.recognize=async(id,age=0,session='a')=>{
        const frame={session,index:id,source_frame_id:id,width:640,height:400,
          detections:[{box:[id+60,80,id+90,116],confidence:.95,label:'car'}]};
        await drawRecognition({frame,fresh:true,age_ms:age},generation,performance.now());
      };
      const paint=window.n16PaintCutinBox;
      window.n16PaintCutinBox=(context,d,w)=>{
        if(context===boxes)window.lastPaint=d.box[0]-60;
        return paint(context,d,w);
      };
      window.visibleBox=()=>overlay.style.opacity==='1'?window.lastPaint:null;
      return [desktop.jpeg_blob instanceof Blob,wide.jpeg===expected,road.road_video.jpeg===expected,
        !wide.jpeg_blob&&!road.jpeg_blob,packet(new Uint8Array(20481),true).jpeg_blob instanceof Blob,
        packet(new Uint8Array(32769),false).jpeg_blob instanceof Blob,
        !packet(new Uint8Array(0),true).road_video.jpeg,
        packet(bytes,true,'video').jpeg===expected,packet(bytes,false,'road').jpeg_blob instanceof Blob,
        packet(bytes,false,'overlays').jpeg_blob instanceof Blob];
    });
    assert.ok(paths.every(Boolean),JSON.stringify(paths));
    const initial=await page.evaluate(async()=>{
      await present(10);await recognize(10);
      const first=visibleBox();
      await recognize(11);await recognize(12);await recognize(13);
      const ahead=visibleBox(),live=overlayRecord.frame.source_frame_id;
      await present(11);const one=visibleBox();
      await present(12);
      return [first,ahead,live,one,visibleBox()];
    });
    assert.deepEqual(initial,[10,10,13,11,12]);
    await page.clock.runFor(239);
    assert.equal(await page.evaluate(()=>visibleBox()),12);
    await page.clock.runFor(2);
    assert.equal(await page.evaluate(()=>visibleBox()),null);
    assert.deepEqual(await page.evaluate(async()=>{
      await present(13);
      const catchUp=visibleBox();
      await recognize(15);
      await present(14);
      const absent=visibleBox();
      await present(15);const exact=visibleBox();
      await present(16,'b');const changed=visibleBox();
      await recognize(16,0,'a');const old=visibleBox();
      await recognize(16,0,'b');const fresh=visibleBox();
      await recognize(17,215,'b');await recognize(18,0,'b');
      await present(17,'b');
      return [catchUp,absent,exact,changed,old,fresh,visibleBox()];
    }),[13,null,15,null,null,16,17]);
    await page.clock.runFor(26);
    assert.equal(await page.evaluate(()=>visibleBox()),null);
    assert.deepEqual(await page.evaluate(async()=>{
      await present(18,'b');const ready=visibleBox();
      for(let id=19;id<=25;id++)await recognize(id,0,'b');
      await present(19,'b');const evicted=visibleBox();
      await present(20,'b');const retained=visibleBox();
      clearDetections();await present(21,'b');await recognize(26,0,'b');
      return [ready,evicted,retained,visibleBox()];
    }),[18,null,20,null]);
    // The video stream can keep moving while results stop. A bridged
    // observation has its own expiry and must not refresh on repaint.
    assert.deepEqual(await page.evaluate(async()=>{
      await present(27,'b');await recognize(27,38,'b');
      await present(28,'b');
      return [visibleBox(),overlayRecord.frame.source_frame_id,recognitionUntil-performance.now()];
    }),[27,27,712]);
    await page.clock.runFor(51);
    assert.equal(await page.evaluate(()=>{paintOverlays();return visibleBox()}),27);
    await page.clock.runFor(2);
    assert.deepEqual(await page.evaluate(()=>[visibleBox(),overlayRecord.frame.source_frame_id]),[null,27]);
    assert.deepEqual(await page.evaluate(async()=>{
      paintOverlays();
      const expired=visibleBox();
      await recognize(28,0,'b');const restored=visibleBox();
      await present(29,'b');const one=visibleBox();
      await present(30,'b');const two=visibleBox();
      await present(31,'b');await recognize(29,0,'b');const late=visibleBox();
      await recognize(30,90,'b');const stale=visibleBox();
      await recognize(31,0,'b');const paired=visibleBox();
      return [expired,restored,one,two,late,stale,paired];
    }),[null,28,28,null,null,null,31]);
    await page.clock.runFor(91);
    assert.equal(await page.evaluate(()=>visibleBox()),31);
    assert.deepEqual(await page.evaluate(async()=>{
      await present(32,'b');
      const prior=visibleBox();
      await recognize(32,0,'b');
      const exact=visibleBox();
      const resized={...overlayRecord.frame,index:'scaled',source_frame_id:33,width:320,height:200};
      await drawRecognition({frame:resized,fresh:true,age_ms:0},generation,performance.now());
      await present(33,'b');const mismatch=visibleBox();
      await present(34,'b');const carried=visibleBox();
      await recognize(34,0,'b');
      return [prior,exact,mismatch,carried,visibleBox()];
    }),[null,32,null,null,34]);
    assert.deepEqual(errors,[]);
  });

test('display GETs retain their deadlines with and without the WebView timeout helper',
  {skip: !html && 'requires N16_VIEWER_HTML'}, async t => {
    const browser=await chromium.launch({channel: process.env.CHROMIUM_CHANNEL || undefined});
    t.after(()=>browser.close());
    const page=await browser.newPage();
    const errors=[];
    page.on('pageerror',error=>errors.push(error.message));
    await page.route('**/*', route=>{
      const url=new URL(route.request().url()).pathname;
      if(url==='/')return route.fulfill({path:html});
      if(/^\/n16-cutin\/(status\.(js|css)|vpn\.js)$/.test(url))
        return route.fulfill({path:path.join(__dirname,'..',path.basename(url))});
      return route.abort();
    });
    await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
    await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
    await page.addInitScript(()=>{
      Object.defineProperty(AbortSignal,'timeout',{value:undefined,writable:true,configurable:true});
      window.readTests=[];
      window.fetch=(url,options={})=>{
        readTests.push([String(url),options.method||'GET',options.signal]);
        return new Promise(()=>{});
      };
      window.WebSocket=undefined;
    });
    await page.goto('http://127.0.0.1:8787/');
    const state=()=>page.evaluate(()=>{
      const revoked=path=>readTests.find(([url,method])=>url.startsWith(path)&&method==='GET')?.[2]?.aborted;
      return [revoked('/api/frame?mode=video'),revoked('/api/frame?mode=overlays'),
        revoked('/api/preview-status'),revoked('/api/driving-model'),typeof AbortSignal.timeout];
    });
    assert.deepEqual(await state(),[false,false,false,false,'undefined']);
    await page.clock.runFor(2499);
    assert.deepEqual(await state(),[false,false,false,false,'undefined']);
    await page.clock.runFor(1);
    assert.deepEqual(await state(),[true,true,true,false,'undefined']);
    await page.clock.runFor(2000);
    assert.deepEqual(await state(),[true,true,true,true,'undefined']);
    assert.deepEqual(await page.evaluate(()=>{
      const calls=[];
      const signal=new AbortController().signal;
      AbortSignal.timeout=ms=>{calls.push(ms);return signal};
      const same=n16ReadTimeout(4500)===signal;
      AbortSignal.timeout=undefined;
      return [same,calls,n16ReadTimeout(2500)instanceof AbortSignal,
        readTests.some(([,method])=>method!=='GET')];
    }),[true,[4500],true,false]);
    assert.deepEqual(errors,[]);
  });

test('wide streaming pairs a fresh result in one paint, keeps the cursor live and disposes stale images',
  {skip: !html && 'requires N16_VIEWER_HTML'}, async t => {
    const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
    t.after(()=>browser.close());
    const page=await browser.newPage({viewport:{width:1920,height:1080}});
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
      window.fetch=()=>new Promise(()=>{});
      window.WebSocket=class {close(){} addEventListener(){}};
    });
    await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
    await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
    await page.goto('http://127.0.0.1:8787/');
    await page.evaluate(()=>{
      networkConnected=true;
      const raw=document.createElement('canvas');
      raw.width=640;raw.height=400;
      const jpeg=raw.toDataURL('image/jpeg').split(',')[1];
      const make=(id,session)=>({source_frame_id:id,index:id,session,width:640,height:400});
      window.pushImage=(id,age=5,stream=true,session='s')=>draw(
        {fresh:true,frame:{...make(id,session),jpeg},age_ms:age},generation,performance.now(),()=>window.valid,stream);
      window.resultFor=(id,session='s')=>drawRecognition({fresh:true,age_ms:8,frame:{
        ...make(id,session),detections:[{box:[id+60,80,id+95,125],confidence:.91,label:'car'}]
      }},generation,performance.now());
      window.valid=true;
      window.pictures=window.closedImages=0;
      const decode=decodeVideo;
      decodeVideo=async f=>{
        const img=await decode(f);
        img.close=()=>closedImages++;
        return img;
      };
      const drawImage=ctx.drawImage.bind(ctx);
      ctx.drawImage=(...args)=>{pictures++;drawImage(...args)};
      const paint=window.n16PaintCutinBox;
      window.n16PaintCutinBox=(context,d,w)=>{
        if(context===boxes)window.boxId=d.box[0]-60;
        return paint(context,d,w);
      };
    });
    const state=()=>page.evaluate(()=>[pictures,closedImages,lastFrameKey,window.boxId]);
    await page.evaluate(async()=>{await pushImage(1);await resultFor(1)});
    assert.deepEqual(await state(),[1,1,'s:1',1]);
    await page.clock.runFor(50);
    const exposure=await page.evaluate(async()=>{await pushImage(2);return performance.now()-5});
    assert.deepEqual(await state(),[1,1,'s:1',1]);
    await page.clock.runFor(9);
    await page.evaluate(()=>resultFor(2));
    assert.deepEqual(await state(),[2,2,'s:2',2]);
    assert.equal(await page.evaluate(()=>lastImageAt),exposure);
    await page.clock.runFor(41);
    await page.evaluate(()=>pushImage(3));
    await page.clock.runFor(39);
    assert.deepEqual(await state(),[2,2,'s:2',2]);
    await page.clock.runFor(1);
    assert.deepEqual(await state(),[3,3,'s:3',2]);
    await page.clock.runFor(10);
    await page.evaluate(()=>pushImage(4));
    // A missing predecessor must not disable pairing for the next JPEG.
    assert.deepEqual(await state(),[3,3,'s:3',2]);
    await page.evaluate(()=>resultFor(4));
    assert.deepEqual(await state(),[4,4,'s:4',4]);
    await page.clock.runFor(50);
    // At 195 ms the remaining wait is capped at 5 ms.
    await page.evaluate(()=>pushImage(5,195));
    await page.clock.runFor(4);
    assert.deepEqual(await state(),[4,4,'s:4',4]);
    await page.clock.runFor(1);
    assert.deepEqual(await state(),[5,5,'s:5',4]);
    await page.evaluate(()=>resultFor(5));
    await page.clock.runFor(45);
    await page.evaluate(async()=>{await pushImage(6);valid=false});
    await page.clock.runFor(40);
    assert.deepEqual(await state(),[5,6,'s:5',5]);
    await page.evaluate(async()=>{valid=true;await pushImage(6,0,false)});
    assert.deepEqual(await state(),[6,7,'s:6',5]);
    await page.evaluate(()=>resultFor(6));
    await page.clock.runFor(40);
    await page.evaluate(async()=>{await pushImage(7);await pushImage(1,0,true,'next')});
    await page.clock.runFor(30);
    assert.deepEqual((await state()).slice(0,3),[7,9,'next:1']);
    assert.equal(await page.evaluate(()=>overlay.style.opacity),'0');
    await page.evaluate(()=>resultFor(1,'next'));
    await page.clock.runFor(20);
    await page.evaluate(()=>{canvas.width+=1;return pushImage(2,0,true,'next')});
    assert.deepEqual((await state()).slice(0,3),[8,10,'next:2']);
    assert.deepEqual(errors,[]);
  });

test('retiring a wide HTTP reader cancels late JPEG, boxes and error responses independently',
  {timeout: 15000, skip: !html && 'requires N16_VIEWER_HTML'}, async t => {
    const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
    t.after(()=>browser.close());
    const page=await browser.newPage({viewport:{width:1920,height:1080}});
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
      window.fetch=()=>new Promise(()=>{});
      window.WebSocket=class {close(){} addEventListener(){}};
    });
    await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
    await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
    await page.goto('http://127.0.0.1:8787/');
    const checked=await page.evaluate(async()=>{
      const picture=document.createElement('canvas');
      picture.width=640;picture.height=400;
      const jpeg=picture.toDataURL('image/jpeg').split(',')[1];
      const result=n=>({fresh:true,sampled_ms:performance.now(),age_ms:1,
        frame:{session:'test',source_frame_id:n,index:n,width:640,height:400,jpeg,detections:[]}});
      const send=async n=>{
        await draw(result(n),generation,performance.now());
        await drawRecognition(result(n),generation,performance.now());
      };
      await send(1);
      const before=window.fetch;
      let started,slow,expired=false,decoding,answer,calls=0,closed=0;
      const entered=new Promise(resolve=>started=resolve),pending=new Promise(resolve=>slow=resolve);
      const decode=decodeVideo;
      decodeVideo=async frame=>{
        if(frame.index!==2)return decode(frame);
        started();
        await pending;
        // Any attempt to draw this object would throw.
        return {close(){closed++}};
      };
      const waiting=new Promise(resolve=>decoding=resolve),late=new Promise(resolve=>answer=resolve);
      window.fetch=async url=>{
        if(!url.startsWith('/api/frame?'))return before(url);
        if(++calls>2)throw Error('unexpected polling');
        if(url.includes('mode=video'))return {ok:true,json:async()=>result(2)};
        decoding();
        return {ok:true,json:async()=>late};
      };
      const video=poll(generation,()=>!expired),marks=pollRecognition(generation,()=>!expired);
      await Promise.all([entered,waiting]);
      expired=true;
      await send(3);
      slow();answer(result(2));
      await Promise.all([video,marks]);
      let cancel=false;
      networkConnected=true;
      window.fetch=async ()=>{cancel=true;throw Error('obsolete HTTP error')};
      await poll(generation,()=>!cancel);
      window.fetch=before;
      return [lastFrameKey,recognitionKey,closed,calls,networkConnected];
    });
    assert.deepEqual(checked,['test:3','test:3',1,2,true]);
    assert.deepEqual(errors,[]);
  });

test('native detail stays on its own image and expires separately in both views',
  {skip: !html && 'requires N16_VIEWER_HTML'}, async t => {
    const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL||undefined});
    t.after(()=>browser.close());
    const page=await browser.newPage({viewport:{width:1280,height:480}});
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
      window.fetch=()=>new Promise(()=>{});
      window.WebSocket=class{close(){} addEventListener(){}};
    });
    await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
    await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
    await page.goto('http://127.0.0.1:8787/');
    const paired=await page.evaluate(async()=>{
      const extra={box:[100,92,140,126],detail:true,estimated:true,age_frames:2,age_ms:100,confidence:.82,label:'car'};
      const primary={box:[200,92,251,126],confidence:.8,label:'car'};
      const canvas=document.createElement('canvas');
      canvas.width=384;canvas.height=240;
      const jpeg=canvas.toDataURL('image/jpeg').split(',')[1];
      window.detailFrame=async (i,measured=false)=>{
        const capture_ns=5e9+i*5e7;
        const detections=[primary,measured?{...extra,estimated:false,age_frames:0,age_ms:0}:extra];
        const frame={session:'x',source_frame_id:i,width:384,height:240,detections};
        const record={frame,arrived:performance.now(),age:5};
        const repaint=()=>{window.visible=n16Wide.select(record,repaint)?.frame.detections.length;};
        window.shiftWide=()=>{n16Wide.image({...frame,source_frame_id:i+1});repaint();};
        n16Wide.image(frame);n16Wide.result(record);repaint();
        const road_video={frame:i,capture_ns,jpeg};
        const road_display={frame:i,capture_ns,mode:'vehicles',age_ms:0,tracked:true,detections};
        await n16RoadVideo({...frame,road_video,road_display},5);
        window.shiftRoad=async()=>{
          const road_video={frame:i+1,capture_ns:capture_ns+5e7,jpeg};
          await n16RoadVideo({...frame,source_frame_id:i+1,road_video,road_context:null},52);
        };
      };
      window.marked=()=>{
        const layer=$('roadOverlay');
        const ink=x=>!layer.hidden&&layer.getContext('2d').getImageData(x,86,48,47).data.some((v,i)=>i%4===3&&v);
        return [window.visible,ink(96),ink(196)];
      };
      await detailFrame(4);
      return marked();
    });
    assert.deepEqual(paired,[2,true,true]);
    await page.clock.runFor(54);
    assert.deepEqual(await page.evaluate(()=>marked()),[2,true,true]);
    await page.clock.runFor(2);
    assert.deepEqual(await page.evaluate(()=>marked()),[1,false,true]);
    assert.deepEqual(await page.evaluate(async()=>{
      await detailFrame(8,true);
      const first=marked();
      shiftWide();
      await shiftRoad();
      return [first,marked()];
    }),[[2,true,true],[1,false,false]]);
    assert.deepEqual(errors,[]);
  });

test('wide-only is read-only by default; an existing dual preference can only be explicitly turned off', async t=>{
  const browser=await chromium.launch({channel:process.env.CHROMIUM_CHANNEL||undefined});
  t.after(()=>browser.close());
  const page=await browser.newPage({offline:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.setContent('<button id="trackArm"></button><button id="trackStop"></button><input id="trackAutomatic">'+
    '<div id="dualCameraOption"><div id="dualCameraLegacyControl" hidden><label>'+
    '<input id="dualCamera" type="checkbox" disabled>기존 동시 감지</label></div><span id="dualState"></span></div>');
  await page.evaluate(()=>{
    window.mode=enabled=>({comma_connected:true,live_settings:true,dual_supported:true,
      dual_editable:true,dual_binding:'session',dual_camera:enabled,pair_entry_supported:true});
    window.next=mode(false);window.writes=[];window.rejectWrite=true;
    window.fetch=async (url,options)=>{
      if(url==='/api/n16-cutin/status')return {ok:true,json:async()=>next};
      if(url==='/api/n16-cutin/dual-camera'){
        const body=JSON.parse(options.body);writes.push(body);
        if(rejectWrite)return {ok:false,json:async()=>({error:'저장 실패'})};
        next=mode(body.enabled);return {ok:true,json:async()=>next};
      }
      return new Promise(()=>{});
    };
  });
  await page.addScriptTag({path:path.join(__dirname,'..','status.js')});
  await page.waitForFunction(()=>document.getElementById('dualState').textContent.includes('광각 단독'));
  assert.equal(await page.locator('#dualCameraLegacyControl').isVisible(),false);
  assert.equal(await page.locator('#dualCamera').isDisabled(),true);
  // A crafted change event or startup must not switch the device to dual.
  await page.evaluate(()=>{dualCamera.checked=true;dualCamera.dispatchEvent(new Event('change'))});
  assert.deepEqual(await page.evaluate(()=>writes),[]);
  await page.evaluate(()=>{next=mode(true)});
  await page.waitForFunction(()=>!dualCameraLegacyControl.hidden&&dualCamera.checked&&!dualCamera.disabled);
  assert.deepEqual(await page.evaluate(()=>writes),[]);
  await page.locator('#dualCamera').click();
  await page.waitForFunction(()=>dualCamera.checked&&!dualCamera.disabled&&dualState.textContent.includes('실패'));
  assert.equal(await page.locator('#dualCameraLegacyControl').isVisible(),true);
  await page.evaluate(()=>{rejectWrite=false});
  await page.locator('#dualCamera').click();
  await page.waitForFunction(()=>dualCameraLegacyControl.hidden&&!dualCamera.checked&&dualCamera.disabled);
  assert.deepEqual(await page.evaluate(()=>writes),[
    {enabled:false,expected:true,binding:'session'},
    {enabled:false,expected:true,binding:'session'}
  ]);
  await page.evaluate(()=>{next={comma_connected:false}});
  await page.waitForFunction(()=>dualState.textContent.includes('감지 모드 확인 전'));
  assert.equal(await page.locator('#dualCameraLegacyControl').isVisible(),false);
  assert.deepEqual(errors,[]);
});

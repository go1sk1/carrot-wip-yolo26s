// CHROMIUM_CHANNEL=chrome node --test tests/viewer_layout.test.js (requires Playwright).
// All interactions use local fixtures, including the management and settings requests.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {chromium} = require('playwright');

const source = file => fs.readFileSync(path.join(__dirname, '..', file), 'utf8');
const viewer = source('yolop/web/index.html');
const script = source('yolop/web/viewer.js');
const cameraScript = source('yolop/web/camera.js');
const controls = source('integration/legacy/project_controls.js');
const shell = `<!doctype html><meta charset="utf-8">
<style>body{margin:0}#viewerShell{display:flex;flex-direction:column;height:100vh}
#toolbar h1{margin:0}#toolbar h1 small{font:normal 12px/1.3 system-ui}
#yolopLive{height:85vh;width:100%;border:none}#management{position:absolute;top:30px;background:black}</style>
<main id="viewerShell">
<header id="toolbar"><h1><small id="drivingModelHeader">주행모델 테스트</small></h1></header>
<div id="screen">YOLO26s</div>
<div id="management" hidden><div class="sheetContent">
<section id="projectSettings"><div id="projectCurrent"></div><div id="projectMessage"></div>
<button id="selectYolo26s"></button><button id="selectYolop"></button><button id="projectCheck"></button>
<button id="restoreSavedState"></button><button id="saveCurrentState"></button></section>
<section id="updateProgress"></section>
<details id="diagnosticPanel"><summary>인식 상세 · 대기 원인 · 진단 정보</summary><pre id="diagnosticText"></pre></details>
</div></div></main><script>${controls}</script>`;

async function setup(t, firstError = false, withoutPanel = false) {
  const browser = await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  const page = await browser.newPage({viewport:{width:844,height:390}});
  page.setDefaultTimeout(6500);
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  t.after(async () => { await browser.close(); assert.deepEqual(errors, []); });
  const pictures = await page.evaluate(() => ['#2155aa','#127a33','#994411'].map(color => {
    const canvas = document.createElement('canvas');
    canvas.width = 384;
    canvas.height = 240;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = color;
    ctx.fillRect(0,0,384,240);
    return canvas.toDataURL('image/jpeg').split(',')[1];
  }));
  const mock = {
    version:1, loads:0, writes:[], project:'yolop', fail:firstError,
    camera:0, pictures, cameraRequests:0, frame:566,
    status:{connected:false, hold:'comma_disconnected', settings:JSON.parse(source('config/default.json'))}
  };
  await page.route('**/*', async route => {
    const req = route.request(), url = new URL(req.url());
    if (url.pathname === '/') return route.fulfill({contentType:'text/html',
      body:withoutPanel ? shell.replace('id="diagnosticPanel"','id="panelPending"') : shell});
    if (url.pathname === '/api/projects') {
      return route.fulfill({json:{project:mock.project,installed:'test',job:{updated:mock.version,state:'complete'}}});
    }
    if (url.pathname === '/yolop/viewer.js') return route.fulfill({contentType:'text/javascript',body:script});
    if (url.pathname === '/yolop/camera.js') return route.fulfill({contentType:'text/javascript',body:cameraScript});
    if (url.pathname === '/yolop/') {
      mock.loads++;
      if (mock.fail) {
        mock.fail = false;
        return route.fulfill({status:503,body:'시작 대기'});
      }
      return route.fulfill({contentType:'text/html',body:viewer.replace('__TOKEN__',String(mock.version).repeat(48))});
    }
    if (/^\/yolop\/api\/status(\/\d+)?$/.test(url.pathname)) {
      if (mock.stall) return;
      const wait_ms = url.pathname.endsWith('status') ? 0 : mock.status.application ? 25 : 80;
      await new Promise(resolve=>setTimeout(resolve,wait_ms));
      if (mock.offline) return route.fulfill({status:503,json:{}});
      return route.fulfill({json:{...mock.status,wait_ms}});
    }
    if (url.pathname === '/yolop/api/settings') {
      mock.writes.push({token:req.headers()['x-yolop-token'], body:req.postDataJSON(),method:req.method()});
      mock.status.settings_pending = true;
      mock.status.desired_settings = {...mock.status.settings,...req.postDataJSON()};
      return route.fulfill({json:{pending:true,settings:mock.status.desired_settings}});
    }
    if (/^\/yolop\/api\/wide(\/\d+)?$/.test(url.pathname)) {
      mock.cameraRequests++;
      if (mock.onCamera) return mock.onCamera(route, url);
      if (mock.cameraStall) return;
      if (mock.hangOnce) { mock.hangOnce=false; return; }
      const wait_ms = url.pathname.endsWith('wide') ? 0 : 45;
      if (wait_ms) await new Promise(r=>setTimeout(r,wait_ms));
      if (mock.drop) { mock.drop--; return route.fulfill({json:{}}); }
      if (mock.offline || mock.camera === null) return route.fulfill({json:{}});
      const s = mock.status;
      const overlay = s.connected && s.result && s.settings.turn_enabled && !s.settings_pending &&
        !['waiting_turn','waiting_model','source_expired','drive_priority','gpu_budget'].includes(s.hold);
      const json = overlay
        ? {source:'turn',jpeg:pictures[1],confidence:s.result.guide?.confidence,valid_ms:190}
        : {source:'camera',jpeg:pictures[mock.camera],confidence:null,valid_ms:450};
      if (!mock.freeze) mock.frame++;
      Object.assign(json,{capture_ms:mock.frame*50,frame_id:mock.frame,wait_ms,paths:mock.paths,
        path_valid_ms:mock.pathLifetime ?? 170});
      if (mock.cameraDelay) await new Promise(r=>setTimeout(r,mock.cameraDelay));
      return route.fulfill({json});
    }
    return route.abort();
  });
  await page.goto('http://localhost/');
  if (withoutPanel) return {page,mock,frame:page.frameLocator('#yolopLive')};
  await page.waitForSelector('#yolopConnection');
  await page.waitForSelector('#turn_enabled:enabled',{state:'attached'});
  return {page, mock, frame:page.frameLocator('#yolopLive')};
}

test('settings follow a late Android panel and header replacement without losing edits', async t => {
  const {page, mock, frame} = await setup(t);
  assert.equal(await page.locator('#updateProgress + #yolopSettings').count(),1);
  assert.equal(await frame.locator('#yolopSettings, #yolopDiagnostics, #yolopConnection').count(),0);
  await page.evaluate(() => {document.getElementById('management').hidden = false;});
  assert.equal(await page.locator('#max_cutin_speed_kph,#cutin_enabled').count(),0);
  await page.locator('#turn_enabled').uncheck();
  await page.evaluate(() => {
    const h = document.querySelector('h1'), model = document.getElementById('drivingModelHeader');
    h.innerHTML = '<button id="apkShutdownTitle">캐롯젯슨뷰어</button><span id="viewerHeaderVersions"></span>';
    h.lastElementChild.append(model);
    const anchor = document.getElementById('updateProgress');
    anchor.insertAdjacentHTML('afterend','<section><button id="carrotAppUpdate"></button></section><section id="carlinkit"></section>');
    document.getElementById('diagnosticPanel').open = true;
  });
  await page.waitForTimeout(400);
  assert.equal(await page.locator('#drivingModelHeader + #yolopConnection').innerText(),'콤마 연결 대기');
  assert.deepEqual(await page.locator('#toolbar small').evaluateAll(nodes=>nodes.map(x=>getComputedStyle(x).fontSize)),['12px','12px']);
  assert.equal(await page.locator('#carrotAppUpdate').evaluate(b => b.closest('section').nextElementSibling.id),'yolopSettings');
  assert.equal(await page.locator('#diagnosticPanel #yolopDiagnostics').count(),1);
  assert.equal(await page.locator('#yolopSettings input').count(),2);
  await page.locator('#yolopSave').click();
  await page.waitForFunction(()=>document.getElementById('yolopSettingsMessage').textContent.includes('콤마 응답을 기다립니다'));
  assert.deepEqual(mock.writes,[{token:'1'.repeat(48),method:'POST',
    body:{control_enabled:true,turn_enabled:false}}]);
  mock.status.connected = true;
  mock.status.settings = mock.status.desired_settings;
  mock.status.settings_pending = false;
  await page.getByText('설정 적용 완료',{exact:true}).waitFor();
  assert.equal(await page.locator('#turn_enabled').isChecked(),false);
});

test('a missing optional settings panel cannot trigger the old two-second reload',async t=>{
  const {page,mock,frame}=await setup(t,false,true);
  await frame.locator('#wide').waitFor();
  const start=Number(await frame.locator('#wide').getAttribute('data-frame'));
  await page.waitForTimeout(2450);
  assert.equal(mock.loads,1);
  assert.ok(Number(await frame.locator('#wide').getAttribute('data-frame'))>start+20);
});

test('the camera keeps updating independently of turn status and expires on missing or late video', async t => {
  const {page, mock, frame} = await setup(t);
  const image = frame.locator('#wide');
  const sample = async () => image.evaluate(img => {
    const c = document.createElement('canvas'), ctx = c.getContext('2d');
    ctx.drawImage(img,0,0,1,1);
    return Array.from(ctx.getImageData(0,0,1,1).data).slice(0,3);
  });
  await frame.locator('#wide[data-source=camera]').waitFor();
  assert.ok((await sample())[2] > 150);
  Object.assign(mock.status,{connected:true,hold:'waiting_turn'});
  await frame.getByText('회전 진입 대기').waitFor();
  mock.status.settings.turn_enabled = false;
  await frame.getByText('회전 분석 꺼짐').waitFor();
  mock.stall = true;
  mock.camera = 2;
  await page.waitForFunction(() => document.querySelector('#yolopLive').contentDocument.querySelector('#wide')
    .getContext('2d').getImageData(0,0,1,1).data[0] > 135);
  assert.ok((await sample())[0] > 135);
  assert.equal(await frame.locator('#steeringBadge').isVisible(),false);
  assert.equal(await frame.locator('#wideConfidence').innerText(),'');
  mock.cameraStall = true;
  await image.waitFor({state:'hidden',timeout:1000});
  assert.equal(await image.getAttribute('data-frame'),null);
  assert.equal(await frame.locator('#wideFps').innerText(),'0.0 FPS');
  assert.equal(await frame.getByText('광각 영상 대기 중').isVisible(),true);
  mock.cameraStall = false;
  mock.cameraDelay = 510;
  await page.waitForTimeout(1000);
  assert.equal(await image.isVisible(),false,'late responses cannot renew an expired exposure');
  mock.cameraDelay = 0;
  await image.waitFor();
  mock.camera = null;
  await image.waitFor({state:'hidden'});
  mock.camera = 0;
  await image.waitFor();
  assert.equal(mock.loads,1);
  assert.equal(mock.writes.length,0);
  assert.ok(mock.cameraRequests >= 6);
});

test('one wide camera fits, application needs feedback and stale results clear on link loss', async t => {
  const {page, mock, frame} = await setup(t);
  const video = frame.locator('.video');
  for (const [width,height] of [[844,390],[1280,720],[390,844],[320,640]]) {
    await page.setViewportSize({width,height});
    const [a] = await video.evaluateAll(nodes=>nodes.map(n=>n.getBoundingClientRect().toJSON()));
    assert.ok(a.width>140 && Math.abs(a.width/a.height-1.6)<.01);
    assert.ok(a.left >= width/2 && a.right <= width+1);
    assert.equal(await video.count(),1);
    assert(await frame.locator('#assistance').evaluate(n=>n.getBoundingClientRect().bottom<=innerHeight+1));
  }
  Object.assign(mock.status,{connected:true,hold:'waiting_model',roundtrip_ms:4});
  await page.getByText('콤마 연결됨',{exact:true}).waitFor();
  await frame.getByText('주행모델 입력 대기').waitFor();
  await frame.locator('#wide[data-source=camera]').waitFor();
  Object.assign(mock.status,{hold:null,control_requested:true,
    result:{turn:'left',guide:{mode:'left',bands:7,width:3.51,confidence:.88},model_frame_id:15,processing_ms:14.5}});
  assert.equal(await frame.locator('#road').count(),0);
  await frame.locator('#wide[data-source=turn]').waitFor();
  assert.equal(await frame.locator('#wideConfidence').innerText(),'경로 일치도 88%');
  await frame.getByText('적용 응답 대기').waitFor();
  assert.match(await frame.locator('#events').innerText(),/왼쪽 유도선 후보/);
  assert.match(await frame.locator('#timing').innerText(),/14.5 ms/);
  mock.status.source = {pairs:203,accepted:200,rejected:1,accepted_age_ms:62.8,
    plan_timing:{samples:166,accepted_by_publication:42},
    model_timing:{model:'N16 Nav',samples:200,overrun:2,median_ms:39.1,p95_ms:42.6,publications:199,publication_overrun:4,publication_p95_ms:48.1}};
  mock.status.result.always_lateral = true;
  mock.status.recording = {status:'ready', frames:19, dropped:2, errors:0, bytes:1572864};
  mock.status.alignment = {approved:true, ready:false, reason:'projection_drift', matches:14,checks:2};
  await page.waitForFunction(()=>document.querySelector('#yolopStats')?.textContent.includes('광각 투영 불일치'));
  const range = await page.locator('#yolopStats').textContent();
  assert.match(range,/상시 조향 중 · 주행보조 꺼짐/);
  assert.match(range,/젯슨 회전 기록 · 저장 준비됨 · 이번 실행 19프레임 · 보관 1\.5MiB/);
  assert.match(range,/기록 누락 2건 · 저장 오류 0건/);
  assert.match(range,/광각 움직임 일치 14점 · 검증 2회/);
  assert.match(range,/왼쪽 유도선 · 관측 7구간 · 추정 폭 3.51m/);
  assert.match(range,/N16 Nav 연산 · 중앙값 39.1 ms · P95 42.6 ms/);
  assert.match(range,/주행모델 50ms 이상 · 최근 200건 중 2건/);
  assert.match(range,/촬영 종료부터 주행모델 발행 시각까지 · P95 .*50ms 이상 4\/199건/);
  assert.match(range,/촬영부터 콤마의 최근 결과 수락까지 62.8 ms/);
  assert.match(range,/횡방향 계획 발행 전 같은 프레임 수락 · 42\/166건/);
  for (const [mode, name] of [['right','오른쪽 유도선'],['both','양쪽 유도선'],['virtual','가상 차선']]) {
    mock.status.result.guide.mode = mode;
    await frame.getByText(name+' 후보').waitFor();
    assert.equal(await frame.locator('#application').getAttribute('data-applied'),'false');
  }
  mock.status.result.sequence = 8;
  mock.status.application = {stage:'lateralPlan',candidate_sequence:8,valid_ms:80,
                             longitudinal_applied:false,lateral_applied:true,mode:'virtual'};
  await frame.getByText('가상 차선 계획 반영').waitFor();
  mock.status.result.context = [true,true,false];
  await frame.getByText('보정값 비교 중 · 조향 미적용').waitFor();
  assert.equal(await frame.locator('#steeringBadge').isVisible(),false);
  assert.equal(await frame.locator('#application').getAttribute('data-applied'),'false');
  mock.status.hold = 'lane_change';
  await frame.getByText('차선 변경',{exact:true}).waitFor();
  delete mock.status.result.context;
  mock.status.recording.status = 'quota';
  mock.status.hold = 'drive_priority';
  mock.status.source.priority = {ready:false,reason:'pose_unhealthy',streak:3,required:10,held:11,
                                epoch:2,last_pause:'pose_unhealthy'};
  mock.status.gpu_skipped = 7;
  await frame.getByText('주행모델 우선 · 보조 연산 대기',{exact:true}).waitFor();
  await frame.locator('#wide[data-source=camera]').waitFor();
  assert.equal(await frame.locator('#wideConfidence').innerText(),'');
  assert.equal(await frame.locator('#application').getAttribute('data-applied'),'false');
  await page.waitForFunction(() => document.querySelector('#yolopStats').textContent.includes('복귀 확인 3/10'));
  assert.doesNotMatch(await page.locator('#yolopStats').textContent(),/상시 조향 중/);
  assert.match(await page.locator('#yolopStats').textContent(),/젯슨 회전 기록 · 보관 한도 도달/);
  assert.match(await page.locator('#yolopStats').textContent(),/콤마 보류 11건 · 젯슨 연산 생략 7건/);
  assert.match(await page.locator('#yolopStats').textContent(),/보조 중단 2회 · 최근 사유 위치 추정 입력 이상/);
  mock.status.source.priority.ready = true;
  mock.status.source.priority.phase_held = true;
  mock.status.source.priority.phase_skips = 2;
  mock.status.hold = 'gpu_budget';
  await frame.getByText('주행모델 우선 · 이번 영상 건너뜀',{exact:true}).waitFor();
  await page.waitForFunction(() => document.querySelector('#yolopStats').textContent.includes('촬영 시각 지연으로 이번 영상 생략'));
  assert.match(await page.locator('#yolopStats').textContent(), /콤마 보류 중 촬영 시각 지연 2건/);
  mock.status.source.priority.phase_held = false;
  mock.status.hold = 'source_expired';
  await frame.locator('#wide[data-source=camera]').waitFor();
  assert.doesNotMatch(await page.locator('#yolopStats').textContent(),/최근 일치|실측 7회|결과 수락까지/);
  assert.equal(await frame.locator('#application').getAttribute('data-applied'),'false');
  mock.status.connected = false;
  await page.getByText('콤마 연결 대기',{exact:true}).waitFor();
  await frame.locator('#wide[data-source=camera]').waitFor();
  assert.equal(await frame.locator('#timing').innerText(),'');
  mock.offline = true;
  await page.getByText('젯슨 연결 대기',{exact:true}).waitFor();
  await frame.locator('#wide').waitFor({state:'hidden'});
  assert.equal(await frame.locator('canvas:visible').count(),0);
});

test('the fixed half-width panels never move as the Korean readouts change', async t => {
  const {page,mock,frame} = await setup(t);
  const geometry = () => frame.locator('main').evaluate(el => {
    const box = id => {
      const node = el.querySelector(id), b = node.getBoundingClientRect();
      return [b.x,b.y,b.width,b.height];
    };
    const ids = ['#recognitionPanel','#recognition','#assistance','#state','#application','.cameras','.video'];
    const clipped = [...el.querySelectorAll('.readout:not([hidden])')].filter(n =>
      n.scrollHeight > n.clientHeight + 1 || n.scrollWidth > n.clientWidth + 1).map(n => n.id);
    return {boxes:ids.map(box),clipped,sizes:['h1','h2','#state','#application'].map(id =>
      parseFloat(getComputedStyle(el.querySelector(id)).fontSize))};
  });
  for (const [width,height] of [[915,331],[1024,366],[1280,436],[844,390],[1920,720],[390,844],[320,640]]) {
    await page.setViewportSize({width,height});
    Object.assign(mock.status,{connected:true,hold:'waiting_turn',result:null});
    await frame.getByText('회전 진입 대기').waitFor();
    await frame.getByText('콤마 경로 유지').waitFor();
    const a = await geometry();
    const [upper,, lower,,, right,video] = a.boxes;
    // An odd subpixel remaining after the grid gap is rounded to one track.
    assert.ok(Math.abs(upper[2]-right[2])<=1/64);
    assert.ok(Math.abs(upper[3]-lower[3])<=1/64);
    assert.equal(lower[2],upper[2]);
    assert.ok(Math.abs(video[2] - Math.min(right[2],right[3]*1.6)) < 1, 'no black bars');
    assert.deepEqual(a.clipped,[]);
    if (width >= 844) assert.ok(a.sizes[0]>=16 && a.sizes[2]>=24 && a.sizes[3]>=20);
    Object.assign(mock.status,{hold:'calibration_or_vehicle_invalid',control_requested:true,
      result:{context:[false,true,false],turn:'left',model_frame_id:12345678,processing_ms:132.45,
        guide:{mode:'virtual',confidence:.91,width:3.54,bands:12}}});
    await frame.getByText('카메라 보정·차량 신호 확인 필요').waitFor();
    const b = await geometry();
    assert.deepEqual(b.boxes,a.boxes);
    assert.deepEqual(b.clipped,[],width+'px');
    mock.status.hold = null;
    await frame.getByText('보정값 비교 중 · 조향 미적용').waitFor();
    const c = await geometry();
    assert.deepEqual(c.boxes,a.boxes);
    assert.deepEqual(c.clipped,[]);
    mock.status.hold = 'gpu_budget';
    await frame.getByText('주행모델 우선 · 이번 영상 건너뜀').waitFor();
    const d = await geometry();
    assert.deepEqual(d.boxes,a.boxes);
    assert.deepEqual(d.clipped,[]);
  }
});

test('FPS counts only newly painted exposures and a brief missing response does not flash', async t => {
  const {page,mock,frame} = await setup(t);
  const canvas = frame.locator('#wide');
  const total = () => frame.locator('#wideCount').evaluate(el=>parseInt(el.textContent.replaceAll(',','')));
  await canvas.waitFor();
  await page.waitForFunction(()=>parseFloat(document.querySelector('#yolopLive').contentDocument.querySelector('#wideFps').textContent)>10);
  await page.waitForTimeout(1000);
  const count = await total();
  assert.ok(count > 10 && count <= mock.frame - 566);
  assert.match(await page.locator('#yolopVideo').textContent(),/광각 표시 .* FPS · 누적 .*프레임 · 최대 간격/);
  await canvas.evaluate(el => {
    el.dataset.blanks = '0';
    new MutationObserver(()=>{if(el.hidden) el.dataset.blanks = '1';}).observe(el,{attributeFilter:['hidden']});
  });
  mock.drop=2;
  await page.waitForTimeout(315);
  assert.ok(await total() > count);
  assert.equal(await canvas.getAttribute('data-blanks'),'0');
  const beforeHang = await total();
  mock.hangOnce=true;
  await page.waitForTimeout(445);
  assert.equal(mock.hangOnce,false);
  assert.ok(await total() > beforeHang);
  assert.equal(await canvas.getAttribute('data-blanks'),'0');
  mock.freeze=true;
  await page.waitForTimeout(125);
  const stopped = await total();
  await canvas.waitFor({state:'hidden',timeout:850});
  assert.equal(await frame.locator('#wideFps').innerText(),'0.0 FPS');
  await page.waitForTimeout(150);
  assert.equal(await total(),stopped);
  assert.equal(await canvas.isVisible(),false);
  mock.frame=1;
  mock.freeze=false;
  await canvas.waitFor();
  assert.ok(await total()>stopped);
});

test('comma stays on the native wide view while only a turn can show the YOLOP proposal', async t => {
  const {page,mock,frame}=await setup(t);
  const canvas=frame.locator('#wide');
  mock.paths={comma:[[[120,209],[192,65]]],yolop:[[[121,209],[193,65]]]};
  Object.assign(mock.status,{connected:true,hold:null,control_requested:true,
    result:{turn:'left',model_frame_id:120,guide:{mode:'both',confidence:.9,width:3.46,bands:12}}});
  await frame.locator('#yolopKey').waitFor();
  const colors = () => canvas.evaluate(c => {
    const data=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
    let blue=0,orange=0;
    for(let i=0;i<data.length;i+=4) {
      if(data[i+2]>240 && data[i+1]>190 && data[i]<100) blue++;
      if(data[i]>245 && data[i+1]>135 && data[i+2]<80) orange++;
    }
    return [blue>20,orange>20];
  });
  assert.deepEqual(await colors(),[true,true]);
  assert.equal(await frame.locator('#steeringBadge').isVisible(),false);
  delete mock.paths.yolop;
  await frame.locator('#yolopKey').waitFor({state:'hidden'});
  assert.deepEqual(await colors(),[true,false]);
  mock.paths.yolop=[[[121,209],[193,65]]];
  await frame.locator('#yolopKey').waitFor();
  mock.status.hold='waiting_turn';
  await frame.locator('#wide[data-source=camera]').waitFor();
  assert.equal(await frame.locator('#commaKey').isVisible(),true);
  assert.deepEqual(await colors(),[true,false]);
  mock.status.settings.turn_enabled=false;
  await frame.getByText('회전 분석 꺼짐').waitFor();
  assert.deepEqual(await colors(),[true,false]);
  mock.status.connected=false;
  await page.getByText('콤마 연결 대기',{exact:true}).waitFor();
  assert.deepEqual(await colors(),[true,false]);
  mock.cameraStall=true;
  await frame.locator('#commaKey').waitFor({state:'hidden'});
  assert.ok(await canvas.isVisible(),'an expired path must not blank the current image');
  assert.deepEqual(await colors(),[false,false]);
  mock.cameraStall=false;
  await frame.locator('#commaKey').waitFor();
  mock.pathLifetime=0;
  await frame.locator('#commaKey').waitFor({state:'hidden'});
  assert.equal(await frame.locator('#commaKey').isVisible(),false);
  assert.deepEqual(await colors(),[false,false]);
  assert.equal(mock.writes.length,0);
});

test('two blocked replies cannot starve the camera or rewind a later exposure', async t => {
  const {page,mock,frame}=await setup(t);
  const canvas=frame.locator('#wide');
  await canvas.waitFor();
  await canvas.evaluate(el=>{
    window.paints=[];
    new MutationObserver(()=>window.paints.push(el.hidden ? null : Number(el.dataset.frame)))
      .observe(el,{attributeFilter:['data-frame']});
  });
  let sent=0;
  mock.onCamera=async route=>{
    const id=++mock.frame;
    const stalled=++sent <= 2;
    await new Promise(resolve=>setTimeout(resolve,stalled ? 390 : 42));
    return route.fulfill({json:{source:'camera',jpeg:mock.pictures[0],valid_ms:450,
      capture_ms:id*50,frame_id:id,wait_ms:42,paths:null}});
  };
  await page.waitForTimeout(760);
  const paints=await canvas.evaluate(()=>window.paints);
  assert.ok(paints.length>=5,JSON.stringify(paints));
  assert.ok(paints.every((n,i)=>n && (!i || n>paints[i-1])),JSON.stringify(paints));
  assert.match(await page.locator('#yolopVideo').textContent(),/영상 만료 0회 · 지연 재요청 [1-9]/);
});

async function shareCamera(page) {
  // Install late, as the host's deferred script can run after the iframe.
  await page.evaluate(() => {
    window.original = function(f) {
      if (this !== window.n16Wide) throw Error('wrong host');
      return f.source_frame_id;
    };
    window.n16Wide = {image:window.original};
    window.exposure = (id,jpeg) => ({source_frame_id:id,capture_ns:id*50e6,index:'video-'+id,
      session:'d'.repeat(32),width:384,height:240,jpeg});
  });
  await page.waitForFunction(() => window.n16Wide.image !== window.original);
}

test('the embedded wide JPEG bridges a stuck project without clearing, stale paths or a rewind',async t=>{
  const {page,mock,frame}=await setup(t);
  const canvas=frame.locator('#wide');
  mock.paths={comma:[[[120,209],[192,65]]]};
  await frame.locator('#commaKey').waitFor();
  await shareCamera(page);
  mock.cameraStall=true;
  const start=mock.frame+5;
  const paints=await page.evaluate(async ({start,jpeg})=>{
    const doc=document.querySelector('#yolopLive').contentDocument;
    const wide=doc.querySelector('#wide');
    const seen={ids:[],clears:0,returns:0};
    new MutationObserver(events=>{
      for (const e of events) {
        if (e.attributeName==='data-frame') seen.ids.push(Number(wide.dataset.frame));
        else ++seen.clears;
      }
    }).observe(wide,{attributeFilter:['hidden','width','height','data-frame']});
    const blob=new Blob([Uint8Array.from(atob(jpeg),c=>c.charCodeAt(0))],{type:'image/jpeg'});
    for(let n=0;n<18;++n) {
      const id=start+n, f=exposure(id,jpeg);
      if(n>=9) {delete f.jpeg;f.jpeg_blob=blob;}
      if(n16Wide.image(f,30)===id) ++seen.returns;
      await new Promise(resolve=>setTimeout(resolve,50));
    }
    seen.pixel=Array.from(wide.getContext('2d').getImageData(15,15,1,1).data);
    window.sharedPaints=seen;
    // Keep the actual 20 Hz source running through HTTP recovery.
    let id=start+17;
    window.feedTimer=setInterval(()=>n16Wide.image(exposure(++id,jpeg),30),50);
    window.latest=()=>id;
    return seen;
  },{start,jpeg:mock.pictures[2]});
  assert.equal(paints.returns,18);
  assert.equal(paints.clears,0);
  assert.ok(paints.ids.some(id=>id>=start&&id<start+9)&&paints.ids.includes(start+17));
  assert.ok(paints.pixel[0]>135 && paints.pixel[2]<40);
  assert.equal(await frame.locator('#commaKey').isVisible(),false);
  assert.match(await page.locator('#yolopVideo').textContent(),/공통 광각 전환 1회/);
  // The first returning HTTP response trails by a frame. It must not repaint.
  let returning=true;
  mock.onCamera=async route=>{
    await new Promise(resolve=>setTimeout(resolve,36));
    const id=await page.evaluate(()=>window.latest());
    mock.frame=returning ? id-1 : Math.max(id,mock.frame+1);
    returning=false;
    return route.fulfill({json:{source:'camera',valid_ms:350,wait_ms:36,jpeg:mock.pictures[0],
      paths:mock.paths,path_valid_ms:150,capture_ms:mock.frame*50,frame_id:mock.frame}});
  };
  await frame.locator('#commaKey').waitFor({timeout:1600});
  const ids=await page.evaluate(()=>{clearInterval(window.feedTimer);return window.sharedPaints.ids;});
  assert.ok(ids.at(-1)>start+17);
  assert.ok(ids.every((n,i)=>i===0||n>ids[i-1]),JSON.stringify(ids));
  delete mock.onCamera;
  mock.cameraStall=false;
  assert.equal(mock.loads,1);
  assert.equal(mock.writes.length,0);
  mock.project='yolo26s';
  await page.locator('#screen').waitFor();
  assert.equal(await page.evaluate(()=>window.n16Wide.image===window.original),true);
});

test('only fresh full wide exposures can fill a gap, with a bounded shared lifetime',async t=>{
  const {page,mock,frame}=await setup(t);
  const canvas=frame.locator('#wide');
  await canvas.waitFor();
  await shareCamera(page);
  mock.camera=null;
  await canvas.waitFor({state:'hidden'});
  const id=mock.frame+20;
  const before=await frame.locator('#wideCount').textContent();
  await page.evaluate(({id,jpeg})=>{
    const f=exposure(id,jpeg);
    for(const age of [-1,NaN,200,Infinity]) n16Wide.image(f,age);
    for(const change of [{capture_ns:0},{source_frame_id:-1},{session:null},{index:'road-'+id},
        {width:640,height:400},{jpeg:'not-a-jpeg'},{jpeg:'a'.repeat(27309)}]) {
      n16Wide.image({...f,...change},20);
    }
  },{id,jpeg:mock.pictures[0]});
  await page.waitForTimeout(270);
  assert.equal(await frame.locator('#wideCount').textContent(),before);
  await page.evaluate(({id,jpeg})=>{
    const f=exposure(id,jpeg);
    n16Wide.image(f,20);
    window.replay=setInterval(()=>n16Wide.image(f,20),30);
  },{id,jpeg:mock.pictures[1]});
  await canvas.waitFor();
  assert.equal(await canvas.getAttribute('data-frame'),String(id));
  const count=await frame.locator('#wideCount').textContent();
  await canvas.waitFor({state:'hidden',timeout:500});
  await page.waitForTimeout(220);
  await page.evaluate(()=>clearInterval(window.replay));
  assert.equal(await frame.locator('#wideCount').textContent(),count);
  assert.equal(await frame.locator('#wideFps').textContent(),'0.0 FPS');
  assert.equal(await canvas.isVisible(),false);
});

test('a 110 ms pair survives a single 50 ms hole but never survives its own deadline',async ()=>{
  // Drive the real camera scheduler with a precise clock. Browser scheduling
  // jitter is larger than the 10 ms margin under test.
  let now=100, frame;
  const timers=new Map();
  const realm=vm.createContext({
    window:{}, document:{hidden:false}, performance:{now:()=>now}, AbortController,
    Image:class {naturalWidth=384; naturalHeight=240; async decode() {}},
    setTimeout(fn,ms) {timers.set(fn,now+ms); return fn;},
    clearTimeout(fn) {timers.delete(fn);}
  });
  vm.runInContext(cameraScript,realm);
  const ctx=new Proxy({}, {get:()=>()=>{}});
  const wide={dataset:{},previousElementSibling:{},getContext:()=>ctx};
  const ui={wide,commaKey:{hidden:true},yolopKey:{hidden:true},wideCount:{},wideFps:{}};
  const camera=realm.wideCamera(ui,(node,s)=>{if(node)node.textContent=s;},async()=>frame);
  function advance(at) {
    now=at;
    for (const [fn,due] of [...timers]) {
      if (fn!==camera.start && due<=now && timers.delete(fn)) fn();
    }
  }
  async function receive(id,line) {
    frame={frame_id:id,capture_ms:id*50,jpeg:'fixture',source:'camera',wait_ms:0,valid_ms:410,
      paths:line?{comma:[[[130,140],[170,80]]]}:null,path_valid_ms:line?110:0};
    await camera.start();
    await new Promise(resolve=>setImmediate(resolve));
  }
  await receive(1,true);
  advance(150);
  await receive(2,false);
  advance(200);
  assert.equal(wide.dataset.frame,1);
  assert.equal(ui.commaKey.hidden,false);
  await receive(3,true);
  assert.equal(wide.dataset.frame,3);
  assert.equal(ui.wideCount.textContent,'2장');
  advance(250);
  await receive(4,false);
  advance(309);
  assert.equal(wide.dataset.frame,3);
  advance(310);
  assert.equal(wide.dataset.frame,4);
  assert.equal(ui.commaKey.hidden,true);
  advance(660);
  assert.equal(wide.hidden,true);
  camera.stop();
});

test('an isolated missing projection is skipped as a whole, a longer loss leaves live bare video',async t=>{
  const {page,mock,frame}=await setup(t);
  mock.paths={comma:[[[120,130],[190,66]]]};
  const canvas=frame.locator('#wide');
  await frame.locator('#commaKey').waitFor();
  await canvas.evaluate(el=>{
    window.paints=[];
    new MutationObserver(()=>window.paints.push([Number(el.dataset.frame),document.querySelector('#commaKey').hidden]))
      .observe(el,{attributeFilter:['data-frame']});
  });
  let enabled=true;
  const omitted=[];
  mock.onCamera=async route=>{
    await new Promise(r=>setTimeout(r,42));
    const n=++mock.frame;
    const missing=!enabled || n%5===0;
    if (missing) omitted.push(n);
    return route.fulfill({json:{source:'camera',jpeg:mock.pictures[missing ? 2 : 0],
      valid_ms:420,frame_id:n,capture_ms:n*50,wait_ms:42,paths:missing?null:mock.paths,
      path_valid_ms:missing?0:170}});
  };
  await page.waitForTimeout(880);
  const first=await canvas.evaluate(()=>window.paints.slice());
  assert.ok(first.length>8 && omitted.length>=2);
  assert.ok(first.every(([n,bare])=>!bare && !omitted.includes(n)),JSON.stringify(first));
  enabled=false;
  await frame.locator('#commaKey').waitFor({state:'hidden'});
  const before=Number(await canvas.getAttribute('data-frame'));
  await page.waitForTimeout(200);
  assert.ok(Number(await canvas.getAttribute('data-frame'))>before);
  const bare=await canvas.evaluate(el=>Array.from(el.getContext('2d').getImageData(10,10,1,1).data));
  assert.ok(bare[0]>135 && bare[2]<40);
  enabled=true;
  await frame.locator('#commaKey').waitFor();
});

test('turn overlays expire into the same clean exposure without counting or renewing it',async t=>{
  const {page,mock,frame}=await setup(t);
  const canvas=frame.locator('#wide');
  await canvas.waitFor();
  const id=mock.frame+10;
  let seen=false;
  mock.onCamera=async route=>{
    await new Promise(resolve=>setTimeout(resolve,44));
    const first=!seen;
    seen=true;
    return route.fulfill({json:{frame_id:id,capture_ms:id*50,wait_ms:44,
      source:first?'turn':'camera',jpeg:mock.pictures[first?1:2],valid_ms:first?195:365,
      fallback:!first,confidence:first ? .92 : null,paths:first?{comma:[[[120,130],[190,66]]]}:null}});
  };
  await frame.locator('#wide[data-source="turn"]').waitFor();
  const count=await frame.locator('#wideCount').innerText();
  await frame.locator('#wide[data-source="camera"]').waitFor({timeout:600});
  assert.equal(await canvas.getAttribute('data-frame'),String(id));
  assert.equal(await frame.locator('#wideCount').innerText(),count);
  assert.equal(await frame.locator('#commaKey').isVisible(),false);
  assert.equal(await frame.locator('#wideConfidence').textContent(),'');
  await canvas.waitFor({state:'hidden',timeout:800});
  await page.waitForTimeout(125);
  assert.equal(await canvas.isVisible(),false);
  assert.equal(await frame.locator('#wideFps').innerText(),'0.0 FPS');
});

test('repeated sub-frame lifetimes do not strobe and stable pairs restore the line',async t=>{
  const {page,mock,frame}=await setup(t);
  const canvas=frame.locator('#wide'), key=frame.locator('#commaKey');
  mock.paths={comma:[[[120,130],[190,65]]]};
  await key.waitFor();
  mock.pathLifetime=36;
  await page.waitForTimeout(460);
  await canvas.evaluate(el=>{
    window.toggles=0;
    new MutationObserver(()=>window.toggles++)
      .observe(document.querySelector('#commaKey'),{attributeFilter:['hidden']});
  });
  const first=Number(await canvas.getAttribute('data-frame'));
  await page.waitForTimeout(410);
  assert.ok(Number(await canvas.getAttribute('data-frame'))>first+3);
  assert.equal(await key.isVisible(),false);
  assert.equal(await canvas.evaluate(()=>window.toggles),0);
  assert.match(await page.locator('#yolopVideo').textContent(),/경로 지연으로 생략 [1-9]/);
  mock.pathLifetime=155;
  await key.waitFor({timeout:850});
});

test('a wedged decoder relinquishes the queue before the previous picture expires',async t=>{
  const {page,frame}=await setup(t);
  const canvas=frame.locator('#wide');
  await canvas.waitFor();
  const start=await canvas.evaluate(el=>{
    const decode=HTMLImageElement.prototype.decode;
    HTMLImageElement.prototype.decode=function() {
      HTMLImageElement.prototype.decode=decode;
      return new Promise(()=>{});
    };
    return Number(el.dataset.frame);
  });
  await page.waitForTimeout(575);
  assert.ok(Number(await canvas.getAttribute('data-frame'))>start+2);
  assert.match(await page.locator('#yolopVideo').textContent(),/영상 만료 0회/);
});

test('turn badge requires a current plan, respects holds and expires even when the network hangs', async t => {
  const {page,mock,frame} = await setup(t);
  const badge = frame.locator('#steeringBadge');
  const s = mock.status;
  Object.assign(s,{connected:true,hold:null,control_requested:true,feedback_accepted:true,
    result:{turn:'left',sequence:21,model_frame_id:33,guide:{mode:'right',confidence:.92,width:3.4,bands:9}}});
  await frame.getByText('적용 응답 대기').waitFor();
  assert.equal(await badge.isVisible(),false);
  s.application = {stage:'lateralPlan',candidate_sequence:21,lateral_applied:true,
                   longitudinal_applied:false,mode:'right',valid_ms:80};
  await frame.getByRole('status',{name:'좌회전 조향보정중'}).waitFor();
  for (const [width,height] of [[844,390],[1280,720],[390,844],[320,640],[416,850],[500,900],[640,280]]) {
    await page.setViewportSize({width,height});
    await frame.locator('#wideConfidence').waitFor();
    assert(await badge.evaluate(el => {
      const b = el.getBoundingClientRect(), camera = el.parentElement.getBoundingClientRect();
      const labels = ['wideTitle','wideConfidence'].map(id => document.getElementById(id).getBoundingClientRect());
      return Math.abs(b.width-1.8*el.offsetWidth)<1 && Math.abs(b.height-1.8*el.offsetHeight)<1 &&
        b.left>=camera.left && b.bottom<=camera.bottom && Math.abs(camera.right-b.right-camera.width*.018)<1 &&
        Math.abs(b.top-camera.top-camera.height*.028)<1 && labels.every(l => l.width>0 && (l.right<b.left || l.top>b.bottom));
    }), `badge placement at ${width}x${height}`);
  }
  s.result.turn = 'right';
  s.result.sequence++;
  await badge.waitFor({state:'hidden'});
  s.application.candidate_sequence++;
  await frame.getByRole('status',{name:'우회전 조향보정중'}).waitFor();
  for (const [target,key,value] of [[s,'hold','driver_override'],[s,'settings_pending',true],
      [s.settings,'turn_enabled',false],[s.settings,'control_enabled',false],[s,'control_requested',false],
      [s.result,'turn','none'],[s.application,'stage','lateralHold'],[s.application,'lateral_applied',false],
      [s.application,'valid_ms',0],[s,'connected',false],[mock,'offline',true]]) {
    const old = target[key];
    target[key] = value;
    await badge.waitFor({state:'hidden'});
    target[key] = old;
    await badge.waitFor();
  }
  mock.stall = true;
  await badge.waitFor({state:'hidden',timeout:450});
  assert.equal(await frame.locator('#application').getAttribute('data-applied'),'false');
  assert.equal(mock.loads,1);
  assert.equal(mock.writes.length,0);
});

test('startup retry, project switches and same-version reinstalls retire the previous controls', async t => {
  const {page,mock} = await setup(t,true);
  assert.equal(mock.loads,2);
  await page.waitForTimeout(2150);
  assert.equal(mock.loads,2,'a healthy wide-only frame must not be reloaded every two seconds');
  mock.project = 'yolo26s';
  await page.locator('#screen').waitFor();
  assert.equal(await page.locator('#yolopConnection, #yolopSettings, #yolopDiagnostics, #yolopLive').count(),0);
  mock.project = 'yolop';
  await page.waitForSelector('#yolopConnection');
  mock.version++;
  const first = await page.locator('#yolopConnection').elementHandle();
  await page.waitForFunction(el=>!el.isConnected,first);
  await page.waitForSelector('#yolopConnection');
  assert.equal(await page.locator('#yolopSettings').count(),1);
  await page.evaluate(()=>{document.getElementById('management').hidden=false;});
  await page.locator('#yolopSave').click();
  await page.waitForFunction(()=>document.getElementById('yolopSettingsMessage').textContent.includes('적용 대기'));
  assert.equal(mock.writes[0].token,'2'.repeat(48));
});

test('the diagnostic comparison is distinct from a steering receipt and clears on disconnect', async t => {
  const {page, mock, frame} = await setup(t);
  const stats = page.locator('#yolopStats');
  Object.assign(mock.status, {connected:true,hold:'waiting_turn',comparison:{
    kind:'comparison',model_frame_id:31,speed_kph:22.3,sensor_times_ok:true,
    long_active:false, authority:'always_lateral',guide:'left',wheel_deg:64.,native_deg:65.4,comparison_deg:66.2,
    measured_accel_mps2:-.08,comparison_k:.021,sensed_k:.0198,
    control_deg:65.2,steering_rate_dps:17.,lateral_delay_s:.371,
    lead:{state:'on_path',distance_m:12.,relative_mps:-1.1},
    longitudinal:{native_mps2:-.2,comparison_mps2:-.3,estimated_gap_1s_m:10.82,gap_spread_1s_m:.16}
  }});
  await page.waitForFunction(()=>document.querySelector('#yolopStats').textContent.includes('비교 계산'));
  const shown=await stats.textContent();
  assert.match(shown,/실제 명령 아님 · 프레임 31 · 22.3km\/h/);
  assert.match(shown,/실측 64.0° · 모델 환산 65.4° · 비교 66.2°/);
  assert.match(shown,/내 경로 일치 · 12.0m · 상대속도 -1.1m\/s/);
  assert.match(shown,/계획 -0.20m\/s² · 비교 -0.30m\/s²/);
  assert.match(shown,/가감속 권한 꺼짐/);
  assert.match(shown,/콤마 제어 목표 환산 65.2° · 핸들 각속도 17.0°\/s · 조향 지연 371ms/);
  assert.match(shown,/1초 후 예상 간격 10.82m · 두 예측의 차이 0.16m/);
  assert.doesNotMatch(shown,/콤마 가속도 요청/);
  assert.equal(await frame.locator('#application').getAttribute('data-applied'),'false');
  Object.assign(mock.status.comparison,{long_active:true,control_accel_mps2:-.3,output_accel_mps2:-.22});
  mock.status.comparison.longitudinal.comparison_mps2=null;
  await page.waitForFunction(()=>document.querySelector('#yolopStats').textContent.includes('계산 보류'));
  assert.match(await stats.textContent(),/콤마 가속도 요청 -0.30m\/s² · 차량 출력 신호 -0.22m\/s²/);
  mock.status.connected=false;
  await page.waitForFunction(()=>!document.querySelector('#yolopStats').textContent.includes('비교 계산'));
  assert.doesNotMatch(await page.locator('#yolopData').textContent(),/66.2/);
  assert.equal(mock.writes.length,0);
});

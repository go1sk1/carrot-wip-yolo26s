// Desktop only. Run with node --test, Playwright and a local Chromium browser.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {chromium} = require('playwright');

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

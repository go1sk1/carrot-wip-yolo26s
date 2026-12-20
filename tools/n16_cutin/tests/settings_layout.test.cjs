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
    for (const name of ['N16 Nav', 'Scarab', 'Springbok', 'Springbok + Parallax']) {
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

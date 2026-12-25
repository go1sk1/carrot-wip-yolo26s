// Run with N16_VIEWER_HTML pointing at the generated viewer. All requests are local fixtures.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {chromium} = require('playwright');

const html = process.env.N16_VIEWER_HTML;
async function settings(t) {
  const browser = await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(() => browser.close());
  const page = await browser.newPage({isMobile:true, hasTouch:true, locale:'ko-KR', viewport:{width:390,height:844}});
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  t.after(() => assert.deepEqual(errors, []));
  page.setDefaultTimeout(5000);
  await page.route('**/*', route => {
    const file = new URL(route.request().url()).pathname;
    if (file === '/') return route.fulfill({path:html});
    if (/^\/n16-cutin\/(status\.(js|css)|vpn\.js|project_controls\.js)$/.test(file))
      return route.fulfill({path:path.join(__dirname, '..', path.basename(file))});
    return route.abort();
  });
  await page.addInitScript(() => {
    window.WebSocket = class { close() {} addEventListener() {} };
    window.posts = [];
    window.reads = 0;
    window.fetch = async (url, options = {}) => {
      if (options.method === 'POST') {
        posts.push([url, JSON.parse(options.body)]);
        return Response.json({error:'시험 요청'}, {status:409});
      }
      if (url === '/api/setup') return Response.json({supported:true, complete:true, boot_id:'test'});
      if (url === '/api/diagnostics') {
        if (window.failRead) return Response.json({}, {status:503});
        if (window.inactiveObserver) return Response.json({unavailable:true,recording_storage:{free_bytes:12300000000}});
        return Response.json({state:'camera_waiting', message:'진단 ' + ++reads});
      }
      if (url === '/api/diagnostic-report') return Response.json({events:[]});
      return new Promise(() => {});
    };
  });
  await page.goto('http://127.0.0.1:8787/');
  await page.locator('#openSettings').tap();
  return page;
}

test('settings start with both power controls and keep confirmation and model shortcuts', {skip:!html}, async t => {
  const page = await settings(t);
  assert.equal(await page.locator('#toolbar #deviceActions').count(), 0);
  assert.equal(await page.locator('.sheetContent > :first-child').getAttribute('id'), 'deviceActions');
  for (const [width,height] of [[320,680],[390,844],[844,390],[1280,720]]) {
    await page.setViewportSize({width,height});
    for (const ids of [['shutdownDevice','rebootDevice'],['refreshDiagnostic','saveDiagnostic']]) {
      const [a,b] = await Promise.all(ids.map(id => page.locator('#'+id).boundingBox()));
      assert.ok(a.x >= 0 && a.x+a.width <= b.x && b.x+b.width <= width && a.y === b.y);
      assert.ok(a.height >= 44 && b.height >= 44);
      if (ids[0] === 'shutdownDevice') assert.ok(a.y >= 0 && a.y+a.height <= height);
    }
  }
  await page.locator('#diagnosticSubmission').scrollIntoViewIfNeeded();
  await page.locator('#closeSettings').tap();
  await page.locator('#openSettings').tap();
  assert.equal(await page.locator('.sheetContent').evaluate(el => el.scrollTop), 0);
  for (const action of ['shutdown','reboot']) {
    const id = '#' + action + 'Device';
    assert.equal(await page.locator(id).count(), 1);
    page.once('dialog', d => d.dismiss());
    await page.locator(id).tap();
    assert.deepEqual(await page.evaluate(() => posts), []);
  }
  for (const action of ['shutdown','reboot']) {
    page.once('dialog', d => d.accept());
    await page.locator('#'+action+'Device').tap();
    await page.waitForFunction(() => !document.getElementById('shutdownDevice').disabled);
  }
  assert.deepEqual(await page.evaluate(() => posts), [
    ['/api/setup',{action:'shutdown'}], ['/api/setup',{action:'reboot'}]
  ]);
  assert.match(await page.locator('#deviceStatus').textContent(), /시험 요청/);
  await page.locator('#closeSettings').tap();
  await page.locator('#drivingModelHeader').tap();
  assert.ok(await page.locator('.sheetContent').evaluate(el => el.scrollTop > 0));
});

test('YOLOP keeps both header labels visible and omits unavailable observer counters', {skip:!html}, async t => {
  const page = await settings(t);
  await page.evaluate(() => {
    document.body.classList.add('yolopSelected');
    window.inactiveObserver = true;
    const model = document.getElementById('drivingModelHeader');
    const status = document.createElement('small');
    status.id = 'yolopConnection';
    status.textContent = '콤마 연결 대기';
    model.textContent = '주행모델 Springbock NOO v8 (내장 사용 중)';
    model.after(status);
  });
  await page.locator('#refreshDiagnostic').tap();
  await page.waitForFunction(() => document.getElementById('diagnosticText').textContent.includes('12.3 GB'));
  assert.doesNotMatch(await page.locator('#diagnosticText').textContent(), /undefined/);
  await page.locator('#closeSettings').tap();
  for (const width of [320,360,390,560,640]) {
    await page.setViewportSize({width,height:760});
    const model = await page.locator('#drivingModelHeader').boundingBox();
    const status = await page.locator('#yolopConnection').boundingBox();
    assert.ok(model.x >= 0 && model.x + model.width <= status.x && status.x + status.width <= width);
    assert.ok(Math.abs(model.y-status.y)<2);
  }
});

test('merged diagnostics refresh and export independently of disclosure and public submission', {skip:!html}, async t => {
  const page = await settings(t);
  for (const id of ['detail','delivery','objects','decision','diagnosticText','sideSettings']) {
    assert.equal(await page.locator('#'+id).count(), 1);
    assert.equal(await page.locator('#diagnosticPanel #'+id).count(), 1);
  }
  for (const id of ['refreshDiagnostic','saveDiagnostic']) {
    assert.equal(await page.locator('#'+id).count(), 1);
    assert.equal(await page.locator('#diagnosticSubmission #'+id).count(), 1);
  }
  const panel = page.locator('#diagnosticPanel');
  assert.equal(await panel.locator('#diagnosticRecognition + #diagnosticText').count(), 1);
  const refresh = page.locator('#refreshDiagnostic'), save = page.locator('#saveDiagnostic');
  assert.equal(await panel.evaluate(el => el.open), false);
  await page.waitForFunction(() => !document.getElementById('saveDiagnostic').disabled);
  await page.evaluate(() => { window.failRead = true; });
  await refresh.tap();
  assert.equal(await save.isDisabled(), true);
  assert.match(await page.locator('#diagnosticFeedback').innerText(), /연결 실패/);
  await page.evaluate(() => { window.failRead = false; });
  await refresh.tap();
  assert.equal(await panel.evaluate(el => el.open), false);
  assert.equal(await save.isEnabled(), true);
  assert.match(await page.locator('#diagnosticText').textContent(), /^진단 2/);
  await page.evaluate(() => {
    // The export link is clicked without being attached to the document.
    HTMLAnchorElement.prototype.click = function () { window.exported = [this.pathname,this.download]; };
  });
  await save.tap();
  assert.deepEqual(await page.evaluate(() => window.exported), ['/api/diagnostic-report/export','jetson-diagnostics.json']);
  await panel.locator('summary').tap();
  await page.waitForFunction(() => document.getElementById('diagnosticText').textContent.startsWith('진단 3'));
  assert.equal(await panel.locator('#detail').isVisible(), true);
  assert.deepEqual(await page.evaluate(() => posts), []);
});

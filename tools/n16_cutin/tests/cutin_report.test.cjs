// Run on the actual generated HTML. All network requests are intercepted locally.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {chromium} = require('playwright');

const html = process.env.N16_VIEWER_HTML;
test('incident selection, explicit consent, progress, independent retry and receipt', {skip:!html}, async t => {
  const browser = await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(() => browser.close());
  const page = await browser.newPage({viewport:{width:420,height:812}, deviceScaleFactor:1.5,
    isMobile:true, hasTouch:true, locale:'ko-KR', timezoneId:'Asia/Seoul'});
  page.setDefaultTimeout(7500);
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.route('**/*', route => {
    const file = new URL(route.request().url()).pathname;
    if (file === '/') return route.fulfill({path:html});
    if (/^\/n16-cutin\/(status\.(js|css)|vpn\.js)$/.test(file))
      return route.fulfill({path:path.join(__dirname, '..', path.basename(file))});
    return route.abort();
  });
  await page.addInitScript(() => {
    window.events = [{id:'a'.repeat(24), utc:'2026-12-21T05:32:18Z', sides:['right'], targets:[17], samples:98, wide:97, road:62},
                     {id:'b'.repeat(24), utc:'2026-12-21T05:25:13Z', sides:['left'], targets:[8], samples:72, wide:40, road:0}];
    window.posts = [];
    window.fixture = {};
    window.fetch = (url, options) => {
      if (String(url) !== '/api/diagnostic-report') return new Promise(() => {});
      if (options?.method === 'POST') {
        const post = JSON.parse(options.body);
        window.posts.push(post);
        window.fixture = post.action === 'retry' ? {...window.fixture, busy:true, stage:'video', total:2097152, sent:1048576}
          : {busy:true, stage:'prepare', includes_video:post.video};
      }
      return Promise.resolve({ok:true, json:async () => ({events:window.events, ...window.fixture})});
    };
    window.WebSocket = class { close() {} addEventListener() {} };
  });
  await page.goto('http://127.0.0.1:8787/');
  await page.evaluate(() => { document.getElementById('openSettings').click(); });
  const box = page.locator('#diagnosticSubmission'), video = page.locator('#crVideo');
  const submit = page.locator('#submitDiagnostic'), choice = page.locator('#crEvent');
  await box.scrollIntoViewIfNeeded();
  await page.waitForFunction(() => !document.getElementById('submitDiagnostic').disabled);
  assert.equal(await video.isChecked(), false);
  assert.equal(await choice.inputValue(), 'a'.repeat(24));
  await video.check();
  await choice.selectOption('b'.repeat(24));
  assert.equal(await video.isChecked(), false);
  await choice.selectOption('a'.repeat(24));
  assert.equal(await box.evaluate(el => el.scrollWidth <= el.clientWidth), true);
  const capture = process.env.N16_MOCK_CAPTURES;
  if (capture) {
    // Only the fixture adds this persistent warning and framing. The controls and renderer are the shipped ones.
    await page.evaluate(() => {
      const card = document.getElementById('diagnosticSubmission');
      const host = document.createElement('div');
      host.id = 'demoHost';
      host.style.cssText = 'position:fixed;inset:0;z-index:10000;padding:24px 16px;background:#0a121a;overflow:auto';
      const tag = document.createElement('div');
      tag.textContent = '젯슨뷰어   /   모의 접수  ·  실제 전송 없음';
      tag.style.cssText = 'font-weight:600;font-size:14px;color:#a2c1d7;margin:0 0 18px 2px;white-space:pre';
      document.body.append(host);
      host.append(tag, card);
    });
  }
  const shot = async name => {
    if (!capture) return;
    assert.ok(await box.evaluate(el => el.getBoundingClientRect().bottom <= innerHeight));
    await page.screenshot({path:path.join(capture, name+'.png')});
  };
  const step = async (data, expected) => {
    await page.evaluate(d => {window.fixture = d;}, data);
    await page.waitForFunction(s => document.getElementById('crStage').textContent.includes(s), expected);
  };
  await shot('01');
  await video.check();
  await shot('02');
  await submit.click();
  await page.waitForFunction(() => document.getElementById('crStage').textContent.includes('준비'));
  await shot('03');
  const post = await page.evaluate(() => window.posts[0]);
  assert.ok(post.video && post.event === 'a'.repeat(24) && /^[0-9a-f]{32}$/.test(post.request_id));
  const received = {request_id:post.request_id, state:'complete', receipt:'JS-9001', number:9001,
    event_utc:'2026-12-21T05:32:18Z', attachment:'pending', issue_url:'https://github.com/go1sk1/carrot-wip-yolo26s/issues/9001'};
  await step({request_id:post.request_id, busy:true, stage:'report', state:'uploading', attachment:'pending'}, '접수번호 확인');
  await shot('04');
  const transfer = {...received, busy:true, stage:'video', total:2097152};
  await step({...transfer, sent:524288}, '영상 전송 중');
  assert.equal(await page.locator('#crCount').textContent(), '25%');
  await shot('05');
  await page.evaluate(() => { window.fixture.sent = 1572864; });
  await page.waitForFunction(() => document.getElementById('crCount').textContent === '75%');
  await shot('06');
  await step({...received, busy:true, stage:'verify'}, '해시 확인');
  await shot('07');
  await step(received, '영상 미완료');
  assert.equal(await submit.textContent(), '영상만 다시 전송');
  await shot('retry');
  await submit.click();
  assert.deepEqual(await page.evaluate(() => window.posts[1]), {request_id:post.request_id, action:'retry'});
  await step({...received, attachment:'verified'}, '영상 검증 완료');
  assert.equal(await page.locator('#crReceipt').textContent(), 'JS-9001');
  await shot('08');
  await submit.click();
  assert.equal(await video.isChecked(), false);
  await choice.selectOption('');
  await submit.click();
  const basic = await page.evaluate(() => window.posts[2]);
  assert.equal(basic.video, false);
  assert.equal(basic.event, null);
  assert.notEqual(basic.request_id, post.request_id);
  assert.deepEqual(errors, []);
});

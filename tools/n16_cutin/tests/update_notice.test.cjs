// Run against the real page returned by viewer.application(). No device traffic.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {chromium} = require('playwright');

const html = process.env.N16_VIEWER_HTML;
const output = process.env.N16_NOTICE_SCREENSHOTS;
const options = {skip:!html && 'requires N16_VIEWER_HTML'};
const url = 'http://127.0.0.1:8787/';
const dialog = '#n16UpdateDialog';
const rows = dialog+' tbody tr:not([hidden])';
async function viewer(t, overrides={}) {
  const browser = await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  t.after(() => browser.close());
  const page = await browser.newPage({isMobile:true, hasTouch:true, locale:'ko-KR', viewport:{width:1280,height:720}});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  t.after(() => assert.deepEqual(errors,[]));
  page.setDefaultTimeout(4500);
  await page.route('**/*', route => {
    const name = new URL(route.request().url()).pathname;
    if (name === '/') return route.fulfill({path:html});
    if (/^\/n16-cutin\/(status\.(js|css)|vpn\.js)$/.test(name))
      return route.fulfill({path:path.join(__dirname,'..',path.basename(name))});
    return route.abort();
  });
  await page.addInitScript(config => {
    window.WebSocket = class { close() {} addEventListener() {} };
    window.state = {gear:'P', speed:0, permit:true, link:true, jetson:true, comma:true, ...config};
    if (state.legacy) Object.defineProperty(AbortSignal,'timeout',{value:undefined});
    const hash = short => short.padEnd(40,'0');
    window.calls = [];
    window.fetch = async (url,options={}) => {
      const action = options.body && JSON.parse(options.body).action;
      if (action) calls.push([url,action]);
      const response = data => ({ok:true,json:async()=>data});
      if (url==='/api/n16-cutin/status') {
        if (state.stall) return new Promise(()=>{});
        return response({dual_binding:state.session,gear:state.gear,speed_kph:state.speed,comma_connected:state.link,
          application:{applied:false,long_active:!!state.active},phase:'waiting',label:'YOLO26s 준비',
          engine_running:true,driving_model:'Parallax',dual_camera:true, dual_supported:true});
      }
      if (url==='/api/n16-cutin/update-park') {
        calls.push([url,'read']);
        if (state.delay) return new Promise(resolve=>{window.allow=()=>resolve(response({parked:true}));});
        return response({parked:state.permit});
      }
      if (url==='/api/update') return response({
        installed:UI_VERSION,version:UI_VERSION,n16_component:true,updating:!!state.busy,
        source_commit:hash('4d2c8a1'),available:state.jetson,native_installed:UI_VERSION,
        check:{error:state.error,release:{source_commit:hash('7b6f203')}},perception_updates_supported:true
      });
      if (url==='/api/comma-git') {
        if (state.diverged) throw Error('branch diverged');
        return response({branch:'carrot-wip-hybrid',head:hash('8e3a914'),behind:state.comma?2:0,
          target:state.comma?hash('c341f60'):hash('8e3a914')});
      }
      return new Promise(()=>{});
    };
  }, overrides);
  await page.goto(url);
  return page;
}
const set = (page, data) => page.evaluate(data=>Object.assign(state,data),data);
const shown = page => page.locator(dialog).waitFor({state:'visible'});
const hidden = page => page.locator(dialog).waitFor({state:'hidden'});
const pause = page => page.waitForTimeout(620);

test('both revisions, responsive layout, later is per page, review only opens Settings',options,async t=>{
  const page = await viewer(t,{legacy:true});
  await shown(page);
  assert.deepEqual(await page.locator(rows).allTextContents(),['젯슨4d2c8a17b6f203','콤마8e3a914c341f60']);
  for (const [width,height] of [[1280,720],[1280,480],[920,510],[640,320],[320,568],[390,844]]) {
    await page.setViewportSize({width,height});
    await page.evaluate(()=>new Promise(requestAnimationFrame));
    const size = await page.locator(dialog).evaluate(el=>({
      overflow:el.scrollWidth>el.clientWidth || el.scrollHeight>el.clientHeight,
      fits:[...el.querySelectorAll('td,th,button')].every(c=>c.clientWidth >= c.scrollWidth),
      targets:[...el.querySelectorAll('button')].every(b=>b.offsetHeight>=44)
    }));
    if(output) await page.screenshot({path:path.join(output,'notice-'+width+'x'+height+'.png')});
    assert.deepEqual(size,{overflow:false,fits:true,targets:true},width+'x'+height);
  }
  await page.click('#n16Later');
  await hidden(page);
  await set(page,{gear:'D'});await pause(page);
  await set(page,{gear:'P'});await pause(page);
  assert.equal(await page.locator(dialog).isVisible(),false);
  await page.reload();
  await shown(page);
  await page.click('#n16Review');
  await hidden(page);
  await page.waitForFunction(()=>!$('management').hidden && $('commaGitPull').getBoundingClientRect().top<innerHeight);
  assert.deepEqual(await page.evaluate(()=>calls.filter(([,a])=>!['check','read'].includes(a))),[]);
  await page.click('#closeSettings');await pause(page);
  assert.equal(await page.locator(dialog).isVisible(),false);
});

test('D stop, moving, engaged, stale, disconnected and in-flight park check cannot cover cameras',options,async t=>{
  const page=await viewer(t,{gear:'D'});
  for (const data of [{},{gear:'R'},{gear:'N'},{gear:'P',speed:1},{speed:0,active:true},{active:false,permit:false}]) {
    await set(page,data);await pause(page);
    assert.equal(await page.locator(dialog).isVisible(),false);
  }
  await set(page,{delay:true});
  await page.waitForFunction(()=>window.allow);
  await set(page,{gear:'D'});await pause(page);
  await page.evaluate(()=>window.allow());await pause(page);
  assert.equal(await page.locator(dialog).isVisible(),false);
  await set(page,{gear:'P',delay:false,permit:true});await shown(page);
  for (const bad of [{gear:'D'},{link:false},{active:true},{permit:false}]) {
    await set(page,bad);await hidden(page);
    await set(page,{gear:'P',link:true,active:false,permit:true});await shown(page);
  }
  await set(page,{stall:true});await hidden(page);
});

test('comma only, existing settings and Escape',options,async t=>{
  const page=await viewer(t,{jetson:false,permit:false});
  await page.click('#openSettings');
  await set(page,{permit:true});await pause(page);
  assert.equal(await page.locator(dialog).isVisible(),false);
  await page.click('#closeSettings');await shown(page);
  assert.deepEqual(await page.locator(rows).allTextContents(),['콤마8e3a914c341f60']);
  if(output) await page.screenshot({path:path.join(output,'notice-comma.png')});
  await page.keyboard.press('Escape');await pause(page);
  assert.equal(await page.locator(dialog).isVisible(),false);
});

test('Jetson only on divergent comma, scroll to update panel without installing',options,async t=>{
  const page=await viewer(t,{diverged:true});
  await shown(page);
  assert.deepEqual(await page.locator(rows).allTextContents(),['젯슨4d2c8a17b6f203']);
  await page.click('#n16Review');
  await page.waitForFunction(()=>!$('management').hidden && $('updateTitle').getBoundingClientRect().top<innerHeight);
  assert.deepEqual(await page.evaluate(()=>calls.filter(([,a])=>!['check','read'].includes(a))),[]);
});
test('current devices, failed channel checks and active installation stay silent',options,async t=>{
  const page=await viewer(t,{jetson:false,comma:false});
  await page.waitForFunction(()=>calls.some(([url,a])=>url==='/api/comma-git' && a==='check'));
  await pause(page);
  for (const data of [{},{available:true,check:{error:'offline'}},{available:true,updating:true},{available:true,restore_reservation:'scheduled'}]) {
    await page.evaluate(data=>window.n16RenderUpdate({updating:false,n16_component:true,source_commit:'a'.repeat(40),
      check:{release:{source_commit:'b'.repeat(40)}},...data}),data);
    await pause(page);assert.equal(await page.locator(dialog).isVisible(),false);
  }
});

test('one unavailable channel does not hide the other, a new session clears the old comparison',options,async t=>{
  const page=await viewer(t,{error:'offline'});
  await shown(page);
  assert.deepEqual(await page.locator(rows).allTextContents(),['콤마8e3a914c341f60']);
  await set(page,{session:'replacement',comma:false,error:null});
  await page.waitForFunction(()=>$('n16CommaRow').hidden && $('n16UpdateDialog').open);
  assert.deepEqual(await page.locator(rows).allTextContents(),['젯슨4d2c8a17b6f203']);
});

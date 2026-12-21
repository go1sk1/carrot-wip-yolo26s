// Run against the actual generated viewer HTML, including the preserved renderer.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

test('a local boundary notice preserves alert priority, duration, session and style', {
  skip: !process.env.N16_VIEWER_HTML,
}, () => {
  const page = fs.readFileSync(process.env.N16_VIEWER_HTML, 'utf8');
  const start = page.indexOf('function renderTargetNotice(now)');
  const end = page.indexOf('async function cutinRequest', start);
  assert.ok(start >= 0 && end > start);
  const badges = {};
  const state = {
    $: id => badges[id] ||= {textContent:'', hidden:true, dataset:{}},
    trackData:null, trackReceivedAt:100, hasImage:true, networkConnected:true,
    lastImageAt:100, lastFrameKey:'a:1', cutinEnabled:true, recognitionUntil:1000,
    overlayRecord:null, detectedUntil:0, detectedKey:'', noticeAspect:1, canvas:{width:1,height:1},
    targetLabels:new Set(['끼어들기 감속']), turnLabels:new Set(), speedLabels:new Set(),
    separateDetection:() => false, placeTargetNotice:() => {},
  };
  vm.runInNewContext(page.slice(start, end), state);
  const render = now => {
    state.renderTargetNotice(now);
    return badges.targetNotice.textContent;
  };
  assert.equal(render(100), '');
  const obs = {stage:'approach',session:'a',observed_s:1,notice_boundary:true};
  state.overlayRecord = {frame:{session:'a',received:1,cutin_observation:obs}, arrived:100,age:0};
  assert.equal(render(100), '차로 경계 접근');
  assert.equal(badges.targetNotice.dataset.kind, 'approach');
  assert.equal(badges.targetNotice.hidden, false);
  assert.equal(render(350), '끼어들기 접근');
  assert.equal(render(651), '');
  state.overlayRecord.arrived = 660;
  delete obs.stage;
  obs.confirmed_s = .8;
  assert.equal(render(660), '차로 경계 접근');
  const until = state.detectedUntil;
  state.trackData = {connected:true,session_id:'a',armed:true,
    application:{available:true,armed:true,schema:'sidevision-control-application-v1',session_id:'a',
      notice:{label:'끼어들기 감속',session_id:'a',age_ms:10}}};
  state.trackReceivedAt = 660;
  assert.equal(render(665), '끼어들기 감속');
  assert.equal(badges.targetNotice.dataset.kind, 'braking');
  state.trackData = null;
  assert.equal(render(920), '끼어들기 접근');
  assert.equal(state.detectedUntil, until);
  state.lastFrameKey = 'b:2';
  assert.equal(render(930), '');
  assert.equal(badges.targetNotice.hidden, true);
});

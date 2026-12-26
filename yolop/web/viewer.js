'use strict';
const ui = Object.fromEntries(Array.from(document.querySelectorAll('[id]'), node => [node.id, node]));
const toggles = ['control_enabled', 'turn_enabled'];
const fields = ui.yolopSettings.querySelector('fieldset');

// The APK replaces the heading and inserts its update panel asynchronously.
// Move existing nodes so an edit survives both changes, even on an older viewer.
function mountViewer(frame) {
  if (frame?.id !== 'yolopLive') return;
  const host = frame.ownerDocument;
  const toolbar = host.getElementById('toolbar');
  const sheet = host.querySelector('#management .sheetContent');
  const summary = sheet?.querySelector('#diagnosticPanel > summary');
  if (!toolbar || !summary) return;
  // The installed shell checks for the retired road camera on load. A
  // successful wide-only view must survive its two-second retry cycle.
  frame.addEventListener('load', () => {
    if (frame.contentDocument === document && ui.wide) delete frame.dataset.retry;
  }, {once:true});
  const styles = ui.yolopStyles.cloneNode(true);
  host.head.append(styles);
  document.body.classList.add('embedded');
  ui.localOptions.hidden = true;
  summary.after(ui.yolopDiagnostics);

  function place() {
    const model = toolbar.querySelector('#drivingModelHeader');
    if (model && model.nextElementSibling !== ui.yolopConnection) model.after(ui.yolopConnection);
    const anchor = sheet.querySelector('#carrotAppUpdate')?.closest('section') ||
        sheet.querySelector('#updateProgress') || sheet.querySelector('#projectSettings');
    if (anchor && anchor.nextElementSibling !== ui.yolopSettings) anchor.after(ui.yolopSettings);
  }
  place();
  const observer = new MutationObserver(place);
  observer.observe(toolbar, {childList:true, subtree:true});
  observer.observe(sheet, {childList:true});
  // Older versions keep the inactive iframe instead of removing it.
  const visibility = new MutationObserver(() => {
    if (frame.hidden) { stopCamera(); detach(); }
    else if (!styles.isConnected) location.reload();
  });
  visibility.observe(frame, {attributes:true, attributeFilter:['hidden']});
  function detach() {
    observer.disconnect();
    for (const node of [ui.yolopConnection, ui.yolopSettings, ui.yolopDiagnostics, styles]) node.remove();
  }
  window.addEventListener('pagehide', () => {visibility.disconnect(); detach();}, {once:true});
}
mountViewer(window.frameElement);

const guides = {both:'양쪽 유도선', left:'왼쪽 유도선', right:'오른쪽 유도선', virtual:'가상 차선'};
const reasons = {
  waiting_turn:'회전 진입 대기', checking_wide_motion:'광각 투영 검증 중', motion_unavailable:'차량 움직임 확인 대기',
  projection_drift:'광각 투영 불일치', mount_changed:'카메라 장착 자세 변경', waiting_live_pose:'카메라 자세 대기',
  camera_geometry:'광각 크기 확인 필요', profile_unapproved:'광각 보정값 확인 필요',
  lane_change:'차선 변경 중', turn_speed:'보정 속도 범위 밖', turn_not_confirmed:'회전 의도 확인 대기',
  turn_conflict:'방향지시등과 회전 정보 불일치', vehicle_intervention:'차량 제어 개입 중',
  vehicle_inconsistent:'차량 신호 불일치', turn_evaluation:'회전 보정 검증 완료 · 미적용',
  response_mismatch:'조향 반응 불일치', response_unavailable:'조향 반응 정보 대기', native_bounds:'기본 경로 허용 범위 초과',
  guide_unstable:'유도선 재확인', confirming_guide:'연속 프레임 확인 중', native_centered:'기본 경로 유지',
  native_path_disagrees:'콤마 경로와 불일치', no_unique_exit:'출구 경계 불명확', markings_ambiguous:'유도선 불명확',
  road_or_branch_unclear:'도로 경계 불명확', waiting_guide:'유도선 확인 대기',
  drive_priority:'주행모델 우선 · 보조 연산 대기', gpu_budget:'주행모델 우선 · 이번 영상 건너뜀',
  waiting_model:'주행모델 입력 대기', waiting_exact_frames:'광각과 주행모델 동기화 대기',
  standstill_reference:'정차 중 · 회전 보정 없음',
  settings_changed:'새 설정으로 영상 동기화 중', source_expired:'새 분석 결과 대기',
  frame_mismatch:'카메라 프레임 불일치', camera_skew:'두 카메라 촬영 시각 불일치',
  model_skew:'주행모델과 촬영 시각 불일치', session_mismatch:'세션 불일치',
  camera_mapping:'주 카메라 설정 확인 필요', model_path_invalid:'주행모델 경로 확인 필요',
  calibration_or_vehicle_invalid:'카메라 보정·차량 신호 확인 필요', inactive:'주행보조 비활성',
  driver_override:'운전자 조작으로 보조 중지', disabled:'실제 제어 꺼짐',
  missing_or_invalid_result:'유효한 인식 결과 대기'
};
const ms = n => Number.isFinite(n) ? n.toFixed(1) + ' ms' : '대기';
// Keep the two panels and every status line fixed, including during a resize.
// Measure only the readouts whose text or available space has actually changed.
function fitReadout(node) {
  if (!node.clientWidth || !node.clientHeight) return;
  node.style.fontSize = '';
  const fits = () => node.scrollWidth <= node.clientWidth + 1 && node.scrollHeight <= node.clientHeight + 1;
  if (fits()) return;
  let high = Math.ceil(parseFloat(getComputedStyle(node).fontSize)), low = 8;
  while (high - low > 1) {
    const mid = (low + high) >> 1;
    node.style.fontSize = mid + 'px';
    if (fits()) low = mid;
    else high = mid;
  }
  node.style.fontSize = low + 'px';
}
const readouts = new ResizeObserver(entries => entries.forEach(e => fitReadout(e.target)));
document.querySelectorAll('.readout').forEach(el => readouts.observe(el));
function text(node, value) {
  if (node.textContent === value) return;
  node.textContent = value;
  if (node.classList.contains('readout')) fitReadout(node);
}

// One network request, one decode, and at most one newer frame waiting.
// An empty response never clears a valid exposure or extends its deadline.
const context = ui.wide.getContext('2d', {alpha:false});
let cameraTimer, frameExpiry, pathExpiry, cameraGeneration = 0, cursor = -1, shown = -1;
let queued = null, drawing = false, drawn = 0, lastDraw = 0, maxGap = 0, gaps = 0;
const times = [];
function meter(now) {
  while (times.length && now - times[0] > 1500) times.shift();
  const fps = times.length >= 2 ? (times.length - 1) * 1000 / Math.max(1, now - times[0]) : 0;
  text(ui.wideFps, fps.toFixed(1) + ' FPS');
  text(ui.wideCount, drawn.toLocaleString('ko-KR') + '장');
  text(ui.yolopVideo, '광각 표시 ' + ui.wideFps.textContent + ' · 누적 ' + drawn +
    '프레임 · 최대 간격 ' + Math.round(maxGap) + ' ms · 100 ms 이상 ' + gaps + '회');
}
// Use the exact coordinates supplied with this JPEG. A dashed centre
// keeps both paths distinguishable even for a subpixel correction.
function paintPaths(paths) {
  ui.commaKey.hidden = !paths?.comma?.length;
  ui.yolopKey.hidden = ui.commaKey.hidden || !paths?.yolop?.length;
  if (ui.commaKey.hidden) return;
  context.save();
  context.lineJoin = 'round';
  const scale = ui.wide.width / 640;
  function stroke(runs, color, width, dash) {
    context.beginPath();
    for (const points of runs) {
      context.moveTo(...points[0]);
      for (let i = 1; i < points.length; ++i) context.lineTo(...points[i]);
    }
    context.lineWidth = width * scale;
    context.strokeStyle = color;
    context.setLineDash(dash.map(length => length * scale));
    context.stroke();
  }
  stroke(paths.comma, '#002432df', 8, []);
  stroke(paths.comma, '#48d7ff', 5.5, []);
  if (!ui.yolopKey.hidden) {
    stroke(paths.yolop, '#562604', 5.5, [9, 6]);
    stroke(paths.yolop, '#ffa438', 3.8, [9, 6]);
  }
  context.restore();
}
function hidePicture() {
  clearTimeout(frameExpiry);
  clearTimeout(pathExpiry);
  ui.wide.hidden = true;
  context.clearRect(0, 0, ui.wide.width, ui.wide.height);
  paintPaths(null);
  delete ui.wide.dataset.source;
  delete ui.wide.dataset.frame;
  ui.wide.previousElementSibling.hidden = false;
  text(ui.wideConfidence, '');
  times.length = 0;
  cursor = -1;
  meter(performance.now());
}
function stopCamera() {
  ++cameraGeneration;
  clearTimeout(cameraTimer);
  queued = null;
  lastDraw = 0;
  hidePicture();
}
async function drawCamera() {
  if (drawing) return;
  drawing = true;
  let caughtUp = false;
  try {
    while (queued) {
      const {frame, deadline, pathDeadline, generation} = queued;
      queued = null;
      const next = new Image();
      next.src = 'data:image/jpeg;base64,' + frame.jpeg;
      try { await next.decode(); } catch { continue; }
      await new Promise(requestAnimationFrame);
      const now = performance.now();
      if (generation !== cameraGeneration || document.hidden || window.frameElement?.hidden ||
          now + 17 >= deadline || frame.capture_ms === shown) continue;
      // The first paint of a WebView may take several camera periods. Skip
      // the backlog once, without starving a consistently slow display.
      if (!caughtUp && queued && queued.frame.capture_ms - frame.capture_ms >= 100) {
        caughtUp = true;
        continue;
      }
      caughtUp = false;
      if (ui.wide.width !== next.naturalWidth || ui.wide.height !== next.naturalHeight) {
        ui.wide.width = next.naturalWidth;
        ui.wide.height = next.naturalHeight;
      }
      clearTimeout(pathExpiry);
      context.drawImage(next, 0, 0);
      // A native camera frame can only carry the comma line. Its model
      // expires sooner than the JPEG, even if all subsequent requests stall.
      const turn = frame.source === 'turn';
      const paths = turn ? frame.paths : {comma:frame.paths?.comma};
      paintPaths(now + 17 < pathDeadline ? paths : null);
      if (!turn && !ui.commaKey.hidden) {
        pathExpiry = setTimeout(() => {
          if (generation !== cameraGeneration || shown !== frame.capture_ms || ui.wide.hidden) return;
          context.drawImage(next, 0, 0);
          paintPaths(null);
        }, Math.max(0, pathDeadline - performance.now()));
      }
      shown = frame.capture_ms;
      ui.wide.hidden = false;
      ui.wide.dataset.source = frame.source;
      ui.wide.dataset.frame = frame.frame_id;
      ui.wide.previousElementSibling.hidden = true;
      const score = frame.source === 'turn' ? frame.confidence : null;
      text(ui.wideConfidence, Number.isFinite(score) ? '경로 일치도 ' + Math.round(score * 100) + '%' : '');
      clearTimeout(frameExpiry);
      frameExpiry = setTimeout(hidePicture, Math.max(0, deadline - performance.now()));
      if (lastDraw) {
        maxGap = Math.max(maxGap, now - lastDraw);
        if (now - lastDraw >= 100) ++gaps;
      }
      lastDraw = now;
      times.push(now);
      ++drawn;
      meter(now);
    }
  } finally {
    drawing = false;
  }
}
async function pollCamera() {
  if (document.hidden || window.frameElement?.hidden) return;
  const generation = cameraGeneration;
  const start = performance.now();
  let delay = 45;
  try {
    // The server waits about 110 ms at most. Leave enough of the displayed
    // exposure's lifetime to retry a stuck request before the screen expires.
    const timeout = ui.wide.dataset.source === 'turn' ? 145 : 225;
    const frame = await request(cursor < 0 ? 'api/wide' : 'api/wide/' + cursor, {}, timeout);
    if (generation !== cameraGeneration || document.hidden || window.frameElement?.hidden) return;
    if (frame.unchanged) {
      delay = 5;
      meter(performance.now());
      return;
    }
    // A turn picture expires before the raw mailbox. Never step back to an
    // older exposure there. A restarted camera clock can recover after 500 ms.
    if (!frame.jpeg || !Number.isFinite(frame.valid_ms) || frame.valid_ms <= 0 ||
        !Number.isSafeInteger(frame.capture_ms) || frame.capture_ms <= cursor || frame.capture_ms === shown ||
        (frame.capture_ms < shown && performance.now() - lastDraw < 500) ||
        !Number.isSafeInteger(frame.frame_id) || !['camera','turn'].includes(frame.source)) return;
    const wait = Math.max(0, Math.min(120, frame.wait_ms || 0, performance.now() - start));
    const deadline = start + wait + Math.min(frame.valid_ms, frame.source === 'turn' ? 200 : 500);
    if (deadline <= performance.now()) return;
    cursor = frame.capture_ms;
    const pathDeadline = frame.source === 'turn' ? deadline :
      start + wait + Math.min(200, frame.path_valid_ms || 0);
    queued = {frame, deadline, pathDeadline, generation};
    drawCamera();
    delay = 0;
  } catch {
    // The last successfully drawn frame has its own expiry timer.
    if (!ui.wide.hidden) delay = 5;
  } finally {
    if (generation === cameraGeneration && !document.hidden && !window.frameElement?.hidden) {
      cameraTimer = setTimeout(pollCamera, delay);
    }
  }
}

let expiry;
function clearApplication() {
  ui.steeringBadge.hidden = true;
  ui.application.dataset.applied = 'false';
  text(ui.application, '보조 계획 반영 없음');
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopCamera();
    clearApplication();
  } else pollCamera();
});
window.addEventListener('pagehide', () => { stopCamera(); clearApplication(); });

function render(s, transit = 0) {
  const live = s?.connected === true;
  const connection = !s ? '젯슨 연결 대기' : live ? '콤마 연결됨' : '콤마 연결 대기';
  text(ui.yolopConnection, connection);
  ui.yolopConnection.dataset.live = String(live);
  const hold = live && s.hold !== 'comma_disconnected' ? s.hold : null;
  const result = live && !['source_expired','drive_priority','gpu_budget','comma_disconnected','waiting_model','waiting_turn'].includes(s.hold) ? s.result : null;
  const reason = live && s.settings?.turn_enabled === false ? '회전 분석 꺼짐' :
    reasons[hold] || (hold ? '입력 확인 필요' : '회전 분석 대기');
  const guide = result?.guide;
  const direction = {left:'좌회전',right:'우회전'}[result?.turn] || '회전 방향 대기';
  const context = result?.context;
  const evaluation = Array.isArray(context) && context.some(Boolean) && ['left','right'].includes(result?.turn);
  const reviewing = evaluation && !hold && !s.settings_pending;
  text(ui.recognition, !result ? reason : hold === 'lane_change' ? '차선 변경' :
       evaluation ? direction + ' 확인 중' : direction);
  ui.events.hidden = ui.timing.hidden = !result;
  ui.events.dataset.alert = 'false';
  text(ui.events, guide ? guides[guide.mode] + ' 후보' : (reasons[result?.guide_reason] || '기본 경로 유지'));
  text(ui.timing, result ? '모델 프레임 ' + result.model_frame_id + ' · 처리 ' + ms(result.processing_ms) : '');

  // A guide or an outgoing request does not confirm application by the comma planner.
  const receipt = result && !evaluation && !hold && !s.settings_pending && s.control_requested === true ? s.application : null;
  const remaining = receipt?.valid_ms - transit;
  const applied = receipt?.stage === 'lateralPlan' && receipt.lateral_applied === true &&
      receipt.longitudinal_applied === false && !receipt.hold && receipt.mode === guide?.mode &&
      Number.isInteger(result.sequence) && receipt.candidate_sequence === result.sequence &&
      ['left','right'].includes(result.turn) && s.settings?.control_enabled === true &&
      s.settings.turn_enabled === true && Number.isFinite(remaining) && remaining > 0 && !document.hidden;
  text(ui.state, !result ? (live ? '콤마 경로 유지' : '입력 대기') : hold ? reason : (reasons[receipt?.hold] || '감시 중'));
  text(ui.application, applied ? guides[receipt.mode] + ' 계획 반영' :
       !s ? '적용 확인 대기' : reviewing ? '보정값 비교 중 · 조향 미적용' :
       result && s.control_requested && !receipt ? '적용 응답 대기' : '보조 계획 반영 없음');
  ui.application.dataset.applied = String(applied);
  clearTimeout(expiry);
  ui.steeringBadge.hidden = !applied;
  if (applied) {
    ui.steeringBadge.dataset.turn = result.turn;
    ui.steeringBadge.setAttribute('aria-label', direction + ' 조향보정중');
    expiry = setTimeout(clearApplication, remaining);
  }

  text(ui.yolopReason, connection + ' · ' + (result && !hold ? '인식 중' : reason));
  text(ui.yolopProcessing, live ? '통신 왕복 ' + ms(s.roundtrip_ms) + ' · 영상 처리 ' + ms(result?.processing_ms) : '');
  const source = live && s.source;
  const stats = [];
  if (evaluation) stats.push('비교 조건 · ' + ['회전 안내 없음','가속페달 입력','7.2km/h 미만']
    .filter((_, i) => context[i]).join(' · '));
  const alignment = s?.alignment;
  if (alignment) {
    stats.push((alignment.approved ? '광각 보정 승인' : '광각 보정 확인 필요') + ' · ' +
      (alignment.ready ? '투영 검증 완료' : (reasons[alignment.reason] || '투영 확인 대기')));
    if (result && Number.isFinite(alignment.matches)) {
      stats.push('광각 움직임 일치 ' + alignment.matches + '점 · 검증 ' + alignment.checks + '회');
    }
  }
  if (result?.always_lateral) stats.push('상시 조향 중 · 주행보조 꺼짐');
  const c = live && s.comparison;
  if (c?.kind === 'comparison') {
    const unit = (x, suffix, n=1) => Number.isFinite(x) ? x.toFixed(n) + suffix : '—';
    const a = c.longitudinal || {};
    const lead = c.lead || {};
    const state = {none:'감지 없음',on_path:'내 경로 일치',outside_or_opposing:'경로 밖 또는 반대 방향',
      invalid:'정보 오류',unverified:'일치 미확인',unavailable:'동기화 대기'};
    stats.push('비교 계산 · 실제 명령 아님 · 프레임 ' + c.model_frame_id + ' · ' + unit(c.speed_kph,'km/h'));
    stats.push('핸들각(좌회전 +) · 실측 ' + unit(c.wheel_deg,'°') +
      ' · 모델 환산 ' + unit(c.native_deg,'°') + ' · 비교 ' + unit(c.comparison_deg,'°'));
    if (Number.isFinite(c.control_deg)) {
      stats.push('콤마 제어 목표 환산 ' + unit(c.control_deg,'°') + ' · 핸들 각속도 ' +
        unit(c.steering_rate_dps,'°/s') + ' · 조향 지연 ' + unit(c.lateral_delay_s*1000 || null,'ms',0));
    }
    const support = {supported:'유도선과 조향 추세 일치', unsupported:'조향 추세 불일치로 기본 모델 유지',
      unavailable:'조향 추세 확인 대기'};
    if (support[c.trend_support]) stats.push(support[c.trend_support]);
    if (c.driver) stats.push('운전자 입력 감지 · 실측에 반영됨');
    stats.push('곡률 · 실측 추정 ' + unit(c.sensed_k,'/m',4) + ' · 비교 ' + unit(c.comparison_k,'/m',4) +
      ' · ' + (guides[c.guide] || '기본 모델'));
    const front = lead.front || lead;
    stats.push('앞차 · ' + (state[lead.state] || '확인 대기') +
      (Number.isFinite(front.distance_m) ? ' · ' + unit(front.distance_m,'m') + ' · 상대속도 ' +
      unit(front.relative_mps,'m/s') : ''));
    if (front.basis === 'selection_only') stats.push('계획에 쓰인 앞차 측정값 확인 대기');
    if (Number.isFinite(a.estimated_gap_1s_m)) {
      stats.push('1초 후 예상 간격 ' + unit(a.estimated_gap_1s_m,'m',2) +
        ' · 두 예측의 차이 ' + unit(a.gap_spread_1s_m,'m',2));
    }
    stats.push('가속도 · 실측 ' + unit(c.measured_accel_mps2,'m/s²',2) + ' · 계획 ' + unit(a.native_mps2,'m/s²',2) +
      ' · ' + (Number.isFinite(a.comparison_mps2) ? '비교 ' + unit(a.comparison_mps2,'m/s²',2) : '계산 보류'));
    if (c.long_active) {
      stats.push('콤마 가속도 요청 ' + unit(c.control_accel_mps2,'m/s²',2) + ' · 차량 출력 신호 ' +
        unit(c.output_accel_mps2,'m/s²',2));
    } else stats.push('가감속 권한 꺼짐');
    if (c.vehicle_hold || !c.sensor_times_ok) stats.push('차량 개입 또는 신호 불일치');
  }
  if (s?.comparison_counts?.errors || s?.comparison_counts?.dropped) {
    stats.push('비교 누락 ' + s.comparison_counts.dropped + '건 · 계산 오류 ' + s.comparison_counts.errors + '건');
  }
  const rec = s?.recording;
  if (rec) {
    const state = {ready:'저장 준비됨',starting:'준비 중',space:'여유 공간 부족',quota:'보관 한도 도달',unavailable:'저장 불가'};
    stats.push('젯슨 회전 기록 · ' + (state[rec.status] || '상태 확인 중') +
      ' · 이번 실행 ' + rec.frames + '프레임 · 보관 ' + (rec.bytes / 1048576).toFixed(1) + 'MiB');
    if (rec.dropped || rec.errors) stats.push('기록 누락 ' + rec.dropped + '건 · 저장 오류 ' + rec.errors + '건');
  }
  if (guide && Number.isFinite(guide.width) && Number.isInteger(guide.bands)) {
    stats.push(guides[guide.mode] + ' · 관측 ' + guide.bands + '구간 · 추정 폭 ' + guide.width.toFixed(2) + 'm');
  }
  if (s?.settings) stats.push('교차로 보정 상한 ' + s.settings.max_turn_speed_kph + 'km/h');
  if (source && Number.isFinite(source.pairs)) {
    stats.push('동기화 ' + source.pairs + '건 · 수락 ' + source.accepted + '건 · 거절 ' + source.rejected + '건');
    const gate = source.priority;
    if (gate) {
      const cause = {pose_unhealthy:'위치 추정 입력 이상',livePose_unhealthy:'위치 추정 수신 불안정',
        cameraOdometry_unhealthy:'카메라 이동 추정 수신 불안정',model_busy:'주행모델 시간 초과',
        model_gap:'주행 프레임 누락',model_stale:'주행모델 응답 지연',takeover:'운전자 인수 경고',
        waiting_model:'정상 입력 대기',modelV2_unhealthy:'주행모델 수신 불안정',
        selfdriveState_unhealthy:'주행보조 상태 수신 불안정',onroadEvents_unhealthy:'경고 정보 수신 불안정',
        native_fault:'콤마 오류 감지',model_invalid:'주행모델 정보 확인 중',
        roadCameraState_unhealthy:'기본 모델 시각 수신 불안정',wideRoadCameraState_unhealthy:'광각 카메라 수신 불안정'};
      const state = gate.ready ? (gate.phase_held ? '촬영 시각 지연으로 이번 영상 생략' : '보조 연산 허용') :
        (cause[gate.reason] || '입력 확인 중') + ' · 복귀 확인 ' + gate.streak + '/' + gate.required;
      stats.push('주행모델 우선 · ' + state);
      stats.push('콤마 보류 ' + gate.held + '건 · 젯슨 연산 생략 ' + (s.gpu_skipped || 0) + '건');
      if (gate.phase_skips) stats.push('콤마 보류 중 촬영 시각 지연 ' + gate.phase_skips + '건');
      if (gate.epoch && gate.last_pause) {
        stats.push('보조 중단 ' + gate.epoch + '회 · 최근 사유 ' + (cause[gate.last_pause] || '입력 이상'));
      }
    }
    const timing = source.model_timing;
    if (timing?.samples) {
      stats.push(timing.model + ' 연산 · 중앙값 ' + ms(timing.median_ms) + ' · P95 ' + ms(timing.p95_ms));
      stats.push('주행모델 50ms 이상 · 최근 ' + timing.samples + '건 중 ' + timing.overrun + '건');
      if (timing.publications) stats.push('촬영 종료부터 주행모델 발행 시각까지 · P95 ' +
        ms(timing.publication_p95_ms) + ' · 50ms 이상 ' + timing.publication_overrun + '/' + timing.publications + '건');
    }
    if (result && Number.isFinite(source.accepted_age_ms)) {
      stats.push('촬영부터 콤마의 최근 결과 수락까지 ' + ms(source.accepted_age_ms));
    }
    const plan = source.plan_timing;
    if (plan?.samples) {
      stats.push('횡방향 계획 발행 전 같은 프레임 수락 · ' + plan.accepted_by_publication + '/' + plan.samples + '건');
    }
  }
  if (live && s.profile) {
    const stages = {wide_segmentation:'광각 마스크', wide_projection:'광각 투영', turn_guide:'회전 경로'};
    for (const [key, label] of Object.entries(stages)) {
      const stage = s.profile[key];
      if (stage) stats.push(label + ' · 중앙값 ' + ms(stage.p50_ms) + ' · P95 ' + ms(stage.p95_ms));
    }
  }
  if (!live && s?.error) stats.push('통신 오류 · ' + s.error);
  if (s?.settings_error) stats.push('설정 오류 · ' + s.settings_error);
  text(ui.yolopStats, stats.join('\n'));
  text(ui.yolopData, s ? JSON.stringify({
    version:s.version, relay_version:s.relay_version, wide_preview:s.wide_preview, hold:s.hold, source:s.source, recording:s.recording,
    comparison:live ? s.comparison : undefined, comparison_counts:s.comparison_counts,
    prefetched_frames:s.prefetched_frames, profile:s.profile, settings:s.settings, alignment:s.alignment,
    settings_pending:s.settings_pending, error:s.error, settings_error:s.settings_error
  }, null, 2) : '젯슨에서 상태를 받지 못했습니다.');
  syncSettings(s);
}

let edited = false, saving = false, submitted = null, saveError = '', saved = false;
fields.addEventListener('change', () => {
  edited = true;
  submitted = null;
  saved = false;
  saveError = '';
  text(ui.yolopSettingsMessage, '변경한 설정을 저장해 주세요.');
});
function syncSettings(s) {
  if (saving) return;
  fields.disabled = !s?.settings;
  const message = ui.yolopSettingsMessage;
  message.dataset.error = String(Boolean(saveError || s?.settings_error));
  if (!s?.settings) return text(message, '젯슨 설정 확인 대기');
  const values = (s.settings_pending && s.desired_settings) || s.settings;
  const confirmed = submitted && Object.keys(submitted).every(key => s.settings[key] === submitted[key]);
  if (confirmed && !s.settings_pending && s.connected) {
    saved = true;
    submitted = null;
  }
  if (!edited && (!submitted || confirmed || s.settings_pending)) {
    for (const key of toggles) ui[key].checked = values[key];
  }
  text(message, saveError || s.settings_error || (edited ? '변경한 설정을 저장해 주세요.' :
    s.settings_pending || submitted ? '설정 적용 대기 · 콤마 응답을 기다립니다.' :
    saved ? '설정 적용 완료' : '설정을 저장하면 콤마 응답 후 두 기기에 적용됩니다.'));
}

async function request(path, options, timeout) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    const response = await fetch(path, {...options, cache:'no-store', signal:controller.signal});
    if (response.status === 403) throw Error('인증이 만료됐습니다. 뷰어를 다시 연결해 주세요.');
    const data = await response.json();
    if (!response.ok) throw Error(data.error || '젯슨 응답 오류');
    return data;
  } finally {
    clearTimeout(timer);
  }
}

ui.yolopSave.addEventListener('click', async () => {
  if (saving || fields.disabled) return;
  saving = fields.disabled = true;
  const changes = {};
  for (const key of toggles) changes[key] = ui[key].checked;
  text(ui.yolopSettingsMessage, '저장 중…');
  try {
    await request('api/settings', {
      method:'POST', headers:{'Content-Type':'application/json','X-Yolop-Token':token},
      body:JSON.stringify(changes)
    }, 5000);
    edited = false;
    submitted = changes;
    saveError = '';
    text(ui.yolopSettingsMessage, '설정 적용 대기');
  } catch (error) {
    saveError = error.message;
    text(ui.yolopSettingsMessage, saveError);
  } finally {
    saving = fields.disabled = false;
  }
});

async function poll(after = null) {
  if (window.frameElement?.hidden) return;
  const start = performance.now();
  let next = null;
  try {
    const s = await request(after === null ? 'api/status' : 'api/status/' + after, {}, 1200);
    render(s, Math.max(0, performance.now() - start - (s.wait_ms || 0)));
    next = s.application?.candidate_sequence || 0;
  } catch {
    render(null);
  } finally {
    setTimeout(() => poll(next), next === null ? 250 : 0);
  }
}
poll();
pollCamera();

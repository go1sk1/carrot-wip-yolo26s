(() => {
  'use strict';
  const bar = document.createElement('section');
  bar.className = 'n16c-bar';
  bar.dataset.phase = 'waiting';
  bar.setAttribute('role', 'status');
  bar.setAttribute('aria-live', 'polite');
  const dot = document.createElement('span');
  dot.className = 'n16c-dot';
  dot.setAttribute('aria-hidden', 'true');
  const text = document.createElement('div');
  const title = document.createElement('strong');
  title.className = 'n16c-title';
  title.textContent = 'YOLO26s 연결 확인 중';
  const detail = document.createElement('span');
  detail.className = 'n16c-detail';
  const side = document.createElement('span');
  side.className = 'n16c-side';
  text.append(title, detail);
  bar.append(dot, text, side);
  const target = document.querySelector('main') || document.body;
  const header = target.querySelector('header');
  if (header) header.insertAdjacentElement('afterend', bar);
  else target.prepend(bar);
  let lastGood = 0, count = null, at = 0, fps = null;
  const number = value => typeof value === 'number' && Number.isFinite(value);
  let disks = {};
  function decorateHardware() {
    for (const [id, disk] of Object.entries(disks)) {
      const node = document.getElementById(id);
      if (!node || !disk) continue;
      const base = node.textContent.replace(/ · 저장 [^·]*/g, ' ');
      const at = base.indexOf('°C');
      if (at < 0) continue;
      const label = number(disk.disk_total_bytes) && number(disk.disk_used_bytes)
        ? (disk.disk_used_bytes/1e9).toFixed(1)+'/'+(disk.disk_total_bytes/1e9).toFixed(1)+' GB'
        : '-- GB';
      const text = base.slice(0,at+2)+' · 저장 '+label+base.slice(at+2);
      if (text !== node.textContent) node.textContent = text;
    }
  }
  for (const id of ['hardware','commaHardware']) {
    const node = document.getElementById(id);
    if (node) new MutationObserver(decorateHardware).observe(node, {childList:true,subtree:true,characterData:true});
  }
  const lateral = document.getElementById('appliedLateral');
  if (lateral) {
    const decorate = () => {
      const text = '조향: N16 기본 판단';
      if (lateral.textContent !== text) lateral.textContent = text;
    };
    new MutationObserver(decorate).observe(lateral, {childList:true,subtree:true,characterData:true});
    decorate();
  }
  function render(value) {
    disks = {hardware:value.jetson_disk, commaHardware:value.hardware};
    decorateHardware();
    const now = performance.now();
    if (number(value.processed) && number(count) && now - at >= 1000) {
      fps = Math.max(0, (value.processed-count)*1000/(now-at));
      count = value.processed;
      at = now;
    } else if (count === null) {
      count = value.processed;
      at = now;
    }
    bar.dataset.phase = value.phase;
    title.textContent = value.label;
    const tracks = Array.isArray(value.tracks) ? value.tracks : [];
    const entering = tracks.filter(t => ['approach','entering','confirmed'].includes(t.state));
    side.textContent = [...new Set(entering.map(t => t.side))].map(s => s === 'left' ? '← 왼쪽 차량' : '오른쪽 차량 →').join(' · ');
    const parts = [value.video_connected ? '콤마 연결' : '콤마 연결 대기'];
    if (value.phase === 'running' || entering.length) {
      if (number(fps)) parts.push(fps.toFixed(1)+'회/초');
      if (number(value.elapsed_ms)) parts.push('감지 처리 '+value.elapsed_ms.toFixed(1)+'ms');
    }
    if (value.control_applied) {
      const a = value.application.afterAcceleration;
      parts.push('끼어들기 감지 ✓ → 감속 적용 ✓');
      parts.push(number(a) ? '적용 목표 '+a.toFixed(2)+'m/s²' : '감속 목표 적용');
    } else if (value.acceleration_trim) parts.push('가속 억제');
    else if (entering.length) {
      parts.push(value.application.long_active ? '끼어들기 감지 → 감속 판단 중' : '크루즈 해제 · 감지·표시 유지');
    }
    const recent = (value.recent_events || []).filter(e => e.kind === 'braking').slice(-1)[0];
    if (recent && !value.control_applied) parts.push('직전 기록: 끼어들기 감지 → 감속 적용');
    if (value.phase === 'hold') parts.push(value.reason || '주행 입력 확인 중');
    detail.textContent = parts.join(' · ');
    lastGood = now;
  }
  async function poll() {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 800);
    try {
      const response = await fetch('/api/n16-cutin/status', {cache:'no-store', signal:controller.signal});
      if (!response.ok) throw Error('status');
      render(await response.json());
    } catch {
      if (performance.now()-lastGood > 1000) {
        bar.dataset.phase = 'stopped';
        title.textContent = 'YOLO26s 상태 확인 대기';
        detail.textContent = '새 상태를 받으면 자동으로 갱신합니다';
        side.textContent = '';
      }
    } finally {
      clearTimeout(timer);
      setTimeout(poll, 250);
    }
  }
  poll();
})();

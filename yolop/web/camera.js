'use strict';

// This module owns the display copy only. Nothing here opens a camera or
// authorizes a model, a plan or a control request.
function wideCamera(ui, text, request) {
  const context = ui.wide.getContext('2d', {alpha:false});
  const flights = new Set(), times = [];
  let cameraTimer, frameExpiry, pathExpiry, pairTimer;
  let generation = 0, cursor = -1, shown = -1, drawing = false;
  let current = null, queued = null, plain = null, deferred = null;
  let drawn = 0, lastDraw = 0, maxGap = 0, gaps = 0, missing = 0, blanks = 0, retries = 0;
  let shortRuns = 0, stable = 0, late = 0;
  const visible = () => !document.hidden && !window.frameElement?.hidden;
  const fresh = item => item && item.generation === generation && visible() &&
      performance.now() + 17 < item.deadline;

  function meter(now) {
    while (times.length && now - times[0] > 1500) times.shift();
    const fps = times.length >= 2 ? (times.length - 1) * 1000 / Math.max(1, now - times[0]) : 0;
    text(ui.wideFps, fps.toFixed(1) + ' FPS');
    text(ui.wideCount, drawn.toLocaleString('ko-KR') + '장');
    text(ui.yolopVideo, '광각 표시 ' + ui.wideFps.textContent + ' · 누적 ' + drawn +
      '프레임 · 최대 간격 ' + Math.round(maxGap) + ' ms · 100 ms 이상 ' + gaps + '회' +
      '\n콤마 선 없이 표시 ' + missing + '장 · 경로 지연으로 생략 ' + late + '장' +
      '\n영상 만료 ' + blanks + '회 · 지연 재요청 ' + retries + '회');
  }

  // Use the exact coordinates supplied with this JPEG. A dashed centre
  // keeps both paths distinguishable even for a subpixel correction.
  function paintPaths(paths) {
    const noComma = !paths?.comma?.length, noProposal = noComma || !paths?.yolop?.length;
    if (ui.commaKey.hidden !== noComma) ui.commaKey.hidden = noComma;
    if (ui.yolopKey.hidden !== noProposal) ui.yolopKey.hidden = noProposal;
    if (noComma) return;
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

  function cancelTimers() {
    clearTimeout(frameExpiry);
    clearTimeout(pathExpiry);
    clearTimeout(pairTimer);
    plain = deferred = null;
  }

  function hidePicture() {
    cancelTimers();
    current = null;
    ui.wide.hidden = true;
    context.clearRect(0, 0, ui.wide.width, ui.wide.height);
    paintPaths(null);
    delete ui.wide.dataset.source;
    delete ui.wide.dataset.frame;
    ui.wide.previousElementSibling.hidden = false;
    text(ui.wideConfidence, '');
    times.length = 0;
    shortRuns = stable = 0;
    cursor = -1;
    meter(performance.now());
  }

  function stop() {
    ++generation;
    clearTimeout(cameraTimer);
    for (const request of flights) request.abort();
    flights.clear();
    queued = null;
    lastDraw = 0;
    hidePicture();
  }

  function expire(item) {
    if (item !== current) return;
    // Strip the road/lane mask by replacing just the pixels with the clean
    // copy. It has the same exposure, so this is never an additional paint
    // in the frame meter. Its original capture deadline remains binding.
    if (present(plain) || present(deferred)) return;
    ++blanks;
    hidePicture();
  }

  function showPaths(item, now) {
    const {frame, pathDeadline} = item;
    const left = pathDeadline - now;
    if (frame.source === 'turn') {
      shortRuns = stable = 0;
      return left > 17 ? frame.paths : null;
    }
    if (!frame.paths?.comma?.length) {
      stable = 0;
      return null;
    }
    // If two lines in a row expired just before the next 20 Hz picture,
    // don't strobe on every refresh. Resume after two consecutive pairs
    // can span a full frame plus one display refresh. No TTL extension.
    if (shortRuns >= 2) {
      stable = left >= 67 ? stable + 1 : 0;
      if (stable < 2) {
        ++late;
        return null;
      }
      shortRuns = stable = 0;
    }
    if (left <= 17) {
      ++late;
      return null;
    }
    return {comma:frame.paths.comma};
  }

  function present(item) {
    if (!fresh(item)) return false;
    const {frame, image, deadline, pathDeadline} = item;
    const now = performance.now();
    cancelTimers();
    current = item;
    if (ui.wide.width !== image.naturalWidth || ui.wide.height !== image.naturalHeight) {
      ui.wide.width = image.naturalWidth;
      ui.wide.height = image.naturalHeight;
    }
    context.drawImage(image, 0, 0);
    const turn = frame.source === 'turn';
    if (!ui.commaKey.hidden) shortRuns = 0;
    paintPaths(showPaths(item, now));
    if (!turn && !ui.commaKey.hidden) {
      pathExpiry = setTimeout(() => {
        if (item !== current) return;
        if (pathDeadline - now < 55) ++shortRuns;
        else shortRuns = 0;
        if (present(deferred)) return;
        context.drawImage(image, 0, 0);
        paintPaths(null);
      }, Math.max(0, pathDeadline - performance.now()));
    }
    shown = frame.capture_ms;
    ui.wide.hidden = false;
    ui.wide.dataset.source = frame.source;
    ui.wide.dataset.frame = frame.frame_id;
    ui.wide.previousElementSibling.hidden = true;
    const score = turn ? frame.confidence : null;
    text(ui.wideConfidence, Number.isFinite(score) ? '경로 일치도 ' + Math.round(score * 100) + '%' : '');
    frameExpiry = setTimeout(() => expire(item), Math.max(0, deadline - performance.now()));
    if (!frame.fallback) {
      if (lastDraw) {
        maxGap = Math.max(maxGap, now - lastDraw);
        if (now - lastDraw >= 100) ++gaps;
      }
      lastDraw = now;
      times.push(now);
      ++drawn;
      if (ui.commaKey.hidden) ++missing;
    }
    meter(now);
    return true;
  }

  async function decode(item) {
    const image = new Image();
    image.src = 'data:image/jpeg;base64,' + item.frame.jpeg;
    let timer;
    try {
      // An unresponsive WebView decoder must not own all subsequent frames.
      const limit = new Promise(resolve => {
        timer = setTimeout(() => resolve(false), Math.min(160, item.deadline - performance.now()));
      });
      if (await Promise.race([image.decode().then(() => true), limit])) item.image = image;
    } catch {
      // A broken JPEG cannot change the current canvas or its timers.
    } finally {
      clearTimeout(timer);
    }
  }

  async function draw() {
    if (drawing) return;
    drawing = true;
    let caughtUp = false;
    try {
      while (queued) {
        const item = queued;
        queued = null;
        await decode(item);
        if (!item.image || !fresh(item)) continue;
        // A ready canvas is composited on the next refresh. Waiting for
        // that refresh before painting can cost the last 16 ms of a pair.
        if (performance.now() - lastDraw < 12) await new Promise(requestAnimationFrame);
        const {frame} = item;
        if (!fresh(item) || frame.capture_ms === shown) continue;
        if (!caughtUp && queued && queued.frame.capture_ms - frame.capture_ms >= 100) {
          caughtUp = true;
          continue;
        }
        caughtUp = false;
        // One isolated missing model need not flash the line off and back on.
        // Keep the complete previous pair for at most one more camera period
        // plus display scheduling, within BOTH original deadlines. A second
        // missing pair immediately shows bare video. Never move an old line.
        if (!deferred && current?.frame.source === 'camera' && frame.source === 'camera' &&
            !ui.commaKey.hidden && !frame.paths?.comma?.length) {
          // Only the incoming JPEG needs a refresh of paint headroom. The
          // current line is already on screen and has its own expiry timer.
          const left = Math.min(current.pathDeadline, item.deadline - 17) - performance.now();
          if (left > 0) {
            deferred = item;
            pairTimer = setTimeout(() => {
              if (deferred === item) {
                deferred = null;
                present(item);
              }
            }, Math.min(70, left));
            continue;
          }
        }
        present(item);
      }
    } finally {
      drawing = false;
    }
  }

  async function preparePlain(item) {
    const target = current;
    if (target?.frame.source !== 'turn' || item.frame.source !== 'camera' ||
        item.frame.capture_ms !== shown || item.frame.frame_id !== target.frame.frame_id || plain) return;
    await decode(item);
    if (item.image && target === current && fresh(item)) plain = item;
  }

  function schedule(delay) {
    clearTimeout(cameraTimer);
    if (visible() && flights.size < 2) cameraTimer = setTimeout(start, delay);
  }

  async function start() {
    if (!visible() || flights.size >= 2) return;
    const controller = new AbortController();
    const epoch = generation, after = cursor, begin = performance.now();
    let delay = 40;
    if (flights.size) ++retries;
    flights.add(controller);
    // Normally there is one request. After two camera periods without a
    // response, let one independent read overtake a blocked Wi-Fi request.
    schedule(current?.frame.source === 'turn' ? 70 : 105);
    try {
      const frame = await request(after < 0 ? 'api/wide' : 'api/wide/' + after, {}, 245, controller);
      if (epoch !== generation || !visible() || controller.signal.aborted) return;
      const now = performance.now();
      if (frame.unchanged) {
        meter(now);
        delay = 5;
        return;
      }
      if (!frame.jpeg || !Number.isFinite(frame.valid_ms) || frame.valid_ms <= 0 ||
          !Number.isSafeInteger(frame.capture_ms) || !Number.isSafeInteger(frame.frame_id) ||
          !['camera','turn'].includes(frame.source)) return;
      const wait = Math.max(0, Math.min(120, frame.wait_ms || 0, now - begin));
      const deadline = begin + wait + Math.min(frame.valid_ms, frame.source === 'turn' ? 200 : 500);
      if (deadline <= now + 17) return;
      const pathDeadline = frame.source === 'turn' ? deadline :
        Math.min(deadline, begin + wait + Math.min(200, frame.path_valid_ms || 0));
      const item = {frame, deadline, pathDeadline, generation};
      if (frame.fallback) {
        preparePlain(item);
        delay = 5;
        return;
      }
      // Neither a delayed response nor an old preview can rewind a live
      // view. Permit a restarted C3X clock after the previous view expires.
      if (frame.capture_ms <= cursor || frame.capture_ms === shown ||
          (frame.capture_ms < shown && now - lastDraw < 500)) return;
      for (const other of flights) {
        if (other === controller) continue;
        flights.delete(other);
        other.abort();
      }
      cursor = frame.capture_ms;
      queued = item;
      draw();
      delay = 0;
    } catch {
      if (current) delay = 5;
    } finally {
      // An overtaken request has already been removed. A timeout frees one
      // slot immediately even when the other request is still waiting.
      if (flights.delete(controller) && epoch === generation) schedule(delay);
    }
  }
  return {start, stop};
}

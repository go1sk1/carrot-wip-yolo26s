"""Serve paired camera feeds and telemetry using the installed Jetson viewer assets."""

from __future__ import annotations

import asyncio
import base64
from contextlib import nullcontext
from contextvars import ContextVar
import importlib
import json
import logging
import os
import shutil
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from .longitudinal import PROFILES
from .snapshot import WIDE_END_PERCENT, WIDE_TOP_PERCENT, camera_size, screen_timing, wide_result
from .display_tracks import (
  DisplayTracker, LeadDetail, PairedLead, PictureTracker, clear_outline, live_notice_review, matched_wide_boxes, measured, project_detail,
  read_notice_model,
  recent_road_boxes, road_estimates,
)
from .viewer_bridge import Bridge, connection_diagnostic, radar_status, settings_editable
from .wire import CD210, HOLD_REASONS, MODEL_NAMES, atomic, dumps, supported, valid_center

RUNTIME = Path('/run/n16-cutin')
NOTICE_MODEL = read_notice_model()
ARCHIVE = Path('/run/carrot-data/sidevision-learning')
ROAD_CPU_DIR = Path('/run/carrot-data/n16-cutin/models/road-cpu-320-fp16-v1')
CLASSES = {2: '승용차', 3: '오토바이', 5: '버스', 7: '트럭'}
STRENGTH_HELP = (
  '약·기본·강 순으로 가속도 감소율은 ' + ' / '.join(f'{PROFILES[i].rate:.1f}' for i in (-1, 0, 1)) + ' m/s³, '
  '최대 감속 목표는 ' + ' / '.join(f'{PROFILES[i].limit:.1f}' for i in (-1, 0, 1)) + ' m/s²입니다. '
  '화면 가장자리에 일부만 보이면 최대 감속 목표를 절반으로 제한합니다.'
)

# Carrot's current catalog spelling is part of its signed-release selection.
# The archived "springbok" entry refers to a different, local installer.
SPRINGBOCK = 'springbock'
SPRINGBOK_SHA = '833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432'
SPRINGBOK_HOST = 'db046c12b59cd8311471adb6fa7a37c81b0b16e1'
SPRINGBOK_BUNDLE_SIZE = 68391875


def springbok_prepared(host=Path('/opt/carrot-jetlink')):
  # Cheap availability check only. The signed updater still re-hashes both
  # source files and probes the engine before the host can become active.
  base = SPRINGBOK_SHA[:16] + '.trt10.3.0.Orin-sm87'
  engines = host / 'cache/engines'
  try:
    meta = json.loads((engines / (base + '.json')).read_bytes())
    return (meta['spec']['sha256'] == SPRINGBOK_SHA and meta['trt_version'] == '10.3.0'
            and meta['device'] == 'Orin-sm87' and meta['fp16'] is True
            and (engines / (base + '.plan')).stat().st_size > 0
            and (host / 'cache/models' / (SPRINGBOK_SHA[:16] + '.onnx')).stat().st_size == meta['spec']['nbytes']
            and (host / 'updates' / (SPRINGBOK_HOST + '.tar.gz')).stat().st_size == SPRINGBOK_BUNDLE_SIZE)
  except (OSError, ValueError, KeyError, TypeError):
    return False


def springbok_loaded(host=Path('/opt/carrot-jetlink')):
  try:
    return ((host / 'current/SOURCE_COMMIT').read_text().strip() == SPRINGBOK_HOST
            and json.loads((host / 'cache/last-loaded.json').read_bytes())['sha256'] == SPRINGBOK_SHA)
  except (OSError, ValueError, KeyError, TypeError):
    return False


INTERNAL = 'comma-internal'
CD210_MODEL = 'CD210 (콤마 내장)'
CD210_NAME = CD210_MODEL + ' + Jetson YOLO26s'
NOO_V8 = 'springbock-noo-v8'
MANUAL_REBOOT = (NOO_V8, SPRINGBOCK, 'scarab', INTERNAL)


def noo_ready(current):
  # Parallax is shared by multiple variants. Only trust the NOO host of
  # this boot, even while another model is queued for the next one.
  from .bootstrap import verified_boot
  from .observe import BOOT_READY, JETLINK, NOO_V8_HOST, NOO_V8_LAB_HOST, NOO_V8_PREVIOUS_HOSTS, NOO_V8_STUDY_HOST
  from .wire import PARALLAX
  link = current.get('jetlink')
  if (current.get('sha256') != PARALLAX or current.get('effective_noo') is not True
      or not isinstance(link, dict) or link.get('fresh') is not True or link.get('state') != 'ready'
      or link.get('severity') == 'error' or type(link.get('active')) is not bool
      or not verified_boot(JETLINK, BOOT_READY, (NOO_V8_HOST, NOO_V8_STUDY_HOST, NOO_V8_LAB_HOST, *NOO_V8_PREVIOUS_HOSTS))):
    return False
  try:
    loaded = json.loads((JETLINK / 'cache/last-loaded.json').read_bytes())
    return isinstance(loaded, dict) and loaded.get('sha256') == PARALLAX
  except (OSError, ValueError):
    return False


def configure_models(bridge):
  # Only the viewer imports this adapter. Keep the installed USB protocol,
  # revision, vehicle checks and guarded Carrot Web save implementation.
  from .observe import NOO_V8_HOST
  from .wire import PARALLAX
  if hasattr(bridge, '_cutin_choices'):
    return
  bridge.MODELS[SPRINGBOCK] = ('Springbock', SPRINGBOK_SHA, SPRINGBOK_HOST)
  bridge.MODELS[NOO_V8] = ('Springbock NOO v8', PARALLAX, NOO_V8_HOST)
  retired = (bridge.SPRINGBOK, SPRINGBOCK, NOO_V8, 'cd210-research')
  bridge.CHOICES = tuple(key for key in bridge.CHOICES if key not in retired) + (SPRINGBOCK, NOO_V8)
  bridge._cutin_choices = bridge.choices
  request, check = bridge.request, bridge._check_library

  def compatible(current):
    choices = bridge._cutin_choices(current)
    available = current.get('_cutin_models', choices)
    allow = current.get('cd210_sha256') == CD210 and (
      current.get('effective') != INTERNAL or current.get('sha256') == CD210)
    return tuple(key for key in choices if key in available and (key != INTERNAL or allow))

  def check_model(response, current, key, expected):
    # Recheck the row from the fresh library on save, even for a direct POST.
    if key not in compatible(current):
      raise ValueError(bridge.INCOMPATIBLE)
    check(response, current, key, expected)
    if key in (INTERNAL, NOO_V8):
      row = next(m for m in response['library']['models'] if isinstance(m, dict) and m.get('id') == key)
      if (key == INTERNAL and row.get('sha256') != CD210) or (key == NOO_V8 and row.get('noo') is not True):
        raise ValueError(bridge.INCOMPATIBLE)

  def current_models():
    # request() validates the nonce, both identities, active hash and pending
    # flag. The private status is always read-only; eligibility is separate.
    current = request()
    current.pop('_cutin_models', None)
    active, selected = current['effective'], current['selected']
    if active == NOO_V8 and not noo_ready(current):
      raise ValueError('젯슨의 NOO v8 실행 상태와 콤마 연결을 확인하세요.')
    if active in MANUAL_REBOOT or selected in MANUAL_REBOOT:
      current.pop('reboot_protocol', None)
    if not bridge.eligible(current) or current.get('reboot_requested') is not False:
      current['eligible'] = False
      return current
    try:
      # Never trust names or arbitrary new identities from the network.
      # Bind the intersection to this reply, never to a process-wide cache.
      response = bridge._exchange(bridge.LIBRARY)
      valid = []
      for key in compatible(current):
        try:
          check_model(response, current, key, selected)
        except ValueError:
          continue
        valid.append(key)
      if active not in valid or selected not in valid:
        raise ValueError(bridge.INCOMPATIBLE)
      current['_cutin_models'] = tuple(valid)
    except (ValueError, OSError):
      current.update(eligible=False, reason='콤마의 모델 목록을 확인하지 못했습니다. 잠시 후 다시 확인하세요.')
    return current

  bridge.choices = compatible
  bridge.request = current_models
  bridge._check_library = check_model


def adapt_selection(value, *, project='yolo26s'):
  # Keep the current and pending choices visible even during recovery.
  internal_name = CD210_MODEL if project == 'yolop' else CD210_NAME
  if 'models' in value and SPRINGBOCK not in (value.get('selected'), value.get('effective')) and not springbok_prepared():
    value['models'] = [entry for entry in value['models'] if entry['id'] != SPRINGBOCK]
  for entry in value.get('models', []):
    if entry.get('id') == INTERNAL:
      entry['name'] = internal_name
  for key in ('effective', 'selected'):
    if value.get(key) == INTERNAL:
      value[key + '_name'] = internal_name
  if any(key in MANUAL_REBOOT for key in (value.get('effective'), value.get('selected'))):
    # The archived privileged helper cannot verify this host ID. Preserve
    # next-boot selection, but don't offer an unsupported paired reboot.
    value['reboot_supported'] = False
  return value


def model_markup(markup):
  # Use an inline acknowledgement. Android WebViews may suppress JS dialogs.
  return (
    markup.replace('주행 모델 · YOLO 결합', '주행 모델')
    .replace('<div id="modelInstallProgress" hidden>', """<div id="nooNotice" hidden>
  <p id="nooWarning" class="note">NOO v8은 실험 모델입니다. 조향과 가감속이 달라질 수 있고 도로 주행 성능은 검증되지 않았습니다.</p>
  <label class="option"><input type="checkbox" id="nooAccept" aria-describedby="nooWarning">실험 모델 안내를 확인했습니다.</label>
 </div>
 <div id="modelInstallProgress" hidden>""", 1)
    .replace('const options=JSON.stringify(d.models);',
             'const draft=modelSelect.value,options=JSON.stringify(d.models);', 1)
    .replace('modelSelect.dataset.options=options;', '''modelSelect.dataset.options=options;
  modelSelect.value=d.models.some(m=>m.id===draft)?draft:d.selected;''', 1)
    .replace('modelApply.hidden=!pending||', """const noo=modelSelect.value==='springbock-noo-v8';
 const warn=noo&&d?.selected!==modelSelect.value&&d?.effective!==modelSelect.value;
 $('nooNotice').hidden=!warn;
 if(!warn||!enabled)$('nooAccept').checked=false;
 if(warn&&!$('nooAccept').checked)modelSave.disabled=true;
 modelApply.hidden=!pending||!d.reboot_supported||""", 1)
    .replace("modelSave.addEventListener('click',saveDrivingModel);",
             "$('nooAccept').addEventListener('change',modelControls);\nmodelSave.addEventListener('click',saveDrivingModel);", 1)
    .replace('renderModelPicker(d);\n  const local=',
             'renderModelPicker(d);\n  if(d.n16_cutin && window.n16RenderModel)return window.n16RenderModel(d.n16_cutin);\n  const local=', 1)
    .replace("const rule=installing?", """const rule=pending&&saved&&!d.reboot_supported?
  '시동을 끈 상태에서 콤마와 젯슨을 모두 재부팅하세요. 현재 모델을 다시 저장하면 예약이 취소됩니다.':
  pending&&modelSelect.value===d.effective?'모델 선택 저장을 누르면 변경 예약이 취소됩니다.':
  noo?'내비게이션 경로 입력을 지원합니다. 정차 후 주행보조를 해제하고 저장하세요.':
  ['springbock','scarab','comma-internal'].includes(modelSelect.value)?
  (document.body.classList.contains('yolopSelected')?'YOLOP 설정에서 끼어들기 감속을 조정할 수 있습니다. ':
   'YOLO26s로 끼어들기를 감지합니다. 내비 경로 입력은 지원하지 않습니다. ')+
  '정차·주행보조 해제 후 저장하고 시동을 끈 상태에서 두 기기를 재부팅하세요.':
  pending&&!saved?'선택한 모델을 먼저 저장하세요.':
  installing?""", 1)
  )


CAMERA_OPTION = '''<div id="dualCameraOption">
  <p class="note" id="dualHelp">기본 구성: 광각 YOLO 감지 · 일반 영상은 콤마 차선·경로·앞차 추정 표시</p>
  <div id="dualCameraLegacyControl" hidden>
    <label class="option"><input type="checkbox" role="switch" id="dualCamera" disabled
      aria-describedby="dualHelp dualState"><span>기존 동시 감지 (해제 가능)</span></label>
  </div>
  <p class="note" id="dualState" role="status">콤마 연결 확인 중</p>
</div>'''


def camera_markup(markup):
  marker = '<label class="option"><input type="checkbox" id="trackAutomatic"'
  return markup.replace(marker, CAMERA_OPTION + marker, 1)


def control_markup(markup):
  # Keep the archived telemetry and polling. The checkbox and both former
  # session buttons now represent the same persistent cut-in setting.
  def replace_section(start, end, replacement):
    nonlocal markup
    left = markup.index(start)
    right = markup.index(end, left)
    markup = markup[:left] + replacement + markup[right:]

  replace_section(' const auto=d.automatic||{},autoLabels=', ' const elapsed=Math.max(0,performance.now()-trackReceivedAt);', '')
  replace_section(" $('trackArm').disabled=trackBusy||", " setText('trackBadge',", ' window.n16RenderControl?.(d,linked);\n')
  replace_section(" if(held){\n  $('trackStatus')", '}\nasync function trackStatus()', '')
  replace_section("$('trackArm').addEventListener('click'", 'async function pollTrack(){', '')
  replace_section('<p class="note">콤마 연결은 Offroad에서도 가능합니다.', '</p>',
                  '<p class="note">끼어들기 감속을 꺼도 차량 감지와 접근 표시는 계속됩니다.</p>')
  return (
    markup.replace('id="trackAutomatic" disabled', 'id="trackAutomatic" role="switch" aria-describedby="trackAutoStatus" disabled')
    .replace('자동 연결·시작 설정 확인 중', '끼어들기 감속 설정 확인 중')
    .replace('콤마 연결 및 트랙 보조', '콤마 연결 및 끼어들기 감속')
    .replace('>트랙 보조 시작</button>', '>감속 켜기</button>')
    .replace('>트랙 보조 종료</button>', '>감속 끄기</button>')
    .replace('인식 상세 · 트랙 보조 세션', '인식 상세 · 끼어들기 감속 켜짐')
    .replace('인식 상세 · 트랙 보조 꺼짐', '인식 상세 · 끼어들기 감속 꺼짐')
    .replace('if(strengthSaving||driverTurnSaving)return;', 'if(trackBusy||strengthSaving||driverTurnSaving)return;')
  )


def strength_markup(markup):
  # The preserved editor confirms the same session and saved values before
  # notifying. The live level applies independently of cruise activation.
  return (
    markup.replace('오프로드 또는 P단 정차·주행보조 해제 후 저장할 수 있습니다. 저장한 값은 다음 트랙 보조 시작부터 적용됩니다.',
                   '강도를 선택하고 설정 저장을 누르면 바로 적용됩니다.')
    .replace("inUse?'현재 세션 · '+strengthText(s.session):d.armed?'현재 세션 강도 확인 중':'트랙 보조 대기 · 다음 시작부터 적용'",
             "validStrength(s.session)?'현재 끼어들기 감속 강도 · '+strengthLabels[s.session.cutin+1]:'현재 강도 확인 중'")
    .replace("'콤마 저장값 · '+strengthText(s.saved)", "'콤마 저장값 · '+strengthLabels[s.saved.cutin+1]")
    .replace("pending?'다음 시작 시 적용'", "pending?'적용 확인 중'")
    .replace('현재 세션은 그대로 유지됩니다. 다음 트랙 보조 시작 시 저장값을 사용합니다.', '콤마 적용 상태 확인 중입니다.')
    .replace('strengthSaving=trackBusy=true;', "window.n16Notice?.('');strengthSaving=trackBusy=true;")
    .replace("strengthMessage='콤마 저장 완료';",
             "strengthMessage='강도가 적용되었습니다.';window.n16Notice?.('강도가 적용되었습니다');")
    .replace('b.disabled=Boolean(locked||invalid||', "b.disabled=Boolean(k!=='cutin'||locked||invalid||")
    .replace('entry.disabled=Boolean(locked||invalid);', 'entry.disabled=true;')
    .replace("slider.disabled=Boolean(locked||invalid||!extended||!choice?.entry);", 'slider.disabled=true;')
    .replace("$('sideSave').disabled=$('strengthSave').disabled||!extended;",
             "$('sideSave').disabled=true;window.n16RenderTrackHints?.();")
  )


def cutin_markup(markup):
  # The archived renderer uses this predicate for the live label, warning
  # colour and inactive status. A hold has no observation to reject.
  markup = markup.replace('input.accepted===false', "(input.accepted===false&&input.reason!=='observation_unavailable')")
  # Preserve the two observation timers and the higher priority of braking.
  # Show one approach notice, with the entry distinction on the vehicle itself.
  return (
    markup.replace("detected?'끼어들기 감지':approaching?'끼어들기 접근':''", "(detected||approaching)?'끼어들기 접근':''")
    .replace("text==='끼어들기 감지'?'detection':", '')
    .replace("const kind=text==='끼어들기 접근'?", "const kind=text==='끼어들기 감속'?'braking':text==='끼어들기 접근'?", 1)
    .replace('if(extra.textContent!==secondary)extra.textContent=secondary;',
             "if(extra.textContent!==secondary){extra.textContent=secondary;extra.dataset.kind=secondary==='끼어들기 감속'?'braking':'applied';}", 1)
    .replace("cutinBadge.dataset.kind=detected?'detection':'approach'", "cutinBadge.dataset.kind='approach'")
    .replace('if(badge.textContent!==text)badge.textContent=text;',
             "const boundary=observation?.notice_boundary===true&&!nativeDetection&&!current&&!speed&&"
             "recognitionUntil>now&&lastFrameKey?.startsWith(observation.session+':')&&"
             "overlayRecord.frame.session===observation.session&&"
             "now-overlayRecord.arrived+overlayRecord.age<250&&"
             "(!detected||detectedKey===observation.session+':'+observation.confirmed_s);"
             "const noticeText=boundary&&text==='끼어들기 접근'?'차로 경계 접근':text;"
             "if(badge.textContent!==noticeText)badge.textContent=noticeText;", 1)
    .replace('data-kind="detection" hidden>끼어들기 감지', 'data-kind="approach" hidden>끼어들기 접근')
    .replace('노란색 ‘끼어들기 접근’ → 진입 확인 시 ‘끼어들기 감지’ → 가속도 목표를 낮추면 ‘끼어들기 감속’',
             '‘끼어들기 접근’은 노란색 박스로 표시하고, 진입이 확인되면 박스가 빨간색으로 바뀝니다. 추가 감속을 적용하면 ‘끼어들기 감속’이 표시됩니다.')
    .replace('끼어들기 감지', '끼어들기 접근')
    .replace('<small>가속도 목표를 낮추는 속도</small>', '<small id="cutinStrengthHint">콤마 연결 확인 중</small>', 1)
    .replace('for(const d of f.detections||[]){',
             'for(const d of f.detections||[]){if(window.n16PaintCutinBox?.(boxes,d,f.width))continue;', 1)
  )


def stream_clock_markup(markup):
  """Resample a contradictory clock before showing the latest wide frame."""
  # Keep the preserved viewer's decoder, age accounting and ACK window.
  # A negative estimated transit time used to discard *every* frame until
  # the next 2 s probe. Hold one newest item for a short recheck instead.
  probe = 'clock.observe(value.echo,arrived,value.server_ms);'
  decode = 'const value=unpack(event.data);'
  missing = 'if(value.transfer_ms===null){ack({value});return}'
  deliver = """value.age_ms=Math.max(0,value.age_ms)+value.transfer_ms;
    receive(value,arrived,Boolean(pending));
    if(pending)ack(pending);
    pending={value,arrived,extra:feedback?excess(value,arrived):null};void drain();"""
  if not all(part in markup for part in (probe, decode, missing, deliver, 'function ping(){lastPing=now();')):
    return markup
  return (markup
          .replace(deliver, 'deliver(value,arrived);', 1)
          .replace('function ping(){lastPing=now();',
                   'let recheck=null,probedAt=-Infinity;\n  function deliver(value,arrived){' + deliver +
                   '}\n  function ping(){lastPing=now();', 1)
          .replace(probe, probe + """
      if(recheck){
       const item=recheck;recheck=null;
       const v=item.value, ms=clock.delay(v.sent_ms,arrived);
       // The new delay includes all time spent waiting for the clock.
       if(arrived-item.arrived<100 && v.sent_ms<=value.server_ms && ms!==null &&
          Math.max(0,v.age_ms)+ms<200){
        v.transfer_ms=ms;deliver(v,arrived);
       }else ack(item);
      }""", 1)
          .replace(decode, decode + '\n    if(recheck){ack(recheck);recheck=null}', 1)
          .replace(missing, """if(value.transfer_ms===null){
     if(mode==='road'){ack({value});return}
     if(pending){ack(pending);pending=null}
     recheck={value,arrived};
     if(arrived-probedAt>=100){probedAt=arrived;ping()}
     return;
    }""", 1))


def wide_silence_markup(markup):
  """Check a silent live wide socket without disturbing idle or decoding clients."""
  # Keep the legacy path intact if the preserved preview does not have
  # clock rechecks, the message callback or the expected timer.
  changes = (
    ('function connect(mode,{frame,receive=()=>{},', """const widePeers=new Map();
 function connect(mode,{frame,receive=()=>{},"""),
    ('let recheck=null,probedAt=-Infinity;', """let recheck=null,probedAt=-Infinity;
  // One open wide connection per mode. A recent frame on the other
  // connection or a matching road photo can verify camera progress.
  const paired=mode==='video'||mode==='overlays';
  let frameId=-1, quietId=null, quickClock=-Infinity, probeSoon=false;
  function peerAdvanced(session,id,road=false){
   if(finished||livePackets!==3||!session||liveSession!==session||
      !Number.isSafeInteger(frameId)||frameId<0||!Number.isSafeInteger(id)||id-frameId<3||
      busy||pending||recheck||socket.readyState!==1||socket.bufferedAmount||
      root.document?.hidden||!isCurrent())return;
   const t=now(), silent=t-lastMessage;
   if(silent<130||t-quickClock>4000||(road&&(id-frameId<4||silent<180)))return;
   if(quietAt===null){
    // Road photos may only initiate a check with both wide sockets open.
    // If one has already failed over, allow the other check to complete.
    if(t-lastPing<120||(road&&widePeers.size!==2))return;
    try{ping();quietAt=t;quietId=id}catch{quickClock=-Infinity}
   }else if(quietId!==null&&id-quietId>=2&&silent>=250&&t-quietAt>=120){
    probeSoon=true;finish();
   }
  }
  if(paired)widePeers.set(mode,peerAdvanced);"""),
    ('finished=true;pending=null;clearInterval(timer);socket.close();if(!stopped&&isCurrent())fallback()',
     'finished=true;pending=null;clearInterval(timer);if(widePeers.get(mode)===peerAdvanced)widePeers.delete(mode);socket.close();if(!stopped&&isCurrent())fallback(probeSoon)'),
    ('clock.observe(value.echo,arrived,value.server_ms);', """clock.observe(value.echo,arrived,value.server_ms);
      quickClock=arrived>=value.echo&&arrived-value.echo<=90?arrived:-Infinity;"""),
    ('lastMessage=now(),lastPing=0;', """lastMessage=now(),lastPing=0;
  let livePackets=0, liveSession=null, quietAt=null;"""),
    ('receive(value,arrived,Boolean(pending));', """if(mode!=='road'&&value.fresh===true&&value.age_ms<240&&!root.document?.hidden){
     if(liveSession!==value.frame.session){liveSession=value.frame.session;livePackets=0}
     livePackets=Math.min(3,livePackets+1);
     const previous=frameId;
     frameId=value.frame.source_frame_id;
     if(paired&&livePackets===3&&frameId>previous&&value.age_ms<140){
      // A failed ping on the quiet channel must never tear down its active peer.
      try{widePeers.get(mode==='video'?'overlays':'video')?.(liveSession,frameId)}catch{}
     }
    }else if(mode==='road'&&widePeers.size&&!root.document?.hidden&&value.fresh===true&&value.age_ms<140){
     // If both wide sockets are quiet, a moving road image can still
     // confirm frame progress. Never count a marks-only update as an image.
     const f=value.frame, id=f.source_frame_id;
     if(!f.marks_only&&Number.isSafeInteger(id)&&id===f.road_video?.frame&&
        (f.jpeg_blob||f.road_video?.jpeg)&&(liveSession!==f.session||id>frameId)){
      liveSession=f.session;frameId=id;
      const video=widePeers.get('video'), marks=widePeers.get('overlays');
      try{video?.(f.session,id,true);marks?.(f.session,id,true)}catch{}
     }
    }
    receive(value,arrived,Boolean(pending));"""),
    ('const arrived=now();lastMessage=arrived;', """const arrived=now();lastMessage=arrived;
   // A clock reply or idle status also proves liveness. Do not keep
   // sending extra pings while the camera is stopped.
   if(quietAt!==null&&typeof event.data==='string')livePackets=0;
   quietId=null;quietAt=null;"""),
    ('if(now()-lastMessage>4000){finish();return}', """const silent=now()-lastMessage;
   if(silent>4000){finish();return}
   // Probe only after a run of fresh pictures or results. A busy decoder,
   // a background tab or a single dropped frame is not a lost connection.
   if(root.document?.hidden){livePackets=0;quietAt=null;quietId=null}
   if(livePackets===3&&silent>300&&!busy&&!pending&&!recheck&&socket.readyState===1){
    if(quietAt===null){quietAt=now();ping();return}
    if(silent>=600&&now()-quietAt>=250){finish();return}
   }"""),
    ("""if(socket.readyState===1&&now()-lastPing>=2000)ping();
  },500);""", """if(socket.readyState===1&&now()-lastPing>=2000)ping();
  },mode==='road'?500:250);"""),
  )
  if 'let recheck=null,probedAt=-Infinity;' not in markup or any(markup.count(old) != 1 for old, _ in changes):
    return markup
  for old, new in changes:
    markup = markup.replace(old, new, 1)
  return markup


def read_deadlines(markup):
  """Keep display GETs bounded on WebViews without the static timeout helper."""
  # Resolve the native function on every call. The Android compatibility mode
  # can install and remove its own shim while the page is still open.
  return (markup
          .replace('const UI_VERSION=', """function n16ReadTimeout(ms){
 if(typeof AbortSignal.timeout==='function')return AbortSignal.timeout(ms);
 const c=new AbortController();
 setTimeout(()=>c.abort(),ms);
 return c.signal;
}
const UI_VERSION=""", 1)
          .replace(",{cache:'no-store',signal:AbortSignal.timeout(", ",{cache:'no-store',signal:n16ReadTimeout(")
          .replace("{headers:{'X-Viewer-Display':'1'},cache:'no-store',signal:AbortSignal.timeout(",
                   "{headers:{'X-Viewer-Display':'1'},cache:'no-store',signal:n16ReadTimeout(", 1))


def wide_recovery_markup(markup):
  """Let either wide channel recover independently from HTTP fallback."""
  changes = (
    (' root.SidevisionStream={unpack,connect,transferClock};', """ // After a broken wide socket, continue polling while probing that channel
 // only. Opening a socket or receiving a heartbeat does not prove delivery.
 function resume(mode,{last,recent,fallback,isCurrent,receive,frame}){
  let poller=null,stopped=false,timer,close,delay=500;
  const active=()=>!stopped&&isCurrent();
  function retry(soon){
   if(!active())return;
   // Allow one early probe on a stall confirmed by another stream. A failed
   // probe retains the usual backoff and reuses the active HTTP reader.
   const first=soon===true&&delay===500&&!poller;
   if(!poller){
    const reader=poller={};
    fallback(()=>active()&&reader===poller);
   }
   if(typeof root.WebSocket!=='function')return;
   timer=setTimeout(open,first?80:delay);
   delay=Math.min(8000,delay*2);
  }
  function open(){
   if(!active())return;
   if(poller&&root.document?.hidden){timer=setTimeout(open,1000);return}
   let first=null;
   close=connect(mode,{isCurrent:active,fallback:retry,
    receive(data,arrived,replaced){
     if(poller){
      const f=data.frame,key=last(),prefix=f.session+':';
      if(data.age_ms>=240||!Number.isSafeInteger(f.source_frame_id)||f.source_frame_id<0||
         !f.session||(mode==='video'&&!f.jpeg_blob&&!f.jpeg))return;
      // A response from a previous run can survive a session change.
      // Prefer a recent HTTP result until both sources agree again.
      if(key&&!key.startsWith(prefix)&&recent(arrived))return;
      // The same frame can arrive via HTTP first. Never rewind, even
      // when the request is still decoding as the new socket takes over.
      if(key&&key.startsWith(prefix)){
       const id=Number(key.slice(prefix.length).replace(/^video-/,''));
       if(Number.isSafeInteger(id)&&id>f.source_frame_id)return;
      }
      poller=null;
     }
     if(first===null)first=arrived;
     if(arrived-first>=2000)delay=500;
     receive?.(data,arrived,replaced);
    },
    frame:(value,arrived,live)=>{if(!poller)return frame(value,arrived,live)}
   });
  }
  open();
  return ()=>{stopped=true;clearTimeout(timer);close?.()};
 }
 root.SidevisionStream={unpack,connect,transferClock,resume};"""),
    ("stopVideo=SidevisionStream.connect('video',", "stopVideo=SidevisionStream.resume('video',"),
    ("stopRecognition=SidevisionStream.connect('overlays',", "stopRecognition=SidevisionStream.resume('overlays',"),
    ('fallback:()=>poll(mine)',
     'last:()=>lastFrameKey,recent:t=>lastImageAt!==null&&t-lastImageAt<240,fallback:active=>poll(mine,active)'),
    ('fallback:()=>pollRecognition(mine)',
     'last:()=>recognitionKey,recent:t=>overlayRecord&&t-overlayRecord.arrived+overlayRecord.age<240,'
     'fallback:active=>pollRecognition(mine,active)'),
    ('async function poll(mine){', 'async function poll(mine,active=()=>true){'),
    ('async function pollRecognition(mine){', 'async function pollRecognition(mine,active=()=>true){'),
    ('await draw(data,mine,arrived);', 'await draw(data,mine,arrived,active);'),
    ('await drawRecognition(data,mine,arrived);', 'await drawRecognition(data,mine,arrived,active);'),
    ('if(mine===generation){networkConnected=false;', 'if(mine===generation&&active()){networkConnected=false;'),
  )
  loops = (
    ('if(retry)await new Promise(resolve=>setTimeout(resolve,250));',
     'if(retry&&active())await new Promise(resolve=>setTimeout(resolve,250));'),
    ('while(mine===generation){', 'while(mine===generation&&active()){'),
    ('arrived=performance.now();if(mine!==generation)return;', 'arrived=performance.now();if(mine!==generation||!active())return;'),
  )
  if any(markup.count(key) != 1 for key, _ in changes) or any(markup.count(key) != 2 for key, _ in loops):
    return markup
  for old, new in changes + loops:
    markup = markup.replace(old, new)
  return markup


def wide_presentation_markup(markup):
  """Offer decoded streaming pictures to the display without delaying receipt."""
  call = 'await draw(data,mine,arrived,current)'
  signature = 'async function draw(data,mine,arrived,current=()=>true){'
  begin = ' if(mine!==generation||!current()){image.close?.();return}'
  end = ' if(resume||(recognitionUntil&&now>=recognitionUntil))renderContinuity();'
  if any(markup.count(tag) != 1 for tag in (call, signature, begin, end)):
    return markup
  if not markup.index(signature) < markup.index(begin) < markup.index(end):
    return markup
  markup = (markup.replace(call, 'await draw(data,mine,arrived,current,true)', 1)
            .replace(signature, 'async function draw(data,mine,arrived,current=()=>true,streaming=false){', 1))
  before, body = markup.split(begin)
  draw, after = body.split(end)
  draw = (draw.replace('renderCost(now-start);', 'renderCost(decoded-start+now-paintAt);', 1)
          .replace('Math.round(now-decoded)', 'Math.round(now-paintAt)', 1))
  # A polling reader needs lastFrameKey before its next GET. Keep that
  # path synchronous, including when the WebSocket just closed.
  return (before + begin + """
 const present=()=>{
 const paintAt=performance.now();
""" + begin + draw + end + """
 };
 const live=streaming&&hasImage&&canvas.width===width&&canvas.height===height&&
   $('holdNotice').hidden&&!f.road_video;
 const age=live?data.age_ms+decoded-arrived:Infinity;
 if(!window.n16Wide?.stage?.(f,age,present,()=>image.close?.()))present();""" + after)


def display_markup(markup):
  """Match results to completed image decodes without queuing video or delaying notices."""
  return (read_deadlines(wide_recovery_markup(wide_presentation_markup(markup)))
          .replace('function unpack(buffer){', 'function unpack(buffer,mode){', 1)
          .replace('const value=unpack(event.data);', 'const value=unpack(event.data,mode);', 1)
          .replace('if(jpeg.byteLength)value.frame.jpeg_blob=',
                   'if(jpeg.byteLength&&!root.n16InlineJPEG?.(mode,value.frame,jpeg))value.frame.jpeg_blob=', 1)
          .replace(".map(d=>d.label+' '+Math.round(d.confidence*100)+'%')",
                   ".map(d=>d.label+' '+(d.image_match?'추적':d.estimated?'추정':Math.round(d.confidence*100)+'%'))", 1)
          .replace('function clearDetections(){', 'function clearDetections(keepImage=false){', 1)
          .replace('overlayRecord=null;overlayImages={};', 'overlayRecord=null;overlayImages={};window.n16Wide?.clear(keepImage);', 1)
          .replace('if(recognitionUntil&&now>=recognitionUntil)clearDetections();',
                   'if(recognitionUntil&&now>=recognitionUntil){clearDetections(true);paintOverlays(false)}', 1)
          .replace('overlayRecord={frame:f,arrived,age};',
                   'overlayRecord={frame:f,arrived,age};window.n16Wide?.result(overlayRecord);', 1)
          .replace('window.n16RepaintRoad?.();', '', 1)
          .replace('function paintOverlays(){',
                   'function paintOverlays(repaintRoad=true){if(repaintRoad)window.n16RepaintRoad?.();', 1)
          .replace('if(!overlayRecord||performance.now()>=recognitionUntil||!hasImage)return;',
                   'if(!hasImage)return;', 1)
          .replace('if(lastFrameKey&&!lastFrameKey.startsWith(overlayRecord.frame.session+',
                   'if(overlayRecord&&lastFrameKey&&!lastFrameKey.startsWith(overlayRecord.frame.session+', 1)
          .replace('const f=overlayRecord.frame,w=canvas.width,h=canvas.height;',
                   'const measured=performance.now()<recognitionUntil?overlayRecord:null;'
                   + 'const shown=window.n16Wide?window.n16Wide.select(measured,()=>paintOverlays(false)):measured;'
                   + 'if(!shown){overlay.style.opacity="0";return}const f=shown.frame,w=canvas.width,h=canvas.height;', 1)
          .replace('overlayRecord.age+performance.now()-overlayRecord.arrived<240',
                   'shown.age+performance.now()-shown.arrived<240', 1)
          .replace('if(resized)paintOverlays();',
                   'if(window.n16Wide?.image(f,data.age_ms+performance.now()-arrived)||resized)paintOverlays(false);', 1))


def split_markup(markup):
  """Keep the two video surfaces independent, including the HTTP fallback."""
  return display_markup(wide_silence_markup(stream_clock_markup(markup))
          .replace("new URL('/api/preview-stream?mode='+mode+",
                   "new URL((mode==='road'?'/n16-road/api/preview-stream?mode=video':'/api/preview-stream?mode='+mode)+", 1)
          .replace('id="objectTitle" class="paneTitle">객체인식', 'id="objectTitle" class="paneTitle">광각 · 측면 끼어들기')
          .replace('class="paneTitle">도로 · 차선인식', 'class="paneTitle">일반 · 차량과 차선')
          # Streaming and HTTP use the same crop. Boxes arrive in full JPEG coordinates.
          .replace('function videoWidth(f){',
                   f'function wideTop(h){{return Math.round(h*{WIDE_TOP_PERCENT}/100)}}\n'
                   f'function wideEnd(h){{return Math.round(h*{WIDE_END_PERCENT}/100)}}\n'
                   'function wideRows(h){return Math.max(1,wideEnd(h)-wideTop(h))}\nfunction videoWidth(f){', 1)
          .replace('paneHeight*f.width/f.height', 'paneHeight*f.width/wideRows(f.height)', 1)
          .replace('const width=videoWidth(f),height=Math.max(1,Math.round(f.height*width/f.width));',
                   'const width=videoWidth(f),height=Math.max(1,Math.round(wideRows(f.height)*width/f.width));', 1)
          .replace('ctx.drawImage(image,0,0,width,height);',
                   'ctx.drawImage(image,0,wideTop(image.height),image.width,wideRows(image.height),0,0,width,height);', 1)
          .replace('차선 표시 · 노란색', '실차선 · 노란색 / 가상차선 · 하늘색 점선', 1)
          .replace('boxes.scale(w/f.width,h/f.height);',
                   'boxes.scale(w/f.width,h/wideRows(f.height));boxes.translate(0,-wideTop(f.height));'
                   'let laneMark;if(overlayRecord.age+performance.now()-overlayRecord.arrived<240)laneMark='
                   'window.n16PaintVirtual?.(boxes,f.native_comparison?.virtual_lane,f.width,wideEnd(f.height),wideTop(f.height));', 1)
          .replace('recognitionUntil=arrived+750-age;', 'recognitionUntil=arrived+750-age;'
                   'if(f.native_comparison?.virtual_lane)setTimeout(()=>{if(recognitionKey===key)paintOverlays()},'
                   'Math.max(1,Math.ceil(241-age-performance.now()+arrived)));', 1)
          .replace('for(const d of f.detections||[]){',
                   'if(!window.n16PaintWideDetections?.(boxes,f,wideTop(f.height),wideEnd(f.height),laneMark))'
                   'for(const d of f.detections||[]){if(d.box?.[3]<=wideTop(f.height)||d.box?.[1]>=wideEnd(f.height))continue;', 1)
          .replace('roadCtx.drawImage(image,0,0,width,height);', '')
          .replace('lastFrameKey=key;lastImageAt=', 'window.n16RoadVideo?.(f,(data.age_ms||0)+performance.now()-arrived);lastFrameKey=key;lastImageAt=')
          .replace('sizeCanvas(roadCanvas,width,height);', '')
          .replace('sizeCanvas(roadOverlay,w,h);', '')
          .replace('roadBoxes.clearRect(0,0,w,h);', '')
          .replace('roadCanvas.hidden=false;', '')
          .replace('roadOverlay.hidden=false;', '')
          .replace("roadOverlay.style.opacity='1';", '')
          .replace("roadOverlay.style.opacity='0';", 'window.n16ClearRoadMarks?.();')
          .replace("for(const [name,id] of [['road','showRoad'],['lane','showLane']])if($(id).checked&&overlayImages[name])roadBoxes.drawImage(overlayImages[name],0,0,w,h);", '')
          .replace('paintNativePath(boxes,f,w,h);paintNativePath(roadBoxes,f,w,h);', 'window.n16RepaintRoad?.();')
          .replace("setText('overlayAge',overlayRecord?", "if(!window.n16Road)setText('overlayAge',overlayRecord?")
          .replace('recognitionKey=key;overlayImages=images;', 'window.n16Road?.(f,age+performance.now()-arrived);recognitionKey=key;overlayImages=images;')
          .replace('이전 버전 복구', '저장한 상태 복구')
          .replace('id="rollbackUpdate" type="button" hidden>저장한 상태 복구</button>',
                   'id="rollbackUpdate" type="button" hidden>저장한 상태 복구</button><span id="pairInfo" role="status"></span>')
          .replace("$('rollbackUpdate').hidden=!data.rollback_available;$('rollbackUpdate').disabled=blocked;",
                   "window.n16Checkpoint?.(data,blocked);window.n16RenderUpdate?.(data);")
          .replace("()=>updateAction('rollback')", "()=>window.n16ConfirmRestore?.()"))


UPDATE_NOTICE = """
<dialog id="n16UpdateDialog" aria-labelledby="n16UpdateHeading">
 <h2 id="n16UpdateHeading" tabindex="-1" autofocus>
  <svg aria-hidden="true" viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
   <path d="M13 29a13.5 13.5 0 1 1 6 0M16 22V10m-5 5 5-5 5 5"/>
  </svg>업데이트가 필요합니다
 </h2>
 <table>
  <thead><tr><th scope="col">기기</th><th scope="col">현재 커밋</th><th scope="col">최신 커밋</th></tr></thead>
  <tbody>
   <tr id="n16JetsonRow" hidden><th scope="row">젯슨</th><td></td><td></td></tr>
   <tr id="n16CommaRow" hidden><th scope="row">콤마</th><td></td><td></td></tr>
  </tbody>
 </table>
 <div><button type="button" id="n16Later">나중에</button>
 <button type="button" id="n16Review">업데이트 확인</button></div>
</dialog>
"""


async def notice_park(request):
  # The legacy viewer validates fresh CAN, P, standstill and disengagement
  # against the paired comma. Never wait for it on the video/status path.
  from aiohttp import web
  from tools.sidevision import mobile_manager  # noqa: TID251  Installed viewer's read-only maintenance probe.

  if request.headers.get('X-N16-View') != 'update-notice':
    raise web.HTTPForbidden()
  try:
    parked = True  # User maintenance policy skips vehicle admission.
  except (mobile_manager.UpdateBlocked, OSError, ValueError, TypeError):
    parked = False
  return web.json_response({'parked': parked}, headers={'Cache-Control': 'no-store'})


def settings_markup(markup):
  """Keep power first in settings, independent of the APK title shortcut."""
  sheet = '<div class="sheetContent">'
  top = markup.find(sheet)
  start = markup.find('<section id="deviceActions"')
  reboot = markup.find('<button id="rebootDevice"', start)
  shutdown = markup.find('<button id="shutdownDevice"', start)
  status = markup.find('<p id="deviceStatus"', start)
  end = markup.find('</section>', start)
  if not 0 <= top < start < reboot < shutdown < status < end:
    return markup
  top += len(sheet)
  end += len('</section>')
  panel = markup[start:reboot] + markup[shutdown:status] + markup[reboot:shutdown] + markup[status:end]
  return ((markup[:top] + panel + markup[top:start] + markup[end:])
          .replace('아래 젯슨 재부팅 버튼', '설정 상단의 젯슨 재부팅 버튼')
          .replace("$('management').hidden=!open;", """$('management').hidden=!open;
 if(open)document.querySelector('#management .sheetContent').scrollTop=0;
 """, 1))


def diagnostic_markup(markup):
  """Share one disclosure and keep local file actions separate from sending a report."""
  start = markup.find('<section class="panel" id="recognitionDetails">')
  detail = markup.find('<p id="detail">', start)
  end = markup.find('</section>', start)
  summary = '<summary>인식 대기 원인 · 진단 정보</summary>'
  heading = markup.find(summary)
  text = markup.find('<pre id="diagnosticText">', heading)
  close = markup.find('</pre>', text)
  if 0 <= start < detail < end < heading < text < close:
    # The APK hides the old standalone #recognitionDetails as a duplicate.
    recognition = '<div id="diagnosticRecognition">' + markup[detail:end] + '</div>'
    close += len('</pre>')
    diagnostics = markup[text:close].replace('<pre ', '<pre tabindex="0" aria-label="인식 대기 원인 및 진단 정보" ', 1)
    markup = (markup[:start] + markup[end + len('</section>'):heading]
              + '<summary>인식 상세 · 대기 원인 · 진단 정보</summary>' + recognition + diagnostics
              + markup[heading + len(summary):text] + markup[close:])

  start = markup.find('<button id="refreshDiagnostic"')
  save = markup.find('<button id="saveDiagnostic"', start)
  end = markup.find('</button>', save)
  report = markup.find('<section id="diagnosticSubmission"')
  choice = markup.find('<div id="crChoice">', report)
  if choice == -1:
    choice = markup.find('<button id="submitDiagnostic"', report)
  load = 'async function diagnosticStatus(){'
  success = "lastDiagnostic=d;$('saveDiagnostic').disabled=false;"
  failure = "}catch{$('diagnosticText').textContent='진단 정보 연결 실패. 새로고침해 주세요.'}"
  if not 0 <= start < save < end < report < choice or not all(part in markup for part in (load, success, failure)):
    return markup
  end += len('</button>')
  actions = ('<div id="diagnosticActions">' + markup[start:end] + '</div>'
             '<p id="diagnosticFeedback" class="cr-note" role="status"></p>')
  markup = markup[:start] + markup[end:choice] + actions + markup[choice:]
  # Android exports lastDiagnostic via its existing capture listener. Refresh
  # it even when settings are opened without expanding the diagnostic panel.
  return (markup
    .replace(load, """$('openSettings').addEventListener('click',diagnosticStatus);
async function diagnosticStatus(){
 const refresh=$('refreshDiagnostic'), feedback=$('diagnosticFeedback');
 if(refresh.disabled)return;
 refresh.disabled=true;
 $('saveDiagnostic').disabled=true;
 feedback.textContent='진단 정보 확인 중…';""", 1)
    .replace(success, '', 1)
    .replace(failure, """
  // The inactive observer has no PID or frame counters in the YOLOP project.
  // Keep the complete diagnostic response for the existing export controls.
  if(d.unavailable && document.body.classList.contains('yolopSelected')){
   const lines=['공통 뷰어 진단 · '+UI_VERSION];
   const free=d.recording_storage?.free_bytes, interval=d.periodic_capture?.interval_s;
   if(Number.isFinite(free))lines.push('남은 저장 공간 '+(free/1e9).toFixed(1)+' GB');
   if(Number.isFinite(interval)&&interval>0)lines.push('진단 기록 간격 '+interval+'초');
   if(d.recording_storage?.maintenance_error)lines.push(d.recording_storage.maintenance_error);
   $('diagnosticText').textContent=lines.join('\\n');
  }
  lastDiagnostic=d;
  $('saveDiagnostic').disabled=false;
  feedback.textContent='진단 정보 갱신 · '+new Date().toLocaleTimeString('ko-KR');
 }catch{
  lastDiagnostic=null;
  feedback.textContent=$('diagnosticText').textContent='진단 정보 연결 실패. 새로고침해 주세요.';
 }finally{refresh.disabled=false}""", 1))


def update_markup(markup):
  return (markup
    .replace('</body>', UPDATE_NOTICE + '</body>', 1)
    .replace("signal:AbortSignal.timeout(body?46000:12000)", "signal:n16ReadTimeout(body?46000:12000)", 1)
    # The first response needs the deferred N16 renderer, just like later polls.
    .replace("setInterval(updateStatus,3000);updateStatus();",
             "window.addEventListener('DOMContentLoaded',()=>{setInterval(updateStatus,3000);void updateStatus()},{once:true});", 1)
    .replace("async function updateAction(action){", """async function updateAction(action){
 if(action==='update'&&!confirm('젯슨이 재부팅됩니다\\n업데이트 후 재부팅 중에는 젯슨 영상과 외부 추론이 잠시 중단됩니다. 계속하시겠습니까?'))return;
""", 1)
    .replace("{version:updateVersion}", "{version:updateVersion,reboot_confirmed:true}", 1)
    .replace("$('applyUpdate').textContent=canDefer?'수동 업데이트 · 지금 설치':'정차 후 업데이트';",
             "$('applyUpdate').textContent='지금 업데이트';")
    .replace("$('applyUpdate').disabled=canDefer?(updateBusy||setupBusy||powerBusy()||completionPending):blocked;",
             "$('applyUpdate').disabled=updateBusy||setupBusy||powerBusy();")
    .replace("자동 업데이트 켜짐 · 인터넷 연결 및 정차 상태를 기다립니다.",
             "자동 업데이트 켜짐 · P단 정차와 주행보조 해제를 확인하면 자동 적용합니다.")
  )



def read(name, limit=262144):
  try:
    with (RUNTIME / name).open('rb') as f:
      b = f.read(limit + 1)
    if len(b) > limit:
      return {}
    value = json.loads(b)
    return value if isinstance(value, dict) else {}
  except (OSError, ValueError, TypeError):
    return {}


def fresh(value, limit=1.0):
  stamp = value.get('updated', value.get('received'))
  return type(stamp) in (float, int) and 0 <= time.monotonic() - stamp <= limit


def secondary_allowed(link):
  return fresh(link, 0.3) and link.get('connected') is True and link.get('parked') is True


def road_retry(link):
  """A hint to an already live display only. RoadFeed still requires a connected session."""
  return (link.get('connected') is False and link.get('state') == 'connecting' and link.get('session') is None
          and link.get('error') == 'TimeoutError' and type(link.get('failures')) is int and link['failures'] == 1
          and fresh(link, .1))


def checked_pair(current, video, jpeg, link):
  """Use a calibrated pair only for this viewer paint, after publication."""
  try:
    session = video['session']
    image, road = video['frame'], current['road_view']
    if (not current.get('dual_active') or road.get('mode') != 'dual' or not cpu_link(link, session)
        or current.get('camera') != 'wide' or current.get('session') != session
        or current.get('driving_model') != link['driving_model'] or video.get('driving_model') != link['driving_model']
        or current['received'] != video['received'] or current['frame'] != image['frame'] or road['frame'] != image['frame']
        or current['source_ns'] != image['capture_ns'] or abs(road['capture_ns'] - image['capture_ns']) > 8_000_000
        or not any(d.get('wide_outline') for d in road.get('display', ()))):
      return current
    other = read('road-video.json', 32768)
    photo = other.get('road_video') or {}
    now = time.monotonic()
    if (other.get('session') != session or photo.get('capture_ns') != road['capture_ns'] or photo.get('frame') != image['frame']
        or not all(0 <= now - v['received'] < .14 and 0 <= v['source_age'] < .20 - (now - v['received']) for v in (video, other))):
      return current
    blob = base64.b64decode(photo['jpeg'], validate=True)
    if 0 < len(blob) <= 20480:
      extra = matched_wide_boxes(current, jpeg, blob)
      if extra:
        rows = [d for d in current['display'] if clear_outline(d['box'], extra)]
        return dict(current, display=rows+extra)
  except Exception:
    pass  # An optional picture check must never interrupt either stream.
  return current


def vehicle_label(row):
  return '대형차' if row.get('large_vehicle') and row['kind'] in (5, 7) else CLASSES.get(row['kind'], '차량')


def display_detections(current):
  return current['display'] if 'display' in current else measured(current)


def picture_tracks(tracker, video, observer, link, result, *, wide=None):
  """Additional marks on one specific video JPEG. No observation or control fields."""
  try:
    session, model = video.get('session'), link.get('driving_model')
    dual = link.get('dual_camera')
    vehicle = (link.get('application') or {}).get('vehicle') or {}
    speed = vehicle.get('speed_kph')
    age = vehicle.get('age_ms')
    if not (session and link.get('session') == session and link.get('connected') is True
            and link.get('parked') is False and supported(model) and type(dual) is bool
            and (wide or (dual and link.get('road_stream') is True)) and fresh(video, .24) and fresh(link, .25)
            and observer.get('engine_ready') is True and observer.get('road_turning') is False
            and observer.get('state') in ('observing', 'lane_unavailable', 'n16_recovery', 'n16_gap', 'n16_timing',
                                          'repeated_frame', 'cooldown', 'camera_stale', 'unaligned', 'decode_late')
            and fresh(observer, .24) and observer.get('started_at') is not None
            and vehicle.get('fresh') is True and vehicle.get('gear') in ('drive', 'low', 'sport', 'eco')
            and type(speed) in (float, int) and -.3 <= speed < 250 and type(age) in (float, int) and age >= 0
            and 0 <= age + (time.monotonic()-link['updated'])*1000 + link.get('roundtrip_ms', 0) < 250):
      tracker.clear()
      return None
    if result and (result.get('session', session) != session or result.get('driving_model', model) != model
                   or result.get('native_only') or result.get('late_preview')):
      tracker.clear()
      return None
    if wide:
      image = video['frame']
      size, jpeg = wide
    else:
      image, size = video['road_video'], (384, 240)
      jpeg = base64.b64decode(image['jpeg'], validate=True)
    if not 0 < len(jpeg) <= 20480:
      tracker.clear()
      return None
    identity = session, model, dual, observer['started_at'], size
    data = tracker.update(image, jpeg, size, video['received'], identity, speed <= .3, result)
    if data:
      rows = [dict(d, box=[round(x*s, 2) for x, s in zip(d['box'], size*2, strict=True)], label=vehicle_label(d))
              for d in data['boxes']]
      return dict(data, session=session, camera='wide' if wide else 'road', boxes=rows)
  except Exception:
    # Never interrupt the video, the native overlay or a fresh detection.
    tracker.clear()
  return None


def road_boxes(road, image=None):
  rows = display_detections(road) if image is None else road_estimates(road, image)
  source = {d.get('visual_id'): i for i, d in enumerate(road.get('display', ()))} if image else {}
  boxes = []
  for d in rows:
    box = [round(v * s, 2) for v, s in zip(d['box'], (384, 240, 384, 240), strict=True)]
    if d.get('estimated'):
      boxes.append({'box': box, 'estimated': True, 'age_ms': d['age_ms'], 'age_frames': d['age_frames'],
                    'between': d.get('between', False), 'label': vehicle_label(d)})
      if d.get('between'):
        boxes[-1]['index'] = source.get(d['visual_id'])
    else:
      item = {'box': box, 'label': vehicle_label(d), 'confidence': d['confidence']}
      if d.get('cutin_state') in ('approach', 'entering', 'confirmed'):
        item['cutin_state'] = d['cutin_state']
      if d.get('secondary'):
        item['exact_only'] = True
      boxes.append(item)
  return boxes


def screen_result(observer, session):
  road = observer.get('road_display')
  if (session and isinstance(road, dict) and road.get('session') == session and fresh(road, .240)
      and (road.get('independent') is True or observer.get('state') in ('lane_unavailable', 'n16_recovery'))):
    return road
  return None


def cpu_link(link, session):
  return bool(session and link.get('session') == session and link.get('connected') is True and link.get('road_stream') is True
              and link.get('dual_camera') is True and link.get('parked') is False and supported(link.get('driving_model')) and fresh(link, .25))


def with_cpu(observer, link):
  """Select a newer real exposure for the viewer only. Never modify the observer's result."""
  session = link.get('session')
  if not cpu_link(link, session):
    return observer
  road = read('road-cpu.json') or {}
  if (road.get('session') != session or road.get('driving_model') != link['driving_model']
      or road.get('independent') is not True or not fresh(road, .240)
      or type(road.get('capture_ns')) is not int or type(road.get('frame')) is not int):
    return observer
  current = screen_result(observer, session)
  if current and (current['capture_ns'] >= road['capture_ns'] or current['frame'] >= road['frame']):
    return observer
  return dict(observer, road_display=road)


# A single low-priority CPU slot is shared by both cameras. Never feed this
# crop, its boxes or its timing into the driving observer or an alert.
WIDE_HOLDS = frozenset({'n16_gap', 'n16_recovery', 'lane_unavailable', 'n16_timing', 'unaligned', 'camera_stale', 'decode_late'})


def detect_center_cpu(model, jpeg):
  from .pipeline import CENTER_SIZE, decode_jpeg
  from .detector import center_detections
  return center_detections(model, decode_jpeg(jpeg, CENTER_SIZE))


def detect_wide_cpu(model, jpeg):
  from .pipeline import decode_jpeg
  from .tracking import Box
  image = decode_jpeg(jpeg, (640, 400))
  # Keep the trained horizon band and resolve smaller vehicles in the
  # central three fifths. Never extrapolate across the edge of the crop.
  boxes = []
  for b in model(image[48:240, 128:512]):
    if not (.004 < b.x1 < b.x2 < .996 and .004 < b.y1 < b.y2 < .985):
      continue
    full = Box((128+384*b.x1)/640, (48+192*b.y1)/400, (128+384*b.x2)/640, (48+192*b.y2)/400, b.score, b.cls)
    if full.valid(virtual_wide=True):
      boxes.append(full)
  return boxes


def wide_cpu_result(observer, link, video):
  """Accept a current CPU result only in the viewer's original stream."""
  session = video.get('session')
  if (not cpu_link(link, session) or (observer.get('state') not in WIDE_HOLDS and observer.get('state') != 'observing')
      or observer.get('engine_ready') is not True or not fresh(observer, .2)):
    return None
  frame = video.get('frame') or {}
  if video.get('driving_model') != link['driving_model'] or camera_size(frame, 'wide') != (640, 400):
    return None
  cpu = read('wide-cpu.json')
  index, stamp = cpu.get('frame'), cpu.get('source_ns')
  age, now = cpu.get('source_age'), time.monotonic()
  if ((observer.get('state') == 'observing' and (not cpu.get('compact_center') or observer.get('road_turning') is not False))
      or cpu.get('cpu') is not True or cpu.get('display_only') is not True or cpu.get('camera') != 'wide'
      or cpu.get('session') != session or cpu.get('driving_model') != link['driving_model']
      or not observer.get('started_at') or cpu.get('observer_start') != observer['started_at']
      or not fresh(cpu, .2) or type(age) not in (float, int) or not 0 <= age < .15 or now - cpu['received'] + age >= .2
      or type(index) is not int or type(stamp) is not int or type(frame.get('frame')) is not int or type(frame.get('capture_ns')) is not int
      or not 0 < index <= frame['frame'] or not 0 < stamp <= frame['capture_ns']
      or (index == frame['frame']) != (stamp == frame['capture_ns'])):
    return None
  # Only the picture tracker can see an older exposure. It needs a saved
  # JPEG with that exact ID and timestamp. The renderer checks both again.
  return cpu


def add_center_detections(current, cpu):
  """Supplement this exact picture once. Never edit fused or alert data."""
  if (not cpu or not cpu.get('compact_center') or not current or not current.get('center_skipped')
      or 'center_detections' in current or cpu.get('display_only') is not True or cpu.get('camera') != 'wide'
      or any(current.get(k) is None or current[k] != cpu.get(k)
             for k in ('session', 'driving_model', 'frame', 'source_ns', 'received'))):
    return current
  rows = list(display_detections(current))
  changed = False
  for item in cpu.get('display', ()):
    if (not item.get('native_center') or not item.get('compact_center') or item.get('cutin_state')
        or any(item.get(k) for k in ('secondary', 'estimated', 'image_match', 'road_match'))
        or not .25 <= item.get('confidence', 0.) <= 1.):
      continue
    conflicts = [r for r in rows if not clear_outline(item['box'], (r,))]
    if any(r.get('cutin_state') or not (r.get('estimated') or r.get('secondary') or r.get('road_match')) for r in conflicts):
      continue
    if len(conflicts) > 1:
      continue
    if conflicts:
      rows.remove(conflicts[0])
    rows.append(dict(item, track_id=0, cutin_state=None))
    changed = True
  return dict(current, display=rows, center_cpu=True) if changed else current


def missing_road(observer):
  return (observer.get('state') == 'observing' and observer.get('road_state') in ('n16_priority', 'road_interval', 'road_unpaired')
          and fresh(observer, .18) and not (observer.get('current') or {}).get('road_view'))


class RoadFallback:
  """One newest independent image during a hold. No model packet or control publisher."""
  HOLDS = (HOLD_REASONS - {'host_health', 'host_memory', 'n16_not_ready', 'awaiting_new_frame'}) | {
    'wideRoadCameraState_invalid', 'wideRoadCameraState_stale', 'wide_engine_unavailable', 'modelV2_stale', 'modelV2_invalid',
    'livePose_stale', 'cameraOdometry_stale', 'selfdriveState_stale', 'selfdriveState_invalid', 'carState_stale', 'carState_invalid',
  }

  def __init__(self, detect, check, *, wide=False, center=None, recheck=None):
    self.detect, self.check, self.wide = detect, check, wide
    self.center = center
    self.recheck = recheck
    self.tracker = DisplayTracker()
    self.identity = None
    self.last_ns = self.last_frame = self.frames = 0
    self.due = 0.

  def process(self, video, observer, link):
    session = video.get('session')
    identity = session, link.get('driving_model'), observer.get('started_at')
    linked = cpu_link(link, session)
    if not linked or self.identity != identity:
      self.tracker.clear()
      self.last_ns = self.last_frame = 0
      self.identity = identity
      if not linked:
        return None
    start = time.monotonic()
    if (start < self.due or (observer.get('state') not in self.HOLDS and not missing_road(observer))
        or not fresh(observer, 1.5) or observer.get('engine_ready') is not True):
      return None
    image = video.get('frame' if self.wide else 'road_video') or {}
    if self.wide and (observer.get('state') not in WIDE_HOLDS or wide_result(observer, session, start)
                      or not observer.get('started_at') or not fresh(observer, .2) or video.get('camera') != 'wide'
                      or video.get('driving_model') != identity[1] or camera_size(image, 'wide') != (640, 400)):
      return None
    frame, stamp = image.get('frame'), image.get('capture_ns')
    received, age = video.get('received'), video.get('source_age')
    if (type(frame) is not int or not self.last_frame < frame < 2**32 or type(stamp) is not int or stamp <= self.last_ns
        or type(received) not in (int, float) or not 0 <= start - received < .085
        or type(age) not in (int, float) or not 0 <= age < .15 or age + start - received >= .15):
      return None
    # A 135 ms CPU slot often opens just before the third 20 Hz photo.
    # At a lane hold let the next poll pick that photo up, instead of
    # starting a 40 ms job on an exposure already 30-40 ms behind.
    # Neither wait in the loop nor consume a slot when skipping the old one.
    if (not self.wide and observer.get('state') == 'lane_unavailable' and self.last_frame
        and frame - self.last_frame <= 3 and start - received > .012 and start - self.due < .033):
      return None
    active = None if self.wide else screen_result(observer, session)
    if active and (active['capture_ns'] >= stamp or active['frame'] >= frame):
      return None
    # On a lane hold the matching road job may still be arriving. Do not
    # spend the only CPU slot ahead of a previously healthy paired stream.
    if (active and active.get('matched_slot') and observer.get('state') == 'lane_unavailable'
        and received > observer['updated'] and start - received < .025):
      return None
    # This is a single synchronous CPU consumer in a different process. No
    # FIFO, GPU context, duplicate exposure, retries or catch-up bursts.
    self.last_ns, self.last_frame = stamp, frame
    self.due = start + .135
    self.check(link['driving_model'])
    jpeg = image.get('jpeg')
    if not isinstance(jpeg, str) or not 0 < len(jpeg) <= 27308:
      return None
    blob = base64.b64decode(jpeg, validate=True)
    if not 0 < len(blob) <= 20480:
      return None
    # Share the existing CPU time slot. When the primary GPU pass was
    # entirely skipped, prefer the real native center if that camera was
    # tracking vehicles there immediately before this hold.
    crop = video.get('center_v1') or {}
    anchor = observer.get('last_center') or {}
    native = bool(self.wide and self.center and valid_center(crop, image) and isinstance(anchor, dict)
                  and anchor.get('session') == session and anchor.get('driving_model') == identity[1]
                  and fresh(anchor, .25) and type(anchor.get('frame')) is int and type(anchor.get('source_ns')) is int
                  and 0 < frame - anchor['frame'] <= 4 and 0 < stamp - anchor['source_ns'] <= 210_000_000)
    if native:
      try:
        blob = base64.b64decode(crop['jpeg'], validate=True)
      except ValueError:
        native = False
    # If the last few images actually needed the second scale, use it in
    # the same single CPU slot. Keep full coverage for any edge vehicle.
    retry = False
    if (active and self.recheck and not active.get('cpu') and observer.get('road_turning') is False
        and 0 < frame-active['frame'] <= 3 and 0 < stamp-active['capture_ns'] <= 160_000_000):
      recent = any(a.get('rechecked_at') and 0 < stamp-a['rechecked_at'] <= 160_000_000 for a in active.get('anchors', ()))
      missed = {d['visual_id'] for d in active.get('display', ()) if d.get('visual_id') and (d.get('estimated') or d.get('secondary'))}
      missing = any(a.get('uid') in missed and a.get('hits', 0) >= 3 for a in active.get('anchors', ()))
      retry = ((recent or missing)
               and all(.04 < d['box'][0] < d['box'][2] < .96 and .03 < d['box'][1] < d['box'][3] < .91
                       for d in (*active['detections'], *active.get('display', ()))))
    prior = active or observer.get('last_road') or {}
    seed = (not self.wide and not prior.get('cpu') and not prior.get('native_only') and prior.get('session') == session
            and prior.get('driving_model', identity[1] if active else None) == identity[1] and fresh(prior, .25)
            and 0 < frame - prior['frame'] <= 4 and 0 < stamp - prior['capture_ns'] <= 210_000_000)
    boxes = self.center(blob) if native else self.recheck(blob) if retry else self.detect(blob)
    end = time.monotonic()
    if end - start >= .12 or end - received + age >= .200:
      self.due = end + .25
      return None
    self.frames += 1
    detections = [{'box': [b.x1, b.y1, b.x2, b.y2], 'kind': b.cls, 'confidence': b.score} for b in boxes]
    if self.wide:
      if native:
        self.tracker.seed(anchor, identity)
      rows = self.tracker.update({'frame': frame, 'source_ns': stamp, 'detections': detections}, identity,
                                 turning=observer.get('road_turning') is not False, sparse=True)
      display = [dict(d, native_center=True) if native else d for d in rows if not d.get('estimated') and not d.get('secondary')]
      return {'frame': frame, 'source_ns': stamp, 'received': received, 'session': session, 'camera': 'wide',
              'display': display, **({'native_center': True} if native else {}),
              'display_only': True, 'cpu': True, 'observer_start': observer['started_at'],
              'driving_model': link['driving_model'], 'source_age': age, 'count': self.frames,
              'elapsed_ms': round((end-start)*1000, 2),
              'detections': detections}
    road = {'frame': frame, 'capture_ns': stamp, 'received': received, 'session': session, 'independent': True, 'cpu': True,
            'driving_model': link['driving_model'], 'count': self.frames, 'elapsed_ms': round((end - start) * 1000, 2),
            'detections': detections}
    if retry:
      road['rechecked'] = True
    # Unknown or stale ego motion permits real boxes only.
    turning = observer.get('road_turning') is not False or not fresh(observer, .18)
    if not turning and seed:
      self.tracker.seed(prior, identity)
    return self.tracker.road_view(road, identity, turning=turning)


def run_detail(worker, detail, link):
  """One optional job in the existing viewer child, without a queued GPU call."""
  start = time.monotonic()
  if start < max(detail.due, worker.due) or not link.get('dual_camera'):
    return
  sample = read('detail-crop.json', 19000)
  cursor = sample.get('session'), sample.get('frame')
  if not sample or detail.cursor == cursor:
    return
  detail.cursor = cursor
  if not (sample.get('session') == link['session'] and sample.get('model') == link['driving_model']
          and fresh(sample, .065) and 0 <= sample['source_age'] + start - sample['received'] < .115):
    return
  detail.due = start + .18
  worker.check(link['driving_model'])
  jpeg = base64.b64decode(sample['jpeg'], validate=True)
  if not 0 < len(jpeg) <= 12288:
    return
  detail.attempts += 1
  boxes = worker.detect(jpeg)
  end = time.monotonic()
  if end - start >= .085 or sample['source_age'] + end - sample['received'] >= .18:
    detail.last = None
    detail.due = end + .5
    return
  extra = detail.match(sample, boxes)
  if extra and cpu_link(read('link.json'), link['session']):
    atomic(RUNTIME / 'detail-lead.json', dumps(extra))


def add_detail(detections, video, name, frame, size, paired=None, current=None):
  """Append only in the viewer, after regular detections and lane processing."""
  try:
    if not (RUNTIME / 'detail-focus.json').is_file():
      if paired is not None:
        paired.recent.clear()
      return
    result = read('detail-lead.json', 2048)
    if paired is None and (not result or result.get('camera') != name or not fresh(result, .16)):
      return
    focus = read('detail-focus.json', 2048)
    if not focus or focus[name][0] != frame.get('capture_ns') or focus['frame'] != frame['frame']:
      if paired is not None:
        paired.recent.clear()
      return
    now = time.monotonic()
    item = project_detail(result, focus, name, video['session'], frame['frame'], video['received'], now, detections, size)
    if paired is not None and name == 'wide':
      measured_box = paired.observe(result, focus, current, video['session'], video['received'], now, detections, size)
      item = item or measured_box
    if item:
      item.update(label=CLASSES[item.pop('kind')], cutin_state=None, track_id=None)
      detections.append(item)
  except (OSError, KeyError, IndexError, TypeError, ValueError, ArithmeticError):
    if paired is not None:
      paired.recent.clear()


def missing_center(observer):
  current = observer.get('current') or {}
  return (observer.get('state') == 'observing' and current.get('center_skipped') is True
          and 'center_detections' not in current and observer.get('road_turning') is False and fresh(observer, .18))


class CenterRecovery:
  """One latest native wide JPEG. No queue, GPU, observation or control access."""
  REFILL_RATE = .60  # CPU seconds per second, within the shared 75% quota.

  def __init__(self, model):
    self.model = model
    self.budget = .12
    self.refill = self.resume = 0.
    self.count = self.late = self.busy = 0
    self.confirmed = None

  def process(self, worker, observer, link):
    now = time.monotonic()
    state = observer.get('state')
    session = link.get('session')
    current = observer.get('current') or {}
    anchor = observer.get('last_center') or {}
    hold = state in ('n16_timing', 'n16_gap', 'n16_recovery', 'decode_late', 'camera_stale')
    if (not (hold or state == 'observing') or not cpu_link(link, session)
        or not observer.get('started_at') or observer.get('engine_ready') is not True
        or observer.get('road_turning') is not False or not fresh(observer, .18)):
      self.confirmed = None
      return None
    identity = session, link['driving_model'], observer['started_at']
    if self.confirmed and self.confirmed[0] != identity:
      self.confirmed = None
    if now < self.resume:
      return None
    if anchor and (anchor.get('session') != session or anchor.get('driving_model') != identity[1]):
      self.confirmed = None
      return None
    # Keep only the identity and timestamps of a real CPU hit. It can reserve
    # the next exposure, never provide a detection or extend a stale box.
    prior = self.confirmed
    recent = prior and prior[0] == identity and 0 <= now - prior[3] < .15
    seeded = bool(anchor.get('display') and fresh(anchor, .25))
    if not seeded and not recent:
      return None
    video = read('video.json', 98304)
    image = video.get('frame') or {}
    crop = video.get('center_v1')
    if (video.get('session') != session or video.get('camera') != 'wide' or video.get('driving_model') != link['driving_model']
        or not valid_center(crop, image) or camera_size(image, 'wide') != (640, 400)):
      return None
    frame, stamp = crop['frame'], crop['capture_ns']
    age, received = video.get('source_age'), video.get('received')
    if (type(received) not in (float, int) or type(age) not in (float, int)
        or not 0 <= now - received < .080 or not 0 <= age < .15 or age + now - received >= .15
        or (anchor and (frame <= anchor['frame'] or stamp <= anchor['source_ns']))):
      return None
    seeded = seeded and frame - anchor['frame'] <= 5 and stamp - anchor['source_ns'] <= 255_000_000
    if not seeded and not (recent and 0 < frame - prior[1] <= 3 and 0 < stamp - prior[2] <= 155_000_000):
      return None
    if not hold:
      # A launch skipped by the normal 40 ms spacing has no new status.
      # Give the primary pass its full interval first. The new exposure
      # must be intact. Never rerun or re-date the previous photograph.
      if current.get('session') != session or current.get('driving_model') != identity[1]:
        return None
      same = (missing_center(observer) and current.get('frame') == frame and current.get('source_ns') == stamp
              and current.get('received') == received)
      unserved = (current.get('frame') == frame - 1 and 0 < stamp - current['source_ns'] <= 70_000_000
                  and current['received'] < received)
      if unserved and now - received < .030:
        # Only an explicit skipped launch can end the wait early. The
        # notice contains no image, inference output or control fields.
        skipped = read('center-cooldown.json', 1024)
        unserved = skipped == {'frame': frame, 'source_ns': stamp, 'received': received, 'session': session,
                               'driving_model': identity[1], 'observer_start': identity[2]}
      if not (same or unserved):
        return None
    if worker.identity != identity:
      worker.tracker.clear()
      worker.last_frame = worker.last_ns = 0
      worker.identity = identity
    if frame <= worker.last_frame or stamp <= worker.last_ns:
      return None
    # Charge actual CPU time to a small burst budget. Full resolution
    # fallback jobs also draw from the same budget. No system quota change.
    self.budget = min(.12, self.budget + self.REFILL_RATE * max(0., now - self.refill))
    self.refill = now
    if self.budget < .038:
      self.busy += 1
      return None
    worker.check(identity[1])
    blob = base64.b64decode(crop['jpeg'], validate=True)
    start = time.monotonic()
    if not 0 <= age + start - received < .15:
      return None
    worker.last_frame, worker.last_ns = frame, stamp
    cost = time.process_time()
    try:
      boxes = detect_center_cpu(self.model, blob)
    finally:
      # Include both NCNN threads, excluding time blocked on the quota.
      self.budget -= max(.035, time.process_time() - cost)
    end = time.monotonic()
    self.resume = start + .020
    worker.due = max(worker.due, start + .078)
    if end - start >= .070 or age + end - received >= .20:
      self.late += 1
      self.resume = end + .25
      return None
    detections = [{'box': [b.x1, b.y1, b.x2, b.y2], 'kind': b.cls, 'confidence': b.score} for b in boxes]
    self.confirmed = (identity, frame, stamp, received) if any(b.score >= .25 for b in boxes) else None
    if seeded:
      worker.tracker.seed(anchor, identity)
    rows = worker.tracker.update({'frame': frame, 'source_ns': stamp, 'detections': detections}, identity, sparse=True)
    display = [dict(d, native_center=True, compact_center=True) for d in rows if not d.get('estimated') and not d.get('secondary')]
    self.count += 1
    worker.frames += 1
    return {'frame': frame, 'source_ns': stamp, 'received': received, 'camera': 'wide', 'session': session,
            'driving_model': identity[1], 'observer_start': identity[2], 'cpu': True, 'native_center': True,
            'compact_center': True, 'display_only': True, 'display': display, 'detections': detections,
            'source_age': age, 'count': worker.frames, 'elapsed_ms': round((end-start)*1000, 2)}


def needs_view(worker, observer):
  return (observer.get('state') in worker.HOLDS or missing_road(observer) or missing_center(observer)
          or (observer.get('state') == 'observing' and observer.get('last_center') and not fresh(observer, .033)))


def fill_view(worker, wide, observer, link):
  """Try at most one real inference, even if both feeds are missing."""
  now = time.monotonic()
  session = link.get('session')
  if not cpu_link(link, session):
    return
  recovery = getattr(wide, 'recovery', None)
  if recovery is not None:
    try:
      result = recovery.process(wide, observer, link)
    except Exception:
      # The regular road and wide paths must survive an optional failure.
      recovery.resume = time.monotonic() + 1.
      return
    if result is not None:
      current = read('link.json')
      if cpu_link(current, session) and current.get('driving_model') == link.get('driving_model'):
        atomic(RUNTIME / 'wide-cpu.json', dumps(result))
      return
    # A full road retry can occupy the worker across two new exposures.
    # Reserve this slot for the next compact pass while the target is live.
    if recovery.confirmed and 0 <= now - recovery.confirmed[3] < .10:
      return
  if (now < max(worker.due, wide.due)
      or (observer.get('state') not in worker.HOLDS and not missing_road(observer))):
    return
  active = screen_result(observer, session)
  other = wide_result(observer, session, now)
  need_wide = (observer.get('state') in WIDE_HOLDS and not other and observer.get('started_at') and fresh(observer, .2))
  # A single skipped wide pass must not take the CPU away from a road
  # stream with no GPU detections. This timestamp never supplies a box.
  recent = observer.get('last_wide_pass') or {}
  served = (recent.get('session') == session and type(recent.get('received')) in (float, int)
            and 0 <= now - recent['received'] < .135)
  prefer_wide = need_wide and ((active and fresh(active, .15)) or (not served and worker.due > wide.due))
  for runner in ((wide, worker) if prefer_wide else (worker, wide)):
    if runner is wide and not need_wide:
      continue
    camera = 'wide' if runner is wide else 'road'
    video = read('video.json' if runner is wide else 'road-video.json', 65536)
    result = runner.process(video, observer, link)
    if result:
      current = read('link.json')
      if cpu_link(current, session) and current.get('driving_model') == link['driving_model']:
        atomic(RUNTIME / (camera+'-cpu.json'), dumps(result))
    if runner.due > now:
      if recovery is not None:
        recovery.budget = max(0., min(.12, recovery.budget + recovery.REFILL_RATE * max(0., now - recovery.refill)) - .080)
        recovery.refill = now
      break


def run_road_cpu():
  # Run inside the viewer CPU/memory limits, outside the driving and GPU
  # observer processes. This worker writes only its private display result.
  os.nice(4)
  import numpy as np
  from PIL import Image
  from .detector import CenterCPU, RoadCPU, road_recheck
  from .observe import resources
  from .pipeline import decode_jpeg

  Image.init()
  model = RoadCPU()
  model(np.zeros((240, 384, 3), dtype=np.uint8))
  worker = RoadFallback(lambda blob: model(decode_jpeg(blob)), resources, recheck=lambda blob: road_recheck(model, decode_jpeg(blob)))
  wide = RoadFallback(lambda blob: detect_wide_cpu(model, blob), resources, wide=True, center=lambda blob: detect_center_cpu(model, blob))
  try:
    compact = CenterCPU(model)
    compact(np.zeros((240, 352, 3), dtype=np.uint8))
    wide.recovery = CenterRecovery(compact)
  except Exception:
    wide.recovery = None
  detail = LeadDetail()
  heartbeat = 0.
  while True:
    try:
      now = time.monotonic()
      if now >= heartbeat:
        atomic(RUNTIME / 'road-cpu-state.json', dumps({'updated': now, 'pid': os.getpid(), 'frames': worker.frames, 'wide_frames': wide.frames,
                                                          'center_cpu': wide.recovery is not None,
                                                          'center_frames': wide.recovery.count if wide.recovery else 0,
                                                          'center_late': wide.recovery.late if wide.recovery else 0,
                                                          'center_busy': wide.recovery.busy if wide.recovery else 0,
                                                          'detail_frames': detail.attempts, 'detail_matches': detail.confirmations}))
        heartbeat = now + 1.
      link = read('link.json')
      session = link.get('session')
      if not cpu_link(link, session):
        detail.last = None
        time.sleep(.04)
        continue
      status = read('status.json')
      if status.get('state') != 'observing':
        detail.last = None
      if needs_view(worker, status):
        fill_view(worker, wide, status, link)
      elif (status.get('state') == 'observing' and status.get('engine_ready') is True and fresh(status, .18)
            and time.monotonic() >= wide.due):
        try:
          run_detail(worker, detail, link)
        except (OSError, KeyError, IndexError, TypeError, ValueError, ArithmeticError):
          detail.last = None
          detail.due = time.monotonic() + .5
      time.sleep(.005 if status.get('last_center') else .008 if status.get('state') in worker.HOLDS else .016)
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError):
      time.sleep(.1)


async def road_worker(app):
  async def supervise():
    while True:
      try:
        child = await asyncio.create_subprocess_exec(sys.executable, '-B', '-m', 'tools.n16_cutin.viewer', '--road-cpu')
        try:
          await child.wait()
        finally:
          if child.returncode is None:
            child.terminate()
            await child.wait()
      except OSError:
        pass
      await asyncio.sleep(30)

  task = asyncio.create_task(supervise()) if ROAD_CPU_DIR.is_dir() else None
  try:
    yield
  finally:
    if task:
      task.cancel()
      await asyncio.gather(task, return_exceptions=True)


def note_draws(request, now):
  """One optional local page sample per existing viewer lease renewal."""
  headers = request.headers
  raw = headers.get('X-N16-Cadence')
  if not raw or len(raw) > 384 or request.method != 'GET':
    return
  try:
    origin = 'http://' + request.host
    site = headers.get('Sec-Fetch-Site')
    if (site not in (None, 'same-origin') or headers.get('Origin', origin) != origin
        or (site is None and not headers.get('Referer', '').startswith(origin + '/'))):
      return
    link = read('link.json')
    if not link.get('connected') or not fresh(link, .3):
      return
    values = json.loads(raw)
    if screen_timing(values, link.get('session')):
      atomic(RUNTIME / 'screen-timing.json', dumps({'updated': now, 'session': link['session'], 'values': values}))
  except (OSError, TypeError, ValueError, RecursionError, OverflowError):
    return  # Diagnostics cannot interrupt a camera or its lease.


def native_marks(road, received):
  result = dict(frame=road['frame'], capture_ns=road['capture_ns'], mode='display',
                detections=[], native_only=True, tracked=True,
                age_ms=max(0., (received - road['received']) * 1000))
  for name in ('lanes_pixels', 'path_pixels', 'native_lead_m', 'native_lead_point'):
    if name in road:
      result[name] = road[name]
  return result


def screen_boxes(observer, video):
  # A viewer result may finish after the video has already moved on.
  # Preserve the real road capture and age. Never synthesize a wide result.
  road = screen_result(observer, video.get('session'))
  image = video.get('road_video')
  if not road or not image:
    return None
  lag = image['frame'] - road['frame']
  if road.get('native_only') is True:
    if lag or road.get('capture_ns') != image.get('capture_ns'):
      return None
    return native_marks(road, video['received'])
  if lag and road.get('late_preview'):
    return None
  delta = image['capture_ns'] - road['capture_ns']
  if not 0 <= lag <= 4 or not 0 <= delta < 240_000_000 or (lag == 0) != (delta == 0):
    return None
  result = {'frame': road['frame'], 'mode': 'vehicles', 'detections': road_boxes(road),
            'age_ms': max(0., (video['received'] - road['received']) * 1000)}
  # A parked, late result bypasses the tracker. The staged JPEG still
  # needs the exact capture to accept it. Use the same bounded drawing
  # path with no anchors, so it cannot appear on the following picture.
  if 'display' in road or road.get('late_preview') is True:
    result['tracked'] = True
    result['capture_ns'] = road['capture_ns']
    result['age_ms'] = max(result['age_ms'], delta * 1e-6)
  if road.get('cpu'):
    result.update(cpu=True, capture_ns=road['capture_ns'])
  if not lag and not road.get('cpu'):
    add_detail(result['detections'], video, 'road', image, (384, 240))
  if lag and 'anchors' in road and observer.get('road_turning') is False:
    # Preserve the detector's frame number and the age of its geometry.
    # Only this newer video exposure may use the projected coordinates.
    result['projection'] = {'frame': image['frame'], 'detections': road_boxes(road, image)}
    if lag == 1 and delta < 90_000_000:
      result['projection']['recent'] = recent_road_boxes(road)
  if not road.get('lanes_pixels') and road.get('virtual_lane') and not road.get('cpu'):
    result.update(mode=road.get('mode', 'display'), virtual_lane=road['virtual_lane'])
  if road.get('lanes_pixels'):
    result.update(mode=road.get('mode', 'display'), lanes_pixels=road['lanes_pixels'], path_pixels=road.get('path_pixels', []))
  return result


def live_native_screen(video, link):
  """Read the current model independently of wide inference. Never wait for a packet."""
  from .observe import native_road_screen
  from .snapshot import Events, MAX_INPUT, driving_health, read_packet, transport_bounds
  from .update import vehicle_schema

  received, packet = read_packet(RUNTIME / 'input.packet')
  peer = packet['cutin_link']
  if (peer['session'] != video['session'] or peer['model'] != link['driving_model']
      or packet.get('driving_model') != peer['model'] or packet.get('dual_camera') is not False
      or packet.get('road_view') is not True or packet.get('road_stream') is not True
      or packet.get('preview_only') is not False or packet.get('n16_ready') is not True or packet.get('view_paused')):
    return None
  bounds = transport_bounds(peer, packet['sent'], received)
  if bounds is None or peer['roundtrip_ms'] >= 18:
    return None
  events = Events(vehicle_schema(), packet)
  _, model = driving_health(events.get)
  if model['meta']['cutinModelSha256'] != peer['model']:
    return None
  # A road-only reply can arrive *after* its model packet. Match the
  # displayed JPEG itself, without editing or republishing input.packet.
  image = video['road_video']
  headers = packet['native_road_headers']
  if (image['capture_ns'] > packet.get('road_floor', 0) and abs(model['timestampEof'] - image['capture_ns']) <= 8_000_000
      and not any(h['capture_ns'] == image['capture_ns'] for h in headers)):
    width, height = video['road_size']
    header = dict(frame=image['frame'], capture_ns=image['capture_ns'], width=384, height=240,
                  source_width=width, source_height=height)
    packet = dict(packet, native_road_headers=[header])
  screen = native_road_screen(events, packet, received, clock=time.monotonic)
  if screen:
    # A second client or the next JPEG may share this projection. Cache
    # only the remaining input budget, including the original relay queue.
    elapsed = packet['sent'] - screen['capture_ns'] * 1e-9 + bounds[1]
    screen['input_deadline'] = received + MAX_INPUT - elapsed
    if received <= time.monotonic() < screen['input_deadline']:
      return screen
  return None


class RoadFeed:
  """Deliver the latest image immediately, then its own detection if it finishes later."""
  def __init__(self):
    self.video = {}
    self.tag = None
    self.pending = None
    self.pictures = PictureTracker()
    self.native_key = self.native_screen = self.native_photo = None

  def poll_delay(self, after):
    # While waiting for an ordinary view's own model, shorten the local
    # file check only. Never poll the camera or request a USB transfer.
    if (self.native_key and self.native_photo == self.tag and after and not after.endswith(':done')
        and fresh(self.video, .080)):
      return .004
    return .010

  def early_marks(self, video, link, observer, packet_tag):
    if (not packet_tag or link.get('dual_camera') is not False or link.get('parked') is not False
        or not supported(link.get('driving_model')) or not fresh(link, .25)
        or observer.get('engine_ready') is not True or not fresh(observer, .24)):
      self.native_key = self.native_screen = None
      return None
    # Shared by HTTP and websocket viewers. Recheck only when a new JPEG
    # or a new input arrives, never once per poll or once per client.
    key = video['session'], link['driving_model'], observer.get('started_at'), packet_tag
    if key != self.native_key or (self.native_screen is None and self.native_photo != self.tag):
      self.native_key, self.native_screen = key, None
      try:
        self.native_screen = live_native_screen(video, link)
      except Exception:
        # The observer can still supply the exact overlay on older hosts,
        # or while the optional schema / a camera event is unavailable.
        pass
    self.native_photo = self.tag
    if self.native_screen and time.monotonic() < self.native_screen['input_deadline']:
      return self.native_screen
    return None

  def next_frame(self, after, *, updates=False):
    try:
      meta = (RUNTIME / 'road-video.json').stat()
      tag = (meta.st_ino, meta.st_mtime_ns)
    except OSError:
      return None
    if tag != self.tag:
      self.video, self.tag = read('road-video.json'), tag
    video = self.video
    image = video.get('road_video')
    session = video.get('session')
    if not image or not session or not fresh(video, .300):
      return None
    cursor = session + ':' + str(image['capture_ns'])
    previous_cpu = after == cursor + ':cpu'
    previous_native = after == cursor + ':native'
    same = after == cursor or previous_cpu or previous_native
    if (same and not updates) or after == cursor + ':done':
      return None
    packet_tag = None
    if updates and video.get('road_size') and fresh(video, .150):
      try:
        raw = (RUNTIME / 'input.packet').stat()
        packet_tag = raw.st_ino, raw.st_mtime_ns
      except OSError:
        pass
    # The receiver publishes the JPEG before the detector finishes. Allow
    # one late CPU or native update, then the exact result. Always
    # preserve each source timestamp and never send the same JPEG twice.
    if same:
      try:
        meta = (RUNTIME / 'status.json').stat()
      except OSError:
        return None
      try:
        cpu_tag = (RUNTIME / 'road-cpu.json').stat().st_mtime_ns
      except OSError:
        cpu_tag = None
      sample = (tag, meta.st_ino, meta.st_mtime_ns, cpu_tag, packet_tag, after)
      if sample == self.pending:
        return None
    link = read('link.json')
    if not (link.get('connected') and link.get('session') == session and link.get('road_stream') and fresh(link, .5)):
      return None
    observer = with_cpu(read('status.json'), link)
    marks = screen_boxes(observer, video)
    road = screen_result(observer, session)
    if not marks and packet_tag and link.get('dual_camera') is False:
      early = self.early_marks(video, link, observer, packet_tag)
      if early and early['frame'] in (image['frame'], image['frame'] - 1):
        road = early
        marks = screen_boxes({'road_display': road}, video)
    tracks = picture_tracks(self.pictures, video, observer, link, road)
    # The next JPEG can already be in the mailbox while the page still
    # shows the preceding image. Keep those marks separate from road_display.
    prior = None
    prior_done = updates and link.get('dual_camera') is False and (after or '').endswith(':done')
    if (updates and not marks and not previous_native and not prior_done and road and road.get('native_only') is True
        and link.get('dual_camera') is False and link.get('parked') is False and supported(link.get('driving_model'))
        and observer.get('road_turning') is False and fresh(observer, .240)
        and road['frame'] == image['frame'] - 1 and type(road.get('capture_ns')) is int
        and 0 < image['capture_ns'] - road['capture_ns'] < 100_000_000):
      prior = native_marks(road, video['received'])
      prior['age_ms'] = max(prior['age_ms'], (image['capture_ns'] - road['capture_ns']) * 1e-6)
    late_cpu = (marks and marks.get('cpu') and marks['frame'] == image['frame'] - 1
                and 0 < image['capture_ns'] - marks['capture_ns'] < 100_000_000)
    if same and not prior and (not marks or (marks['frame'] != image['frame'] and (not late_cpu or previous_cpu))):
      self.pending = sample
      return None
    frame = {'session': session, 'source_frame_id': image['frame'], 'road_display': marks}
    # Box-only CPU results must not erase a fresh lane or prolong its life.
    # Scope any visual carry-over to an uninterrupted, straight drive.
    frame['road_context'] = None
    if observer.get('road_turning') is False and fresh(observer, .240):
      frame['road_context'] = [link.get('driving_model'), link.get('dual_camera'), link.get('parked'), observer.get('started_at')]
    if same:
      frame['marks_only'] = True
      frame['capture_ns'] = image['capture_ns']
      if late_cpu and tracks and tracks['reviewed'] == marks['frame']:
        frame['image_tracks'] = tracks
    else:
      frame['road_video'] = image
      if tracks:
        frame['image_tracks'] = tracks
    if updates and marks and marks['frame'] == image['frame']:
      cursor += ':done'
    elif prior or prior_done:
      if prior:
        frame['previous_native'] = prior
      cursor += ':native'
    elif updates and late_cpu:
      cursor += ':cpu'
    return {'cursor': cursor, 'frame': frame, 'age_ms': (time.monotonic() - video['received']) * 1000}

  async def get(self, request):
    from aiohttp import web
    if request.headers.get('X-N16-View') != 'pair' or request.headers.get('Sec-Fetch-Site') == 'cross-site':
      raise web.HTTPForbidden()
    after = request.query.get('after', '')
    updates = request.query.get('updates') == '1'
    start = time.monotonic()
    while time.monotonic() - start < .25:
      value = self.next_frame(after, updates=updates)
      if value:
        value['wait_ms'] = (time.monotonic() - start) * 1000
        return web.json_response(value, headers={'Cache-Control': 'no-store'})
      await asyncio.sleep(self.poll_delay(after))
    return web.Response(status=204, headers={'Cache-Control': 'no-store'})


class RoadStream:
  """Use the preserved preview's clock, bounded ACK window and binary JPEG transport."""
  clock = staticmethod(time.monotonic)

  def __init__(self, feed):
    self.feed = feed
    self.video_changed = self
    # Each viewer runs in its own websocket request task. Neither its cursor
    # nor the JPEG paired with a snapshot can advance another viewer.
    self.cursor = ContextVar('road_cursor', default='')
    self.jpeg = ContextVar('road_jpeg', default=b'')

  @property
  def video_jpeg(self):
    return self.jpeg.get()

  async def wait(self):
    await asyncio.sleep(self.feed.poll_delay(self.cursor.get()))

  def snapshot(self, state, mode, *, binary, display):
    data = self.feed.next_frame(self.cursor.get(), updates=True)
    if not data:
      return {'fresh': False, 'state': 'waiting', 'frame': None}
    frame = data['frame']
    image = frame.get('road_video')
    jpeg = b''
    if image:
      # The HTTP fallback shares this cache. Strip base64 only on the wire.
      jpeg = base64.b64decode(image['jpeg'], validate=True)
      frame['road_video'] = {k: v for k, v in image.items() if k != 'jpeg'}
    self.cursor.set(data['cursor'])
    self.jpeg.set(jpeg)
    frame.update(index=data['cursor'], width=384, height=240)
    return dict(data, fresh=True, state='receiving', sampled_ms=self.clock() * 1000)


def add_road_routes(app, add_stream_routes):
  from aiohttp import web
  from .proxy import same_origin

  @web.middleware
  async def road_only(request, handler):
    if not same_origin(request) or request.query.get('mode') != 'video' or request.query.get('view') != 'display':
      raise web.HTTPForbidden()
    return await handler(request)

  feed = RoadFeed()
  app.router.add_get('/api/n16-cutin/road', feed.get)
  streams = web.Application(middlewares=[road_only])
  add_stream_routes(streams, RoadStream(feed), lambda: None)
  app.add_subapp('/n16-road', streams)


def recording_status():
  value = read('recording.json')
  if not value:
    return {}
  stamp = value.get('updated')
  if type(stamp) not in (float, int):
    return {}
  age = time.monotonic() - stamp
  if age < 0:
    return {}
  if value.get('state') == 'saving' and age > 5:
    return dict(value, state='error', error='주행기록 저장 상태 확인 중 · 임시 기록은 보존됩니다.', age_ms=age * 1000)
  return dict(value, age_ms=age * 1000)


def current_review(observer, current, link):
  return live_notice_review(observer, current, link, NOTICE_MODEL, time.monotonic())


def summary():
  observer, link = read('status.json'), read('link.json')
  observer = with_cpu(observer, link)
  engine_live, link_live = fresh(observer, 2.0), fresh(link, 2.0)
  connected = link_live and link.get('connected') is True
  video_at = link.get('video_at')
  video_live = connected and type(video_at) in (float, int) and 0 <= time.monotonic() - video_at < 0.75
  road_at = link.get('road_at')
  road_live = connected and type(road_at) in (float, int) and 0 <= time.monotonic() - road_at < .35
  current = observer.get('current') if fresh(observer, 0.25) and observer.get('state') in ('observing', 'preview_observing') else None
  wide = wide_result(observer, link.get('session'), time.monotonic()) if video_live else None
  if wide and wide.get('driving_model') == link.get('driving_model'):
    current = wide
  if current and not current.get('preview_only') and current.get('driving_model') != link.get('driving_model'):
    current = None
  source = int(current.get('source_ns', 0)) if current else 0
  application = link.get('application', {}) if link_live else {}
  application_age = application.get('age_ms')
  if type(application_age) in (int, float):
    application_age += (time.monotonic() - link.get('updated', 0)) * 1000 + link.get('roundtrip_ms', 0)
  applied = (
    application.get('supported') is True
    and application.get('applied') is True
    and application.get('long_active') is True
    and type(application_age) in (int, float)
    and 0 <= application_age < 200
    and application.get('sourceTimestampNs', 0) > 0
  )
  braking = (
    applied
    and type(application.get('commanded_acceleration')) in (int, float)
    and application['commanded_acceleration'] < -0.01
    and application.get('afterAcceleration', 0) < -0.01
  )
  tracks = current.get('tracks', []) if current else []
  confirmed = [t for t in tracks if t['state'] == 'confirmed']
  approach = [t for t in tracks if t['state'] in ('approach', 'entering')]
  review = current_review(observer, current, link) if confirmed or approach else None
  state = observer.get('state', 'stopped') if engine_live else 'stopped'
  vehicle = application.get('vehicle') or {}
  gear = None
  speed = None
  age = vehicle.get('age_ms')
  if connected and type(age) in (float, int) and 0 <= age + (time.monotonic() - link['updated']) * 1000 + link.get('roundtrip_ms', 0) < 250:
    if vehicle.get('fresh') is True:
      gear = {'drive': 'D', 'park': 'P', 'neutral': 'N', 'reverse': 'R'}.get(vehicle.get('gear'))
      speed = vehicle.get('speed_kph')
  reasons = {
    'waiting_for_boot_model': '젯슨 부팅 중 · 주행 모델 확인 대기',
    'wrong_model': '주행 모델과 젯슨 호스트 버전 확인 필요',
    'recovering': '주행 모델을 우선하며 감지기를 다시 준비합니다.',
    'awaiting_new_frame': '감지기 준비 완료 · 새 광각 영상 대기',
    'n16_timing': '주행 모델 처리 지연',
    'n16_gap': '주행 모델 입력 간격 확인 중 · 감지 일시 중지',
    'n16_recovery': '주행 모델 우선 · 정상 입력 3장 확인 중',
    'camera_stale': '광각 영상 지연 · 새 영상 대기',
    'decode_late': '광각 영상 처리 지연 · 새 영상 대기',
    'pose_unhealthy': '위치 입력 확인 중',
    'livePose_invalid': '위치 입력 확인 중',
    'cameraOdometry_invalid': '카메라 이동량 확인 중',
    'driving_warning': '주행보조 경고 확인 중',
    'lane_unavailable': '차선과 예상 경로 확인 중',
    'unaligned': '영상과 주행 결과 시각 확인 중',
    'n16_not_ready': '주행 모델 연결 준비 중',
    'host_health': '젯슨 상태 확인 중',
    'detector_late': '감지 처리 지연',
    'auxiliary_fault': '감지 보조 연결 확인 · 기본 주행 판단 유지',
  }
  if state == 'preview_observing':
    phase, label = 'running', '정차 영상 객체인식 시험 · 제동 미적용'
    braking = False
  elif braking:
    phase, label = 'braking', '끼어들기 감속'
  elif confirmed or approach:
    phase = 'confirmed' if confirmed else 'approach'
    label = '차선 없이 주행 경로 진입 확인' if confirmed and current.get('ego_path') else '끼어들기 접근'
    if review and review['boundary']:
      label = '차로 경계 접근'
  elif state == 'observing' and current:
    phase, label = 'running', '차선 없이 주행 경로 감시 중' if current.get('ego_path') else 'YOLO26s 감지 중'
  elif current and current.get('display_only'):
    phase, label = 'running', '차선 없이 차량 인식 중 · 끼어들기 판단 보류'
  elif state == 'recovering':
    phase, label = 'warming', 'YOLO26s 재준비 중'
  elif state in ('initializing', 'waiting_for_boot_model'):
    phase, label = 'warming', 'YOLO26s 준비 중'
  elif state in ('no_hud', 'hud_expired') and engine_live:
    phase, label = 'waiting', 'YOLO26s 준비 · 콤마 영상 대기'
  else:
    phase, label = 'hold', '감지 보류'
  try:
    disk = shutil.disk_usage('/run/carrot-data')
    jetson_disk = {'disk_total_bytes': disk.total, 'disk_used_bytes': disk.used, 'disk_free_bytes': disk.free}
  except OSError:
    jetson_disk = {}
  return {
    'driving_model': MODEL_NAMES.get(link.get('driving_model')) if connected else None,
    'phase': phase,
    'label': label,
    'decision_model': observer.get('decision_model') if engine_live else None,
    'boundary_decisions': observer.get('counts', {}).get('boundary_decisions', 0) if engine_live else 0,
    'notice_model': NOTICE_MODEL[0] if NOTICE_MODEL else None,
    'notice_review': review,
    'state': state,
    'reason': reasons.get(state, '영상과 주행 입력 확인 중'),
    'engine_running': engine_live and observer.get('engine_ready') is True,
    'wide_640': engine_live and observer.get('wide_640') is True,
    'wide_640x192': engine_live and observer.get('wide_640x192') is True,
    'wide_640x256': engine_live and observer.get('wide_640x256') is True,
    'comma_connected': connected,
    'connection': connection_diagnostic(link if link_live else {}),
    'video_connected': video_live,
    'road_stream': connected and link.get('road_stream') is True,
    'road_retry': road_retry(link),
    'radar': radar_status(observer, link),
    'road_connected': road_live,
    'video_frames': link.get('video_frames', 0) if connected else 0,
    'gear': gear,
    'speed_kph': speed,
    'recording': recording_status(),
    'frame': current.get('frame') if current else None,
    'tracks': tracks,
    'detections': display_detections(current) if current else [],
    'elapsed_ms': current.get('elapsed_ms') if current else None,
    'application': application,
    'control_applied': bool(braking),
    'acceleration_trim': bool(applied and not braking),
    'control_enabled': link_live and link.get('control_enabled') is True,
    'strength_limits': connected and link.get('strength_limits') is True,
    'dual_supported': connected and link.get('dual_supported') is True,
    'pair_entry_supported': connected and link.get('pair_entry_supported') is True,
    'dual_camera': connected and link.get('dual_camera') is True,
    'live_settings': connected and link.get('live_settings') is True,
    'dual_editable': connected and settings_editable(link) and link.get('dual_supported') is True,
    'dual_binding': link.get('session') if connected else None,
    'dual_active': bool(current and current.get('dual_active') and connected and link.get('dual_camera')),
    'wide_display': bool(current and current.get('display_only')),
    'dual_frames': observer.get('counts', {}).get('dual_frames', 0),
    'road_state': observer.get('road_state') if engine_live else None,
    'road_display': bool((road_live or video_live) and screen_result(observer, link.get('session'))),
    'road_cpu': bool((screen_result(observer, link.get('session')) or {}).get('cpu')),
    'road_cpu_ready': fresh(read('road-cpu-state.json') or {}, 2.5),
    'road_display_frames': observer.get('counts', {}).get('road_display_frames', 0),
    'recent_events': [e for e in link.get('feedback', {}).get('events', []) if 0 <= time.monotonic() - e.get('at', -10) < 5] if link_live else [],
    'receipt': link.get('receipt', {}) if link_live else {},
    'source_ns': source,
    'hardware': link.get('hardware', {}) if link_live else {},
    'jetson_disk': jetson_disk,
    'processed': sum(observer.get('counts', {}).get(key, 0) for key in ('observing', 'preview_observing', 'wide_display_frames')),
  }


def preserved_source():
  selection = json.loads((ARCHIVE / 'app-updater/selection.json').read_bytes())
  version = selection['active']
  if not isinstance(version, str) or any(c not in '0123456789.' for c in version):
    raise ValueError('Invalid viewer release')
  source = ARCHIVE / 'app-updater/releases' / version
  if source.resolve(strict=True) != source or not (source / 'tools/sidevision/wifi_view.py').is_file():
    raise ValueError('Missing preserved viewer release')
  return source


def add_center_match(detections, hit, frame):
  if not (hit.get('native_center') and 0 < frame - hit['source_frame'] <= 2 and 0 < hit['age_ms'] <= 110):
    return
  # A low-resolution image can merge a car with a structure above it.
  # Require a strong car anchor and a successful check on this JPEG
  # at the same ground edge. Retain the raw detection in the observer.
  overlaps = [d for d in detections if not clear_outline(hit['box'], (d,))]
  if overlaps:
    if len(overlaps) != 1 or not hit.get('verified_car'):
      return
    old = overlaps[0]
    if (old.get('estimated') or old.get('cutin_state') or old.get('confidence', 1.) >= .40
        or old.get('label') not in ('대형차', '트럭', '버스')):
      return
    l, t, r, b = hit['box']
    x, y, u, v = old['box']
    if not (.8 * (r-l) <= min(r, u)-max(l, x) and abs(v-b) <= .20*(b-t)
            and .27*(u-x)*(v-y) <= (r-l)*(b-t) <= .60*(u-x)*(v-y) and t-y >= .4*(b-t)):
      return
    detections.remove(old)
  detections.append({'box': hit['box'], 'label': hit['label'], 'estimated': True, 'image_match': True,
                     'detail': True, 'age_ms': hit['age_ms'], 'exact_only': True, 'track_id': None, 'cutin_state': None})


class AdaptedPreview:
  def __init__(self, original):
    self.original = original
    self.pictures = PictureTracker()
    self.paired_photos = PictureTracker()
    self.latest_photo = self.previous_photo = None
    self.notice_session = None
    self.confirmations = {}
    self.paired_lead = PairedLead()
    self.diagnostic_frames = None
    self.last_files = None
    self.stopping_signal = False

  def __getattr__(self, name):
    return getattr(self.original, name)

  @property
  def last_requested(self):
    return getattr(self.original, 'last_requested', 0)

  @last_requested.setter
  def last_requested(self, now):
    # WebSocket sets this on the adapter. HTTP updates the archived Preview.
    self.original.last_requested = now

  @staticmethod
  def file_key(name):
    try:
      st = (RUNTIME / name).stat()
      return st.st_ino, st.st_mtime_ns
    except OSError:
      return None

  async def refresh_changed(self):
    # Video and detection are replaced atomically, in either order. A late
    # result wakes the overlay stream without resending or re-dating video.
    image = self.file_key('video.json')
    if image is None:
      self.last_files = None
      return
    keys = image, self.file_key('status.json'), self.file_key('wide-cpu.json')
    if keys != self.last_files:
      await self.refresh()
      self.last_files = keys

  async def refresh(self):
    video = read('video.json')
    state = read('status.json')
    if self.diagnostic_frames is not None:
      self.diagnostic_frames.append((video, state))
    if not fresh(video, 0.75):
      return
    frame, session = video.get('frame', {}), video.get('session')
    size = camera_size(frame, 'wide')
    if not session or size is None:
      return
    width, height = size
    try:
      jpeg = base64.b64decode(frame['jpeg'], validate=True)
    except (KeyError, ValueError):
      return
    if len(jpeg) > 20480:
      return
    wide = wide_result(state, session, time.monotonic())
    link = None
    if wide is None and state.get('state') in WIDE_HOLDS:
      link = read('link.json')
      wide = wide_cpu_result(state, link, video)
    current = state.get('current') if state.get('state') in ('observing', 'preview_observing') else wide
    if current and state.get('state') == 'observing' and (current.get('center_skipped') or current.get('frame') != frame['frame']):
      link = read('link.json')
      cpu = wide_cpu_result(state, link, video)
      if (cpu and cpu['frame'] == frame['frame'] and cpu['received'] == video['received']
          and cpu['frame'] > current['frame'] and cpu.get('display')):
        # Only an unserved, later picture. No old alert or command metadata.
        current = wide = cpu
      else:
        current = add_center_detections(current, cpu)
    tracks_on_image = None
    if 0 <= time.monotonic() - self.last_requested < 1.:
      link = link or read('link.json')
      if (size == (640, 400) and state.get('state') == 'observing' and state.get('road_turning') is False
          and current and current.get('road_view') and fresh(state, .2)):
        current = checked_pair(current, video, jpeg, link)
      tracks_on_image = picture_tracks(self.pictures, video, state, link, current, wide=(size, jpeg))
    else:
      self.pictures.clear()
    if (self.original.video is None or self.original.video.get('session') != session
        or self.original.video.get('source_frame_id') != frame['frame']):
      self.original.publish_video(
        {
          'session': session,
          'index': 'video-' + str(frame['frame']),
          'road_video': video.get('road_video'),
          'road_display': screen_boxes(state, video),
          'width': width,
          'height': height,
          'received': video['received'],
          'source_frame_id': frame['frame'],
          'capture_ns': frame.get('capture_ns'),
          **({'image_tracks': tracks_on_image} if tracks_on_image else {}),
          'detections': [],
          'processing_ms': None,
          'receive_to_result_ms': None,
        },
        jpeg,
      )
    # Results and video are independent sockets. Retain at most the last
    # consecutive exposure so an in-flight result can reach a browser still
    # showing that exact photograph. Never replace or re-date live video.
    if self.latest_photo is None or self.latest_photo[0] != (session, frame['frame'], frame.get('capture_ns')):
      self.previous_photo = self.latest_photo
      self.latest_photo = (session, frame['frame'], frame.get('capture_ns')), video, jpeg
    if not fresh(state, 0.25) or not current:
      return
    late = current['frame'] != frame['frame']
    if late:
      if not self.previous_photo or current['frame'] != frame['frame']-1 or not current.get('source_ns') or not frame.get('capture_ns'):
        return
      key, prior, earlier = self.previous_photo
      if (key != (session, current['frame'], current['source_ns']) or current.get('session') != session
          or current.get('received') != prior.get('received') or not fresh(prior, .14)
          or not 0 < video['received'] - prior['received'] <= .09
          or not 0 < frame['capture_ns'] - current['source_ns'] <= 80_000_000
          or camera_size(prior['frame'], 'wide') != size):
        return
      link = link or read('link.json')
      if (not fresh(link, .2) or link.get('session') != session or link.get('connected') is not True
          or link.get('parked') is not False or not supported(link.get('driving_model'))
          or current.get('driving_model') != link['driving_model']):
        return
      video, frame, jpeg = prior, prior['frame'], earlier
    if wide and (not frame.get('capture_ns') or wide['source_ns'] != frame['capture_ns']):
      return
    if current.get('source_ns') and frame.get('capture_ns') and current['source_ns'] != frame['capture_ns']:
      return
    # A CPU addition has a distinct transport cursor, but retains the
    # same photo, source ID, receipt time, GPU boxes and warning fields.
    prior_overlay = self.original.frame
    index = str(frame['frame']) + '-center' if current.get('center_cpu') else frame['frame']
    if (prior_overlay is not None and prior_overlay.get('session') == session
        and type(prior_overlay.get('source_frame_id')) is int):
      previous = prior_overlay['source_frame_id']
      if previous > frame['frame'] or (previous == frame['frame'] and
          (not current.get('center_cpu') or prior_overlay.get('index') == index)):
        return
    detections = [
      {
        'box': [v * s for v, s in zip(d['box'], size * 2, strict=True)],
        'label': ('일반 ' if d.get('road_match') else '') + vehicle_label(d),
        'confidence': d['confidence'],
        'track_id': d.get('visual_id', d['track_id']),
        'estimated': d.get('estimated', False),
        'cutin_state': d['cutin_state'],
        **({'exact_only': True} if late or d.get('secondary') or d.get('road_match') or d.get('compact_center') or current.get('cpu') else {}),
      }
      for d in display_detections(current)
    ]
    paired = current if state.get('state') == 'observing' and state.get('road_turning') is False else None
    if (paired and not late and current.get('center_skipped') and size == (640, 400) and link and cpu_link(link, session)
        and current.get('driving_model') == link.get('driving_model') and current.get('session') == session
        and current.get('received') == video.get('received') and time.monotonic() - self.last_requested < 1.):
      # A delayed wide-only overlay must not erase a texture match already
      # proven on this very JPEG. Never substitute it for an actual pass.
      check = (self.original.video or {}).get('image_tracks') or {}
      if (check.get('session') == session and check.get('frame') == frame['frame']
          and check.get('capture_ns') == frame['capture_ns'] and check.get('camera') == 'wide'):
        for d in check['boxes']:
          add_center_match(detections, d, frame['frame'])
    # A skipped road inference is not a negative detection. Independently
    # verify the last paired crop on this wide photo for up to two skips.
    # Any actual road pass, including an empty one, supersedes it.
    if (paired and not late and size == (640, 400) and link and link.get('dual_camera') is True
        and current.get('frame') == frame['frame'] and current.get('source_ns') == frame.get('capture_ns')
        and current.get('session') == session and current.get('driving_model') == link.get('driving_model')
        and 0 <= time.monotonic() - self.last_requested < 1.):
      anchors = [d for d in current.get('display', ()) if d.get('road_match') and not d.get('secondary')]
      skipped = not current.get('road_view') and state.get('road_state') in ('n16_priority', 'road_interval')
      measured_pair = None if skipped else dict(current, display=anchors)
      check = picture_tracks(self.paired_photos, video, state, link, measured_pair, wide=(size, jpeg))
      if skipped and check:
        for d in check['boxes']:
          if (0 < frame['frame'] - d['source_frame'] <= 2 and d['age_ms'] <= 110 and clear_outline(d['box'], detections)):
            detections.append({'box': d['box'], 'label': d['label'], 'estimated': True, 'image_match': True,
                               'detail': True, 'age_ms': d['age_ms'], 'exact_only': True, 'track_id': None, 'cutin_state': None})
    else:
      self.paired_photos.clear()
    if not late and not current.get('cpu'):
      add_detail(detections, video, 'wide', frame, size, self.paired_lead, paired)
    road = current.get('road_view')
    self.road = None
    if (road and road.get('frame') == frame['frame'] and type(frame.get('capture_ns')) is int and
        type(road.get('capture_ns')) is int and abs(road['capture_ns'] - frame['capture_ns']) <= 8_000_000):
      view = dict(road, detections=road_boxes(road), tracked='display' in road)
      add_detail(view['detections'], video, 'road', road, (384, 240))
      view.pop('display', None)
      self.road = (session, frame['frame'], view)
    if session != self.notice_session:
      self.notice_session, self.confirmations = session, {}
    tracks = current.get('tracks', [])
    confirmed = [t for t in tracks if t.get('state') == 'confirmed' and type(t.get('entered_at')) in (int, float)]
    observation = {'available': wide is None, 'tracks': tracks, 'session': session, 'observed_s': video['received']}
    if wide is None and (current.get('cutin_decision') or
                         (NOTICE_MODEL and any(t.get('state') in ('entering', 'confirmed') for t in tracks))):
      link = read('link.json')
      if link.get('session') == session:
        review = current_review(state, current, link)
        if review and review['boundary']:
          observation['notice_boundary'] = True
    if confirmed:
      track = confirmed[0]
      key = (track['id'], track['entered_at'])
      if key not in self.confirmations:
        self.confirmations[key] = video['received'] - max(0, current['source_ns'] * 1e-9 - track['entered_at'])
      observation['confirmed_s'] = self.confirmations[key]
    elif any(t.get('state') in ('approach', 'entering') for t in tracks):
      observation['stage'] = 'approach'
    if len(self.confirmations) > 64:
      oldest = min(self.confirmations, key=self.confirmations.get)
      self.confirmations.pop(oldest)
    self.original.publish(
      {
        'session': session,
        'index': index,
        'width': width,
        'height': height,
        'received_monotonic_s': video['received'],
        'source_frame_id': frame['frame'],
        'detections': detections,
        'processing_ms': current['elapsed_ms'],
        'receive_to_result_ms': current['elapsed_ms'],
        'cutin_observation': observation,
        'native_comparison': {
          'available': wide is None,
          'path_pixels': [[x * width, y * height] for x, y in current.get('native_path', [])],
          'lanes_pixels': [[[x * width, y * height] for x, y in line] for line in current.get('native_lanes', [])],
          'virtual_lane': None if current.get('native_lanes') else current.get('virtual_lane'),
          'driving_model': MODEL_NAMES.get(current.get('driving_model'), '주행 모델'),
        },
      },
      jpeg,
    )

  async def next_snapshot(self, *args, **kwargs):
    await self.refresh()
    return self.with_lanes(await self.original.next_snapshot(*args, **kwargs))

  def snapshot(self, *args, **kwargs):
    return self.with_lanes(self.original.snapshot(*args, **kwargs))

  def with_lanes(self, value):
    # 0.1.19 reduces display packets to a fixed set of native fields.
    # Restore only the geometry belonging to the exact returned recognition.
    frame = value.get('frame') if isinstance(value, dict) else None
    original = self.original.frame
    if (
      not isinstance(frame, dict) or not original or 'native_comparison' not in frame
      or frame.get('session') != original.get('session')
      or frame.get('source_frame_id') != original.get('source_frame_id')
    ):
      return value
    geometry = original.get('native_comparison') or {}
    lanes = geometry.get('lanes_pixels')
    road = getattr(self, 'road', None)
    if road and road[:2] == (frame.get('session'), frame.get('source_frame_id')):
      frame = dict(frame, road_view=road[2])
      value = dict(value, frame=frame)
    if lanes is not None:
      restored = dict(frame['native_comparison'], lanes_pixels=lanes)
      if lanes:
        restored.pop('virtual_lane', None)
      elif geometry.get('virtual_lane'):
        restored['virtual_lane'] = geometry['virtual_lane']
      return dict(value, frame=dict(frame, native_comparison=restored))
    return value


async def preview_loop(preview, signal_preview=None):
  # The archived signal worker may take a second to exit. Withdraw its
  # permission immediately, but keep camera and overlay refresh independent.
  async def retire(task):
    try:
      if task is not None:
        await asyncio.gather(task, return_exceptions=True)
      if signal_preview.process is not None:
        await signal_preview.stop()
    except Exception:
      logging.exception('Could not close the parked signal preview')
    finally:
      preview.stopping_signal = False

  cleanup = None
  next_check = 0.
  try:
    while True:
      await preview.refresh_changed()
      now = time.monotonic()
      if signal_preview is not None and now >= next_check:
        next_check = now + .035
        if (cleanup is None or cleanup.done()) and not secondary_allowed(read('link.json')):
          task = signal_preview.task
          busy = task is not None and not task.done()
          if busy:
            task.cancel()
          if busy or signal_preview.process is not None:
            preview.stopping_signal = True
            cleanup = asyncio.create_task(retire(task))
      await asyncio.sleep(.005 if preview.last_files is not None else .035)
  finally:
    if cleanup is not None:
      await cleanup


def status():
  video = read('video.json')
  info = summary()
  return {
    'state': 'receiving' if fresh(video, 0.75) else 'camera_waiting',
    'session': video.get('session') if fresh(video, 0.75) else None,
    'simulation': False,
    'reason': info['label'],
    'trial_capture': {'enabled': False},
    'n16_cutin': info,
  }


def setup_status(value, version, boot):
  operation = value.get('operation')
  power = isinstance(operation, dict) and operation.get('action') in ('reboot', 'shutdown')
  result = dict(value, supported=True, complete=True, reboot_required=False, manager_update_required=False,
                gpu_update_required=False, boot_id=boot, version=version, error=None, error_code=None,
                detail='YOLO26s 연결 프로그램이 설치되어 있습니다.')
  if not power:
    result.update(busy=False, operation=None)
  elif operation.get('state') == 'failed':
    error = operation.get('error', '전원 요청을 확인해 주세요')
    result.update(error=error, detail=error, error_code='power_failed')
  return result


def prepare_picture_tracking():
  # Do the first OpenCV load and JPEG codec initialization before a viewer
  # connects. This process is independent of the detector and the receiver.
  try:
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    image = np.arange(32*32, dtype=np.uint8).reshape(32, 32)
    encoded = cv2.imencode('.jpg', image)[1]
    small = cv2.imdecode(encoded, cv2.IMREAD_REDUCED_GRAYSCALE_2)
    cv2.matchTemplate(small, small[:8, :8], cv2.TM_CCOEFF_NORMED)
  except Exception:
    logging.warning('Preview image matching unavailable at startup')


def application():
  # The signed viewer source and every existing route stay in its original tree.
  # A dedicated process loads them, so no namespace collision affects inference.
  source = preserved_source()
  own = Path(__file__).parent
  sys.path.insert(0, str(source))
  sys.modules['tools'].__path__.append(str(source / 'tools'))
  legacy = importlib.import_module('tools.sidevision.wifi_view')
  from .maintenance_policy import configure_mobile
  configure_mobile(importlib.import_module('tools.sidevision.mobile_manager'))
  model_bridge = importlib.import_module('tools.sidevision.model_switch')
  configure_models(model_bridge)
  from aiohttp import web

  prepare_picture_tracking()
  preview = AdaptedPreview(legacy.Preview())
  args = SimpleNamespace(output=None, simulation=False)
  from tools.sidevision.track_bridge import TrackBridge  # noqa: TID251  Preserved viewer interface.

  bridge = TrackBridge(ARCHIVE, args)
  from . import update as updater
  from .proxy import same_origin
  from tools.sidevision import mobile_setup_ui  # noqa: TID251  Preserved parked power controls.

  async def maintenance_worker(root, value):
    if value != {'action': 'status'}:
      raise ValueError('Unsupported maintenance query')
    return {'updating': updater.status()['updating']}

  # The archived updater's control socket stays stopped. Power actions retain
  # their original exclusive locks, USB backup and current vehicle-state gates.
  mobile_setup_ui.worker = maintenance_worker

  latest_update_request = None

  class DiagnosticBridge(Bridge):
    def status(self):
      state = super().status()
      try:
        state['jetson_update'] = {**updater.diagnostic_snapshot(), 'last_manual_request': latest_update_request}
      except (OSError, ValueError, TypeError, AttributeError):
        state['jetson_update'] = {'snapshot': 'unavailable', 'last_manual_request': latest_update_request}
      return state

  bridge = DiagnosticBridge(bridge, read, RUNTIME)
  cutin = SimpleNamespace(enabled=True)
  from . import cutin_report

  reports = source / 'tools/sidevision/github_diagnostics.py'
  adapter = cutin_report.install(importlib.import_module('tools.sidevision.github_diagnostics'), read, preview) if reports.is_file() else nullcontext()
  with adapter:
    app = legacy.application(
      preview, status, installation_root=ARCHIVE, comma_endpoint='http://192.168.60.1:7000', viewer_port=8787, track_bridge=bridge, cutin=cutin
    )
  signal_preview = next((getattr(route.handler, '__self__', None) for route in app.router.routes() if route.resource.canonical == '/api/traffic-signal'), None)
  from . import tailscale_viewer
  vpn = tailscale_viewer.attach(app)

  @web.middleware
  async def adapt(request, handler):
    nonlocal latest_update_request
    if request.path == '/api/update':
      if request.method == 'POST':
        if not same_origin(request):
          raise web.HTTPForbidden()
        value = await request.json()
        action = value.get('action')
        if action == 'check':
          try:
            await asyncio.to_thread(updater.check)
          except Exception:
            pass
        elif action == 'automatic' and type(value.get('enabled')) is bool:
          atomic(updater.ROOT / 'update-config.json', dumps({'enabled': value['enabled']}))
        elif action in ('update', 'schedule_restore', 'cancel_restore'):
          if action == 'update' and value.get('reboot_confirmed') is not True:
            return web.json_response({'error': '젯슨이 재부팅됩니다. 알림을 확인한 뒤 업데이트해 주세요.'}, status=409)
          if updater.status()['updating'] or updater.HOST_BUSY.is_set() or updater.HOST_STATE == 'rebooting':
            if action == 'update':
              latest_update_request = 'busy'
            return web.json_response({'error': '업데이트 작업을 확인 중입니다'}, status=409)
          try:
            if action != 'update':
              from .checkpoint import schedule
              await asyncio.to_thread(schedule, updater.ROOT, value.get('checkpoint'), action == 'cancel_restore')
            else:
              await asyncio.to_thread(updater.launch, 'apply')
              latest_update_request = 'queued'
          except Exception as exc:
            if action == 'update':
              latest_update_request = 'failed'
            return web.json_response({'error': str(exc)[:250]}, status=409)
        else:
          return web.json_response({'error': '지원하지 않는 요청입니다'}, status=400)
      return web.json_response(updater.status(), headers={'Cache-Control': 'no-store'})
    if request.path == '/api/setup' and request.method == 'POST':
      if not same_origin(request):
        raise web.HTTPForbidden()
      try:
        value = await request.json()
      except (ValueError, TypeError):
        return web.json_response({'error': '잘못된 요청입니다.'}, status=400)
      if isinstance(value, dict) and value.get('action') == 'install':
        return web.json_response({'error': '새 감지기 설정이 설치되어 있습니다. 새 버전 확인 메뉴를 사용해 주세요.'}, status=409)
    if request.path == '/api/traffic-signal' and (preview.stopping_signal or not secondary_allowed(read('link.json'))):
      return web.json_response({'state': 'unavailable', 'reason': 'cutin_priority'})
    if request.path == '/api/driving-model' and (request.headers.get('Sec-Fetch-Site') == 'cross-site'
                                                 or request.headers.get('Origin') not in (None, 'http://' + request.host)):
      raise web.HTTPForbidden()
    if request.path == '/api/driving-model' and request.method == 'POST' and 0 < (request.content_length or 0) <= 256:
      if not same_origin(request):
        raise web.HTTPForbidden()
      try:
        action = await asyncio.wait_for(request.json(), 0.5)
      except (ValueError, TypeError, asyncio.TimeoutError):  # noqa: UP041  Jetson Python 3.10.
        return web.json_response({'error': '잘못된 요청입니다.'}, status=400)
      if isinstance(action, dict) and action.get('action') == 'select' and action.get('model') == SPRINGBOCK and not springbok_prepared():
        return web.json_response({'error': '젯슨에 검증된 Springbok 엔진을 먼저 준비하세요.'}, status=409)
    response = await handler(request)
    if request.path == '/api/network' and response.status == 200:
      state = json.loads(response.body)
      state['tailscale'] = vpn.describe()[0]
      response.body = dumps(state)
      response.headers['Cache-Control'] = 'no-store'
    if request.path == '/' and response.status == 200:
      markup = update_markup(split_markup(control_markup(strength_markup(camera_markup(cutin_markup(model_markup(response.text)))))))
      if preview.diagnostic_frames is not None:
        markup = cutin_report.markup(markup)
      markup = diagnostic_markup(settings_markup(markup))
      add = '<link rel="stylesheet" href="/n16-cutin/status.css"><script defer src="/n16-cutin/status.js"></script>'
      markup = project_manager.markup(markup)
      add += '<script defer src="/n16-cutin/vpn.js"></script>'
      response.text = (
        markup.replace('</head>', add + '</head>', 1)
        .replace("$('networkStatus').textContent=networkError||name;", "$('networkStatus').textContent=networkError||name;window.n16Vpn?.(networkData);", 1)
        .replace("const UI_VERSION='2026.12.16.15';", "const UI_VERSION='" + updater.VIEWER + "';")
        .replace(updater.VIEWER, updater.status()['installed'])
        .replace('const current=valid&&n.age_ms+elapsed<3000;', 'const current=valid&&n.age_ms+elapsed<300;')
        .replace('250-(performance.now()-started)', '100-(performance.now()-started)')
        .replace('function paintNativePath(c,f,w,h){',
                 "function paintNativePath(c,f,w,h){if(typeof window.n16PaintLanes==='function')window.n16PaintLanes(c,f,w,h);")
        .replace('트랙 주행 보조', '측면 끼어들기 보조')
        .replace('자동 연결·트랙 세션 시작', '크루즈에서 끼어들기 감속 사용')
        .replace('콤마 내장 주행 모델을 기본으로 끼어들기 감속·회전 조향을 보조합니다. 별도의 속도 상한·10분 타이머는 없습니다. '
                 + '콤마 상태 응답이 늦어지면 보정을 멈춥니다. 마지막 정상 응답 후 6초 안에 같은 주행과 세션을 확인하면 새 영상부터 사용합니다. '
                 + '장기 단절과 연결 오류 시 세션을 종료합니다. 통행을 차단한 트랙에서 정차·주행보조 해제 후 시작하세요.',
                 '주행 모델의 판단과 현재 차간거리를 기준으로 측면 끼어들기 감속을 보조합니다. 상시조향만 사용할 때는 감지·표시를 유지하고, '
                 + '크루즈의 종방향 제어가 켜진 경우에만 감속합니다. 촬영 후 200ms가 지난 결과와 무효 입력은 사용하지 않습니다.')
        .replace('커브 보조는 주행 모델의 경로와 양쪽 차선을 사용합니다. 약·기본·강은 보정 속도 90·100·110%에 해당하며 최대 보정량은 같습니다. '
                 + '통행을 차단한 트랙에서만 사용하세요.',
                 '조향과 커브 판단은 주행 모델의 기본 기능을 사용합니다. <span id="cutinStrengthInfo">지원 버전 기준: ' + STRENGTH_HELP + '</span>')
        .replace('세션 개입 · ', '수신 확인 구간 · ')
        .replace('YOLO11n · 2차 학습', 'YOLO11n · 정차 미리보기')
        .replace("unavailable:['모델 확인 필요','사용 불가']", "unavailable:['차량 인식 우선','보관됨']")
        .replace("reasons.source_path_waiting=", "reasons.preview_only='정차 영상 왕복 시험 · 제동 미적용'; reasons.source_path_waiting=")
      )
    elif request.path == '/api/setup' and request.method == 'GET' and response.status == 200:
      value = setup_status(json.loads(response.body), updater.status()['installed'], updater.boot_id())
      response.body = dumps(value)
    elif request.path == '/api/driving-model' and response.status == 200:
      value = json.loads(response.body)
      link = read('link.json')
      adapt_selection(value, project=project_manager.selected())
      value['paired'] = fresh(link, 0.3) and link.get('connected') is True
      value['n16_cutin'] = summary()
      response.body = dumps(value)
    elif request.path in ('/api/frame', '/api/preview-status') and response.status == 200:
      value = json.loads(response.body)
      info = summary()
      value['n16_cutin'] = info
      value['comma_hardware'] = info['hardware'] or None
      response.body = dumps(value)
    return response

  from . import project_manager
  project_manager.attach(app, same_origin)
  app.middlewares.append(adapt)

  last_view = 0.

  async def current(request):
    nonlocal last_view
    now = time.monotonic()
    if request.headers.get('X-N16-View') == 'pair' and now - last_view >= .4:
      atomic(RUNTIME / 'view.lease', str(now).encode())
      last_view = now
      note_draws(request, now)
    return web.json_response(summary(), headers={'Cache-Control': 'no-store'})

  async def camera_setting(request):
    if not same_origin(request):
      raise web.HTTPForbidden()
    if not 0 < (request.content_length or 0) <= 256 or request.content_type != 'application/json':
      raise web.HTTPBadRequest()
    try:
      body = await asyncio.wait_for(request.json(), 0.5)
      await bridge.set_dual_camera(body)
    except (ValueError, TypeError, OSError, asyncio.TimeoutError) as exc:
      return web.json_response({'error': str(exc) if isinstance(exc, ValueError) else '카메라 설정을 저장하지 못했습니다.'}, status=409)
    return web.json_response(summary(), headers={'Cache-Control': 'no-store'})

  app.router.add_post('/api/n16-cutin/dual-camera', camera_setting)

  async def asset(request):
    return web.FileResponse(own / ('status.' + request.match_info['suffix']), headers={'Cache-Control': 'no-store'})

  app.router.add_get('/api/n16-cutin/status', current)
  app.router.add_get('/api/n16-cutin/update-park', notice_park)
  add_road_routes(app, importlib.import_module('tools.sidevision.viewer_stream').add_routes)
  app.router.add_get('/n16-cutin/status.{suffix:css|js}', asset)

  async def vpn_ui(request):
    return web.FileResponse(own / 'vpn.js', headers={'Cache-Control': 'no-store'})

  app.router.add_get('/n16-cutin/vpn.js', vpn_ui)

  async def refresher(app):
    task = asyncio.create_task(preview_loop(preview, signal_preview))
    yield
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

  app.cleanup_ctx.append(refresher)
  app.cleanup_ctx.append(road_worker)
  async def updates(app):
    async def work():
      await asyncio.sleep(5)
      attempted = -900.0
      prepared = updater.prepared_release() is not None
      checked = time.monotonic() if prepared else -900.0
      while True:
        try:
          updater.finish_reboot()
          if updater.automatic():
            if time.monotonic() - checked >= 900 and not updater.status()['updating']:
              checked = time.monotonic()
              await asyncio.to_thread(updater.prefetch)
              prepared = updater.prepared_release() is not None
            if prepared and time.monotonic() - attempted >= 3 and updater.auto_ready():
              attempted = time.monotonic()
              await asyncio.to_thread(updater.launch, 'auto')
            elif prepared and not updater.status()['available']:
              prepared = False
          else:
            prepared = False
            checked = -900.0
        except Exception:
          prepared = updater.prepared_release() is not None
          checked = time.monotonic() - 840
        await asyncio.sleep(.5 if prepared else 10)

    task = asyncio.create_task(work())
    yield
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

  app.cleanup_ctx.append(updates)

  async def parallax_updates(app):
    async def monitor():
      sync = updater.ParallaxSync()
      while True:
        await asyncio.sleep(.5)
        await asyncio.to_thread(sync.poll)

    task = asyncio.create_task(monitor())
    try:
      yield
    finally:
      task.cancel()
      await asyncio.gather(task, return_exceptions=True)

  app.cleanup_ctx.append(parallax_updates)
  return app


def main():
  from aiohttp import web

  os.umask(0o077)
  web.run_app(application(), host='0.0.0.0', port=8787, access_log=None, print=None)


if __name__ == '__main__':
  if sys.argv[1:] == ['--road-cpu']:
    run_road_cpu()
  else:
    main()

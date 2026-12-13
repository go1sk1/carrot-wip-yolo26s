/* Controller-confirmed target contributions. No vehicle commands. */
(function(root){
 'use strict';
 const finite=Number.isFinite,fmt=(v,n=3)=>finite(v)?v.toFixed(n):'확인 대기';
 const signed=(v,n)=>finite(v)?(v>0?'+':'')+v.toFixed(n):'확인 대기';
 const reasons={driver_turn_disabled:'사거리 회전 보정 꺼짐 · 후보 기록',status_timeout:'통신 지연 · 보정 일시중지',session_not_armed:'보조 세션 꺼짐',native_control_inactive:'주행보조 비활성',native_longitudinal_unavailable:'콤마 종방향 제어 비활성',source_checks_failed:'차량 신호 확인 대기',driver_override:'운전자 개입',stale_request:'인식 결과 유효시간 경과',native_limits_or_no_increment:'기존 제어 한계 또는 추가 보정 불필요',observing:'보정 조건 대기',no_request:'보정 요청 없음',applied_to_control_target:'제어 목표에 반영',not_configured:'보조 설정 확인 필요',observation_unavailable:'사용 가능한 인식 결과 수신 대기',stale_or_future_source:'촬영 시각 기준 200ms 초과 또는 시각 불일치',source_frame_unavailable:'원본 카메라·모델 프레임 정합 대기',source_timestamp_mismatch:'원본 촬영 시각 불일치',connection_or_timeout:'콤마 연결 또는 응답 지연',observation_rejected:'인식 결과 검증 거절',observation_upload_timeout:'인식 결과 전송 시간 초과',receiving:'인식 결과 수신 정상'};
 Object.assign(reasons,{calibration_unavailable:'카메라 보정 정보 수신·완료 대기',invalid_calibration:'카메라 보정값 범위 확인 필요',unknown_camera_intrinsics:'카메라 센서 정보 확인 필요',cropped_or_invalid_image:'카메라 원본 영상 비율 불일치',invalid_detection_box:'객체 영역 좌표 검증 거절',invalid_detection:'객체 분류·신뢰도 검증 거절',invalid_detections:'객체 목록 형식 확인 필요',ambiguous_track_identity:'객체 추적 번호 중복·오류',invalid_mask_size:'도로·차선 마스크 크기 불일치',invalid_mask_length:'도로·차선 마스크 데이터 불일치',source_path_unavailable:'원본 주행 경로 확인 대기',invalid_observation_identity:'인식 모델·세션 정보 불일치',invalid_frame_id:'원본 프레임 번호 오류',duplicate_or_reordered_observation:'중복되거나 순서가 지난 인식 결과'});
 Object.assign(reasons,{selfdrive_inactive:'주행보조 꺼짐',driver_or_vehicle_gate:'운전자·차량 조건 대기',model_or_source_invalid:'주행모델·차량 신호 대기',invalid_vehicle_speed:'속도 신호 확인 필요',gear_not_forward:'전진 기어 대기',stale_or_future_observation:'인식 유효시간 경과 또는 시각 불일치',confirming_visual_path:'연속 차선 확인 중',visual_path_centered:'추가 조향 불필요',visual_boundaries_missing:'차선·도로 경계 확인 대기',lateral_unavailable:'조향 보정 조건 대기',limited_view_traffic:'주변 차량 확인 중',turn_direction_conflict:'회전 방향 불일치'});
 const reasonText=code=>reasons[code]||(typeof code==='string'&&/^[a-z0-9_]{1,80}$/.test(code)?'검증 코드: '+code:'인식 결과 확인 대기');
 reasons.source_path_waiting='원본 전방 경로 대기';
 Object.assign(reasons,{response_timeout:'콤마 응답 시간 초과',stream_disconnected:'USB 입력 연결 끊김',expired_before_send:'전송 전 유효시간 경과',invalid_receipt:'응답 형식 오류',receipt_mismatch:'응답 프레임 또는 세션 불일치'});
 function recentText(counts){
  const parts=[['accepted','수락'],['late','지연'],['rejected','거절'],['skipped','생략'],['unconfirmed','미확인']];
  if(!counts||!parts.every(([key])=>Number.isInteger(counts[key])&&counts[key]>=0))return '';
  const total=parts.reduce((sum,[key])=>sum+counts[key],0);
  if(total<1||total>20)return '';
  return '최근 '+total+'건 '+parts.filter(([key])=>key==='accepted'||counts[key]).map(([key,label])=>label+' '+counts[key]).join(' · ');
 }
 function liveInput(input,measured,timing,predicted,noReply){
  const recent=recentText(input.recent);
  // Narrow screens show the fault before the rolling count and timings.
  const line=(detail,times)=>[detail,recent,times].filter(Boolean).join(' | ');
  if(predicted)return line('전송 생략 · 도착 지연 예상'+(finite(input.estimated_arrival_ms)?' '+fmt(input.estimated_arrival_ms,1)+'ms':''));
  if(input.reason==='expired_before_send')return line(reasonText(input.reason)+' · 전송 생략');
  if(noReply)return line(reasonText(input.reason)+timing);
  const times=measured?'수신 '+fmt(input.ingress_age_ms,1)+'ms · 검사 '+fmt(input.check_age_ms,1)+'ms':
   finite(input.source_age_ms)?'촬영 후 '+fmt(input.source_age_ms,1)+'ms':'';
  let detail=reasonText(input.reason);
  if(input.accepted===true&&input.reason==='receiving')detail=recent?'':'수락';
  if(input.accepted===false){
   if(input.reason==='stale_or_future_source'&&finite(input.source_age_ms)&&input.source_age_ms>=200){
    const stage=!measured?'':input.ingress_age_ms>=200?'도착 시 ':input.check_age_ms>=200?'검사 시 ':'검사 후 ';
    detail=stage+'기한 경과 · 폐기';
   }else detail='거절 · '+detail;
  }
  return line(detail,times?times+' / 200ms'+timing:'');
 }
 function axis(value,name,elapsed){
  const item=value?.[name],s=item?.sample,scope=name==='lateral'?'lateral_target_after_curvature_limit':'longitudinal_target';
  const fresh=item?.fresh===true&&finite(item.age_ms)&&item.age_ms+elapsed<=750&&item.age_ms>=0;
  const valid=s?.formatVersion===1&&s.valid===true&&s.scope===scope&&[s.nativeValue,s.finalValue,s.deltaValue].every(finite)&&Math.abs((s.finalValue-s.nativeValue)-s.deltaValue)<1e-8;
  return {sample:s,known:fresh&&valid,active:fresh&&valid&&s.applied===true&&Math.abs(s.deltaValue)>1e-15};
 }
 function view(value,options={}){
  const recorded=options.recorded===true,elapsed=recorded?0:Math.max(0,options.elapsed_ms||0);
  const ok=value?.schema==='sidevision-control-application-v1'&&value.available===true;
  const lat=axis(ok?value:null,'lateral',elapsed),lon=axis(ok?value:null,'longitudinal',elapsed);
  const active=lat.active||lon.active,requested=(lat.known&&lat.sample.requested)||(lon.known&&lon.sample.requested);
  const result={active,mode:active?'applied':requested?'requested':'waiting',state:active?'YOLO 제어 목표에 반영 중':requested?'YOLO 요청 있음 · 추가 반영 없음':'YOLO 실제 반영 데이터 대기',
   lateral:'조향: 확인 대기',longitudinal:'감속: 확인 대기',totals:'세션 개입 시간: 확인 대기',response:'실측 차량 반응: 수신 대기'};
  if(lat.known){const s=lat.sample;result.lateral='조향 Δ '+signed(s.deltaValue,7)+' 1/m · 횡가속도 환산 '+signed(s.lateralAccelerationDelta,3)+' m/s²\n기본 '+signed(s.nativeValue,7)+' → 최종 '+signed(s.finalValue,7)+' 1/m · '+(reasons[s.reason]||s.reason)}
  if(lon.known){const s=lon.sample;result.longitudinal='추가 감속 '+fmt(Math.max(0,-s.deltaValue))+' m/s²\n기본 '+signed(s.nativeValue,3)+' → 최종 '+signed(s.finalValue,3)+' m/s² · '+(reasons[s.reason]||s.reason)}
  if(!active&&!requested&&(lat.known||lon.known))result.state='YOLO 추가 반영 없음 · 최신 제어 목표 확인';
  // Control samples and camera receipts are separate timelines. A single
  // rejected image cannot explain an earlier controller decision.
  const live=!recorded&&ok&&value.armed===true&&!!value.session_id;
  if(live&&!active){
   const axes=[lat,lon].filter(a=>a.known&&a.sample.sessionId===value.session_id);
   if(requested)result.state='YOLO 보정 요청 · 목표 변경 없음';
   else if(axes.length===2)result.state='YOLO 기본 목표 유지 · 보정 요청 없음';
   else result.state='YOLO 제어 상태 확인 중';
   const gate=axes[0]?.sample.requestReason;
   const matching=axes.length===2&&axes.every(a=>a.sample.requestReason===gate);
   if(!requested&&matching&&['selfdrive_inactive','model_or_source_invalid','invalid_vehicle_speed','gear_not_forward','driver_override'].includes(gate)){
    result.state='YOLO 보정 대기 · '+reasonText(gate);
   }else if(requested){
    const asks=axes.filter(a=>a.sample.requested),reason=asks[0]?.sample.reason;
    if(asks.length&&asks.every(a=>a.sample.reason===reason)&&
       ['stale_request','native_limits_or_no_increment','driver_override','source_checks_failed','native_control_inactive','native_longitudinal_unavailable'].includes(reason))
     result.state='YOLO 보정 요청 · '+reasonText(reason);
   }else if(axes.length===2){
    const reason=axes[0].sample.reason;
    const blocked=['stale_request','stale_or_future_observation','observation_unavailable','source_checks_failed','driver_override','native_control_inactive'];
    if(reason===axes[1].sample.reason&&blocked.includes(reason))
     result.state='YOLO 보정 대기 · '+reasonText(reason);
    else if(matching&&['stale_or_future_observation','observation_unavailable'].includes(gate))
     result.state='YOLO 보정 대기 · '+reasonText(gate);
    else if(axes.some(a=>a.sample.reason==='visual_path_centered')&&axes.every(a=>['visual_path_centered','no_request','observing'].includes(a.sample.reason)))
     result.state='YOLO 기본 목표 유지 · '+reasonText('visual_path_centered');
   }
  }
  const input=value?.input, inputFresh=input?.fresh===true&&finite(input.age_ms)&&input.age_ms>=0&&input.age_ms+elapsed<=1500;
  result.input='촬영 → 콤마 수신 지연: 측정 대기';
  if(inputFresh){
   const noReply=['connection_or_timeout','response_timeout','stream_disconnected','invalid_receipt','receipt_mismatch'].includes(input.reason);
   const expired=input.reason==='expired_before_send', predicted=input.reason==='predicted_late';
   const measured=finite(input.ingress_age_ms)&&finite(input.check_age_ms)&&finite(input.source_age_ms)&&
    0<=input.ingress_age_ms&&input.ingress_age_ms<=input.check_age_ms&&input.check_age_ms<=input.source_age_ms;
   const checked=measured?input.check_age_ms:input.source_age_ms;
   const late=input.reason==='stale_or_future_source'&&finite(checked)&&checked>200;
   const link=input.transport==='websocket'?'USB 전용':input.transport==='http'?'HTTP':'';
   const timing=link&&finite(input.round_trip_ms)&&!expired?' · '+link+(noReply?' 대기 ':' 왕복 ')+fmt(input.round_trip_ms,0)+'ms':'';
   if(live){
    result.input=liveInput(input,measured,timing,predicted,noReply);
    result.inputWarning=input.accepted===false;
   }else{
    result.input=finite(input.source_age_ms)?'촬영 → 콤마 수신 '+fmt(input.source_age_ms,0)+'ms / 허용 200ms'+timing+' · '+reasonText(input.reason):reasonText(input.reason)+timing;
    if(measured&&!noReply)result.input='촬영 → 콤마 수신 '+fmt(input.ingress_age_ms,1)+'ms · 검사 '+fmt(checked,1)+'ms / 허용 200ms'+timing+' · '+reasonText(input.reason);
    if(predicted)result.input='촬영 → 콤마 도착 예상 '+(finite(input.estimated_arrival_ms)?fmt(input.estimated_arrival_ms,1)+'ms':'시간 초과')+' / 허용 200ms · 전송 생략';
    if(!active&&!requested&&input.accepted===false){
     if(predicted)result.state='YOLO 전송 보류 · 새 프레임 대기';
     else if(late)result.state='YOLO 입력 시간 초과 · 해당 프레임 폐기';
     else result.state=noReply?'YOLO 입력 응답 미확인':expired?'YOLO 입력 전송 만료':'YOLO 입력 거절 · '+reasonText(input.reason);
    }
    if(!active&&!requested&&input.accepted===true&&input.reason==='source_path_waiting')result.state='YOLO 입력 수신 정상 · 원본 전방 경로 대기';
   }
  }else if(!recorded&&input){
   result.input=input.fresh===true?'인식 결과 갱신 대기':reasons[input.reason]||'인식 결과 수신 대기';
  }
  const summary=[];
  for(const [name,label,unit,n] of [['lateral','조향','1/m',7],['longitudinal','감속','m/s²',3]]){
   const s=ok?value[name]?.sample:null;
   if(s?.summarySessionId&&[s.appliedSeconds,s.observedSeconds,s.peakAbsDelta].every(finite)&&s.observedSeconds>=0&&s.appliedSeconds>=0&&s.appliedSeconds<=s.observedSeconds+.001){
    const percent=s.observedSeconds>0?100*s.appliedSeconds/s.observedSeconds:0;
    summary.push(label+' '+fmt(s.appliedSeconds,2)+'초 / '+fmt(s.observedSeconds,2)+'초 ('+fmt(percent,1)+'%) · 최대 Δ '+fmt(s.peakAbsDelta,n)+' '+unit);
   }
  }
  // The explicit session state is independent of the 750 ms lifetime of
  // measured values. Never imply a lost connection or revive a stale axis.
  const off=!recorded&&ok&&value.armed===false&&input?.reason==='session_not_armed'&&elapsed<=1500&&!active&&!requested;
  if(off){
   result.state='YOLO 트랙 보조 꺼짐';
   result.input=lat.known||lon.known?'콤마 제어 목표 수신 중':'콤마 제어 목표 갱신 대기';
  }
  if(summary.length)result.totals=(!off&&(lat.known||lon.known)?'세션 개입 · ':'마지막 수신 요약 · ')+summary.join(' | ');
  const v=ok?value.vehicle:null;
  if(v?.fresh===true&&finite(v.age_ms)&&v.age_ms+elapsed<=750&&finite(v.steeringAngleDeg)&&finite(v.aEgo))result.response='실측 조향각 '+signed(v.steeringAngleDeg,1)+'° · 가속도 '+signed(v.aEgo,3)+' m/s²';
  const notice=ok&&value.armed&&value.session_id&&elapsed<=1500?value.notice:null;
  if(notice&&notice.session_id===value.session_id&&['좌회전 보정','우회전 보정'].includes(notice.label)&&
     finite(notice.age_ms)&&notice.age_ms>=0&&notice.age_ms+elapsed<3000)
    result.lateral=notice.label+' · '+result.lateral;
  if(recorded){result.state='기록 시점 · '+(value?result.state:'실제 반영 수치가 없는 과거 기록');result.mode=active?'applied':'recorded'}
  return result;
 }
 function render(value,options={}){
  const v=view(value,options),doc=options.document||root.document;if(!doc)return v;
  for(const [id,key] of [['appliedState','state'],['appliedInput','input'],['appliedLateral','lateral'],['appliedLongitudinal','longitudinal'],['appliedTotals','totals'],['appliedResponse','response']]){const e=doc.getElementById(id);if(e&&e.textContent!==v[key])e.textContent=v[key]}
  const line=doc.getElementById('appliedInput');
  if(line){
   line.dataset.warning=v.inputWarning?'yes':'no';
   line.title=v.input;
  }
  const p=doc.getElementById('appliedPanel');if(p&&p.dataset.mode!==v.mode)p.dataset.mode=v.mode;
  return v;
 }
 root.SidevisionApplication={view,render};
})(globalThis);

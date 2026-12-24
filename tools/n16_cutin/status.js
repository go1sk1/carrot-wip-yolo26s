(() => {
  'use strict';
  const bar = document.createElement('section');
  bar.className = 'n16c-bar';
  bar.dataset.phase = 'waiting';
  bar.setAttribute('role', 'status');
  bar.setAttribute('aria-live', 'polite');
  const title = document.createElement('strong');
  title.className = 'n16c-title';
  title.textContent = 'YOLO26s 연결 확인 중';
  const detail = document.createElement('span');
  detail.className = 'n16c-detail';
  const side = document.createElement('span');
  side.className = 'n16c-side';
  bar.append(title, side, detail);

  // The archived viewer restores the details preference before this deferred script runs.
  // Keep one live region, even when the user gives both cameras the full width.
  const details = document.getElementById('screenDetails');
  const footerState = document.getElementById('state');
  const radarTotals = document.createElement('div');
  radarTotals.id = 'n16RadarTotals';
  const radarInfo = document.createElement('span');
  const radarCounts = document.createElement('span');
  radarTotals.append(radarInfo, radarCounts);
  details?.prepend(radarTotals);
  function placeStatus() {
    if (details && !details.hidden) details.prepend(bar);
    else if (footerState) footerState.after(bar);
  }
  placeStatus();
  if (details) new MutationObserver(placeStatus).observe(details, {attributes:true, attributeFilter:['hidden']});
  let lastGood = 0, count = null, at = 0, fps = null;
  const number = value => typeof value === 'number' && Number.isFinite(value);
  const saveBanner = document.createElement('section');
  saveBanner.id = 'n16SaveBanner';
  saveBanner.hidden = true;
  saveBanner.setAttribute('role','status');
  saveBanner.setAttribute('aria-live','polite');
  const saveLabel = document.createElement('strong');
  const savePercent = document.createElement('span');
  const saveMeter = document.createElement('progress');
  saveMeter.max = 100;
  saveMeter.setAttribute('aria-label','주행기록 저장 진행률');
  saveBanner.append(saveLabel,savePercent,saveMeter);
  document.body.prepend(saveBanner);
  function showRecording(value) {
    const current = value && number(value.updated) && value.boot_id;
    if (!current) { saveBanner.hidden = true; return; }
    const saving = value.state === 'saving';
    const complete = value.state === 'complete';
    const justSaved = complete && number(value.age_ms) && value.age_ms<6000;
    const failed = value.state === 'error';
    saveBanner.hidden = !(saving || justSaved || failed);
    saveBanner.dataset.state = value.state;
    saveLabel.textContent = saving ? '주행기록 저장중입니다' : failed ? (value.error||'주행기록 저장 상태를 확인해 주세요') : '주행기록 저장 완료';
    const percent = number(value.percent) ? Math.max(0,Math.min(100,value.percent)) : 0;
    savePercent.textContent = failed ? '' : percent+'%';
    saveMeter.hidden = failed;
    saveMeter.value = percent;
  }
  function paintEstimate(ctx, box, width) {
    const [x, y, right, bottom] = box;
    ctx.save();
    ctx.setLineDash([5, 3]);
    ctx.strokeStyle = '#a1e6c1';
    ctx.lineWidth = Math.max(2, width / 320);
    ctx.strokeRect(x, y, right - x, bottom - y);
    ctx.restore();
  }
  // The viewer matched a crop on this JPEG. It is neither another YOLO
  // measurement nor a reason to keep a notice, a lane or a confidence score.
  function checkedImage(f,camera,id,capture,at,width,height){
    const t=f.image_tracks;
    if(!t||!f.session||t.session!==f.session||t.camera!==camera||
       !Number.isSafeInteger(capture)||capture<=0||t.capture_ns!==capture||
       t.frame!==id||!Number.isSafeInteger(id)||!Number.isSafeInteger(t.reviewed)||
       t.reviewed<0||t.reviewed>=id||id-t.reviewed>80||
       !number(at)||performance.now()>=at+240||!Array.isArray(t.boxes)||t.boxes.length>12)return null;
    const detections=[];
    for(const d of t.boxes){
      if(!Array.isArray(d?.box)||d.box.length!==4||!d.box.every(number)||
         !Number.isSafeInteger(d.source_frame)||d.source_frame<0||d.source_frame>t.reviewed||
         ![360,2200,4000].includes(d.limit_ms)||id-d.source_frame>d.limit_ms/50||
         !number(d.age_ms)||d.age_ms<=0||d.age_ms>=d.limit_ms)return null;
      const [x,y,r,b]=d.box;
      if(x<0||y<0||r>width||b>height||x>=r||y>=b||typeof d.label!=='string'||d.label.length>8)return null;
      detections.push({box:d.box,label:d.label,estimated:true,image_match:true,
        corroborated:camera==='wide'&&(d.native_center===true||d.paired_match===true)&&id-d.source_frame<=3&&d.age_ms<=160,
        stopped:d.confirmed_stop===true&&d.limit_ms>360,expires:at+Math.min(240,d.limit_ms-d.age_ms)});
    }
    return {source:t.reviewed,detections,expires:at+240};
  }
  function visibleTracks(checked,now){
    // An empty list is meaningful. A failed appearance check must not
    // expose an older one-frame grace box underneath it.
    const rows=checked.detections.filter(d=>d.expires>now);
    const expires=Math.min(checked.expires,...rows.map(d=>d.expires));
    return {rows,expires};
  }
  function supplement(measured,tracks){
    if(!measured?.some(d=>!d.estimated&&!d.detail))return measured;
    const distinct=(t,d)=>{
      const [l,y,r,b]=t.box;
      const [x,top,right,bottom]=d.box;
      const area=Math.max(0,Math.min(r,right)-Math.max(l,x))*Math.max(0,Math.min(b,bottom)-Math.max(y,top));
      return area<.10*((r-l)*(b-y)+(right-x)*(bottom-top)) &&
        area<.50*Math.min((r-l)*(b-y),(right-x)*(bottom-top));
    };
    // An older velocity estimate might already have expired. It must
    // neither suppress a checked crop nor become a second rectangle.
    const extra=tracks.filter(t=>t.stopped&&measured.every(d=>d.estimated||distinct(t,d)));
    return extra.length?measured.filter(d=>!d.estimated||extra.every(t=>distinct(t,d))).concat(extra):measured;
  }
  function paintImageBox(ctx,d,width,tags){
    const [x,y,r,b]=d.box;
    ctx.save();
    ctx.setLineDash([16,2]);
    ctx.lineWidth=width===384?1.8:Math.max(2,width/420);
    ctx.strokeStyle=width===384?'#8df9ae':'#81f6b2';
    ctx.strokeRect(x,y,r-x,b-y);
    ctx.restore();
    if(d.label&&(width>384||r-x>=44))tags.push({
      box:d.box,text:d.label+' 추적',priority:-1,bg:width===384?'#0d2a20e8':'#102c24',fg:width===384?'#b7ffd5':'#afffd0'
    });
  }
  // Layout lives for one camera paint only. Positions are in full sensor pixels,
  // including the translated wide crop. Never move or discard a detector box.
  function paintLabels(ctx, tags, obstacles, width, top, bottom, height, laneMark) {
    if (!tags.length) return;
    const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
    const occupied = [];
    const overlaps = ([l,t,r,b], [x,y,u,v]) => l < u+1 && r+1 > x && t < v+1 && b+1 > y;
    const free = rect => !occupied.some(other => overlaps(rect, other));
    // Give current alerts first choice. Keep equal-priority labels in spatial
    // order so fluctuating confidence cannot reshuffle adjacent cars.
    tags.sort((a,b) => b.priority-a.priority || a.box[0]-b.box[0]);
    const placed = [];
    ctx.save();
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    for (const tag of tags) {
      const [x,y,r,b] = tag.box;
      const w = Math.ceil(ctx.measureText(tag.text).width)+8;
      if (w > width || height > bottom-top) continue;
      const cx = (x+r)/2;
      const step = height+3;
      const candidates = [y-step, y-step*2, b+3, y-step*3, b+step+3, y-step*4, b+step*2+3, y-step*5];
      let slot;
      for (const row of candidates) {
        if (row < top || row+height > bottom) continue;
        for (const shift of [.5,.8,.2,1,0,1.2,-.2]) {
          const left = clamp(Math.round(cx-w*shift), 0, width-w);
          const rect = [left,row,left+w,row+height];
          if (free(rect) && !obstacles.some(other => overlaps(rect, other))) {
            slot = rect;
            break;
          }
        }
        if (slot) break;
      }
      // Cars on a diagonal can leave a free gap between the rows above.
      // Try the actual edges of nearby captions before skipping a label.
      if (!slot) {
        const edges = [top+1, bottom-height-1];
        for (const [,t,,u] of occupied) edges.push(t-height-2, u+2);
        edges.sort((a,b) => Math.abs(y-a-height)-Math.abs(y-b-height));
        for (const row of edges) {
          if (row<top || row+height>bottom || (row < b && row+height > y)) continue;
          for (const shift of [.5,1,0,1.25,-.25]) {
            const left=clamp(Math.round(cx-w*shift),0,width-w);
            const rect=[left,row,left+w,row+height];
            if (free(rect) && !obstacles.some(other => overlaps(rect,other))) {
              slot=rect;
              break;
            }
          }
          if (slot) break;
        }
      }
      // A nearby bus can span the entire crop. Use its inside edge if
      // necessary. Never mask an existing caption or the virtual lane mark.
      if (!slot) {
        const left = clamp(cx-w/2, 0, width-w);
        const start = clamp(y+3,top,bottom-height);
        for (let row=start; row+height<=bottom; row+=height+2) {
          const rect = [left,row,left+w,row+height];
          if (free(rect) && !obstacles.some(other => other!==tag.box && overlaps(rect,other))) {
            slot = rect;
            break;
          }
        }
      }
      if (!slot) {
        // At a cropped edge, nested detections may leave no clear background.
        // Keep the caption near its box, above the first free row of text.
        const anchor=clamp(y,top,bottom-height);
        const rows=[anchor];
        for (let offset=height+2; offset<bottom-top; offset+=height+2) rows.push(anchor-offset,anchor+offset);
        for (const row of rows) {
          if (row<top || row+height>bottom) continue;
          const left=clamp(cx-w/2,0,width-w);
          const rect=[left,row,left+w,row+height];
          if (free(rect) && (!laneMark || !overlaps(rect,laneMark))) {
            slot=rect;
            break;
          }
        }
      }
      if (!slot) continue;
      occupied.push(slot);
      placed.push({tag,slot});
      const [l,t,u,v] = slot;
      if (v < y-4 || t > b+4 || ((v < y || t > b) && (cx < l || cx > u))) {
        ctx.beginPath();
        ctx.moveTo(cx, v < y ? y : b);
        ctx.lineTo(clamp(cx,l+3,u-3), v < y ? v : t);
        ctx.lineWidth=1;
        ctx.strokeStyle=tag.fg;
        ctx.stroke();
      }
    }
    for (const {tag,slot:[l,t,r,b]} of placed) {
      ctx.fillStyle=tag.bg;
      ctx.fillRect(l,t,r-l,b-t);
      ctx.fillStyle=tag.fg;
      ctx.fillText(tag.text,l+4,(t+b)/2);
    }
    ctx.restore();
  }

  window.n16PaintWideDetections = (ctx, frame, top, bottom, laneMark) => {
    const {width, detections} = frame;
    const obstacles = laneMark ? [laneMark] : [], tags = [];
    ctx.save();
    ctx.font = 'bold '+Math.max(12, Math.round(width/42))+'px sans-serif';
    for (const d of detections || []) {
      if (!Array.isArray(d.box) || d.box.length!==4 || !d.box.every(number)) continue;
      const [x,y,r,b]=d.box;
      if (b<=top || y>=bottom || r<=x || b<=y) continue;
      obstacles.push(d.box);
      if (d.image_match) {paintImageBox(ctx,d,width,tags);continue}
      if (window.n16PaintCutinBox(ctx,d,width,tags)) continue;
      ctx.strokeStyle='#81f6b2';
      ctx.lineWidth=Math.max(2,width/420);
      ctx.strokeRect(x,y,r-x,b-y);
      if (d.label && number(d.confidence)) tags.push({
        box:d.box, text:d.label+' '+Math.round(d.confidence*100)+'%', priority:0, bg:'#102c24', fg:'#afffd0'
      });
    }
    paintLabels(ctx,tags,obstacles,width,top,bottom,Math.max(18,Math.round(width/29)),laneMark);
    ctx.restore();
    return true;
  };


  // The preserved page paints ordinary detections. Highlight only the matching
  // vehicle in this overlay, independently of the longer-lived notice above it.
  window.n16PaintCutinBox = (ctx, detection, width, tags) => {
    // Short display-only bridge. Never paint a previous alert or confidence.
    if (detection.estimated === true) {
      paintEstimate(ctx, detection.box, width);
      return true;
    }
    const state = detection.cutin_state;
    const confirmed = state === 'confirmed';
    if (!confirmed && state !== 'approach' && state !== 'entering') return false;
    const [x, y, right, bottom] = detection.box;
    const label = detection.label + ' ' + Math.round(detection.confidence * 100) + '%';
    ctx.save();
    ctx.strokeStyle = confirmed ? '#ff3535' : '#ffeb3b';
    ctx.lineWidth = Math.max(3, width / 320);
    ctx.strokeRect(x, y, right - x, bottom - y);
    const bg = confirmed ? '#921b23' : '#372e00';
    const fg = confirmed ? '#ffffff' : '#ffeb3b';
    if (tags) {
      tags.push({box:detection.box,text:label,priority:confirmed?2:1,bg,fg});
      ctx.restore();
      return true;
    }
    // Legacy page, without a frame-level layout pass.
    const labelWidth = ctx.measureText(label).width + 8;
    const left = Math.max(0, Math.min(x, width - labelWidth));
    const baseline = Math.max(25, y - 6);
    ctx.fillStyle = bg;
    ctx.fillRect(left, baseline - 25, labelWidth, 30);
    ctx.fillStyle = fg;
    ctx.fillText(label, left + 4, baseline);
    ctx.restore();
    return true;
  };
  // Both overlays receive full-camera pixels. The wide canvas translates
  // to the visible band. Never move the 30 m mark to a shorter path.
  window.n16PaintVirtual=(c,v,w,h,top=0)=>{
    if(!document.getElementById('showLane')?.checked||!v||!number(v.range_m)||v.range_m<6||v.range_m>30||
        !Array.isArray(v.lines)||v.lines.length!==2||!v.lines.every(line=>Array.isArray(line)&&line.length>=3&&
          line.length<=33&&line.every(p=>Array.isArray(p)&&p.length===2&&p.every(number))))return;
    const [a,b]=v.lines.map(line=>line[line.length-1]);
    const visible=p=>p[0]>=0&&p[0]<w&&p[1]>=top&&p[1]<h;
    let labelMark;
    const mark=v.range_m===30&&visible(a)&&visible(b)&&a[0]<b[0];
    const scale=w/384;
    c.save();
    c.lineJoin='round';
    for(const [color,weight] of [['rgba(0,30,45,.78)',3.1],['#57e9ff',1.55]]){
      c.strokeStyle=color;c.lineWidth=weight*scale;c.setLineDash([4*scale,3*scale]);
      for(const line of v.lines){
        c.beginPath();
        for(let i=line.length-1;i>=0;i--){
          const [x,y]=line[i];
          if(i===line.length-1)c.moveTo(x,y);else c.lineTo(x,y);
        }
        c.stroke();
      }
      if(mark){
        c.setLineDash([]);c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke();
      }
    }
    if(mark){
      const x=b[0]+5*scale,y=b[1];
      c.font='bold '+(11*scale)+'px sans-serif';
      c.textBaseline='middle';c.textAlign='left';
      if(x+33*scale<w){
        c.fillStyle='rgba(0,26,42,.90)';c.fillRect(x,y-7*scale,33*scale,14*scale);
        labelMark=[x,y-7*scale,x+33*scale,y+7*scale];
        c.fillStyle='#87f3ff';c.fillText('30 m',x+3*scale,y+.5*scale);
      }
    }
    c.restore();
    return labelMark;
  };
  window.n16PaintLanes=(ctx,frame,width,height)=>{
    const lanes=frame.native_comparison?.lanes_pixels;
    if(ctx.canvas.id!=='roadOverlay'||!Array.isArray(lanes)||lanes.length!==2||lanes.some(line=>line.length<3))return;
    if(!lanes.every(line=>line.every(p=>p.length===2&&p.every(number))))return;
    ctx.save();ctx.scale(width/frame.width,height/frame.height);
    const line=points=>{points.forEach(([x,y],i)=>{if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y)})};
    if(document.getElementById('showRoad')?.checked){
      ctx.beginPath();line([...lanes[0],...lanes[1].slice().reverse()]);
      ctx.closePath();ctx.fillStyle='rgba(66,221,143,.20)';ctx.fill();
    }
    if(document.getElementById('showLane')?.checked){
      ctx.strokeStyle='#ffe26b';ctx.lineWidth=2;
      for(const points of lanes){ctx.beginPath();line(points);ctx.stroke()}
    }
    ctx.restore();
  };
  // WebView pays for a round trip through blob storage on each of the
  // two live JPEG streams. Reuse the existing inline image decoder for
  // small packets only. The wire format, ACKs and expiry clocks are unchanged.
  window.n16InlineJPEG=(mode,frame,bytes)=>{
    if(mode!=='video'&&mode!=='road')return false;
    if(!document.documentElement.classList.contains('carrotNativeApp')||
       !(bytes instanceof Uint8Array)||!bytes.length||bytes.length>(mode==='road'?20480:32768))return false;
    const target=mode==='road'?frame.road_video:frame;
    if(!target||typeof target!=='object'||frame.marks_only)return false;
    let data='';
    for(let i=0;i<bytes.length;i+=8192)data+=String.fromCharCode.apply(null,bytes.subarray(i,i+8192));
    target.jpeg=btoa(data);
    return true;
  };

  // The two sockets can arrive in either order. Keep a short history
  // of marks and at most one decoded exposure. Never block receipt,
  // acknowledgements, alerts or the independent road canvas.
  let wideImage, wideExpiry, pendingWide, detailExpiry;
  function freshDetails(value, repaint, previous){
    clearTimeout(detailExpiry);
    const items=value?.frame?.detections;
    if(!Array.isArray(items)||!items.some(item=>item.detail||(previous&&item.exact_only)))return value;
    const age=value.age+performance.now()-value.arrived;
    const detections=items.filter(item=>{
      if(previous&&item.exact_only)return false;
      if(!item.detail)return true;
      const left=160-item.age_ms-age;
      if(previous||!(left>0))return false;
      detailExpiry=setTimeout(repaint,Math.ceil(left));
      return true;
    });
    return {...value,frame:{...value.frame,detections}};
  }
  const regularWide=dt=>dt>=20&&dt<=70; // 50 ms feed, allow 20 ms late.
  function releaseWide(item,discard=false){
    if(item!==pendingWide)return;
    pendingWide=undefined;
    clearTimeout(item.timer);
    if(discard||document.hidden||performance.now()-item.at>=240)item.close();
    else item.present();
  }
  // Only consecutive, visible canvas calls count. Send numbers on the
  // existing status read, never a separate poll, a JPEG or a vehicle id.
  let drawSession, sampleGroup;
  const drawings=[null,null,null,null];
  function resetDrawings(){
    drawings.fill(null);
    drawSession=null;
    sampleGroup=Math.floor(Math.random()*4294967296);
  }
  document.addEventListener('visibilitychange',resetDrawings);
  function drawn(slot,session,id){
    if(document.hidden||!Number.isInteger(id)||id<=0||id>=4294967296||typeof session!=='string')return;
    if(session!==drawSession){
      if(slot%2||!/^[0-9a-f]{32}$/.test(session))return;
      resetDrawings();drawSession=session;
    }
    const now=performance.now(), last=drawings[slot];
    if(slot%2&&drawings[slot-1]?.[0]!==id)return;
    if(last&&id===last[0])return;
    if(last&&id<last[0]){
      if(slot%2)return;
      resetDrawings();drawSession=session;
    }
    const prev=drawings[slot], gap=prev?now-prev[1]:0;
    drawings[slot]=[id,now,(prev?.[2]||0)+1,(prev?.[3]||0)+Number(gap>=100),Math.max(prev?.[4]||0,gap)];
  }
  function viewHeaders(){
    if(document.hidden)return {};
    const headers={'X-N16-View':'pair'}, now=performance.now();
    if(drawSession&&[0,2].some(i=>drawings[i]&&now-drawings[i][1]<2000)){
      const rows=drawings.map(row=>row&&row.map(Math.round));
      headers['X-N16-Cadence']=JSON.stringify([parseInt(drawSession.slice(-8),16),sampleGroup,Math.round(now),...rows]);
    }
    return headers;
  }
  const wideHistory=[];
  const numbered=f=>Number.isSafeInteger(f?.source_frame_id)&&f.source_frame_id>=0;
  window.n16Wide={
    stage(f,age,present,close){
      if(pendingWide){
        releaseWide(pendingWide,pendingWide.session!==f.session||pendingWide.id===f.source_frame_id);
        return false;
      }
      const now=performance.now();
      // A bounded one-picture wait also helps when the previous result was
      // missed. Do not throttle the video: a newer decode flushes the pending
      // image immediately; an exact result already in history needs no wait.
      // The original 240 ms picture age still applies.
      if(!wideImage||!numbered(f)||!f.session||f.session!==wideImage.session||
         f.source_frame_id<=wideImage.id||wideImage.width!==f.width||wideImage.height!==f.height||
         !number(age)||age<0||age>=200||document.hidden||
         wideHistory.some(({frame:r})=>r.session===f.session&&r.source_frame_id===f.source_frame_id&&
           r.width===f.width&&r.height===f.height))return false;
      const item=pendingWide={session:f.session,id:f.source_frame_id,at:now-age,present,close};
      item.timer=setTimeout(()=>releaseWide(item),Math.min(40,200-age));
      return true;
    },
    clear(keepImage=false){
      clearTimeout(wideExpiry);
      clearTimeout(detailExpiry);
      wideHistory.length=0;
      if(wideImage&&!keepImage)wideImage.match=null;
    },
    result(record){
      const f=record.frame;
      if(!numbered(f)){this.clear();return}
      if(wideHistory.length&&wideHistory[0].frame.session!==f.session)this.clear();
      const {session,source_frame_id,width,height,detections}=f;
      const native_comparison={virtual_lane:f.native_comparison?.virtual_lane};
      wideHistory.unshift({frame:{session,source_frame_id,width,height,detections,native_comparison},
        age:record.age,arrived:record.arrived});
      if(wideHistory.length>6)wideHistory.pop();
      const item=pendingWide;
      // Let drawRecognition finish publishing the observation and its
      // original expiry before painting the paired video in this task.
      if(item&&item.session===session&&source_frame_id>=item.id)queueMicrotask(()=>releaseWide(item));
    },
    image(f,age){
      const latest=wideHistory[0]?.frame;
      const leading=wideImage&&latest&&latest.session===wideImage.session&&latest.source_frame_id>wideImage.id;
      const now=performance.now();
      const previous=wideImage?.match;
      const match=f.image_tracks&&number(age)&&age>=0&&!document.hidden&&
        checkedImage(f,'wide',f.source_frame_id,f.capture_ns,now-age,f.width,f.height);
      const recovering=wideImage&&(f.session!==wideImage.session||f.source_frame_id!==wideImage.id+1||
        !regularWide(now-wideImage.at));
      wideImage=numbered(f)?{id:f.source_frame_id,session:f.session,width:f.width,height:f.height,at:now,recovering,match}:null;
      if(wideImage)drawn(0,f.session,wideImage.id);
      // A newer picture can also invalidate boxes already on the canvas.
      return leading||Boolean(previous||match||(wideImage&&latest&&latest.session===wideImage.session));
    },
    select(latest,repaint){
      clearTimeout(wideExpiry);
      wideExpiry=undefined;
      if(!wideImage)return latest;
      const {session,id,width,height}=wideImage;
      const checked=wideImage.match, now=performance.now();
      if(checked&&(now>=checked.expires||document.hidden))wideImage.match=null;
      if(wideImage.match&&(!latest||latest.frame.session===session)){
        // A future result on the other socket must not erase this exposure.
        const newer=wideHistory.find(({frame:f})=>f.session===session&&
          f.source_frame_id>checked.source&&f.source_frame_id<=id);
        const {rows,expires}=visibleTracks(checked,now);
        if(!newer){
          if(!rows.length)return null;
          wideExpiry=setTimeout(repaint,Math.ceil(expires-now));
          return {age:0,arrived:wideImage.at,frame:{session,source_frame_id:id,width,height,detections:rows}};
        }
        const f=newer.frame;
        // A CPU result can confirm the previous exposure just after this
        // JPEG has already passed its own texture check. A missing, weak
        // or ambiguous prior result still cancels the match.
        if(f.source_frame_id===id-1&&f.width===width&&f.height===height){
          const confirmed=rows.filter(t=>{
            if(!t.corroborated)return false;
            const [x,y,r,b]=t.box;
            const overlap=(f.detections||[]).filter(d=>{
              if(d.estimated||!d.exact_only||!number(d.confidence)||d.confidence<.25||d.confidence>1||
                 !Array.isArray(d.box)||d.box.length!==4||!d.box.every(number))return false;
              const [l,u,v,w]=d.box;
              const common=Math.max(0,Math.min(r,v)-Math.max(x,l))*Math.max(0,Math.min(b,w)-Math.max(y,u));
              return common>=.40*((r-x)*(b-y)+(v-l)*(w-u));
            });
            return overlap.length===1;
          });
          if(confirmed.length){
            wideExpiry=setTimeout(repaint,Math.ceil(expires-now));
            return {age:0,arrived:wideImage.at,frame:{session,source_frame_id:id,width,height,detections:confirmed}};
          }
        }
        if(f.source_frame_id===id&&f.width===width&&f.height===height){
          const detections=supplement(f.detections,rows);
          if(detections!==f.detections){
            drawn(1,session,id);
            wideExpiry=setTimeout(repaint,Math.ceil(expires-now));
            return freshDetails({...newer,frame:{...f,detections}},repaint,false);
          }
        }
        wideImage.match=null;
      }
      if(!latest||!numbered(latest.frame))return latest;
      if(latest.frame.session!==session)return null;
      const delta=id-latest.frame.source_frame_id;
      // Keep the normal exact pair and its original recognition clock.
      // Bridge only one consecutive picture while waiting for its result.
      if(delta>1)return null;
      if(delta>=0&&(latest.frame.width!==width||latest.frame.height!==height))return null;
      if(delta===0){
        drawn(1,session,id);
        return freshDetails(latest,repaint,false);
      }
      const match=delta===1?latest:wideHistory.find(({frame:f})=>f.session===session&&f.source_frame_id===id&&
        f.width===width&&f.height===height);
      if(!match)return null;
      const left=(delta===1?90:240)-match.age-(performance.now()-match.arrived);
      if(!(left>0))return null;
      wideExpiry=setTimeout(repaint,Math.ceil(left));
      if(delta<0)drawn(1,session,id);
      return freshDetails(match,repaint,delta===1);
    }
  };

  // The video clock belongs to the camera. Recognition can arrive earlier or later.
  const road = document.getElementById('roadCanvas');
  const layer = document.getElementById('roadOverlay');
  const ageLabel = document.getElementById('overlayAge');
  const radarLabel = document.createElement('strong');
  radarLabel.id='n16Radar';
  document.getElementById('roadPane')?.append(radarLabel);
  const planLabels = {
    radar_gap_brake:'보정 후 감속 목표 추가', radar_gap_hold:'보정 후 감속 보류',
    radar_moving_out:'바깥쪽 이동으로 제외', radar_confirmed_cutin:'보정값으로 감속 판단',
    radar_adequate_gap:'차간거리 충분', radar_native_stronger:'기존 감속 유지'
  };
  let radarTimer;
  function showRadar(value,transfer=0){
    clearTimeout(radarTimer);
    const r=value?.comma_connected&&value.radar;
    const plan=r?.recent_plan;
    const recent=plan&&planLabels[plan.reason]&&number(plan.age_ms)&&plan.age_ms>=0&&plan.age_ms+transfer<1500;
    const current=r&&number(r.age_ms)&&r.age_ms>=0&&r.age_ms+transfer<350;
    const stage=current&&['receiving','matched','corrected'].includes(r.stage)?r.stage:'waiting';
    const label={waiting:r?.state==='unsupported_vehicle'?'설정 확인':'대기',receiving:'수신',matched:'차량 일치',corrected:'보정'}[stage];
    const text='레이더 '+(recent?'최근 판단 반영':label);
    if(radarLabel.textContent!==text)radarLabel.textContent=text;
    radarLabel.dataset.stage=recent?'plan':stage;
    const totals=number(r?.received_frames)&&number(r.matches)&&number(r.corrections);
    const info=recent?'최근 반영 · '+planLabels[plan.reason]:
      totals?'레이더 수신 '+r.received_frames+'프레임':text;
    const counts=totals?'차량 일치 '+r.matches+'회 · 보정 '+r.corrections+'회':'';
    if(radarInfo.textContent!==info)radarInfo.textContent=info;
    if(radarCounts.textContent!==counts)radarCounts.textContent=counts;
    // Do not leave a positive indication on screen if polling stalls.
    if(recent||stage!=='waiting'){
      const ttl=recent?1500-plan.age_ms:350-r.age_ms;
      radarTimer=setTimeout(()=>showRadar(null),Math.min(400,Math.max(1,ttl-transfer)));
    }
  }
  showRadar(null);
  // Only the last *already displayed* picture may bridge a short gap.
  // Both deadlines include transport and decode time. Marks expire separately.
  const roadLiveMs=350, roadBlankMs=1500, roadPairMs=40;
  let roadHeld=false;
  let epoch=0, roadSession, roadIndex=-1, roadCapture, roadAt, newest=-1, activeRoad=null, waiting=null, clearTimer, marksTimer;
  let projection=null, geometry=null, roadContext, nativeContext=false, estimateTimer, roadMatch;
  // If the live model repeatedly trails its own photo, wait only as long
  // as recently observed. One adjacent JPEG may overtake the pending
  // marks. Neither the websocket ACK nor the HTTP cursor waits for them.
  let staged=null, preceding=null, nativeWait=roadPairMs;
  function discardPreceding(){
    clearTimeout(preceding?.timer);
    preceding=null;
  }
  function discardStaged(){
    discardPreceding();
    clearTimeout(staged?.timer);
    staged=null;
  }
  function clearMarks(){
    clearTimeout(marksTimer);
    clearTimeout(estimateTimer);
    projection=null;
    geometry=null;
    activeRoad=null;
    nativeWait=roadPairMs;
    if(layer&&!layer.hidden){
      layer.hidden=true;layer.style.opacity='0';
      layer.getContext('2d').clearRect(0,0,layer.width,layer.height);
    }
    const text=nativeContext?'콤마 기본 인식 · 동기화 대기':'일반 영상 · 인식 대기';
    if(ageLabel&&!roadHeld&&!road?.hidden&&ageLabel.textContent!==text)ageLabel.textContent=text;
  }
  function blankRoad(){
    clearTimeout(clearTimer);
    roadMatch=null;
    waiting=null;roadIndex=newest=-1;roadCapture=undefined;
    roadHeld=false;
    if(road)road.hidden=true;
    clearMarks();
    if(ageLabel){
      ageLabel.removeAttribute('data-held');
      ageLabel.textContent='일반 영상 대기 · 주행모델 우선';
    }
  }
  function clearRoad(){
    ++epoch;
    discardStaged();
    roadContext=undefined;nativeContext=false;
    blankRoad();
  }
  function holdRoad(blankAt){
    const remaining=blankAt-performance.now();
    if(remaining<=0){blankRoad();return}
    roadHeld=true;
    roadMatch=null;
    clearMarks();
    if(ageLabel){
      ageLabel.setAttribute('data-held','');
      ageLabel.textContent='일반 영상 멈춤 · 마지막 화면';
    }
    // Timing out the old picture must not cancel a fresh decode in progress.
    clearTimer=setTimeout(blankRoad,remaining);
  }
  function paintRoad(){
    if(!layer||!road||road.hidden||roadHeld)return;
    const now=performance.now();
    if(waiting?.data.frame===roadIndex&&number(waiting.data.capture_ns)&&
        number(roadCapture)&&waiting.data.capture_ns!==roadCapture)waiting=null;
    if(waiting && waiting.data.frame<=roadIndex){
      activeRoad=waiting;waiting=null;
      activeRoad.shown=roadIndex;
      const data=activeRoad.data;
      // A result travelling on another socket can report a lower age.
      // It still belongs to the same original video exposure.
      if(data.frame===roadIndex){
        activeRoad.at=Math.min(roadAt,activeRoad.at);
        activeRoad.expires=activeRoad.at+240;
        if(nativeContext&&data.native_only&&data.capture_ns===roadCapture){
          // Leave one poll plus a little network jitter. Decay the
          // allowance on faster pairs and never restart either TTL.
          nativeWait=Math.max(roadPairMs,nativeWait-2,Math.min(80,now-roadAt+18));
        }
      }
      if(data.lanes_pixels?.length===2||data.virtual_lane||(data.native_only&&data.path_pixels?.length>1))geometry=activeRoad;
      clearTimeout(marksTimer);
      marksTimer=setTimeout(paintRoad,Math.max(0,Math.ceil(activeRoad.expires-now)));
    }
    if(roadMatch&&activeRoad?.data.frame===roadIndex)roadMatch.expires=Math.min(roadMatch.expires,activeRoad.expires);
    if(roadMatch&&(now>=roadMatch.expires||document.hidden||activeRoad?.data.native_only||
        (activeRoad?.data.frame>roadMatch.source&&activeRoad.data.frame!==roadIndex)))roadMatch=null;
    if(!activeRoad||now>=activeRoad.expires||roadIndex-activeRoad.data.frame>4){
      clearMarks();
      if(!roadMatch)return;
    }
    const r=activeRoad?.data, w=layer.width, h=layer.height;
    const verified=roadMatch?visibleTracks(roadMatch,now):null;
    const visual=verified&&r?.frame!==roadIndex;
    let nextExpiry=verified?.expires??Infinity;
    clearTimeout(estimateTimer);
    // A box-only result has its own clock. It cannot erase a fresh road
    // boundary or restart the lifetime of one from an earlier exposure.
    if(geometry){
      const g=geometry.data, gap=roadIndex-g.frame;
      const delta=roadCapture-g.capture_ns;
      const legacyReal=roadContext===undefined&&geometry===activeRoad&&g.lanes_pixels?.length===2;
      if(now>=geometry.expires||gap>4||gap<0||(g.native_only===true&&gap!==0)||
         ((gap||geometry!==activeRoad)&&!legacyReal&&(!roadContext||!number(delta)||delta<0||delta>=240e6||(gap===0)!==(delta===0)))){
        geometry=null;
      }else nextExpiry=Math.min(nextExpiry,geometry.expires);
    }
    const lane=geometry?.data;
    const c=layer.getContext('2d');
    c.clearRect(0,0,w,h);
    if(lane)window.n16PaintLanes(c,{width:384,height:240,native_comparison:lane},w,h);
    c.save();
    c.scale(w/384,h/240);
    if(lane?.path_pixels?.length>1){
      c.lineWidth=2.7;c.strokeStyle='#6ed2ff';c.beginPath();
      lane.path_pixels.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));
      c.stroke();
    }
    const obstacles=[],tags=[];
    let laneMark;
    if(lane&&lane.lanes_pixels?.length!==2){
      laneMark=window.n16PaintVirtual(c,lane.virtual_lane,384,240);
      if(laneMark)obstacles.push(laneMark);
    }
    // A native marker indicates only the estimated ground position of the
    // current model lead, not a YOLO box or radar measurement.
    if(r?.native_only===true&&r.frame===roadIndex&&r.capture_ns===roadCapture&&
       Array.isArray(r.native_lead_point)&&r.native_lead_point.length===2&&r.native_lead_point.every(number)){
      const [x,y]=r.native_lead_point;
      if(x>0&&x<384&&y>0&&y<240){
        c.save();c.lineJoin='round';c.beginPath();
        c.moveTo(x-8,y-8);c.lineTo(x,y);c.lineTo(x+8,y-8);
        c.strokeStyle='#062535';c.lineWidth=4.5;c.stroke();
        c.strokeStyle='#6ed2ff';c.lineWidth=2.2;c.stroke();
        // Place the range beside the ground point, clear of the car above it.
        if(number(r.native_lead_m)){
          const text=r.native_lead_m.toFixed(1)+' m';
          c.font='bold 11px sans-serif';c.textAlign='left';c.textBaseline='middle';
          const width=Math.ceil(c.measureText(text).width)+9;
          const left=Math.round(x+13+width<=382?x+13:x-13-width);
          const top=Math.min(213,Math.round(y+3));
          c.fillStyle='#082636eb';c.fillRect(left,top,width,16);
          c.fillStyle='#acecff';c.fillText(text,left+4,top+8);
        }
        c.restore();
      }
    }
    c.lineWidth=1.8;
    // A fresh detection may first arrive one exposure behind the video.
    // On subsequent images use only the projection for that exact capture.
    const projected=!visual&&projection?.from===r.frame&&projection.frame===roadIndex&&
      (!number(r.capture_ns)||projection.capture===r.capture_ns);
    const between=r?.tracked && (roadIndex!==activeRoad.shown || roadIndex-r.frame>1 ||
      (roadIndex>r.frame&&roadContext===null));
    let rows=visual?verified.rows:between ? (projected ? projection.detections : []) : r.detections;
    if(verified&&!visual)rows=supplement(rows,verified.rows);
    // The JPEG often lands a few milliseconds before its own detection.
    // Show the same one-frame-old measurement regardless of arrival order.
    // Only isolated boxes approved by this exposure can use that grace.
    if(projected&&roadIndex===r.frame+1&&Array.isArray(projection.recent)){
      const until=Math.min(activeRoad.at+90,projection.at+90-projection.age);
      if(now<until){
        rows=projection.recent.map(i=>projection.measured[i]).filter(Boolean)
          .concat(projection.detections.filter(d=>!projection.recent.includes(d.index)));
        nextExpiry=Math.min(nextExpiry,until);
      }else rows=projection.detections;
    }
    for(const d of rows||[]){
      const [x,y,right,bottom]=d.box;
      if(!d.box.every(number)||right<=x||bottom<=y)continue;
      if(d.exact_only&&roadIndex!==r.frame)continue;
      if(d.image_match){
        c.clearRect(x,y,right-x,bottom-y);
        paintImageBox(c,d,384,tags);
        obstacles.push(d.box);
        continue;
      }
      if(d.detail){
        const until=activeRoad.at+160-d.age_ms;
        if(roadIndex!==r.frame||!number(d.age_ms)||d.age_ms<0||now>=until)continue;
        nextExpiry=Math.min(nextExpiry,until);
      }
      if(d.estimated===true){
        const frames=d.age_frames+(projected?0:roadIndex-r.frame);
        const pending=projected&&d.between===true&&frames===roadIndex-r.frame;
        const until=(projected?projection.at:activeRoad.at)+(pending?240:160)-d.age_ms;
        if(!Number.isInteger(frames)||frames<1||frames>(pending?4:3)||!number(d.age_ms)||d.age_ms<=0||
           (pending&&d.age_ms>210)||now>=until)continue;
        nextExpiry=Math.min(nextExpiry,until);
        c.clearRect(x,y,right-x,bottom-y);
        paintEstimate(c,d.box,384);
      }else{
        c.clearRect(x,y,right-x,bottom-y);
        if(roadIndex===r.frame&&d.cutin_state&&window.n16PaintCutinBox(c,d,384,tags)){
          obstacles.push(d.box);
          continue;
        }
        c.strokeStyle='#8df9ae';c.strokeRect(x,y,right-x,bottom-y);
      }
      obstacles.push(d.box);
      if(right-x<44||!d.label)continue;
      const text=d.label+' '+(d.estimated?'추정':Math.round(d.confidence*100)+'%');
      tags.push({box:d.box,text,priority:d.estimated?-1:0,bg:'#0d2a20e8',fg:'#b7ffd5'});
    }
    c.font='bold 12px sans-serif';
    paintLabels(c,tags,obstacles,384,0,240,17,laneMark);
    if(nextExpiry<(activeRoad?.expires??Infinity))estimateTimer=setTimeout(paintRoad,Math.ceil(nextExpiry-now));
    c.restore();
    layer.hidden=false;layer.style.opacity='1';
    if(r?.frame===roadIndex)drawn(3,roadSession,roadIndex);
    if(ageLabel){
      const lag=roadIndex-(visual?roadMatch.source:r.frame);
      const label=lane?.lanes_pixels?.length!==2&&number(lane?.virtual_lane?.width_m)
        ?'가상차선 · '+lane.virtual_lane.width_m.toFixed(1)+' m 폭'
        :lane?.lanes_pixels?.length===2?(lane.mode==='dual'?'두 카메라 감지':'일반 카메라 · 표시 전용'):'차량 감지 · 차선 정보 대기';
      const nativeLabel=lane?.lanes_pixels?.length===2
        ?(lane.path_pixels?.length>1?'콤마 차선 · 경로':'콤마 차선')
        :lane?.path_pixels?.length>1?'콤마 경로':'콤마 기본 인식';
      const text=visual?(rows.length?'영상 추적 · '+lag+'프레임 전 인식':'일반 영상 · 인식 대기'):r.native_only===true
        ?nativeLabel+(number(r.native_lead_m)?(lag===0?' · 앞차 추정 ':' · 최근 앞차 추정 ')+r.native_lead_m.toFixed(1)+' m':'')
        :r.mode==='vehicles'
        ?(r.cpu?'일반 YOLO · CPU 표시 전용':'차량 인식 · 표시 전용')+(lag?' · '+lag+'프레임 전':'')
        :label+(lag?' · '+lag+'프레임 전':'');
      const info=lane&&lane.frame!==r?.frame?text+' · 차선 '+(roadIndex-lane.frame)+'프레임 전':text;
      if(ageLabel.textContent!==info)ageLabel.textContent=info;
    }
  }
  window.n16ClearRoad=clearRoad;
  window.n16ClearRoadMarks=()=>{if(!roadEnabled){waiting=null;roadMatch=null;clearMarks()}};
  window.n16RepaintRoad=paintRoad;
  window.n16Road=(f,age,presenting=false)=>{
    const r=f.road_view;
    if(document.hidden||!r||!Number.isInteger(r.frame)||r.frame!==f.source_frame_id||
        !Number.isFinite(age)||age<0||age>=240||!f.session)return;
    if(roadSession && f.session!==roadSession)return;
    if(roadHeld&&r.frame<=roadIndex)return;
    if(staged?.r.frame===r.frame&&staged.r.capture_ns!==r.capture_ns)return;
    if(r.frame===roadIndex&&number(roadCapture)&&number(r.capture_ns)&&roadCapture!==r.capture_ns)return;
    if(r.frame<=Math.max(activeRoad?.data.frame??-1,waiting?.data.frame??-1)||roadIndex-r.frame>4)return;
    // A delayed recognition must never rewind the image.
    const at=performance.now()-age;
    waiting={data:r,session:f.session,at,expires:at+240};
    if(staged?.r.frame===r.frame){presentRoad(staged);return}
    // A picture carrying its own marks is painted once by presentRoad.
    if(!presenting)paintRoad();
  };
  function checkContext(f){
    if(!('road_context' in f))return;
    const next=f.road_context&&JSON.stringify(f.road_context);
    nativeContext=Array.isArray(f.road_context)&&f.road_context[1]===false;
    if(roadContext&&next!==roadContext){
      nativeWait=roadPairMs;
      geometry=projection=roadMatch=null;
      if(activeRoad?.data.frame<roadIndex)clearMarks();
    }
    roadContext=next;
  }
  function hasRoadImage(f,r){
    return f.jpeg_blob instanceof Blob ? f.jpeg_blob.size>0&&f.jpeg_blob.size<=20480 :
      typeof r.jpeg==='string'&&r.jpeg.length>0&&r.jpeg.length<=27308;
  }
  function paintVisibleCPU(f,age){
    // The next JPEG is staged, but the CPU's own exposure may still be
    // visible. Paint that exact measurement now, never on a later photo.
    const r=f.road_display, capture=f.road_video?.capture_ns??f.capture_ns;
    if(!roadEnabled||road.hidden||roadHeld||f.session!==roadSession||r?.cpu!==true||
       r.mode!=='vehicles'||r.frame!==roadIndex||r.capture_ns!==roadCapture||
       !Number.isSafeInteger(roadCapture)||!Number.isSafeInteger(capture)||
       f.source_frame_id!==roadIndex+1||capture<=roadCapture||capture-roadCapture>=100000000||
       !number(r.age_ms)||r.age_ms<0||f.road_context?.[1]!==true||
       JSON.stringify(f.road_context)!==roadContext)return;
    const markAge=Math.max(r.age_ms,(capture-roadCapture)/1e6);
    window.n16Road({session:f.session,source_frame_id:r.frame,road_view:r},Math.max(performance.now()-roadAt,age+markAge));
  }
  function paintPreviousNative(f,age){
    // A late model result belongs only to the original photo. The current
    // JPEG and its own marks stay independent, even during socket handoff.
    const m=f.previous_native, capture=f.road_video?.capture_ns??f.capture_ns;
    if(!roadEnabled||road.hidden||roadHeld||!nativeContext||f.session!==roadSession||
       f.road_context?.[1]!==false||f.road_context[2]!==false||JSON.stringify(f.road_context)!==roadContext||
       m?.native_only!==true||m.mode!=='display'||m.frame!==f.source_frame_id-1||
       !Number.isSafeInteger(capture)||!Number.isSafeInteger(m.capture_ns)||m.capture_ns<=0||
       capture<=m.capture_ns||capture-m.capture_ns>=100000000||!number(age)||age<0||!number(m.age_ms)||m.age_ms<0)return;
    const pending=[preceding,staged].find(item=>item?.r.frame===m.frame&&item.r.capture_ns===m.capture_ns&&
      JSON.stringify(item.f.road_context)===roadContext);
    if(!pending&&(m.frame!==roadIndex||m.capture_ns!==roadCapture))return;
    const elapsed=performance.now()-(pending?pending.frameAt:roadAt);
    if(pending&&pending===preceding){
      const markAge=Math.max(elapsed,age+Math.max(m.age_ms,(capture-m.capture_ns)/1e6));
      if(markAge>=240)return;
      pending.f.road_display={...m,age_ms:markAge-elapsed};
      presentRoad(pending);
      return;
    }
    window.n16Road({session:f.session,source_frame_id:m.frame,road_view:m},
                   Math.max(elapsed,age+Math.max(m.age_ms,(capture-m.capture_ns)/1e6)));
  }
  window.n16RoadVideo=async(f,age,current=()=>true)=>{
    if(!road||!layer||!f.session||document.hidden)return;
    if(f.previous_native&&current())paintPreviousNative(f,age);
    // At HTTP → WebSocket handoff the socket may repeat the last JPEG
    // with its first exact detections. Accept just the matching marks
    // through the normal late-result path, never a second image deadline.
    const r=f.road_video, update=f.road_display;
    if(!f.marks_only&&roadEnabled&&roadSession===f.session&&r?.frame===newest&&
       r.frame===f.source_frame_id&&update?.frame===r.frame&&update.capture_ns===r.capture_ns&&
       Number.isSafeInteger(r.capture_ns)&&r.capture_ns>0&&['vehicles','display','dual'].includes(update.mode)){
      f={...f,marks_only:true,capture_ns:r.capture_ns};
    }
    if(f.marks_only===true){
      const marks=f.road_display;
      if(!marks||roadSession!==f.session||!Number.isSafeInteger(f.capture_ns)||!current()||
         !number(age)||age<0||!number(marks.age_ms)||marks.age_ms<0||age+marks.age_ms>=240)return;
      const exact=marks.frame===f.source_frame_id&&(!number(marks.capture_ns)||marks.capture_ns===f.capture_ns);
      const lateCPU=marks.cpu===true&&marks.mode==='vehicles'&&marks.frame===f.source_frame_id-1&&
        Number.isSafeInteger(marks.capture_ns)&&f.capture_ns>marks.capture_ns&&f.capture_ns-marks.capture_ns<100000000;
      if(!exact&&!lateCPU)return;
      if(staged&&f.source_frame_id===staged.r.frame&&f.capture_ns===staged.r.capture_ns){
        if(exact&&marks.capture_ns!==f.capture_ns)return;
        staged.f.road_display=marks;
        staged.f.road_context=f.road_context;
        if(lateCPU&&f.image_tracks?.reviewed===marks.frame)staged.f.image_tracks=f.image_tracks;
        staged.marksAt=performance.now()-age;
        if(exact)return presentRoad(staged);
        paintVisibleCPU(f,age);
        return;
      }
      if(road.hidden||roadHeld||roadIndex!==f.source_frame_id||roadCapture!==f.capture_ns)return;
      // Use the original picture age. A late result cannot extend the
      // image deadline, restart a held video or count another exposure.
      checkContext(f);
      // A newly finished CPU pass can also recheck its crop on the
      // already visible JPEG. Keep the original picture's clock and
      // let an exact result supersede it, including an empty result.
      if(lateCPU&&f.image_tracks?.reviewed===marks.frame&&roadContext&&f.road_context?.[1]===true&&
         marks.frame>Math.max(activeRoad?.data.frame??-1,waiting?.data.frame??-1)){
        roadMatch=checkedImage(f,'road',roadIndex,roadCapture,Math.min(roadAt,performance.now()-age),384,240);
      }
      const picturedAge=Math.max(age,performance.now()-roadAt);
      const markAge=lateCPU?Math.max(marks.age_ms,(f.capture_ns-marks.capture_ns)/1e6):marks.age_ms;
      window.n16Road({session:f.session,source_frame_id:marks.frame,road_view:marks},picturedAge+markAge);
      return;
    }
    if(roadEnabled&&!f.road_video)return;
    if(f.session!==roadSession){
      const first=!roadSession&&waiting?.session===f.session?waiting:null;
      clearRoad();roadSession=f.session;waiting=first;
    }
    const independent=r?.independent===true&&Number.isInteger(f.source_frame_id)&&
      Number.isInteger(r.capture_ns)&&r.capture_ns>0&&Math.abs(r.frame-f.source_frame_id)<=2;
    const binary=f.jpeg_blob instanceof Blob;
    if(!r||!Number.isInteger(r.frame)||(!independent&&r.frame!==f.source_frame_id)||r.frame<=newest||
        !hasRoadImage(f,r)||!Number.isFinite(age)||age<0||age>=300)return;
    newest=r.frame;
    const mine=epoch,frameAt=performance.now()-age,expires=frameAt+roadLiveMs;
    const image=new Image();
    const url=binary?URL.createObjectURL(f.jpeg_blob):null;
    image.src=url||'data:image/jpeg;base64,'+r.jpeg;
    try{await image.decode()}catch{return}finally{if(url)URL.revokeObjectURL(url)}
    if(!current()||mine!==epoch||document.hidden||r.frame<=roadIndex||performance.now()>=expires||
       image.naturalWidth!==384||image.naturalHeight!==240)return;
    if(staged&&staged.r.frame>=r.frame)return;
    const item={f:{...f},r,image,current,mine,frameAt,expires};
    const now=performance.now(), native=Array.isArray(f.road_context)&&f.road_context[1]===false;
    const contiguousNative=native&&typeof f.road_context[0]==='string'&&Boolean(f.road_context[0])&&
      roadIndex>=0&&!roadHeld&&roadContext===JSON.stringify(f.road_context);
    // The model and JPEG now travel in parallel. Time spent in transport
    // and decode already counts toward pairing, including on a slow phone.
    const recent=activeRoad?.data;
    const priorFrame=staged?.r.frame??roadIndex, priorStamp=staged?.r.capture_ns??roadCapture;
    const paired=contiguousNative&&recent?.native_only&&now<activeRoad.expires&&
      r.frame===priorFrame+1&&r.capture_ns>priorStamp&&r.capture_ns-priorStamp<100000000&&
      ((recent.frame===roadIndex&&recent.capture_ns===roadCapture)||
       (recent.frame===roadIndex-1&&roadCapture>recent.capture_ns&&roadCapture-recent.capture_ns<100000000));
    const left=frameAt+(paired?nativeWait:roadPairMs)-now;
    const ready=[f.road_display,waiting?.data].some(m=>m?.frame===r.frame&&m.capture_ns===r.capture_ns);
    // Align the independent feed only. Never queue video, block a poll,
    // or move a single expiry forward to compensate for presentation time.
    if(roadEnabled&&Number.isSafeInteger(r.capture_ns)&&!ready&&left>0&&(!native||contiguousNative)){
      if(staged){
        // A previous_native message can accompany this JPEG or arrive
        // just after it. Keep only its own still-pending exposure, with
        // its original deadline. A ready newer pair always wins.
        if(paired&&nativeWait>roadPairMs&&JSON.stringify(staged.f.road_context)===roadContext){
          if(preceding)presentRoad(preceding);
          preceding=staged;
        }else presentRoad(staged);
      }
      staged=item;
      paintVisibleCPU(f,now-frameAt);
      item.timer=setTimeout(()=>presentRoad(item),Math.ceil(left));
      return true;
    }
    discardStaged();
    return presentRoad(item);
  };
  function presentRoad(item){
    if(staged===item)discardStaged();
    else if(preceding===item)discardPreceding();
    else if(item.timer!==undefined)return;
    const {f,r,image,current,mine,frameAt,expires}=item;
    if(!current()||mine!==epoch||document.hidden||r.frame<=roadIndex||performance.now()>=expires)return;
    if(road.width!==384||road.height!==240||layer.width!==384||layer.height!==240){
      road.width=layer.width=384;road.height=layer.height=240;
    }
    road.getContext('2d',{alpha:false}).drawImage(image,0,0,384,240);
    newest=Math.max(newest,r.frame);
    roadIndex=r.frame;roadCapture=r.capture_ns;roadAt=frameAt;road.hidden=false;
    drawn(2,f.session,r.frame);
    checkContext(f);
    roadMatch=f.image_tracks&&roadContext&&!nativeContext&&f.road_context?.[1]===true&&
      checkedImage(f,'road',r.frame,r.capture_ns,frameAt,384,240);
    if(roadHeld){roadHeld=false;ageLabel?.removeAttribute('data-held')}
    clearTimeout(clearTimer);
    clearTimer=setTimeout(()=>holdRoad(frameAt+roadBlankMs),Math.max(0,expires-performance.now()));
    const marks=f.road_display;
    projection=null;
    if(marks&&['vehicles','display','dual'].includes(marks.mode)&&marks.frame<=r.frame&&marks.age_ms>=0&&
       (marks.frame!==r.frame||!number(marks.capture_ns)||marks.capture_ns===r.capture_ns)){
      if(marks.projection?.frame===r.frame && r.frame>marks.frame && r.frame-marks.frame<=4&&f.road_context!==null){
        projection={...marks.projection,from:marks.frame,frame:r.frame,capture:marks.capture_ns,
                    at:frameAt,age:marks.age_ms,measured:marks.detections};
      }
      window.n16Road({session:f.session,source_frame_id:marks.frame,road_view:marks},
                     performance.now()-Math.min(frameAt,item.marksAt??frameAt)+marks.age_ms,true);
    }
    paintRoad();
    return true;
  }
  clearRoad();
  // Reuse the preview's bounded, latest-only binary flow on its own
  // connection. A late overlay may replace a queued (not yet decoded)
  // picture, so retain the JPEG only for that exact exposure.
  const roadBackoffMs=5000, overlapDelayMs=800;
  let roadStream=null, retryStreamAt=0, earlyProbes=0, probeAt=0, awaitingCamera=false;
  let skippedRoad=0, parallelAt=0, retiring=null;
  function stopStream(){
    const stream=roadStream;
    roadStream=null;
    if(stream?.retrying)roadEnabled=false;
    if(stream){clearTimeout(stream.timer);clearTimeout(stream.decoding?.recheck);stream.stop?.()}
  }
  function startStream(joining=false){
    const stream=roadStream={starting:joining,joining};
    const cold=awaitingCamera&&road.hidden;
    awaitingCamera=false;
    const current=()=>roadStream===stream&&roadEnabled&&!document.hidden;
    function fallback(){
      if(!current())return;
      stopStream();
      if(!roadEnabled)return;
      // Keep the two early attempts for a previously live connection.
      // A slow but advancing HTTP feed may spend the first one in parallel.
      // A cold start or exhausted budget keeps the normal five-second backoff.
      const now=performance.now();
      retryStreamAt=(stream.live?now:(stream.httpStarted??now))+roadBackoffMs;
      if(stream.live){earlyProbes=2;skippedRoad=0}
      probeAt=now+(earlyProbes===2?280:450);
      readRoad();
    }
    function watch(ms,action=fallback){
      clearTimeout(stream.timer);
      stream.timer=setTimeout(action,ms);
    }
    function watchLive(){
      const limit=performance.now()+300;
      watch(210,()=>{
        if(!current())return;
        const pending=stream.decoding;
        // The next picture can already be in WebView's decoder. Start
        // HTTP on schedule, but let that exact new exposure finish on
        // the current socket. No decode, retry or mark resets this limit.
        const left=pending&&Math.min(limit,pending.expires)-performance.now();
        if(!pending||left<=0||stream.retrying||roadHeld||road.hidden||
           pending.session!==roadSession||pending.id!==newest||pending.id<=roadIndex)return fallback();
        stream.starting=true;
        watch(Math.min(left,90));
        readRoad();
      });
    }
    // The stream can be requested before either camera starts. Still
    // start the HTTP fallback at 250 ms. Keep this first socket available
    // only until a JPEG arrives or the bounded startup interval ends.
    if(cold){
      stream.timer=setTimeout(()=>{
        if(!current())return;
        stream.httpStarted=performance.now();
        stream.starting=true;
        watch(3250);
        readRoad();
      },250);
    }else watch(250);
    function canFinish(item){
      if(!item?.overlap)return true;
      // Two slow decodes can overlap. Only finish the first if it
      // still advances the live image, before its successor is ready.
      const next=stream.decoding;
      // Once HTTP is racing or the picture is on hold, only a JPEG
      // within the result freshness limit may complete this handover.
      const limit=stream.starting||roadHeld?240:300;
      return stream.live&&!stream.retrying&&!road.hidden&&
        next?.session===roadSession&&item.session===roadSession&&
        next.id===newest&&next.id>=item.id+2&&next.capture>item.capture&&
        item.id>roadIndex&&item.capture>roadCapture&&performance.now()-item.at<limit;
    }
    function considerNext(busy,f,arrived,age){
      const next=f.road_video;
      if(!current()||stream.decoding!==busy||!stream.live||stream.retrying||stream.starting||
         stream.yielded||busy.session!==roadSession||f.session!==roadSession||busy.id!==newest||
         busy.id<=roadIndex||f.marks_only||!Number.isInteger(next.frame)||
         next.frame!==f.source_frame_id||next.frame<busy.id+2||
         !Number.isSafeInteger(next.capture_ns)||next.capture_ns<=busy.capture||
         !Number.isFinite(age)||age<0||!hasRoadImage(f,next))return;
      const now=performance.now(), left=busy.since+80-now;
      if(age+Math.max(now,busy.since+80)-arrived>=150)return;
      if(left>0){
        // A bounded socket can fill before the decoder is late. Recheck
        // only while this exact JPEG is still the latest pending packet.
        busy.recheck=setTimeout(()=>considerNext(busy,f,arrived,age),Math.ceil(left));
      }else if(!retiring){
        // Do not pass two decodes in succession. On a busy WebView,
        // every JPEG can take over 80 ms. Let the next one finish.
        stream.yielded=true;
        retiring=busy;
        busy.overlap=true;
        busy.release(false);
      }
    }
    stream.stop=window.SidevisionStream.connect('road',{
      isCurrent:current,fallback,
      receive(data,arrived,replacing){
        const f=data.frame, last=stream.latest, busy=stream.decoding;
        if(f.road_video){
          clearTimeout(busy?.recheck);
          if(cold&&!stream.latest){
            stream.starting=false;
            // Cancel only an unanswered request. A decoded HTTP picture
            // may still be waiting for marks for the very same exposure.
            stream.pendingHTTP?.abort();
            watch(250);
          }
          stream.latest=f;
          if(busy?.release)considerNext(busy,f,arrived,data.age_ms);
        }
        else if(f.marks_only&&last?.session===f.session&&last.source_frame_id===f.source_frame_id&&
                last.road_video.capture_ns===f.capture_ns){
          // A result received during decode can go into the first paint.
          // The repeated marks-only callback cannot renew that paint.
          if(f.previous_native)last.previous_native=f.previous_native;
          if(f.road_display)last.road_display=f.road_display;
          last.road_context=f.road_context;
          if(f.road_display?.cpu&&f.image_tracks?.reviewed===f.road_display.frame)last.image_tracks=f.image_tracks;
          if(replacing&&(roadSession!==f.session||f.source_frame_id>newest))data.frame=last;
        }
        // Only a matching marks update retains the pending JPEG.
        if(!data.frame.road_video)clearTimeout(busy?.recheck);
      },
      async frame(data,arrived,valid){
        if(!current())return;
        const f=data.frame, r=f.road_video;
        const pending=stream.decoding=r&&!f.marks_only&&r.frame===f.source_frame_id&&
          Number.isSafeInteger(r.capture_ns)&&r.capture_ns>0&&Number.isFinite(data.age_ms)?
          {session:f.session,id:r.frame,capture:r.capture_ns,since:performance.now(),
           at:arrived-data.age_ms,expires:arrived-data.age_ms+roadLiveMs}:null;
        const decode=window.n16RoadVideo(f,data.age_ms+performance.now()-arrived,()=>valid()&&canFinish(pending));
        // A previous decode can finish while this one is running. Check
        // the one-outstanding limit in receive, when the new JPEG arrives.
        const shown=await (pending&&stream.live?
          Promise.race([decode,new Promise(resolve=>{pending.release=resolve})]):decode);
        clearTimeout(pending?.recheck);
        stream.decoding=null;
        if(pending?.overlap){
          const settled=ok=>{
            if(retiring===pending)retiring=null;
            if(ok&&current()&&stream.live&&!stream.retrying&&
               pending.session===roadSession&&roadIndex===pending.id&&roadCapture===pending.capture){
              if(stream.starting){stream.starting=false;stream.pendingHTTP?.abort()}
              stream.yielded=false;
              watchLive();
            }
          };
          decode.then(settled,()=>settled(false));
          return;
        }
        if(!current())return;
        // A newer HTTP image may have overtaken the socket during decode.
        if(f.session===roadSession&&f.source_frame_id>=newest)roadCursor=data.cursor;
        if(shown){
          if(stream.starting){stream.starting=false;stream.pendingHTTP?.abort()}
          stream.live=true;stream.yielded=false;roadFailures=0;watchLive();
        }
      }
    });
    if(joining&&current()&&stream.starting)readRoad();
  }
  let roadFetch=null, roadCursor='', roadEnabled=false, roadFailures=0, lastHTTPPicture=-Infinity;
  async function readRoad(){
    if(!roadEnabled||document.hidden||roadFetch||roadStream?.retrying||
       (roadStream&&!roadStream.starting)||!road)return;
    const now=performance.now();
    // A progressing fallback can still skip every other picture. After
    // three distinct jumps and 800 ms, try once without interrupting HTTP.
    // Limit this overlap to one attempt per five seconds, even on flaps.
    const joining=earlyProbes===2&&skippedRoad>=3&&now>=parallelAt&&
      now>=retryStreamAt-roadBackoffMs+overlapDelayMs&&now<retryStreamAt&&now<probeAt&&!roadHeld&&!road.hidden;
    if(!roadStream&&window.SidevisionStream?.connect&&
       (now>=retryStreamAt||(earlyProbes&&now>=probeAt)||joining)){
      // A five-second retry must not interrupt a healthy HTTP picture
      // stream. Retire its reader only when a socket JPEG can take over.
      const liveHTTP=now>=retryStreamAt&&now-lastHTTPPicture<roadLiveMs&&!road.hidden&&!roadHeld;
      earlyProbes=now>=retryStreamAt?0:earlyProbes-1;
      if(joining)parallelAt=now+roadBackoffMs;
      startStream(Boolean(joining||liveHTTP));return;
    }
    const controller=roadFetch=new AbortController(), startup=roadStream;
    if(startup)startup.pendingHTTP=controller;
    // A healthy long poll lasts at most 250 ms on the server. Give a
    // stalled live request one prompt retry, then back off during outages.
    const live=!road.hidden&&!roadHeld&&roadFailures===0;
    const timer=setTimeout(()=>controller.abort(),live?170:600), start=performance.now();
    let retry=0;
    try{
      const reply=await fetch('/api/n16-cutin/road?updates=1&after='+encodeURIComponent(roadCursor),
        {cache:'no-store',headers:{'X-N16-View':'pair'},signal:controller.signal});
      if(!reply.ok)throw Error('road');
      if(reply.status===204){roadFailures=0;return}
      const data=await reply.json();
      // An HTTP reply issued during startup must not move a connected
      // reader back to an older cursor or session.
      if(controller.signal.aborted||!roadEnabled||document.hidden||(roadStream&&!roadStream.starting))return;
      const next=data.frame.road_video;
      if((startup?.live||startup?.joining)&&roadStream===startup&&
         (data.frame.session!==roadSession||(next&&next.frame<newest))){retry=40;return}
      roadFailures=0;
      if(startup)startup.pendingHTTP=null;
      if(data.frame.session!==roadSession||data.frame.source_frame_id>=newest)roadCursor=data.cursor;
      const transfer=Math.max(0,performance.now()-start-data.wait_ms);
      const advances=next&&(roadSession!==data.frame.session||next.frame>newest);
      const jump=!startup&&earlyProbes===2&&roadSession===data.frame.session&&newest>=0&&
        Number.isInteger(next?.frame)&&next.frame>newest+1&&next.capture_ns>roadCapture;
      const shown=await window.n16RoadVideo(data.frame,data.age_ms+transfer,()=>!controller.signal.aborted);
      if(shown&&advances)lastHTTPPicture=performance.now();
      if(shown&&jump)skippedRoad=Math.min(3,skippedRoad+1);
      // An isolated HTTP picture cannot guarantee continued playback.
      // Keep the finite retry budget, deferring it while pictures advance.
      if(shown&&advances&&earlyProbes)probeAt=Math.max(probeAt,performance.now()+280);
    }catch{
      if(!startup||startup.starting)retry=++roadFailures===1?20:180;
    }
    finally{
      clearTimeout(timer);
      if(startup)startup.pendingHTTP=null;
      if(roadFetch===controller)roadFetch=null;
      if(roadEnabled&&!document.hidden)setTimeout(readRoad,retry);
    }
  }
  document.addEventListener('visibilitychange',()=>{
    if(document.hidden){
      if(pendingWide)releaseWide(pendingWide,true);
      if(wideImage?.match){
        window.n16Wide.clear();
        const overlay=document.getElementById('overlay');
        if(overlay)overlay.style.opacity='0';
      }
      earlyProbes=0;lastHTTPPicture=-Infinity;stopStream();roadFetch?.abort();roadCursor='';clearRoad();
    }
    else readRoad();
  });
  let restore, booking, saving=false, armedAt=0, feedback='';
  const rollbackButton=document.getElementById('rollbackUpdate');
  const pairInfo=document.getElementById('pairInfo');
  function bookingAction(){
    return ['scheduled','cancelling'].includes(booking)?'cancel_restore':'schedule_restore';
  }
  window.n16Checkpoint=(data,blocked)=>{
    if(!rollbackButton||!pairInfo)return;
    if(restore?.id!==data.checkpoint?.id || booking!==data.restore_reservation || blocked || !data.restore_ready)armedAt=0;
    restore=data.checkpoint;
    pairInfo.toggleAttribute('data-saved', !!restore);
    booking=data.restore_reservation;
    rollbackButton.hidden=false;
    rollbackButton.disabled=!!(saving||blocked||!restore||!data.restore_ready||booking==='invalid');
    const armed=armedAt && performance.now()-armedAt<12000;
    const cancel=bookingAction()==='cancel_restore';
    rollbackButton.textContent=cancel?(armed?'확인 · 예약 취소':'복구 예약 취소'):
      armed?'확인 · 다음 부팅에 복구':booking==='requesting'?'예약 확인 재시도':'저장한 상태 복구';
    const saved=restore?new Date(restore.saved*1000).toLocaleString('ko-KR',{timeZone:'Asia/Seoul',hour12:false}):'';
    let note='지금은 예약만 합니다. 두 기기를 각각 재부팅하면 적용됩니다.';
    if(booking==='scheduled')note='복구 예약됨 · 안전하게 정차한 뒤 젯슨과 콤마를 모두 재부팅하세요.';
    if(booking==='requesting'||booking==='cancelling')note='양쪽 확인 미완료 · 재부팅 전에 다시 눌러 주세요.';
    if(booking==='failed'||booking==='invalid')note='복구 확인 실패 · 두 기기 버전을 확인하세요.';
    if(booking==='changed')note='저장 지점이 변경되어 이전 예약을 적용할 수 없습니다.';
    if(!data.restore_ready)note='두 기기의 연결과 저장 지점을 확인하세요.';
    if(armed)note=cancel?'12초 안에 다시 누르면 복구 예약을 취소합니다.':
      '다시 누르면 다음 재부팅에 두 기기 코드를 복구합니다. 복구 후 젯슨 자동 업데이트는 꺼집니다.';
    if(saving)note='두 기기에 예약 상태를 확인하고 있습니다.';
    pairInfo.textContent=restore?saved+' 저장 · 젯슨 '+restore.version+' · 콤마 '+restore.comma.slice(0,8)+
      ' · '+(feedback||note):'기기에 저장된 복구 지점이 없습니다.';
  };
  window.n16ConfirmRestore=async()=>{
    if(saving||!restore||!rollbackButton||rollbackButton.disabled)return;
    feedback='';
    const now=performance.now();
    const current={checkpoint:restore,restore_ready:true,restore_reservation:booking};
    if(!armedAt||now-armedAt>=12000){
      armedAt=now;
      window.n16Checkpoint(current,false);
      setTimeout(()=>{if(armedAt===now){armedAt=0;window.n16Checkpoint(current,rollbackButton.disabled)}},12000);
      return;
    }
    const body=JSON.stringify({action:bookingAction(),checkpoint:restore.id});
    armedAt=0;saving=true;
    window.n16Checkpoint(current,false);
    let next=current;
    try{
      const response=await fetch('/api/update',{method:'POST',headers:{'Content-Type':'application/json'},
        body,signal:AbortSignal.timeout(9000)});
      const result=await response.json();
      if(!response.ok||result.error)throw Error(result.error||'예약 실패');
      next=result;
    }catch(err){
      feedback=err.message+' · 두 기기의 예약 상태를 확인하세요.';
      setTimeout(()=>{feedback=''},7000);
    }finally{
      saving=false;
      window.n16Checkpoint(next,!!next.updating);
      if(typeof updateStatus==='function')void updateStatus();
    }
  };
  let webConnected = false;
  let disks = {};
  const notice = document.createElement('div');
  notice.id = 'n16Notice';
  notice.setAttribute('role', 'status');
  notice.setAttribute('aria-live', 'polite');
  (document.querySelector('#management .sheet') || document.body).append(notice);
  let noticeTimer;
  window.n16Notice = message => {
    clearTimeout(noticeTimer);
    notice.textContent = message;
    if (message) noticeTimer = setTimeout(() => { notice.textContent = ''; }, 3000);
  };
  const control = document.getElementById('trackAutomatic');
  const controlHint = document.getElementById('trackAutoStatus');
  const arm = document.getElementById('trackArm');
  const stop = document.getElementById('trackStop');
  let controlSaving = false, controlError = '', errorUntil = 0;
  window.n16RenderControl = (data, linked) => {
    const value = data.automatic;
    const ready = linked && value?.editable === true;
    if (!controlSaving && linked) control.checked = value?.enabled === true;
    control.disabled = trackBusy || !ready;
    arm.disabled = control.disabled || control.checked;
    stop.disabled = control.disabled || !control.checked;
    const hint = controlSaving ? '콤마에 저장 중…' : performance.now() < errorUntil ? controlError :
      !linked ? '콤마 연결 대기 중' : !ready ? '콤마 연결과 업데이트 상태를 확인해 주세요.' :
      '주행 중에도 바로 켜고 끌 수 있습니다. 크루즈의 종방향 제어가 활성화된 동안만 감속합니다.';
    if (controlHint.textContent !== hint) controlHint.textContent = hint;
    const status = document.getElementById('trackStatus');
    const label = !linked ? '콤마 연결 확인 중' :
      value?.enabled ? '끼어들기 감속 켜짐' : '끼어들기 감속 꺼짐 · 접근 표시 유지';
    if (status.textContent !== label) status.textContent = label;
  };
  async function changeControl(enabled) {
    if (trackBusy || control.disabled) return;
    const session = trackData.session_id;
    control.checked = enabled;
    errorUntil = 0;
    window.n16Notice('');
    controlSaving = trackBusy = true;
    renderTrack();
    try {
      // Drain the previous GET so its reply cannot undo the new display.
      if (trackPolling) await trackPolling;
      if (trackData?.session_id !== session || !trackData.automatic?.editable || performance.now()-trackReceivedAt > 1500)
        throw Error('콤마 연결을 확인한 뒤 다시 시도해 주세요.');
      const r = await fetch('/api/track', {
        method:'POST', headers:{'Content-Type':'application/json'}, signal:AbortSignal.timeout(5000),
        body:JSON.stringify({action:'automatic',enabled})
      });
      const data = await r.json();
      if (!r.ok || data.session_id !== session || data.automatic?.enabled !== enabled)
        throw Error(data.error || '콤마에서 설정을 확인하지 못했습니다.');
      trackData = data;
      trackReceivedAt = performance.now();
      window.n16Notice(enabled ? '끼어들기 감속을 켰습니다' : '끼어들기 감속을 껐습니다');
    } catch (err) {
      control.checked = !enabled;
      controlError = '저장 실패 · ' + (err.message || '콤마 연결을 확인해 주세요.');
      errorUntil = performance.now()+3500;
    } finally {
      controlSaving = trackBusy = false;
      renderTrack();
    }
  }
  control.addEventListener('change', () => changeControl(control.checked));
  arm.addEventListener('click', () => changeControl(true));
  stop.addEventListener('click', () => changeControl(false));
  const dual = document.getElementById('dualCamera');
  const dualState = document.getElementById('dualState');
  const legacyDual = document.getElementById('dualCameraLegacyControl');
  let dualBusy = false, dualStatus = null, dualErrorUntil = 0;
  function showCamera(value) {
    if (!dual || dualBusy) return;
    dualStatus = value;
    const known = value?.comma_connected === true && value.dual_supported === true && typeof value.dual_camera === 'boolean';
    const existing = known && value.dual_camera === true;
    const ready = known && value.live_settings === true;
    // Default installations are already wide-only. Do not silently write a
    // control preference stored on another device. A confirmed older dual
    // installation retains an explicit one-way opt-out until it is disabled.
    if (legacyDual) legacyDual.hidden = !existing;
    dual.checked = existing;
    dual.disabled = !existing || !ready || !value.dual_editable || !value.dual_binding;
    if (performance.now() < dualErrorUntil) return;
    let note;
    if (!value?.comma_connected) note = '콤마 연결 대기 · 감지 모드 확인 전';
    else if (!known) note = '감지 모드 확인 대기';
    else if (!existing) note = '광각 단독 · 일반은 콤마 기본 표시';
    else {
      note = '기존 동시 감지 사용 중 · 해제하면 광각 단독';
      if (!ready) note = '기존 동시 감지 사용 중 · 콤마 업데이트 후 해제';
    }
    if (dualState.textContent !== note) dualState.textContent = note;
  }
  dual?.addEventListener('change', async () => {
    if (dualBusy || dual.disabled || !dualStatus?.dual_editable || dualStatus.dual_camera !== true || dual.checked) {
      if (!dualBusy) showCamera(dualStatus);
      return;
    }
    const previous = dualStatus;
    const body = {enabled:false,expected:true,binding:previous.dual_binding};
    window.n16Notice('');
    dualBusy = dual.disabled = true;
    dualState.textContent = '콤마에 저장 중…';
    try {
      const response = await fetch('/api/n16-cutin/dual-camera', {
        method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body),
        signal:AbortSignal.timeout(5000)
      });
      const value = await response.json();
      if (!response.ok || value.dual_binding !== body.binding || value.dual_camera !== body.enabled)
        throw Error(value.error || '저장 상태를 확인해 주세요.');
      dualErrorUntil = 0;
      dualStatus = value;
      window.n16Notice('광각 단독 모드로 변경했습니다');
    } catch (err) {
      dual.checked = previous.dual_camera;
      dualState.textContent = err.message || '저장 실패 · 콤마 연결을 확인해 주세요.';
      dualErrorUntil = performance.now()+3200;
    } finally {
      dualBusy = false;
      showCamera(dualStatus);
    }
  });
  function showStrength(value) {
    const hint = document.getElementById('cutinStrengthHint');
    const limits = value?.comma_connected && value.strength_limits === true;
    const text = !value?.comma_connected ? '콤마 연결 확인 중' :
      !value.live_settings ? '저장하려면 콤마를 업데이트해 주세요.' :
      limits ? '가속도 감소율과 최대 감속 목표' : '감소율만 조절됨 · 최대 감속 변경은 콤마 업데이트 필요';
    if (hint && hint.textContent !== text) hint.textContent = text;
  }
  function set(id, text) {
    const node = document.getElementById(id);
    if (node && node.textContent !== text) node.textContent = text;
  }
  // Both a poll and a tap on a strength button render the archived editor.
  // Replace its hints in the same turn, before the browser lays out the sheet.
  window.n16RenderTrackHints = () => {
    set('entryScope', 'YOLO26s 측면 차량 인식 · 감속은 크루즈에서 작동');
    set('senseHint', '차량 진입과 현재 차간거리·접근 속도로 판단');
    set('driverTurnStatus', '당근파일럿 기본 조향 설정 사용');
    set('driverTurnHelp', '조향과 회전 판단은 현재 주행 모델이 담당합니다.');
  };
  window.n16RenderModel = value => {
    const usb = value.comma_connected ? '콤마 USB 연결됨' : '콤마 USB 연결 대기';
    const name = value.driving_model;
    const status = value.state === 'wrong_model' ? '주행 모델과 젯슨 호스트 확인 필요' :
      value.engine_running ? 'YOLO26s 준비 완료' : value.state === 'recovering' ? 'YOLO26s 재준비 중' : 'YOLO26s 준비 중';
    set('vehicleProcessor', status);
    set('drivingModelStatus', [usb, name ? name + ' 추론 중' : '주행 모델 출력 대기', status].join(' · '));
  };
  function updateNotice() {
    const byId = id => document.getElementById(id);
    const dialog = byId('n16UpdateDialog');
    if (!dialog || typeof dialog.showModal !== 'function') return null;
    const jetson = byId('n16JetsonRow'), comma = byId('n16CommaRow');
    let dismissed = false, checking = false, checkedInPark = false, nextCheck = 0;
    let session, generation = 0;
    let idle = null, jetsonChecked = false, lastUpdate = -Infinity, lastStatus = -Infinity;
    let permit = null, expires = 0, nextPark = 0, watchdog;

    function row(tr, current, latest) {
      const sha = v => typeof v === 'string' && /^[0-9a-f]{40}([0-9a-f]{24})?$/.test(v);
      tr.hidden = !(sha(current) && sha(latest) && current.length === latest.length && current !== latest);
      if (tr.hidden) return;
      tr.cells[1].textContent = current.slice(0,7);
      tr.cells[2].textContent = latest.slice(0,7);
    }
    function withdraw() {
      clearTimeout(watchdog);
      permit?.abort();
      permit = null;
      expires = 0;
      if (dialog.open) dialog.close();
    }
    function update(data) {
      lastUpdate = performance.now();
      idle = data?.n16_component === true && data.updating === false && !data.restore_reservation &&
        !['preparing','rebooting'].includes(data.parallax_sync);
      // The updater already verified the channel and compared component versions.
      const latest = jetsonChecked && data?.available === true && !data.check?.error && data.check?.release?.source_commit;
      row(jetson, data?.source_commit, latest);
      if (!idle || (jetson.hidden && comma.hidden)) withdraw();
    }
    async function check(parked) {
      const attempt = generation;
      checking = true;
      // While driving only read the comma's regular background Git comparison.
      // At Park request a fresh comparison, using the same validation as Settings.
      const [local, remote] = await Promise.allSettled([
        fetch('/api/update', {method:'POST', headers:{'Content-Type':'application/json'},
          body:JSON.stringify({action:'check'}), signal:n16ReadTimeout(12000)})
          .then(r => r.ok ? r.json() : null).then(data => {
            if (attempt !== generation || dismissed || !data) return false;
            jetsonChecked = !data.check?.error;
            update(data);
            return jetsonChecked;
          }),
        gitApi(parked ? {action:'check'} : null)
      ]);
      checking = false;
      if (attempt !== generation || dismissed) return;
      const info = remote.value;
      row(comma, info?.head, info?.branch && Number.isSafeInteger(info.behind) && info.behind > 0 && info.target);
      if (!local.value) {
        jetsonChecked = false;
        row(jetson);
      }
      checkedInPark = parked;
      nextCheck = performance.now() + (local.value && info ? 300000 : 60000);
    }
    function mainScreen() {
      return !dismissed && !document.hidden && byId('management').hidden && saveBanner.hidden &&
        !document.querySelector('dialog[open]:not(#n16UpdateDialog)') &&
        !updateBusy && !setupBusy && !powerBusy() && !commaGitBusy && !completionPending;
    }
    // A network response is never permission to cover a moving vehicle's view.
    // The regular status stream can revoke an in-flight park check immediately.
    async function confirmPark(now) {
      const request = permit = new AbortController();
      nextPark = now + 450;
      const timer = setTimeout(() => request.abort(), 550);
      try {
        const reply = await fetch('/api/n16-cutin/update-park', {cache:'no-store', signal:request.signal,
          headers:{'X-N16-View':'update-notice'}});
        const ok = reply.ok && (await reply.json()).parked === true;
        if (request !== permit) return;
        if (!ok || request.signal.aborted || performance.now()-now > 550 ||
            performance.now()-lastStatus > 300 || !mainScreen()) return withdraw();
        expires = now + 1000;
        clearTimeout(watchdog);
        watchdog = setTimeout(withdraw, expires-performance.now());
        if (!dialog.open) dialog.showModal();
      } catch {
        if (request === permit) withdraw();
      } finally {
        clearTimeout(timer);
        if (request === permit) permit = null;
      }
    }
    function status(value, elapsed) {
      if (dismissed) return;
      if (!value?.comma_connected || elapsed > 300) return withdraw();
      if (session !== value.dual_binding) {
        session = value.dual_binding;
        generation++;
        checkedInPark = false;
        nextCheck = 0;
        row(comma);
        withdraw();
      }
      const now = performance.now();
      lastStatus = now;
      const parked = value.gear === 'P' && value.speed_kph === 0 &&
        value.application?.long_active === false && value.application?.applied === false;
      if (!parked && now < nextCheck) return withdraw();
      if (idle === false || !mainScreen()) return withdraw();
      if (!checking && (now >= nextCheck || (parked && !checkedInPark))) void check(parked);
      if (!parked || !idle || !checkedInPark || checking || now-lastUpdate > 6500 ||
          (jetson.hidden && comma.hidden)) return withdraw();
      if (!permit && now >= nextPark) void confirmPark(now);
    }
    function dismiss() {
      dismissed = true; // This page only. Never change update preferences.
      withdraw();
    }
    // A manual Git operation in Settings may change the branch or its HEAD.
    byId('openSettings').addEventListener('click', () => {
      generation++;
      checkedInPark = false;
      withdraw();
    });
    byId('n16Later').onclick = dismiss;
    dialog.addEventListener('cancel', dismiss);
    byId('n16Review').onclick = () => {
      const now = performance.now();
      if (!mainScreen() || now >= expires || now-lastStatus > 300) return withdraw();
      dismiss();
      byId('openSettings').click();
      const panel = byId(comma.hidden ? 'updates' : 'carrotWebPanel');
      requestAnimationFrame(() => panel.scrollIntoView({block:'start'}));
    };
    document.addEventListener('visibilitychange', withdraw);
    window.addEventListener('pagehide', withdraw);
    return {status, update, withdraw};
  }
  const updatePrompt = updateNotice();
  window.n16RenderUpdate = sourceUpdate => {
    updatePrompt?.update(sourceUpdate);
    if (!sourceUpdate?.n16_component) return;
    set('perceptionUpdateDetail','YOLO26s FP16 · 새 감지기 소스 업데이트 · 학습 가중치는 별도 검증 후 적용');
    set('maintenanceRule','자동 업데이트는 P단 정차 후 주행보조가 꺼지면 적용합니다. ‘지금 업데이트’를 누르고 확인하면 젯슨이 재부팅됩니다.');
    set('applyUpdate','지금 업데이트');
    if(sourceUpdate.operation?.state==='rebooting')set('updateActionStatus','젯슨이 재부팅됩니다 · 다시 연결될 때까지 기다려 주세요.');
    set('updateTitle',sourceUpdate.updating?'YOLO26s 연결 프로그램 업데이트 중':sourceUpdate.available?'새 연결 프로그램이 있습니다':'YOLO26s 연결 프로그램');
    // The Android app provides its own version. Show the installed Jetson
    // component here, independently of the archived page it was built on.
    const installed=sourceUpdate.installed, detector=sourceUpdate.native_installed;
    const version=installed&&installed===detector?'젯슨 뷰어·감지기 '+installed:
      '젯슨 뷰어 '+(installed||'확인 중')+' · 감지기 '+(detector||'확인 중');
    const next=sourceUpdate.available&&sourceUpdate.native_latest?'새 버전 '+sourceUpdate.native_latest:'';
    const hostNote=({
      waiting:'Parallax 버전 다름 · 정차와 주행보조 해제 확인 대기',
      preparing:'Parallax 다운로드 및 확인 중 · 정차가 유지되면 젯슨이 재부팅됩니다',
      rebooting:'Parallax 적용을 위해 젯슨을 재부팅합니다',
      retry:'Parallax 준비 실패 · 연결과 파일 확인 후 자동 재시도',
      blocked:'Parallax 버전 확인 필요 · 반복 재부팅 방지 중'
    })[sourceUpdate.parallax_sync];
    set('updateDetail',[version,hostNote,sourceUpdate.check?.error||next].filter(Boolean).join(' · '));
  };
  function connectionHint(value) {
    if (value.comma_connected) return '콤마에서 새 광각 영상을 받으면 자동으로 표시합니다.';
    const info = value.connection;
    if (!info || info.consecutive_failures < 4 && info.stage !== 'receiver_wait')
      return '두 기기가 연결되면 영상 상태를 확인합니다.';
    if (info.stage === 'receiver_wait') return '젯슨 영상 수신기 시작 대기';
    if (info.usb_network === 'waiting' && ['session_wait','exchange','timeout'].includes(info.stage))
      return '콤마 USB 장치 인식 대기 · 정차 후 케이블과 Jetlink 자동 모드를 확인하세요.';
    const usb = info.usb_network === 'configured' ? 'USB 네트워크 인식 · ' : '';
    switch (info.stage) {
      case 'session_wait': return usb + 'Jetlink 인증 정보 대기 · 콤마 연결 상태를 확인하세요.';
      case 'service_refused': return '콤마 영상 서비스 연결 거부 · 콤마 버전을 확인하세요.';
      case 'timeout': return usb + '콤마 영상 응답 시간 초과';
      case 'response_rejected': return '콤마 영상 응답 검증 실패 · 두 기기의 연결과 버전을 확인하세요.';
      case 'response_format': return '콤마 응답 형식 또는 모델 불일치 · 두 기기의 버전을 확인하세요.';
      case 'camera_packet': return '콤마 응답 수신 · 영상 처리 실패';
      default: return usb + '콤마 영상 통신 재시도 중';
    }
  }
  function decorateControls(value) {
    showCamera(value);
    showStrength(value);
    if (!webConnected) {
      const original = document.getElementById('openCarrotWeb');
      if (original) {
        const button = original.cloneNode(true);
        original.replaceWith(button);
        button.disabled = false;
        button.textContent = '당근웹 · 깃·브랜치 관리';
        button.addEventListener('click', () => { location.href='http://'+location.hostname+':7000/'; });
        webConnected = true;
      }
    }
    for (const key of ['steering','curve','sensitivity']) {
      for (let i=0;i<3;i++) {
        const node=document.getElementById('strength-'+key+'-'+i);
        if(node)node.disabled=true;
      }
    }
    for(const id of ['cutinEnabled','sidePercent','sideSave','driverTurn']) {
      const node=document.getElementById(id);
      if(node)node.disabled=true;
    }
    const empty=document.getElementById('empty');
    if(empty&&!empty.hidden) {
      set('emptyTitle',value.comma_connected?'콤마 카메라 영상 대기':'콤마 연결 대기');
      set('emptyDetail',connectionHint(value));
    }
    window.n16RenderTrackHints();
    window.n16RenderModel(value);
    set('carrotWebHint','젯슨과 연결된 콤마의 당근웹을 엽니다. 같은 핫스팟에서 깃·브랜치를 관리할 수 있습니다.');
    set('loopHelp','감지·차량 상태를 초당 2회 기록하고 실제 P단 신호가 확인되면 SSD에 자동 저장합니다. 저장 중 상단에 진행률을 표시합니다. 영상은 저장하지 않습니다.');
    const repair=document.getElementById('repairManager');
    if(repair)repair.hidden=true;
    const v=value.application?.vehicle;
    if(v?.fresh===true&&number(v.aEgo)&&number(v.age_ms)&&v.age_ms<150) {
      set('appliedResponse','실측 차량 가속도 '+v.aEgo.toFixed(2)+'m/s² · 조향각 '+v.steeringAngleDeg.toFixed(1)+'°');
    }
  }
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
      const text = '조향: 당근파일럿 기본 설정';
      if (lateral.textContent !== text) lateral.textContent = text;
    };
    new MutationObserver(decorate).observe(lateral, {childList:true,subtree:true,characterData:true});
    decorate();
  }
  function render(value,transfer) {
    showRecording(value.recording);
    updatePrompt?.status(value,transfer);
    showRadar(value,transfer);
    // A short USB retry must not cost another status poll and socket handshake.
    // Only keep the live reader. A status reply never renews its frame watchdog.
    const retry=value.road_retry===true&&value.comma_connected===false&&value.road_stream===false&&
      roadStream?.live===true&&!roadStream.retrying&&!document.hidden&&!road.hidden&&!roadHeld;
    if(roadStream)roadStream.retrying=retry;
    if(retry)roadStream.pendingHTTP?.abort();
    if(!roadEnabled)awaitingCamera=value.road_stream===true&&value.comma_connected===true&&
      value.road_connected===false&&value.video_connected===false&&road?.hidden===true;
    roadEnabled=value.road_stream===true||retry;
    if(roadEnabled)readRoad();
    else {earlyProbes=0;lastHTTPPicture=-Infinity;discardStaged();stopStream();roadFetch?.abort()}
    disks = {hardware:value.jetson_disk, commaHardware:value.hardware};
    decorateHardware();
    decorateControls(value);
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
    title.textContent = value.road_display && value.phase==='hold' ? '끼어들기 판단 보류' : value.label;
    const tracks = Array.isArray(value.tracks) ? value.tracks : [];
    const entering = tracks.filter(t => ['approach','entering','confirmed'].includes(t.state));
    side.textContent = [...new Set(entering.map(t => t.side))].map(s => s === 'left' ? '← 왼쪽 차량' : '오른쪽 차량 →').join(' · ');
    const parts = [value.comma_connected ? '콤마 연결' : '콤마 연결 대기'];
    if (value.driving_model) parts.push(value.driving_model);
    if (value.gear) parts.push(value.gear + '단' + (number(value.speed_kph) ? ' ' + value.speed_kph.toFixed(1) + ' km/h' : ''));
    if (value.comma_connected) {
      const fallback = value.road_state === 'road_fault' ? '광각 수신 · 일반 감지 오류' : '광각 수신 · 일반 감지 대기';
      const nativeOnly=value.dual_supported===true&&value.dual_camera===false;
      const mode = nativeOnly?'광각 감지 · 일반 콤마 표시':value.wide_display ? (value.road_display ? '광각 + 일반 차량 인식' : '광각 차량 인식') :
        value.road_display && value.road_cpu ? '일반 YOLO · CPU 표시 전용' :
        value.dual_active ? '광각 + 일반 감지 중' : value.road_display ? '일반 차량 인식 · 표시 전용' :
        value.dual_camera ? fallback : '광각 감지 · 일반 화면 전용';
      if(value.video_connected)parts.push(mode);
      else parts.push(value.road_connected ? (nativeOnly?'일반 콤마 표시 · 광각 대기':value.road_display?'일반 차량 인식 · 광각 대기':'일반 수신 · 광각 대기') : '광각 영상 대기');
    }
    if (value.phase === 'running' || entering.length) {
      if (number(fps)) parts.push(fps.toFixed(1)+'회/초');
      if (number(value.elapsed_ms)) parts.push('감지 처리 '+value.elapsed_ms.toFixed(1)+'ms');
    }
    if (value.control_applied) {
      const a = value.application.afterAcceleration;
      parts.push('감속 적용 ✓');
      parts.push(number(a) ? '적용 목표 '+a.toFixed(2)+'m/s²' : '감속 목표 적용');
    } else if (value.acceleration_trim) parts.push('가속 억제');
    else if (entering.length) {
      parts.push(value.application.long_active ? '감속 판단 중' : '크루즈 해제 · 접근 표시 유지');
    }
    if (value.phase === 'hold') parts.push(value.reason || '주행 입력 확인 중');
    detail.textContent = parts.join(' · ');
    lastGood = now;
  }
  async function poll() {
    const start=performance.now();
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 500);
    try {
      const headers=viewHeaders();
      // Private HTTP does not send Sec-Fetch-Site. The page normally
      // omits Referer. Send only our root to the same viewer when
      // attaching draw times, never an address path, query or fragment.
      const local=headers['X-N16-Cadence']&&location.protocol==='http:'?
        {mode:'same-origin',redirect:'error',referrerPolicy:'same-origin',referrer:location.origin+'/'}:{};
      const response = await fetch('/api/n16-cutin/status', {cache:'no-store', signal:controller.signal,headers,...local});
      if (!response.ok) throw Error('status');
      const value=await response.json();
      render(value,performance.now()-start);
    } catch {
      updatePrompt?.withdraw();
      if (performance.now()-lastGood > 400) {
        showRadar(null);
        showCamera(null);
        showStrength(null);
        bar.dataset.phase = 'stopped';
        title.textContent = 'YOLO26s 상태 확인 대기';
        detail.textContent = '새 상태를 받으면 자동으로 갱신합니다';
        side.textContent = '';
      }
    } finally {
      clearTimeout(timer);
      setTimeout(poll, 100);
    }
  }
  poll();
})();

// Cut-in diagnostic submission
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const panel = $('diagnosticSubmission');
  if (!panel?.hasAttribute('data-cutin-report')) return;
  const endpoint = '/api/diagnostic-report';
  const choice = $('crEvent'), check = $('crVideo'), submit = $('submitDiagnostic');
  const phases = {wait: '경고 후 5초까지 기록 중', prepare: '진단 파일 준비 중', report: '로그 전송 및 접수번호 확인 중',
    video: 'MP4 영상 전송 중', verify: '저장된 영상의 크기와 해시 확인 중'};
  const time = utc => new Date(utc).toLocaleTimeString('ko-KR', {hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit'});
  const amount = n => (n / 1048576).toFixed(2);
  let state, polling, posting, timer, receipt = '', draft = '', signature, generation = 0, selected = false;

  function selectEvent() {
    const events = state.events || [];
    const next = events.map(e => e.id).join('.');
    if (signature !== next) {
      const previous = choice.value;
      choice.replaceChildren(...events.map(e => {
        const side = e.sides.map(s => ({left: '왼쪽', right: '오른쪽'})[s] || '방향 미상').join('·');
        return new Option(time(e.utc) + '  ·  ' + side + '  ·  차량 ' + e.targets.map(n => '#' + n).join(' '), e.id);
      }), new Option('기본 진단만 접수', ''));
      if (selected) choice.value = events.some(e => e.id === previous) ? previous : '';
      if (choice.value !== previous) check.checked = false;
      signature = next;
    }
    const event = events.find(e => e.id === choice.value);
    choice.disabled = !events.length || !!posting;
    const cameras = event ? [event.wide >= 2 && '광각', event.road >= 2 && '일반'].filter(Boolean) : [];
    check.disabled = !cameras.length || !!posting;
    if (!cameras.length) check.checked = false;
    $('crDetail').textContent = event ? '차량 추적 ' + event.samples + '건  ·  ' + (cameras.join('·') || '첨부할 영상 없음')
      : events.length ? '장면을 선택하면 차량별 기록도 포함됩니다.' : '최근 30분 동안 저장된 접근 기록이 없습니다.';
    submit.textContent = check.checked ? '진단로그와 영상 접수' : '진단로그 접수';
  }

  function render(d) {
    state = d;
    const current = d.state === 'complete' && Number.isSafeInteger(d.number) && d.receipt === 'JS-' + d.number ? d.receipt : '';
    const pending = d.attachment === 'pending', verified = d.attachment === 'verified';
    const busy = !!d.busy, retry = !!d.request_id && (!current || pending);
    const done = current && !pending && !busy && !d.notice && draft !== d.request_id;
    const show = !done && !busy && !retry;
    if (busy || retry) draft = '';
    if (receipt !== current) {
      $('copyReceiptStatus').textContent = '';
      $('receiptCopyText').hidden = true;
      receipt = current;
    }
    $('crChoice').hidden = !show;
    $('crResult').hidden = !current || !!show;
    $('crFlow').hidden = !(busy || done || retry);
    $('crReceipt').textContent = receipt;
    const url = 'https://github.com/go1sk1/carrot-wip-yolo26s/issues/' + d.number;
    $('reportIssue').hidden = d.issue_url !== url;
    if (d.issue_url === url) $('reportIssue').href = url;
    $('crOmit').hidden = !pending || busy;
    $('crOmit').disabled = !!posting;
    submit.disabled = busy || !!posting;
    panel.dataset.mode = busy ? 'busy' : retry || d.notice ? 'retry' : done ? 'done' : 'ready';
    const withVideo = pending || verified || d.includes_video || ['video', 'verify'].includes(d.stage);
    const stage = done ? 4 : current ? (d.stage === 'verify' ? 3 : 2) : ['wait', 'prepare'].includes(d.stage) ? 0 : 1;
    Array.from($('crSteps').children).forEach((el, i) => {
      el.hidden = i >= 2 && !withVideo;
      el.dataset.step = i < stage ? 'done' : i === stage ? 'now' : 'next';
    });
    const transfer = d.stage === 'video' && d.total > 0;
    const percent = transfer ? Math.floor(d.sent * 100 / d.total) : 0;
    $('crProgress').hidden = !transfer;
    $('crProgress').value = percent;
    $('crCount').textContent = transfer ? percent + '%' : '';
    $('crLabel').textContent = busy ? '접수 중' : retry ? '확인 필요' : done ? '접수 완료' : '접수 준비';
    $('crStage').textContent = busy ? phases[d.stage] || '접수 준비 중'
      : retry ? current ? '로그 접수 완료 · 영상 미완료' : '로그 접수 미완료'
      : verified ? '로그 접수 및 영상 검증 완료' : '진단로그 접수 완료';
    const message = transfer ? amount(d.sent) + ' / ' + amount(d.total) + ' MB 전송 확인'
      : busy ? '화면을 닫아도 젯슨에서 접수를 계속합니다.'
      : retry && current ? '새 접수번호를 만들지 않고 남은 영상만 보냅니다.'
      : done ? (d.event_utc ? time(d.event_utc) + ' 접근 기록  ·  ' : '') +
        ({verified: '영상 첨부 완료', expired: '영상 재시도 기한 만료', omitted: '남은 영상 전송 취소'}[d.attachment] || '영상 미첨부')
      : retry ? '저장된 파일로 다시 접수할 수 있습니다.' : '';
    $('reportStatus').textContent = (show || retry ? d.notice || d.error : '') || message;
    if (show) selectEvent();
    else {
      check.checked = false;
      submit.textContent = busy ? '접수 진행 중' : retry ? current ? '영상만 다시 전송' : '기존 접수 재시도' : '새 진단로그 작성';
    }
  }

  choice.addEventListener('change', () => { selected = true; check.checked = false; selectEvent(); });
  check.addEventListener('change', () => { selected = true; selectEvent(); });
  async function poll(force) {
    clearTimeout(timer);
    if (!polling && !posting && (force || state?.busy || !$('management')?.hidden)) {
      polling = true;
      const id = generation;
      try {
        const response = await fetch(endpoint, {cache: 'no-store', signal: AbortSignal.timeout(5000)});
        if (!response.ok) throw Error();
        const data = await response.json();
        if (id === generation) render(data);
      } catch {
        if (id === generation) {
          $('reportStatus').textContent = '접수 상태 연결이 끊겼습니다. 다시 확인 중입니다.';
          submit.disabled = true;
        }
      } finally { polling = false; }
    }
    clearTimeout(timer);
    timer = setTimeout(() => poll(false), state?.busy ? 450 : 2500);
  }

  async function send(omit) {
    if (!state || posting || state.busy) return;
    if (!omit && state.state === 'complete' && state.attachment !== 'pending' && draft !== state.request_id) {
      draft = state.request_id;
      selected = false;
      signature = undefined;
      render(state);
      return;
    }
    const retry = !!state.request_id && (state.state !== 'complete' || state.attachment === 'pending');
    const payload = retry ? {request_id: state.request_id, action: omit ? 'omit' : 'retry'} :
      {request_id: Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, '0')).join(''),
        event: choice.value || null, video: check.checked && !check.disabled};
    posting = true;
    generation++;
    submit.disabled = $('crOmit').disabled = choice.disabled = check.disabled = true;
    $('reportStatus').textContent = '접수 요청 중…';
    try {
      const response = await fetch(endpoint, {method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload), signal: AbortSignal.timeout(12000)});
      const data = await response.json();
      if (!response.ok) throw Error();
      posting = false;
      render(data);
    } catch {
      $('reportStatus').textContent = '접수 상태를 다시 확인합니다. 장면과 접수번호를 확인해 주세요.';
    } finally {
      posting = false;
      clearTimeout(timer);
      timer = setTimeout(() => poll(true), 550);
    }
  }
  submit.addEventListener('click', () => send(false));
  $('crOmit').addEventListener('click', () => send(true));
  $('copyReceipt').addEventListener('click', async () => {
    const value = receipt;
    if (!value) return;
    const field = $('receiptCopyText');
    field.value = value;
    let copied = false;
    try {
      if (globalThis.isSecureContext && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(value);
        copied = true;
      }
    } catch {}
    if (!copied) {
      field.hidden = false;
      field.focus({preventScroll: true});
      field.select();
      field.setSelectionRange(0, value.length);
      try { copied = document.execCommand('copy'); } catch {}
      if (copied) { field.hidden = true; $('copyReceipt').focus({preventScroll: true}); }
    }
    if (value === receipt) $('copyReceiptStatus').textContent = copied ? '접수번호를 복사했습니다.' : '아래 접수번호를 길게 눌러 복사해 주세요.';
  });
  poll(true);
})();

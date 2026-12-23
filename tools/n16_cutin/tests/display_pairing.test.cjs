// Deterministic rendering harness: test the actual viewer pairing functions,
// independent of hardware/browser startup. No vehicle or native publisher.
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'..','status.js'),'utf8');
const session='a'.repeat(32), other='b'.repeat(32);
function timing(){
  let now=0, seq=0, tasks=[], micro=[];
  const env={
    performance:{now:()=>now},
    number:x=>typeof x==='number'&&Number.isFinite(x),
    setTimeout:(fn,ms)=>{const id=++seq;tasks.push({id,at:now+Math.max(0,ms),fn});return id},
    clearTimeout:id=>{tasks=tasks.filter(t=>t.id!==id)},
    queueMicrotask:fn=>micro.push(fn), Math,
  };
  const flush=()=>{while(micro.length)micro.shift()()};
  const advance=t=>{assert.ok(t>=now);while(tasks.length){
    tasks.sort((a,b)=>a.at-b.at||a.id-b.id);if(tasks[0].at>t)break;
    const task=tasks.shift();now=task.at;task.fn();flush();
  }now=t;flush()};
  return {env,advance,flush,now:()=>now};
}
function wideHarness(code=source){
  const clock=timing(), window={}, document={hidden:false,addEventListener(){}};
  const ctx=vm.createContext({...clock.env,window,document});
  vm.runInContext(code.slice(code.indexOf('  let wideImage,'),code.indexOf('  // The video clock belongs to the camera.')),ctx);
  const frames=[],discarded=[];
  let image,latest,shown;
  const repaint=()=>{shown=latest?window.n16Wide.select(latest,repaint):null};
  const frame=(id,s=session)=>({session:s,source_frame_id:id,width:640,height:400,detections:[{box:[1,1,20,20]}]});
  const push=(id,age=50,s=session)=>{
    const f=frame(id,s);
    const present=()=>{image=f;frames.push([clock.now(),id,s]);window.n16Wide.image(f);repaint()};
    if(!window.n16Wide.stage(f,age,present,()=>discarded.push(id)))present();
    clock.flush();
  };
  const result=(id,age=75,s=session)=>{
    latest={frame:frame(id,s),arrived:clock.now(),age};
    window.n16Wide.result(latest);repaint();clock.flush();
  };
  return {...clock,document,push,result,frames,discarded,visible:()=>shown?.frame.source_frame_id,
    image:()=>image?.source_frame_id};
}

test('wide late overlays pair with missed predecessors and all valid photos still paint',()=>{
  const h=wideHarness();
  h.push(1);h.advance(50);h.push(2);assert.equal(h.image(),1);
  h.advance(80);h.result(2);assert.equal(h.image(),2);assert.equal(h.visible(),2);
  h.advance(100);h.push(3);h.advance(140);assert.equal(h.image(),3);
  h.advance(150);h.push(4);h.advance(180);h.result(4);assert.equal(h.image(),4);assert.equal(h.visible(),4);
  assert.deepEqual(h.frames.map(x=>x[1]),[1,2,3,4]);
  h.advance(200);h.push(5);h.advance(220);h.push(6);
  assert.deepEqual(h.frames.map(x=>x[1]),[1,2,3,4,5,6]);assert.deepEqual(h.discarded,[]);
  h.advance(250);h.result(6);h.advance(500);
});
test('wide wait is bounded and session/hidden data cannot leave a pending image',()=>{
  for(const scenario of ['timeout','session','hidden','old','same']){
    const h=wideHarness();
    h.push(1);h.advance(50);h.push(2,scenario==='old'?205:50);
    if(scenario==='old'){assert.equal(h.image(),2);continue}
    h.advance(70);
    if(scenario==='session'){h.push(1,50,other);assert.deepEqual(h.discarded,[2]);assert.equal(h.image(),1)}
    else if(scenario==='hidden'){h.document.hidden=true;h.advance(100);assert.deepEqual(h.discarded,[2]);assert.equal(h.image(),1)}
    else if(scenario==='same'){h.result(2);assert.equal(h.visible(),2)}
    else{h.advance(90);assert.equal(h.image(),2);assert.equal(h.visible(),undefined)}
  }
});

test('16 fps photos with sparse 8 Hz recognition do not drop pictures in the pairing queue',()=>{
  const h=wideHarness();
  const events=[];
  for(let i=1;i<=40;i++){
    const at=(i-1)*62;
    events.push([at,0,i]);
    if(i%2===1)events.push([at+30,1,i]);
  }
  events.sort((a,b)=>a[0]-b[0]);
  for(const [at,type,id] of events){h.advance(at);if(type)h.result(id,75);else h.push(id,45)}
  h.advance(2600);
  assert.equal(h.frames.length,40);
  assert.deepEqual(h.frames.map(x=>x[1]),Array.from({length:40},(_,i)=>i+1));
  assert.deepEqual(h.discarded,[]);
  for(const [at,id] of h.frames)assert.ok(at-(id-1)*62<=40);
});

function roadHarness(){
  const clock=timing(), paints=[], calls=[];
  const context=new Proxy({},{
    get(o,k){return k in o?o[k]:(...args)=>{
      if(k==='drawImage')paints.push(clock.now());
      if(k==='clearRect')calls.length=0;
      if(k==='moveTo'||k==='lineTo'||k==='strokeRect')calls.push([k,...args]);
    }},
  });
  const road={hidden:true,width:384,height:240,getContext:()=>context};
  const layer={...road,style:{},getContext:()=>context};
  const ageLabel={textContent:'',removeAttribute(){},setAttribute(){}};
  const document={hidden:false};
  const window={n16PaintLanes(){},n16PaintVirtual(){}};
  class Image{naturalWidth=384;naturalHeight=240;async decode(){}}
  const ctx=vm.createContext({...clock.env,window,document,road,layer,ageLabel,roadEnabled:true,
    Image,Blob,URL,drawn(){},paintLabels(){},paintEstimate(){}});
  vm.runInContext(source.slice(source.indexOf('  const roadLiveMs='),source.indexOf('  // Reuse the preview\'s bounded, latest-only binary flow')),ctx);
  const roadContext=dual=>['native-model',dual,false,1];
  const marks=(id,native=true,changes={})=>({frame:id,capture_ns:id*50000000,age_ms:0,tracked:true,
    mode:native?'display':'dual',native_only:native,native_lead_point:[210,160],native_lead_m:22.4,
    detections:[],...changes});
  const picture=(id,dual=false,display=undefined,age=10,s=session)=>window.n16RoadVideo({
      session:s,source_frame_id:id,road_context:roadContext(dual),
      road_video:{frame:id,capture_ns:id*50000000,jpeg:'AA=='},road_display:display},age);
  const late=(id,display,dual=false,s=session)=>window.n16RoadVideo({
      session:s,source_frame_id:id,capture_ns:id*50000000,road_context:roadContext(dual),
      marks_only:true,road_display:display},0);
  return {...clock,paints,calls,picture,marks,late,ageLabel,road,layer};
}
test('native and dual ordinary frames each receive a bounded wait; native marker exact only',async()=>{
  for(const dual of [false,true]){
    const h=roadHarness();
    await h.picture(1,dual,h.marks(1,!dual));
    assert.equal(h.paints.length,1);
    h.advance(50);await h.picture(2,dual);
    assert.equal(h.paints.length,1);
    h.advance(69);await h.late(2,h.marks(2,!dual),dual);
    assert.equal(h.paints.length,2);
    if(!dual){
      assert.match(h.ageLabel.textContent,/앞차 추정 22.4/);
      assert.ok(h.calls.some(c=>c[0]==='lineTo'&&c[1]===210&&c[2]===160));
    }
    h.advance(100);await h.picture(3,dual);
    h.advance(140);
    assert.equal(h.paints.length,3);
    if(!dual){
      assert.match(h.ageLabel.textContent,/최근 앞차 추정/);
      assert.ok(!h.calls.some(c=>c[0]==='lineTo'&&c[1]===210&&c[2]===160));
    }
    h.advance(150);await h.picture(4,dual);
    h.advance(165);await h.late(4,h.marks(4,!dual,{capture_ns:4*50000000+1}),dual);
    assert.equal(h.paints.length,3);
    h.advance(190);assert.equal(h.paints.length,4);
    h.advance(400);
    if(!dual)assert.match(h.ageLabel.textContent,/동기화 대기/);
  }
});
test('native earlier pending picture paints before new one even with no model response',async()=>{
  const h=roadHarness();await h.picture(1,false,h.marks(1));h.advance(50);await h.picture(2);
  h.advance(70);await h.picture(3);
  assert.equal(h.paints.length,2);
  h.advance(110);assert.equal(h.paints.length,3);
  assert.ok(!h.calls.some(c=>c[0]==='lineTo'&&c[1]===210&&c[2]===160));
});

// Exercise the installed page's video and overlay paths together, with real JPEG decodes.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {chromium} = require('playwright');
const html = process.env.N16_VIEWER_HTML;
const options = {skip: !html && 'requires N16_VIEWER_HTML'};

async function viewer(t) {
  const browser = await chromium.launch({channel:process.env.CHROMIUM_CHANNEL || undefined});
  const page = await browser.newPage({viewport:{width:1600,height:900}});
  const errors = [];
  page.on('pageerror',e=>errors.push(e.message));
  t.after(async()=>{await browser.close();assert.deepEqual(errors,[])});
  await page.route('**/*',route=>{
    const url=new URL(route.request().url()).pathname;
    if(url==='/')return route.fulfill({path:html});
    if(/^\/n16-cutin\/(status\.(js|css)|vpn\.js)$/.test(url))
      return route.fulfill({path:path.join(__dirname,'..',path.basename(url))});
    return route.abort();
  });
  await page.addInitScript(()=>{
    window.WebSocket=class {close(){} addEventListener(){}};
    window.fetch=async url=>url==='/api/n16-cutin/status'?
      {ok:true,json:async()=>({road_stream:true,comma_connected:true,phase:'observing',application:{}})}:new Promise(()=>{});
  });
  await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
  await page.clock.pauseAt(new Date('2026-01-01T00:00:01Z'));
  await page.goto('http://127.0.0.1:8787/');
  await page.evaluate(()=>{
    networkConnected=true;
    const jpg=(width,height)=>{
      const c=document.createElement('canvas');
      c.width=width;c.height=height;
      return c.toDataURL('image/jpeg').split(',')[1];
    };
    const wide=jpg(640,400),road=jpg(384,240);
    const layer=$('roadOverlay');
    const painted=[[],[]],labels=[[],[]],colors=[[],[]];
    for(const [i,c] of [overlay,layer].entries()){
      const x=c.getContext('2d'),clear=x.clearRect.bind(x),stroke=x.strokeRect.bind(x),text=x.fillText.bind(x);
      x.clearRect=(a,b,w,h)=>{
        if(!a&&!b&&w===c.width&&h===c.height){painted[i]=[];labels[i]=[];colors[i]=[]}
        clear(a,b,w,h);
      };
      x.strokeRect=(a,b,w,h)=>{painted[i].push([a,x.getLineDash()[0]||0]);colors[i].push(x.strokeStyle);stroke(a,b,w,h)};
      x.fillText=(s,...args)=>{labels[i].push(s);text(s,...args)};
    }
    const session='d'.repeat(32),context=['model',true,false,1];
    const base=id=>({session,source_frame_id:id,capture_ns:id*5e7,index:id});
    window.showImage=async(id,opts={})=>{
      const data=base(id);
      const marks=camera=>opts.none?undefined:{
        session,camera,frame:id,capture_ns:data.capture_ns,reviewed:id-1,boxes:opts.empty?[]:[{
          source_frame:id-1,limit_ms:360,age_ms:50,label:'승용차',box:[88,80,170,160],
          cutin_state:'confirmed',confidence:.99,...opts.box
        }],...opts.marks};
      const age=opts.age??45;
      await draw({fresh:true,age_ms:age,frame:{...data,width:640,height:400,jpeg:wide,image_tracks:marks('wide')}},
                 generation,performance.now());
      await window.n16RoadVideo({...data,road_context:opts.native?['model',false,false,1]:context,
        road_video:{frame:id,capture_ns:data.capture_ns,jpeg:road},image_tracks:marks('road')},age);
    };
    window.observeImage=async(id,rows,age=50)=>{
      const f=base(id);
      await drawRecognition({fresh:true,age_ms:age,frame:{...f,width:640,height:400,detections:rows}},
                            generation,performance.now());
      await window.n16RoadVideo({...f,marks_only:true,road_context:context,
        road_display:{frame:id,capture_ns:f.capture_ns,age_ms:0,mode:'vehicles',tracked:true,detections:rows}},age);
    };
    window.lateRoad=async(id,change={})=>{
      const data=base(id);
      const tracks={session,camera:'road',frame:id,capture_ns:data.capture_ns,reviewed:id-1,boxes:[{
        source_frame:id-1,limit_ms:360,age_ms:50,label:'승용차',box:[104,70,179,146]
      }],...change};
      await window.n16RoadVideo({...data,road_context:context,marks_only:true,image_tracks:tracks,
        road_display:{frame:id-1,capture_ns:(id-1)*5e7,cpu:true,tracked:true,age_ms:50,
                      mode:'vehicles',detections:[actual(97)],projection:{frame:id,detections:[],recent:[]}}},20);
    };
    window.actual=x=>({box:[x,80,x+82,160],label:'트럭',confidence:.87});
    window.visibleBoxes=()=>[overlay,layer].map((c,i)=>c.hidden||c.style.opacity==='0'?[]:painted[i]);
    window.visibleTags=()=>labels;
    window.visibleColors=()=>colors;
  });
  return page;
}

const boxes=page=>page.evaluate(()=>visibleBoxes());
const both=rows=>[rows,rows];
const tracks=both([[88,16]]);
const none=both([]);

test('the object list does not give a score to a checked image or a prediction',options,async t=>{
  const page=await viewer(t);
  await page.evaluate(async()=>{
    await showImage(120,{none:true});
    await observeImage(120,[
      {box:[22,68,83,126],label:'대형차',image_match:true,estimated:true,exact_only:true,detail:true,age_ms:50},
      {...actual(128),estimated:true,confidence:0,age_ms:50,age_frames:1},
      {...actual(250),label:'일반 승용차',exact_only:true}
    ]);
  });
  assert.deepEqual(await page.locator('#objects li').allTextContents(),['대형차 추적','트럭 추정','일반 승용차 87%']);
});

test('a late CPU check uses the current road photo and cannot delay expiry or override an exact miss',options,async t=>{
  const page=await viewer(t);
  const road=async()=>(await boxes(page))[1];
  await page.evaluate(async()=>{
    await showImage(35,{age:5});
    await lateRoad(35);
  });
  await page.clock.runFor(40);
  assert.deepEqual(await road(),[[104,16]]);
  await page.evaluate(()=>observeImage(35,[]));
  assert.deepEqual(await road(),[]);
  await page.evaluate(()=>lateRoad(35));
  assert.deepEqual(await road(),[]);
  await page.evaluate(()=>showImage(38,{age:60}));
  await page.clock.runFor(30);
  await page.evaluate(()=>lateRoad(38));
  assert.deepEqual(await road(),[[104,16]]);
  await page.clock.runFor(150);
  assert.deepEqual(await road(),[]);
  await page.evaluate(async()=>{
    await showImage(42,{age:5});
    await lateRoad(42,{capture_ns:1});
  });
  await page.clock.runFor(40);
  assert.deepEqual(await road(),[]);
});

test('the previous CPU measurement paints only the photograph still visible during pairing',options,async t=>{
  const page=await viewer(t);
  const road=async()=>(await boxes(page))[1];
  await page.evaluate(()=>showImage(140,{age:50,none:true}));
  await page.clock.runFor(36);
  await page.evaluate(async()=>{
    await showImage(141,{age:5,none:true});
    await lateRoad(141);
  });
  assert.deepEqual(await road(),[[97,0]]);
  await page.clock.runFor(36);
  assert.deepEqual(await road(),[[104,16]]);
  await page.evaluate(()=>observeImage(141,[]));
  assert.deepEqual(await road(),[]);
  await page.evaluate(async()=>{
    await showImage(143,{age:5,none:true});
    await lateRoad(143);
  });
  assert.deepEqual(await road(),[]);
});

test('both image checks keep the original photo deadline and never copy alert or confidence',options,async t=>{
  const page=await viewer(t);
  await page.evaluate(()=>showImage(20));
  assert.deepEqual(await boxes(page),tracks);
  const labels=await page.evaluate(()=>visibleTags());
  for(const tags of labels){
    assert.ok(tags.some(s=>s.includes('추적')));
    assert.ok(!tags.some(s=>s.includes('%')||s.includes('끼어들기')));
  }
  await page.clock.runFor(194);
  await page.evaluate(()=>paintOverlays());
  assert.deepEqual(await boxes(page),tracks);
  await page.clock.runFor(1);
  assert.deepEqual(await boxes(page),none);
  await page.evaluate(()=>showImage(21,{box:{age_ms:300}}));
  await page.clock.runFor(14);
  assert.deepEqual(await boxes(page),tracks);
  await page.clock.runFor(1);
  assert.deepEqual(await boxes(page),none);
});

test('late measurements replace matches, explicit absence wins, and a checked miss blocks grace',options,async t=>{
  const page=await viewer(t);
  await page.evaluate(async()=>{await showImage(25);await observeImage(25,[actual(96)])});
  assert.deepEqual(await boxes(page),both([[96,0]]));
  await page.evaluate(()=>showImage(26,{empty:true}));
  assert.deepEqual(await boxes(page),none);
  await page.evaluate(()=>showImage(27));
  assert.deepEqual(await boxes(page),tracks);
  await page.evaluate(()=>observeImage(27,[]));
  assert.deepEqual(await boxes(page),none);
  await page.clock.runFor(195);
  assert.deepEqual(await boxes(page),none);
  await page.evaluate(()=>showImage(28,{none:true}));
  assert.deepEqual(await boxes(page),none);
});

test('a repeatedly seen stopped car can replace an expired prediction beside real detections',options,async t=>{
  const page=await viewer(t);
  await page.evaluate(async()=>{
    await showImage(100,{box:{confirmed_stop:true,source_frame:97,age_ms:150,limit_ms:2200}});
    await observeImage(100,[actual(240),{box:[86,81,171,160],estimated:true,age_ms:150,age_frames:3}]);
  });
  assert.deepEqual(await boxes(page),both([[240,0],[88,16]]));
  await page.evaluate(async()=>{
    await showImage(101,{box:{confirmed_stop:true,limit_ms:2200}});
    await observeImage(101,[actual(92)]);
  });
  assert.deepEqual(await boxes(page),both([[92,0]]));
  await page.evaluate(async()=>{
    await showImage(102,{box:{confirmed_stop:true,limit_ms:4000}});
    await observeImage(102,[]);
  });
  assert.deepEqual(await boxes(page),none);
});

test('session, view, exact exposure, boundaries, native mode and a hidden tab invalidate checks',options,async t=>{
  const page=await viewer(t);
  let n=101;
  for(const item of [{marks:{session:'old'}},{marks:{capture_ns:3}},{marks:{camera:'other'}},
      {marks:{frame:12}},{box:{age_ms:360}},{box:{source_frame:1}},{box:{limit_ms:9000}},
      {box:{box:[-1,80,180,160]}},{age:240}]){
    await page.evaluate(([id,o])=>showImage(id,o),[n++,item]);
    assert.deepEqual(await boxes(page),none,JSON.stringify(item));
  }
  await page.evaluate(id=>showImage(id,{native:true}),n++);
  assert.deepEqual(await boxes(page),[[[88,16]],[]]);
  await page.evaluate(id=>showImage(id),n++);
  assert.deepEqual(await boxes(page),tracks);
  await page.evaluate(()=>{
    Object.defineProperty(document,'hidden',{configurable:true,value:true});
    document.dispatchEvent(new Event('visibilitychange'));
  });
  assert.deepEqual(await boxes(page),none);
});

test('fresh stopped matches survive the overlay clock, then disappear without a new photo',options,async t=>{
  const page=await viewer(t);
  await page.evaluate(async()=>{await showImage(90,{none:true});await observeImage(90,[actual(82)])});
  for(let gap=1;gap<=38;gap++){
    await page.clock.runFor(50);
    await page.evaluate(n=>showImage(90+n,{marks:{reviewed:90},box:{confirmed_stop:true,limit_ms:2200,age_ms:n*50,source_frame:90}}),gap);
    assert.deepEqual(await boxes(page),tracks);
  }
  assert.equal(await page.evaluate(()=>recognitionUntil),0);
  await page.clock.runFor(195);
  assert.deepEqual(await boxes(page),none);
  await page.clock.runFor(110);
  assert.equal(await page.locator('#overlayAge').getAttribute('data-held'),'');
});

test('a late prior exposure can corroborate only a unique current native-window texture match',options,async t=>{
  const page=await viewer(t);
  const wide=async()=>(await boxes(page))[0];
  await page.evaluate(async()=>{
    await showImage(180,{marks:{reviewed:178},box:{source_frame:178,age_ms:100,native_center:true}});
    await observeImage(179,[{...actual(90),exact_only:true,cutin_state:'confirmed'}]);
  });
  assert.deepEqual(await wide(),[[88,16]]);
  const tags=(await page.evaluate(()=>visibleTags()))[0];
  assert.ok(tags.some(s=>s.includes('추적')));
  assert.ok(!tags.some(s=>s.includes('끼어들기')||s.includes('%')));
  await page.clock.runFor(196);
  assert.deepEqual(await wide(),[]);
  await page.evaluate(async()=>{
    await showImage(182,{marks:{reviewed:180},box:{source_frame:180,age_ms:100,paired_match:true}});
    await observeImage(181,[{...actual(90),exact_only:true}]);
  });
  assert.deepEqual(await wide(),[[88,16]]);
  for(const [i,kind] of ['empty','estimated','weak','ambiguous','unrelated','other','expired'].entries()){
    await page.evaluate(async({id,kind})=>{
      const row={...actual(kind==='unrelated'?210:89),exact_only:true,estimated:kind==='estimated',confidence:kind==='weak'?.22:.8};
      const delta=kind==='expired'?4:2;
      await showImage(id,{marks:{reviewed:id-delta},box:{source_frame:id-delta,age_ms:50*delta,native_center:kind!=='other'}});
      await observeImage(id-1,kind==='empty'?[]:kind==='ambiguous'?[row,{...row,box:[91,80,173,160]}]:[row]);
    },{id:185+i*5,kind});
    await page.clock.runFor(40);
    assert.deepEqual(await wide(),[],kind);
  }
  await page.evaluate(async()=>{
    await showImage(222,{marks:{reviewed:220},box:{source_frame:220,age_ms:100,native_center:true}});
    await observeImage(221,[{...actual(91),exact_only:true}]);
    await observeImage(222,[]);
  });
  assert.deepEqual(await wide(),[]);
});

test('late CPU and lower-score wide results belong only to the original exposure',options,async t=>{
  const page=await viewer(t);
  await page.evaluate(async()=>{
    await showImage(66,{none:true});
    await observeImage(66,[{...actual(102),confidence:.22,exact_only:true}]);
  });
  assert.deepEqual((await boxes(page))[0],[[102,0]]);
  assert.ok((await page.evaluate(()=>visibleTags()))[0].some(s=>s.includes('22%')));
  await page.clock.runFor(30);
  await page.evaluate(()=>showImage(67,{none:true}));
  assert.deepEqual((await boxes(page))[0],[]);
  await page.evaluate(()=>observeImage(67,[actual(109)]));
  assert.deepEqual((await boxes(page))[0],[[109,0]]);
});

test('an entry highlights only the car on the matching road photograph',options,async t=>{
  const page=await viewer(t);
  await page.evaluate(async()=>{
    await showImage(76,{none:true});
    await observeImage(76,[actual(10),{...actual(166),cutin_state:'entering'}]);
  });
  assert.deepEqual((await page.evaluate(()=>visibleColors()))[1],['#8df9ae','#ffeb3b']);
  await page.clock.runFor(30);
  await page.evaluate(()=>showImage(77,{none:true}));
  assert.ok(!(await page.evaluate(()=>visibleColors()))[1].includes('#ffeb3b'));
});

import test from 'node:test';
import assert from 'node:assert/strict';
import {checked,comparisonLabel,projection,status,protocol,wheelMode,Display} from '../viewer.mjs';

const path=Array.from({length:6},(_,i)=>[(i+1)*3,(i+1)*.1]);
const fixture=()=>({protocol,boot:'boot',state:'proposal',valid_for_ms:200,
  data:{frame:100,model_ns:1e12,source:'cd210',peak_m:.15,proposal:1,native:path.map(p=>[...p]),proposed:path.map(([x,y])=>[x,y+.1])}});

test('same six points are displayed without magnifying the displacement',()=>{
  const input=fixture(),before=structuredClone(input);const value=checked(input,30);
  assert.equal(value.remaining,170);assert.deepEqual(input,before);
  const p=projection([path,input.data.proposed],800,500);
  const a=p.point([5,0]),b=p.point([5,.1]),f=p.point([5.1,0]);
  assert.ok(Math.abs(Math.hypot(b[0]-a[0],b[1]-a[1])-.1*p.scale)<1e-9);
  assert.ok(Math.abs(Math.hypot(f[0]-a[0],f[1]-a[1])-.1*p.scale)<1e-9);
});
test('slow, stale and malformed input is rejected instead of extending its lifetime',()=>{
  assert.equal(checked(fixture(),201),null);
  for(const change of [{protocol:'old'},{boot:''},{valid_for_ms:301},{valid_for_ms:0},{state:'simulation'}]){
    assert.equal(checked({...fixture(),...change}),null);
  }
  const input=fixture();input.data.native[0][0]=NaN;assert.equal(checked(input),null);
});
test('a displayed proposal cannot be promoted to an applied target by its geometry',()=>{
  const input=fixture();input.enabled=true;input.vehicle={lat_active:true,steering_deg:-42};
  assert.match(status(input)[1],/반영 미확인/);assert.equal(wheelMode(input),'native');
  input.state='applied';assert.equal(status(input)[0],'조향보조 작동 중');assert.equal(wheelMode(input),'applied');
  input.vehicle.lat_active=false;assert.equal(wheelMode(input),'idle');
  input.vehicle={override:true};assert.match(status(input)[0],/운전자 개입/);
  input.state='native';input.vehicle=null;input.data.proposed=null;assert.equal(wheelMode(input),'idle');
});
test('target confirmation expires before the paired geometry',()=>{
  const input={...fixture(),state:'applied',applied_for_ms:10};
  assert.equal(checked(input,11).snapshot.state,'proposal');
  assert.equal(checked(input,5).snapshot.state,'applied');
  assert.equal(checked(input,5).appliedRemaining,5);
});

const drive=()=>({...fixture(),state:'applied',enabled:true,applied_for_ms:60,
  vehicle:{speed_kph:60.4,steering_deg:-25.5,valid_for_ms:80,stamp_ns:1e12+50e6,lat_active:true,override:false}});
const pending=()=>{const s=drive();s.state='native';s.reason='comparison_waiting';
  Object.assign(s.data,{proposal:0,peak_m:0,proposed:null,reason:s.reason});return s;};
test('a legacy zero shift is never a proposal, even with the turn signal on',()=>{
  const d=new Display(), s=pending();
  Object.assign(s.data,{indicator:-1,proposed:structuredClone(s.data.native),reason:'road'});
  s.reason='road';s.vehicle.left=true;
  d.receive(s,5,1000);
  assert.equal(d.at(1000).data.proposed,null);
  assert.equal(d.at(1000).data.reason,'road');
  assert.match(comparisonLabel(d.at(1000).data),/도로 정보 부족/);
  assert.match(comparisonLabel(d.at(1300).data),/대기/);
  assert.equal(wheelMode(d.at(1000)),'native');
  assert.ok(s.data.proposed,'original transport evidence must survive normalization');
  const bogus=drive();bogus.data.proposed=structuredClone(bogus.data.native);
  assert.equal(checked(bogus),null);
});
test('a late matching comparison may fill a live native frame only once, without extending it',()=>{
  const d=new Display(),s=pending();s.valid_for_ms=130;
  d.receive(s,10,1000);
  const next=drive();next.state='proposal';next.data.native[0][0]+=.000004;
  next.vehicle.stamp_ns+=20e6;
  d.receive(next,5,1020);
  assert.equal(d.at(1020).state,'proposal');assert.ok(d.at(1119).data.proposed);
  assert.equal(wheelMode(d.at(1020)),'native');
  d.receive(next,0,1070);assert.equal(d.at(1120).data.proposed,undefined);
  for(const alter of [v=>v.data.frame++,v=>v.data.source='scarab',v=>v.data.native[1][0]+=.001,
                      v=>v.data.model_ns--,v=>v.vehicle.stamp_ns--,v=>v.data.capture_ns+=9e6]){
    const x=new Display(),start=pending(),late=drive();
    start.data.capture_ns=late.data.capture_ns=1e12-40e6;alter(late);
    x.receive(start,0,1000);x.receive(late,0,1010);
    assert.ok(!x.at(1010).data?.proposed);assert.notEqual(wheelMode(x.at(1010)),'applied');
  }
  const x=new Display();x.receive(s,0,1000);x.receive(next,0,1130);
  assert.ok(!x.at(1130).data.proposed);
});
test('an intervening driver input or loss of lateral authority retires the live overlay',()=>{
  for(const changed of [{override:true},{lat_active:false}]){
    const v=new Display(),s=drive();v.receive(s,5,1000);
    v.receive({protocol,boot:s.boot,state:'instruments',vehicle:{...s.vehicle,stamp_ns:1e12+60e6,...changed}},1,1010);
    assert.ok(v.at(1010).data.native);assert.ok(!v.at(1010).data.proposed);
    assert.equal(v.at(1010).state,'native');assert.equal(wheelMode(v.at(1010)),'idle');
    v.receive({...s,vehicle:{...s.vehicle,stamp_ns:1e12+70e6}},1,1020);
    assert.ok(!v.at(1020).data.proposed);assert.notEqual(v.at(1020).state,'applied');
  }
});
test('measured values survive normal RTT; confirmation, comparison and recent path expire separately',()=>{
  const d=new Display();d.receive(drive(),30,1000);
  assert.equal(wheelMode(d.at(1029)),'applied');
  assert.equal(wheelMode(d.at(1030)),'native');
  assert.equal(wheelMode(d.at(1050)),'idle');
  assert.ok(d.at(1169).data.proposed);
  assert.equal(d.at(1170).data.proposed,undefined);
  assert.equal(d.at(1170).recent,true);
  assert.equal(d.at(1170).sample.steering_deg,-25.5);
  assert.equal(d.at(1420).data,null);
  assert.equal(d.at(1499).sample.speed_kph,60.4);
  assert.equal(d.at(1500).sample,null);
  d.reset();d.receive(drive(),120,1000);
  assert.equal(wheelMode(d.at(1000)),'idle');
  assert.equal(d.at(1000).sample.speed_kph,60.4);
  assert.equal(d.at(1000).state,'proposal');
});
test('instruments update between paths and never renew or promote control',()=>{
  const d=new Display(),s=drive();
  d.receive(s,30,1000);
  const packet=(i,override=false)=>({protocol:s.protocol,boot:s.boot,state:'instruments',
    vehicle:{...s.vehicle,stamp_ns:s.vehicle.stamp_ns+i*20e6,steering_deg:i,speed_kph:i+40,override}});
  d.receive(packet(1),30,1020);
  assert.equal(d.at(1020).sample.steering_deg,1);
  assert.equal(wheelMode(d.at(1020)),'applied');
  assert.equal(wheelMode(d.at(1030)),'native');
  d.receive(packet(2),30,1040);
  d.receive(packet(1),30,1041);
  assert.equal(d.at(1041).sample.speed_kph,42);
  assert.equal(wheelMode(d.at(1050)),'idle');
  d.receive(packet(3),30,1060);
  assert.equal(wheelMode(d.at(1060)),'idle');
  assert.equal(d.at(1420).data,null);
  d.receive(packet(3),0,1559);
  assert.equal(d.at(1560).sample,null);
  d.reset();d.receive(s,30,1000);
  d.receive(packet(1,true),30,1020);
  assert.equal(wheelMode(d.at(1020)),'idle');
  d.receive({...packet(2),boot:'second'},30,1040);
  assert.equal(d.at(1040).data,null);
});
test('a stationary wheel never alternates labels between 20 Hz paths and 100 Hz measurements',()=>{
  const d=new Display(),s=drive();
  for(let i=0;i<1000;i++){
    const time=1000+i*10;
    const vehicle={...s.vehicle,stamp_ns:s.vehicle.stamp_ns+i*10e6,lat_active:false,
      control_valid_for_ms:72,speed_kph:0,steering_deg:-.7};
    const p=i%5?{protocol,boot:s.boot,state:'instruments',vehicle}:
      {...s,data:{...s.data,model_ns:s.data.model_ns+i*10e6},vehicle};
    d.receive(p,15,time);
    const current=d.at(time);
    assert.deepEqual(status(current),['조향 대기','횡제어 비활성']);
    assert.equal(current.sample.steering_deg,-.7);
    assert.equal(current.sample.speed_kph,0);
    assert.equal(wheelMode(current),'idle');
  }
  assert.deepEqual(status(d.at(11047)),['실측값 표시','조향 상태 확인 중']);
  assert.equal(d.at(11506).sample,null);
});
test('new inactive and override messages supersede a confirmation, never regrant it and expire independently',()=>{
  const d=new Display(),s=drive();
  const send=(i,v)=>d.receive({protocol,boot:s.boot,state:'instruments',
    vehicle:{...s.vehicle,stamp_ns:s.vehicle.stamp_ns+i*10e6,control_valid_for_ms:40,...v}},5,1000+i*10);
  d.receive(s,5,1000);
  assert.equal(wheelMode(d.at(1000)),'applied');
  send(1,{override:true});
  assert.equal(status(d.at(1010))[0],'운전자 개입');
  send(2,{});
  assert.equal(wheelMode(d.at(1020)),'idle');
  send(3,{lat_active:false});
  assert.equal(status(d.at(1064))[0],'조향 대기');
  assert.equal(status(d.at(1065))[0],'실측값 표시');
  for(const ttl of [0,-1,101,null]){
    send(4,{lat_active:false,control_valid_for_ms:ttl});
    assert.equal(d.at(1040).vehicle,null);
  }
  send(5,{lat_active:null,control_valid_for_ms:60});
  assert.equal(d.at(1050).vehicle,null);
  assert.equal(d.at(1050).sample.speed_kph,60.4);
});
test('timely active models display immediately, including the first frame',()=>{
  const d=new Display();
  for(let i=0;i<500;i++){
    const s=drive(),now=1000+i*10;
    s.data.model_ns+=i*10e6;
    s.vehicle.stamp_ns+=i*10e6;
    s.vehicle.steering_deg=i*.1;
    if(i%5){s.state='instruments';s.data=null;}
    d.receive(s,15,now);
    assert.equal(d.at(now).sample.steering_deg,i*.1);
    assert.equal(wheelMode(d.at(now)),'applied');
  }
});
test('repeated expired control windows cannot flash positive on every reading',()=>{
  const d=new Display();
  const push=(i,elapsed=55,changes={})=>{
    const s=drive(),now=1000+i*50;
    s.data.model_ns+=i*50e6;
    s.vehicle.stamp_ns+=i*50e6;
    Object.assign(s.vehicle,{steering_deg:i},changes);
    d.receive(s,elapsed,now);
    return d.at(now);
  };
  for(let i=0;i<20;i++){
    const view=push(i);
    assert.equal(view.sample.steering_deg,i);
    if(i>=2)assert.equal(wheelMode(view),'idle');
    assert.equal(d.at(1025+i*50).vehicle,null);
  }
  for(let i=20;i<=23;i++)assert.equal(wheelMode(push(i,5)),'idle');
  assert.equal(wheelMode(push(24,5)),'applied');
  push(25);push(26);push(27);
  assert.equal(status(push(28,10,{override:true}))[0],'운전자 개입');
  assert.equal(status(push(29,10,{lat_active:false}))[0],'조향 대기');
  assert.equal(wheelMode(push(30,10)),'applied');
});
test('dropped model, separate vehicle and frozen samples cannot renew old data',()=>{
  const d=new Display(),s=drive();
  d.receive(s,80,1000);
  d.receive(structuredClone(s),5,1200);
  const waiting={...s,state:'waiting',reason:'model',data:null,valid_for_ms:0,vehicle:null};
  d.receive(waiting,1,1250);
  assert.ok(d.at(1300).data.native);
  assert.equal(wheelMode(d.at(1300)),'idle');
  d.receive({...waiting,vehicle:{...s.vehicle,speed_kph:0,steering_deg:0,stamp_ns:1.1e12}},30,1350);
  assert.equal(d.at(1370).data,null);
  assert.equal(d.at(1370).sample.speed_kph,0);
  assert.equal(d.at(1370).sample.steering_deg,0);
  d.receive({...s,boot:'two',state:'waiting',reason:'model',data:null,vehicle:null},0,1400);
  assert.equal(d.at(1400).sample,null);
});
test('only newest valid measured carState with a recent timestamp can supply missing instruments',()=>{
  const s=drive(),d=new Display();s.vehicle=null;s.data.capture_ns=1e12-40e6;
  const row=[1e12+55e6,10,0,-34,0,0,0,0,false,false,false,false,false,true,true,false,false];
  s.events={schema:1,at_ns:1e12+60e6,carState:[row]};
  d.receive(s,120,1000);
  assert.equal(d.at(1000).sample.speed_kph,36);
  assert.equal(d.at(1000).sample.steering_deg,-34);
  assert.equal(d.at(1000).state,'proposal');
  assert.equal(wheelMode(d.at(1000)),'idle');
  for(const changes of [{0:1e12-60e6},{0:1e12+61e6},{1:null},{3:NaN},{14:false}]){
    d.reset();s.events.carState=[row,Object.assign([...row],changes)];
    d.receive(s,0,1000);assert.equal(d.at(1000).sample,null);
  }
});
test('a burst of delayed responses cannot replay old frames, controls or meters',()=>{
  const d=new Display(),s=drive();
  d.receive(s,950,1000);assert.equal(d.at(1000).data,null);assert.equal(d.at(1000).sample,null);
  d.receive(s,0,1050);assert.equal(d.at(1050).data,null);assert.equal(d.at(1050).sample,null);
  d.reset();d.receive(drive(),20,2000);
  s.data.model_ns--;s.vehicle.stamp_ns--;s.vehicle.steering_deg=22;
  d.receive(s,5,2010);assert.equal(d.at(2010).sample.steering_deg,-25.5);
  assert.equal(wheelMode(d.at(2010)),'idle');
  d.reset();assert.equal(d.at(2010).sample,null);assert.equal(d.at(2010).data,null);
});
test('automatic scale does not jump across the same boundary on every read',()=>{
  const scale=(x,last)=>projection([[[x,0]]],800,500,0,last).forward;
  assert.equal(scale(50.1,50),55);assert.equal(scale(49.9,55),55);assert.equal(scale(49,55),50);
  assert.equal(projection([path],800,500,10,55).forward,10);
});

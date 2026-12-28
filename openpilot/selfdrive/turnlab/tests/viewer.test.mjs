import test from 'node:test';
import assert from 'node:assert/strict';
import {checked,projection,status,protocol,wheelMode} from '../viewer.mjs';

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

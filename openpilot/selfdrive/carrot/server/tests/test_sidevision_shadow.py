"""Receive-only context regressions, runnable without a vehicle or cereal."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
path=Path(__file__).parents[1]/'features/sidevision_shadow.py'
spec=importlib.util.spec_from_file_location('context_under_test',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class ContextTests(unittest.TestCase):
  def cache(self):
    c=module.ContextCache();c.route='route-a'
    ts=2_000_000_000
    model={k:{} for k in (*module.GROUPS,'action')}
    model.update(frameId=7,timestampEof=ts)
    c.add('modelV2',ts+50_000_000,True,model)
    c.add('roadCameraState',ts+1_000_000,True,{'frameId':7,'timestampEof':ts,'sensor':'ar0231'})
    c.add('carState',ts-20_000_000,True,{'vEgo':10})
    c.add('liveCalibration',ts-100_000_000,True,{'calStatus':'calibrated','rpyCalib':[0,0,0],'height':[1.2]})
    return c,ts

  def test_exact_frame_and_preceding_car(self):
    c,ts=self.cache()
    c.add('carState',ts+1,True,{'vEgo':99})
    r=c.snapshot(7,ts+100_000_000)
    self.assertTrue(r['available']);self.assertFalse(r['vehicle_control_enabled'])
    self.assertEqual(r['state']['car']['vEgo'],10)
    self.assertEqual(r['state']['alignment']['car_age_ms'],20)
    self.assertFalse(c.snapshot(8,ts+100_000_000)['available'])

  def test_invalid_new_calibration_revokes_valid(self):
    c,ts=self.cache()
    c.add('liveCalibration',ts-1,False,{'calStatus':'calibrated','rpyCalib':[0,0,0],'height':[1.2]})
    self.assertEqual(c.snapshot(7,ts+1)['reason'],'invalid_source_message')

  def test_expired_future_and_wrong_camera(self):
    c,ts=self.cache()
    for now in (ts-1,ts+700_000_001):
      self.assertEqual(c.snapshot(7,now)['reason'],'stale_or_future_frame')
    c.cameras[7]['value']['timestampEof']+=2_000_000
    self.assertEqual(c.snapshot(7,ts+100_000_000)['reason'],'camera_model_timestamp_mismatch')

  def test_stale_ego_and_calibration(self):
    c,ts=self.cache();c.cars[0]['mono']=ts-100_000_001
    self.assertEqual(c.snapshot(7,ts+1)['reason'],'stale_or_future_context')
    c,ts=self.cache();c.calibration[0]['mono']=ts-1_000_000_001
    self.assertEqual(c.snapshot(7,ts+1)['reason'],'stale_calibration')

  def test_route_reset_and_bounded_cache(self):
    c,ts=self.cache()
    for fid in range(200):c.add('roadCameraState',ts,True,{'frameId':fid})
    self.assertEqual(len(c.cameras),160)
    epoch=c.epoch;c.reset('route-b')
    self.assertNotEqual(c.epoch,epoch);self.assertFalse(c.models);self.assertFalse(c.cameras)
    self.assertFalse(c.snapshot(7,ts+1)['available'])

  def test_invalid_model_overwrites_previous(self):
    c,ts=self.cache();c.add('modelV2',ts+1,False,c.models[7]['value'])
    self.assertEqual(c.snapshot(7,ts+50_000_000)['reason'],'invalid_source_message')

  def test_actual_output_is_timestamped_and_never_claimed_exact_camera_alignment(self):
    c,ts=self.cache()
    c.add('carControl',ts+60_000_000,True,{'actuators':{'accel':-.2}})
    c.add('carControl',ts+200_000_000,True,{'actuators':{'accel':99}})
    result=c.snapshot(7,ts+100_000_000)
    row=result['native_telemetry']['carControl']
    self.assertEqual(row['value']['actuators']['accel'],-.2)
    self.assertEqual(row['offset_from_camera_ms'],60.)
    self.assertIn('full-rate chronology',row['alignment'])
    c.reset('next-route')
    self.assertFalse(c.telemetry['carControl'])

  def test_published_track_request_is_distinct_from_actual_output(self):
    c,ts=self.cache()
    c.models[7]['value']['sidevisionTrack']={'active':True,'curvatureDelta':.0001,'reason':'native_turn_lane_assist'}
    c.add('carOutput',ts+70_000_000,False,{'actuatorsOutput':{'steer':0.}})
    result=c.snapshot(7,ts+100_000_000)
    self.assertTrue(result['state']['model']['sidevisionTrack']['active'])
    self.assertFalse(result['native_telemetry']['carOutput']['valid'])
    self.assertIsNone(module.json_safe({'bad':float('nan')})['bad'])


if __name__=='__main__':unittest.main()

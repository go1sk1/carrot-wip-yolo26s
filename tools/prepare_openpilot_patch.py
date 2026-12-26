"""Generate reviewable Carrot changes without editing the input checkout."""
import argparse
import difflib
from pathlib import Path


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('openpilot anchor changed: ' + old[:90])
    return text.replace(old, new, 1)


def planner_source(text, name):
    return once(text, 'class ' + name + ':',
                'from yolop.openpilot_hooks import OpenpilotHooks\n\n\nclass ' + name + ':')


def changes_for(root):
    base = Path(root)
    changes = {}
    name = 'openpilot/selfdrive/controls/lib/longitudinal_planner.py'
    old = (base/name).read_text(encoding='utf-8')
    new = planner_source(old, "LongitudinalPlanner")
    new = once(new, '    self.n16_cutin = N16CutinConsumer()',
               '    self.n16_cutin = N16CutinConsumer()\n    self.yolop = OpenpilotHooks("longitudinal")')
    new = once(new, '    self.n16_cutin.apply(self, sm, reset_state, carrot)',
               """    if self.yolop.longitudinal(self, sm, reset_state):
      self.n16_cutin.value = {'applied': False, 'reason': 'yolop_selected'}
    else:
      self.n16_cutin.apply(self, sm, reset_state, carrot)""")
    changes[name] = (old, new)
    name = 'openpilot/selfdrive/controls/lib/lateral_planner.py'
    old = (base/name).read_text(encoding='utf-8')
    new = once(old, 'class LateralPlanner:', 'from yolop.turn_plan import TurnPlan\n\n\nclass LateralPlanner:')
    new = once(new, '    self.laneless_only = True\n\n  def reset_mpc',
               '    self.laneless_only = True\n    self.yolop = TurnPlan(LateralMpc, yaw_from_path_no_scipy, vehicle=CP)\n\n  def reset_mpc')
    new = once(new, '    self.lat_mpc.run(self.x0,',
               '    self.yolop.capture(self, sm, model_active, p, (self.lateralPathCost, self.lateralMotionCost,\n'
               '                                                 LATERAL_ACCEL_COST, LATERAL_JERK_COST, STEERING_RATE_COST))\n'
               '    self.lat_mpc.run(self.x0,')
    changes[name] = (old, new)
    name = 'openpilot/selfdrive/controls/plannerd.py'
    old = (base/name).read_text(encoding='utf-8')
    new = once(old, "'livePose', 'cameraOdometry'],", "'livePose', 'cameraOdometry', 'liveCalibration', 'navInstruction', 'liveDelay'],")
    new = once(new, "ignore_avg_freq=['radarState'],", "ignore_avg_freq=['radarState', 'liveCalibration', 'navInstruction'],")
    new = once(new, '      lateral_planner.publish(sm, pm, carrot)',
               '      if not lateral_planner.yolop.publish_if_ready(lateral_planner, sm, pm, carrot):\n'
               '        lateral_planner.publish(sm, pm, carrot)')
    new = once(new, '    diagnostics.record(',
               "    elif sm.updated['liveTracks'] and sm.seen['modelV2']:\n"
               "      lateral_planner.yolop.publish_if_ready(lateral_planner, sm, pm, carrot)\n\n"
               '    diagnostics.record(')
    changes[name] = (old, new)
    name = 'openpilot/system/manager/process_config.py'
    old = (base/name).read_text(encoding='utf-8')
    new = once(old, 'def signal_color_observer(', """def yolop_link(started: bool, params: Params, CP: car.CarParams) -> bool:
  return os.path.isfile('/data/yolop-project/link.key')


def signal_color_observer(""")
    anchor = '  CutinObserverProcess("n16cutind", "tools.n16_cutin.comma", n16_cutin_camera, enabled=TICI, restart_if_crash=True, spawn=True),'
    new = once(new, anchor, anchor + '\n  CutinObserverProcess("yolopd", "yolop.comma_daemon", yolop_link, enabled=TICI, restart_if_crash=True, spawn=True),')
    changes[name] = (old, new)
    return changes


def generate(root):
    return ''.join('\n' if line == ' \n' else line
                   for name, (old, new) in changes_for(root).items()
                   for line in difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                    fromfile='a/'+name, tofile='b/'+name))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    Path(args.output).write_text(generate(args.root), encoding='utf-8', newline='\n')

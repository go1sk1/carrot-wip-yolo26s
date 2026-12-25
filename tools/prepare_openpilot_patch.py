"""Produce a reviewable patch; never edit the supplied openpilot checkout."""
import argparse
import difflib
from pathlib import Path


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('openpilot anchor changed: ' + old[:90])
    return text.replace(old, new, 1)


def generate(root):
    base = Path(root)
    changes = {}
    name = 'openpilot/selfdrive/controls/lib/longitudinal_planner.py'
    old = (base/name).read_text(encoding='utf-8')
    new = once(old, 'class LongitudinalPlanner:', 'from yolop.openpilot_hooks import OpenpilotHooks\n\nclass LongitudinalPlanner:')
    new = once(new, '    self.n16_cutin = N16CutinConsumer()', '    self.n16_cutin = N16CutinConsumer()\n    self.yolop = OpenpilotHooks("longitudinal")')
    new = once(new, '    self.n16_cutin.apply(self, sm, reset_state, carrot)',
               '    # YOLOP owns external assistance in this project.\n    self.yolop.longitudinal(self, sm, reset_state)')
    changes[name] = (old,new)
    name = 'openpilot/selfdrive/controls/lib/lateral_planner.py'
    old = (base/name).read_text(encoding='utf-8')
    new = once(old, 'class LateralPlanner:', 'from yolop.openpilot_hooks import OpenpilotHooks\n\nclass LateralPlanner:')
    new = once(new, '    self.laneless_only = True\n\n  def reset_mpc', '    self.laneless_only = True\n    self.yolop = OpenpilotHooks("lateral")\n\n  def reset_mpc')
    new = once(new, '    if self.lanelines_active:\n      self.plan_yaw, self.plan_yaw_rate',
               '    yolop_corrected = self.yolop.lateral(self, sm)\n    if self.lanelines_active or yolop_corrected:\n      self.plan_yaw, self.plan_yaw_rate')
    changes[name] = (old,new)
    name = 'openpilot/selfdrive/controls/plannerd.py'
    old = (base/name).read_text(encoding='utf-8')
    new = once(old, "'livePose', 'cameraOdometry'],", "'livePose', 'cameraOdometry', 'liveCalibration', 'navInstruction'],")
    changes[name] = (old,new)
    return ''.join(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+name,tofile='b/'+name)) for name,(old,new) in changes.items())


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    Path(args.output).write_text(generate(args.root),encoding='utf-8')


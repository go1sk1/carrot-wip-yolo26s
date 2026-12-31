"""PC-only steering and chassis plant. The controller is in k5_control.

Fitted to non-overridden K5 torque/angle samples. This is an empirical,
uncertain response model, especially at large wheel angles. No EPS interface.
"""
from __future__ import annotations

from collections import deque
import math
import numpy as np

import k5_control as k

# Effective carOutput -> angle response. One additional tick represents
# controlsd -> card; camera delay is a separate upstream queue.
DELAY = 8
PIPE = DELAY + 1
STIFF, LOAD, DRAG, DAMP = .403897, .050061, 3.631152, .015062
TAU, BREAKAWAY, HAND, BANK = .030943, 35.725677, .180431, 814.760582
CHASSIS_RATIO = 13.55


def dynamics(wheel, rate, delivered, v2, *, driver=0., roll=0., offset=0., batch=False):
    """Coulomb breakaway plus speed-dependent centering and viscous damping."""
    stiffness = STIFF + LOAD*v2/(1.+.00115*v2)
    balance = delivered + HAND*driver - BANK*roll - stiffness*(wheel-offset)
    clip = np.clip if batch else k._clip
    target = (balance-clip(balance, -BREAKAWAY, BREAKAWAY))/(DRAG+DAMP*v2)
    rate = rate + (k.DT/TAU)*(target-rate)
    return wheel + k.DT*rate, rate


def yaw_rate(speed, wheel):
    # Physical steering ratio and controller SteerRatioRate are distinct.
    return speed*(math.pi / 180.)*wheel/(CHASSIS_RATIO*k.BASE*(1.-k.SLIP*speed**2))


def curvature(road_degrees):
    return -math.tan(math.radians(road_degrees)) / k.BASE


class Steering:
    """One continuous controller, issued-torque FIFO and plant for one trial."""
    def __init__(self, car, ratio):
        self.wheel = float(car.steer*ratio)
        self.rate = 0.
        self.ratio = ratio
        self.control = k.Control(k.Geometry(car.v).actual(self.wheel))
        self.queue = deque([0]*PIPE)
        self.ticks = self.slew = self.full = self.cut = self.extrapolated = 0
        self.sum_change = self.peak_rate = 0.
        self.outputs = []

    def snapshot(self, speed, last, cmd):
        c = self.control
        return (speed, self.wheel, self.rate, c.desired, c.integral, c.output, c.limited,
                c.high_frames, last, cmd, *self.queue)

    def step(self, car, target, v_next, *, held, previous):
        old = car.hd
        car.saturated = False
        c = self.control
        for j in range(5):
            v = car.v+(v_next-car.v)*(j+.5)/5.
            vm = k.Geometry(v)
            prior = c.output
            applied = c.tick(vm, self.wheel, curvature(previous if j < held else target))
            self.outputs.append(applied)
            self.queue.append(applied)
            self.wheel, self.rate = dynamics(self.wheel, self.rate, self.queue.popleft(), vm.v2)
            self.ticks += 1
            self.full += int(abs(c.torque) >= 1.-1.e-6)
            self.slew += int(c.requested != c.output)
            self.cut += int(not c.request)
            self.extrapolated += int(abs(self.wheel) >= 85.)
            self.sum_change += abs(c.output-prior)
            self.peak_rate = max(self.peak_rate, abs(self.rate))
            yaw = yaw_rate(v, self.wheel)
            car.saturated |= abs(yaw*v) > 7.
            dh = k._clip(yaw, -7./v, 7./v)*k.DT
            car.rear[0] += k.DT*v*math.cos(car.hd+.5*dh)
            car.rear[1] += k.DT*v*math.sin(car.hd+.5*dh)
            car.hd += dh
        car.steer = self.wheel/self.ratio
        car.yaw = (car.hd-old)/(5*k.DT)
        car.v = v_next
        car.position = car.rear+(k.BASE-k.FRONT)*np.array([math.cos(car.hd),math.sin(car.hd)])

    def summary(self):
        return dict(controller=k.MODEL, ticks=self.ticks, slew=self.slew, full=self.full, cut=self.cut,
                    extrapolated=self.extrapolated, torque_change=round(self.sum_change/max(1,self.ticks),6),
                    peak_rate=round(self.peak_rate,4))

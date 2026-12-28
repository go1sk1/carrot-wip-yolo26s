"""Matched perturbation pairs reserved for the camera experiment, PC only."""
from __future__ import annotations
from dataclasses import replace
import numpy as np
from turn_courses import Course


def reserved():
    # All radii, nominal speeds and angles are distinct from the original
    # learning grid. Paired disturbances retain the same geometry and speed.
    cases=[]
    for j,(radius,velocity,angle) in enumerate(((10,14.5,93),(16,17.5,62),(20,21.5,78),(22,26.5,91),
                                                (30,28.5,119),(37,31.5,133),(42,37.5,97),(53,38.5,111),
                                                (56,33.5,129),(61,37.,88.5),(75,42.5,89),(81,48.5,92))):
        for sign in (1,-1):
            speed=velocity if sign==1 or velocity<40 else velocity-11.
            shape=j%6
            k=len(cases)//2
            seed=96000+k
            base=Course(f'D{k+1:02}a',sign,radius,angle,speed,shape=shape,
                        width=3.5,marks=0,light=0,profile=0,lamp=0,lag=.12,tilt=.5,drift=0.,seed=seed)
            cases.append(base)
            rng=np.random.default_rng(seed)
            variation=(j+(sign<0))%4
            cases.append(replace(base,name=f'D{k+1:02}b',width=3.15 if j%2 else 3.85,
                                 marks=(1,2,3,1)[variation],light=(3,1,2,2)[variation],
                                 profile=(1,2,3,3)[variation],lamp=(0,0,1,2)[variation],lag=.185,
                                 drift=-.55 if j%2 else .55,tilt=float(rng.uniform(-.7,1.55))))
    return cases

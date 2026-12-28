"""Deterministic PC roads for nested training, development and sealed comparison."""
from __future__ import annotations

from functools import lru_cache
import math
import random

from turn_courses import Course, courses

# Each increment is an entire block of 6 shapes x 2 directions. The radius
# ends in a different millimetre digit per bank, separate from earlier grids.
BANKS={'train':('L',90,312831,3),'dev':('T',4,452918,1),'hold':('H',12,513242,7)}


def _road(bank,i,attempt):
    prefix,_,seed,last=BANKS[bank]
    side=1 if not i%2 else -1
    shape=(i//2)%6
    rep=i//12
    rng=random.Random(seed+7919*i+attempt*1000000007)
    # Stratify speed independently within each direction and bend family.
    maximum=60 if side==1 else 40
    lo,hi=8,maximum
    velocities=list(range(lo,hi+1))
    group,index=divmod(rep,len(velocities))
    random.Random(seed+shape*39+side*17+group*51).shuffle(velocities)
    speed=velocities[index]
    v=speed/3.6
    factor=(1.,1.18,1.5,1.5,1.7,2.12)[shape]
    # These are nominal design parameters. Actual feasibility is checked
    # with the delayed steering, rate limit, lane boundaries and yaw state.
    lower=max(6.7*factor,factor*v*v/5.45)
    upper=min(119.95,max(lower+2.,factor*max(14.,v*v/.98)))
    raw=lower+(upper-lower)*rng.random()**1.65
    radius=(int(100*raw)*10+last)/1000.
    top=min(145,max(53,int(math.degrees(17.5*v/radius))))
    angle=rng.randint(43,top)
    name=f'{prefix}{i+1:04d}'
    return Course(name,side,radius,angle,speed,shape,
                  width=rng.choice((3.,3.15,3.3,3.5,3.75,4.,4.2)),
                  marks=(rep+shape+side)%4,light=rng.randrange(4),
                  profile=(rep//4+shape+side)%4,
                  lamp=rng.choice((0,0,0,0,1,2,2,3)),
                  lag=rng.choice((.065,.09,.12,.15,.18,.22,.25)),
                  tilt=round(rng.uniform(-.62,1.68),4),
                  drift=round(rng.uniform(-.58,.58),4),
                  seed=seed+i)


@lru_cache(maxsize=3)
def roads(bank='train'):
    _,blocks,_,_=BANKS[bank]
    out=courses('train') if bank=='train' else []
    used={c.radius for c in out}
    for i in range(12*blocks):
        attempt=0
        c=_road(bank,i,attempt)
        while c.radius in used:
            attempt+=1
            c=_road(bank,i,attempt)
        out.append(c)
        used.add(c.radius)
    layout={(c.sign,c.radius,c.angle,c.shape) for c in out}
    if len(layout)!=len(out):
        raise ValueError('코스 설계가 중복됩니다.')
    return tuple(out)

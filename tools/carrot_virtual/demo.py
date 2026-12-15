"""A deterministic, synthetic road with a merging lead and a braking interval."""
import io
import math

from PIL import Image, ImageDraw
from drive import Drive


def ease(t):
    t = min(1, max(0, t))
    return t*t*(3-2*t)


def picture(t, offset, distance, side, braking):
    img = Image.new("RGB", (800, 448), (127, 165, 189))
    p = ImageDraw.Draw(img)
    p.rectangle((0, 192, 800, 448), "#435D51")
    for n in range(-1, 22):
        x = n*48+14*math.sin(n)
        y = 129-35*math.sin(2+n*7)-20*math.cos(1+n*2)
        p.rectangle((x, y, x+42, 192), fill=("#637E8F", "#657887", "#7894A3")[n%3])
        for j in range(int((190-y)/12)):
            for i in range(3):
                p.rectangle((x+4+i*12, y+3+j*12, x+11+i*12, y+8+j*12), fill="#98B1C0")

    def pt(lateral, z, height=0):
        return (400-lateral*485/z, 192+(1.35-height)*485/z)

    def strip(a, b, z1, z2, color):
        p.polygon([pt(a, z1), pt(a, z2), pt(b, z2), pt(b, z1)], fill=color)
    strip(-6, 6, 2, 250, "#47545E")
    for sign in (-1,1):
        strip(sign*5.45, sign*5.57, 2, 180, "#F8D57D")
    for i in range(24, -1, -1):
        z = (i+1)*8-offset%8
        if z <= 2:
            continue
        for sign in (-1, 1):
            strip(sign*1.85, sign*1.75, z, z+3, "#D8E0E1")
            x, y = pt(sign*5.9, z)
            p.line((x, y, x, y-445/z), fill="#B3C7CD", width=max(1, int(55/z)))
    for sign in (-1,1):
        p.polygon([pt(5.9*sign, z, y) for z, y in [(2,.7), (175,.7), (175,.95), (2,.95)]], fill="#B7C7CE")
    for z, pos, color in ((57, 0, "#999FAF"), (39-t*.8,3.6,"#CB7654"), (distance,side,"#E7E9E4")):
        x, y = pt(pos, z)
        w, h = 930/z, 760/z
        p.ellipse((x-w*.64,y-h*.07,x+w*.64,y+h*.06),fill="#2A353E")
        for s in (-.38,.38):
            p.rectangle((x+w*s-w*.07, y-.25*h, x+w*s+w*.07, y), fill="#1E2730")
        p.rounded_rectangle((x-.5*w,y-h,x+.5*w,y-h*.08), radius=h*.13, fill=color)
        p.rounded_rectangle((x-.4*w,y-.93*h,x+.4*w,y-h*.6), radius=h*.05, fill="#1E3446")
        for s in (-.37,.37):
            p.rectangle((x+(s-.1)*w,y-.51*h,x+(s+.1)*w,y-.40*h),
                        fill="#FF3C27" if braking and pos==side else "#9E323B")
        p.rectangle((x-w*.13,y-.37*h,x+w*.13,y-.25*h),fill="#A4B1B3")
    out = io.BytesIO()
    img.save(out, "JPEG", quality=89)
    return out.getvalue()


def demo():
    frames = []
    offset = 0.
    for i in range(320):
        t = i/20
        # The ego car slows by 8 m/s over four seconds after the lead changes lanes.
        accel = -2 if 7 <= t < 11 else 0
        v = 21-2*min(max(t-7,0),4)
        y = -3.6*(1-ease((t-3)/3.2))
        d = 33-1.2*t-2*min(4,max(0,t-5))+2*max(0,t-10)
        dv = -1.2-2*(5 < t <= 9)+2*(t>10)
        lead = dict(id=22,d=round(d,2),y=round(y,3),dv=dv,radar=True)
        other = dict(id=13,d=39-t*.8,y=3.6,dv=-.8,radar=True)
        lane = lambda lat:[(float(m), lat) for m in range(0,91,4)]
        frames.append(dict(t=t,fid=i,demo=True, jpeg=picture(t,offset,d,y,5<t<9),
            car=dict(speed=v,accel=accel,angle=0,left=False,right=False,brake=accel<0,gas=False,
                     lights=accel<0,gear="drive"),
            tracks=[lead, other],lines=[lane(q) for q in (-5.4,-1.8,1.8,5.4)],path=lane(0),
            radar=dict(lead=lead if abs(y)<1.8 else None,neighbors=[],risk=lead if 4.65<=t<=5.3 else None)))
        offset += v/20
    return Drive("가상 예제 · 우측 진입과 감속", frames, "demo-v1", "합성 영상 · 20 Hz")

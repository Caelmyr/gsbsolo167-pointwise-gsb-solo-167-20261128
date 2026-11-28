"""Procedural front-lit and backlit photographs of a thin neutral film coupon."""
from datetime import datetime,timedelta,timezone

import numpy as np

from .frame import Frame,Scene


TRAINING_SOURCE="filmbench-k7-native-coating-v1"
TRAINING_LABEL="K-7 · Synthetic thin coating coupon"
WIDTH,HEIGHT=466,288


def synthetic(index):
    y,x=np.indices((HEIGHT,WIDTH))
    base=np.full((HEIGHT,WIDTH),166.,dtype=float)
    film=(x>=47)&(x<=409)&(y>=45)&(y<=244)
    left=film&(x<201+np.rint(2*np.sin(y*.06)))
    right=film&~left
    transmitted=index in (1,3)
    base[left]=96 if transmitted else 117
    base[right]=190 if transmitted else 200
    inside=film&(x>72)&(x<382)&(y>60)&(y<219)
    base[inside]+=7.3*np.sin(x[inside]*.111+y[inside]*.04)+2.5*np.cos(y[inside]*.14)
    dr=(y-130)-.13*(x-147)
    mark=(x>=121)&(x<=181)&(abs(dr)<=2.2)
    base[mark]=199 if transmitted else 49
    for cx,cy,ur,vr in [(261,103,8,5),(312,163,6,4),(235,202,5,5)]:
        region=((x-cx)/ur)**2+((y-cy)/vr)**2<1
        base[region]=218 if transmitted else 71
    outline=film&((x<52)|(x>405)|(y<50)|(y>239))
    base[outline]=78
    sheen=inside&(abs((x-145)*.29+y-230)<2)
    if not transmitted:
        base[sheen]+=11
    base+=np.random.default_rng(512+index).normal(0,1.05,size=y.shape)
    channels=np.stack([base*.981,base,base*1.009+1.1],axis=-1)
    return np.rint(np.clip(channels,0,255)).astype(np.uint8)


def survey_frames():
    t=datetime(2026,11,28,6,45,tzinfo=timezone.utc)
    names=("K-7 · Original reflected coating","K-7 · Aligned transmitted coating",
           "K-7 · Reflected repeat","K-7 · Alternate backlight")
    result=[]
    for n,name in enumerate(names):
        observed=np.ones((HEIGHT,WIDTH),dtype=bool)
        if n in (1,3):
            observed[120:125,156:160]=False
        scene=Scene.read({
            "name":name,"captured_at":(t+timedelta(minutes=6*n)).isoformat(),
            "orientation":"upright","light_mode":"transmitted" if n in (1,3) else "reflected",
            "instrument":"Synthetic thin coating photo stand",
            "specimen_kind":"coat-original" if n==0 else "coat-repeat",
            "specimen_part":"film-window","mm_per_pixel":.02,
            "notes":"Procedural coupon with two different optical lighting views.",
        },synthetic=True)
        result.append(Frame(synthetic(n),observed,scene))
    return result

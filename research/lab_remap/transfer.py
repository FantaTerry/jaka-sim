"""A-stage plain-box transfer under stock S5 position servos. Simulation only."""
import numpy as np
import mujoco as mj
from .sidecarry import PERIOD

def request(lab,src,dst,draw,high=.035):
    clear=lab.l*.5+.072
    q=None
    def wp(name,t,y,z=0.,x=src,gap=0.,load=1.):
        nonlocal q
        dest=np.array([x,y,z,0.,0.,0.,gap,load])
        if q is None:q=dest
        n=round(t/PERIOD)
        for u in np.arange(1,n+1)/n:
            a=q+(dest-q)*(u*u*(3-2*u))
            yield name,a[:6],a[6],a[7]
        q=dest
    yield from wp('ready',.30,-clear,gap=.014,load=0.)
    yield from wp('approach',1.6,0.,gap=.014,load=0.)
    yield from wp('close',.5,0.,load=0.)
    yield from wp('press',.42,0.)
    yield from wp('lift',.8,0.,high)
    yield from wp('draw',3.,-draw,high)
    yield from wp('pause',.40,-draw,high)
    yield from wp('align',1.2,-draw,high,dst)
    yield from wp('seat',3.,0.,high,dst)
    yield from wp('lower',.9,0.,0.,dst)
    yield from wp('unload',.46,0.,0.,dst,load=0.)
    yield from wp('release',.48,0.,0.,dst,gap=.014,load=0.)
    yield from wp('withdraw',1.6,-clear,0.,dst,gap=.014,load=0.)
    yield from wp('rest',.36,-clear,0.,dst,gap=.014,load=0.)

def simulate(lab,seq,force=9.,monitor=None):
    m,d=lab.m,lab.d
    n=round(PERIOD/m.opt.timestep)
    last=None
    bad=set()
    for label,a,g,u in seq:
        q,tau=lab.solve(a,g,(u*force,u*lab.mass*4.905))
        if last is None:
            lab.init(q)
            last=q
        dq=(q-last)/PERIOD
        for i in range(n):
            d.ctrl[:12]=last+(q-last)*(i/n)+(tau+65*dq)/1100
            mj.mj_step(m,d)
            loads,off=lab.contacts()
            bad.update(off)
            if monitor is not None:monitor(label,loads,off,d)
        last=q
        mj.mj_forward(m,d)
        b,z=lab.read()
        yield label,a,b,z,loads,bad.copy(),d.time,d.qpos.copy()

"""Offline lab A. No robot I/O. SI, rack axes: right, in, up."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
import mujoco as mj
import jaka_s5_lab as lab

HERE = Path(__file__).resolve().parent
ITEMS = {v["name"]:v for v in json.loads((lab.HERE/'layout.json').read_text())['items']}
ARMS = np.array([list(range(2,8)),list(range(10,16))])
SEED = np.deg2rad([[-58.65,109.39,105.41,153.22,102.91,-85.62],
                  [-121.09,71.21,-106.28,27.65,-102.54,85.97]])
SIGNS=(-1,1)
PERIOD=.02

class Lab:
    def __init__(self,m,kind,base=.65,offset=0.,source=0.,centre=False):
        self.m=m
        self.d=d=mj.MjData(m)
        self.kind=kind
        lab.reset(m,d,kind)
        self.A=A=d.body('station_A').xmat.reshape(3,3).copy()
        self.home=home=d.site('A_stage').xpos.copy()
        d.joint(kind+'_free').qpos[:3]+=A[:,0]*source
        d.mocap_pos[0,:2]=(home+A@[offset,-(base+.175),0])[:2]
        d.mocap_quat[0]=np.roll(Rotation.from_matrix(A[:,[1,0,2]]*[1,-1,1]).as_quat(),1)
        self.w,self.l,self.h=ITEMS[kind]['size']
        self.width=self.w-(.040 if kind=='tote' else 0.)
        self.mass=m.body(kind).mass[0]
        self.ids=[m.body(side+'_tcp').id for side in ('left','right')]
        self.pads=[m.geom(side+'_finger_right_collision_2').id for side in ('left','right')]
        self.cargo=m.geom_bodyid==m.body(kind).id
        self.robot=m.body_rootid[m.geom_bodyid]==m.body("base_link").id
        self.rs=[A@np.array([[s,0,0],[0,0,1],[0,-s,0]]) for s in SIGNS]
        self.ikd=i=mj.MjData(m)
        i.mocap_pos[:]=d.mocap_pos
        i.mocap_quat[:]=d.mocap_quat
        i.qpos[:]=d.qpos
        i.qpos[ARMS]=SEED
        self.j=np.empty((6,m.nv))
        self.obj=m.body(kind).id
        # Model mass and reference COM are calibrated constants, no object tracking.
        self.depth=.027 if centre else m.body(kind).ipos[1]
        # Tilt stability: suspend above COM, avoiding the tote's lid & camera.
        self.lift=.015 if kind=='tote' else .030
        mj.mj_forward(m,d)
    def solve(self,pose,space=0.,feed=(0.,0.)):
        # pose is the desired pose of the nominal box centre, z relative to shelf seat.
        m,d=self.m,self.ikd
        rot=Rotation.from_rotvec(pose[3:]).as_matrix()
        U=self.A@rot
        centre=self.home+self.A@(pose[:3]+[0,0,self.h*.5])
        tau=np.zeros((2,6))
        for k,(s,b,cols) in enumerate(zip(SIGNS,self.ids,ARMS)):
            T=self.A@rot@self.A.T@self.rs[k]
            p=centre+U@[s*(self.width*.5+.054+space),self.depth,self.lift]
            for _ in range(35):
                mj.mj_kinematics(m,d)
                mj.mj_comPos(m,d)
                e=np.r_[p-d.xpos[b],Rotation.from_matrix(T@d.xmat[b].reshape(3,3).T).as_rotvec()]
                if np.max(np.abs(e))<2e-8:break
                mj.mj_jacBody(m,d,self.j[:3],self.j[3:],b)
                J=self.j[:,cols]
                v=np.linalg.solve(J.T@J+1.e-7*np.eye(6),J.T@e)
                d.qpos[cols]+=v/max(1.,np.max(np.abs(v))/.25)
            else: raise ValueError(('IK',self.kind,k,pose))
            if np.any(d.qpos[cols]<m.jnt_range[cols,0]) or np.any(d.qpos[cols]>m.jnt_range[cols,1]):
                raise ValueError(('range',self.kind,k,pose))
            # Feedforward lever remains at nominal pad centre, not estimated true contact.
            mj.mj_jac(m,d,self.j[:3],None,centre+U@[s*self.width/2,self.depth-.027,self.lift],b)
            tau[k]=self.j[:3,cols].T@(-s*U[:,0]*feed[0]+np.array([0,0,feed[1]]))
        return d.qpos[ARMS].flatten(),tau.ravel()

    def init(self,q):
        self.d.qpos[ARMS.ravel()]=q
        self.d.ctrl[:12]=q
        self.d.ctrl[12:]=.080
        mj.mj_forward(self.m,self.d)
    def read(self):
        d=self.d
        U=self.A.T@d.xmat[self.obj].reshape(3,3)
        p=self.A.T@(d.xpos[self.obj]-self.home)+U[:,2]*self.h/2-[0,0,self.h/2]
        zh=p[2]+self.h/2-abs(U[2])@[self.w/2,self.l/2,self.h/2]
        return np.r_[p,Rotation.from_matrix(U).as_rotvec()],zh
    def contacts(self):
        f=np.zeros(6)
        load=np.zeros(5)
        bad=set()
        for j,c in enumerate(self.d.contact):
            a,b=map(int,c.geom)
            if self.cargo[a] or self.cargo[b]:
                other,sign=(a,1) if self.cargo[b] else (b,-1)
                # normal points geom1 -> geom2. Positive force acting on cargo.
                mj.mj_contactForce(self.m,self.d,j,f)
                fz=sign*(f[:3]@c.frame.reshape(3,3))[2]
                if other in self.pads:
                    k=self.pads.index(other)
                    load[k]+=f[0];load[k+2]+=fz
                elif not self.robot[other]:
                    load[4]+=fz
                    if self.m.geom(other).name!='task_deck_1':
                        bad.add('cargo/'+self.m.geom(other).name)
                    if not hasattr(self,'support'):self.support=set()
                    self.support.add(self.m.geom(other).name)
                else:bad.add(self.m.geom(other).name)
            elif self.robot[a] or self.robot[b]:
                bad.add(self.m.geom(a).name+'/'+self.m.geom(b).name)
        return load,bad

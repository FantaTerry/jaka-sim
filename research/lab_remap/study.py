"""A single rack transfer. Each run starts ungrasped. No site pose fed to the mapper."""
import csv,json
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as Rot
from .sidecarry import HERE, Lab, lab, ITEMS, SIGNS, PERIOD
from .transfer import request,simulate

OUT=HERE/'results'
SPAN=.800-.3475
DRAW=.380
SWING=np.r_[.012,0.,0.,0.,0.,np.deg2rad(1.5)]
AIR={'draw','pause','align','seat','steady','adjust','endfix'}
def scene(m,kind,centre=False,stock=None):
    # In preparation only. Unused sealed box occupies the white bench.
    b=Lab(m,kind,base=.68,offset=SPAN/2,source=SPAN,centre=centre)
    if kind!='sealed':
        q=b.d.joint('sealed_free').qpos
        q[:3]=b.d.site('B_center').xpos+[0,0,.0002]
        q[3:]=b.d.body('station_B').xquat
    if stock:
        assert kind=='sealed' and stock in ('occupied','cleared')
        b=Lab(m,kind,base=.65,offset=.5475/2,source=.5475)
        b.d.joint('sealed_free').qpos[:3]-=b.A[:,1]*.009
        if stock=='cleared':
            b.d.joint('open_free').qpos[:3]=b.d.site('B_center').xpos+[0,0,.0002]
            b.d.joint('open_free').qpos[3:]=b.d.body('station_B').xquat
    mj.mj_forward(m,b.d)
    return b

def polar(X):
    a,_,c=np.linalg.svd(X)
    return (a*[1,1,np.linalg.det(a@c)])@c

def paired(h0,handposes):
    # Frozen rigid 6-DoF dual-input mapping. Translations of wrist midpoint,
    # polar average of the two wrist rotations, offset from hand to part centre.
    ref,p0,R0,offset=h0
    p,R=handposes
    U=polar((R@R0.transpose(0,2,1)).sum(0))
    return np.r_[ref+(p-p0).mean(0)+(np.eye(3)-U)@offset,Rot.from_matrix(U).as_rotvec()]

def stream(b,history='nominal',correct=True,log=None):
    # Cubic interpolation simulates compatible hands, not observations of human behaviour.
    shape={'nominal':1.6,'linear':1.,'arc':2.5}[history]
    held=None
    mid=np.r_[0.,b.depth,b.lift]
    p0=np.array([[s*.19,0,0] for s in SIGNS])
    R0=np.repeat(np.eye(3)[None,:,:],2,axis=0)
    anchor=(np.r_[SPAN,0.,0.],p0,R0,mid)
    def encode(phase,x,g,u):
        if phase in AIR or phase in ('lift','lower'):
            U=Rot.from_rotvec(x[3:]).as_matrix()
            p=p0@U.T+x[:3]-anchor[0]+(U-np.eye(3))@mid
            R=U@R0
            target=paired(anchor,(p,R))
            if np.max(abs(target-x))>1.e-10:raise AssertionError('incompatible hands')
            if log is not None:log.append((phase,*p.ravel(),*Rot.from_matrix(R).as_quat().ravel(),*target))
            return phase,target,g,u
        return phase,x,g,u
    for phase,x,g,u in request(b,SPAN,0.,DRAW):
        f=abs(x[1]/DRAW)
        if phase=='draw':x[0]=SPAN*(1.-.5*f**1.6)
        if phase in ('pause','align'):x[0]=SPAN*.5
        if phase=='seat':
            x[0]=SPAN*.5*f**shape
            if history!='nominal':x+=(1-f)*SWING
            held=x.copy()
        if phase=='lower' and held is not None and history!='nominal':
            for i in range(15):yield encode('steady',held,0.,1.)
            for t in np.arange(1,31)/30:
                yield encode('adjust',held-int(correct)*SWING*t*t*(3.-2.*t),0.,1.)
            for i in range(15):yield encode('endfix',held-int(correct)*SWING,0.,1.)
            held=None
        if history!='nominal' and not correct and phase in ('lower','unload','release','withdraw','rest'):
            x+=SWING
        yield encode(phase,x,g,u)

def estimate(b):
    # Arm FK plus a calibrated rigid offset. Ignores deflection & slip.
    d=b.d
    U=polar(sum(d.xmat[j].reshape(3,3)@R.T for j,R in zip(b.ids,b.rs)))
    T=b.A.T@U@b.A
    p=b.A.T@(d.xpos[b.ids].mean(0)-b.home)-T@[0.,b.depth,b.lift]-[0,0,b.h/2]
    return np.r_[p,Rot.from_matrix(T).as_rotvec()]

def point(v,b):
    return v[:3]+Rot.from_rotvec(v[3:]).apply([0,b.l/2,0])

def stock_commands(b):
    # Original sealed centre at (.895, .166) m. Same entry in both checks.
    for phase,x,g,u in request(b,.5475,0.,.350):
        f=abs(x[1]/.350)
        if phase in ('ready','approach','close','press','lift'):x[1]-=.009
        if phase=='draw':
            x[1]-=.009*(1.-f)
            x[0]-=.27375*f**1.6
        if phase=='seat':x[0]=.27375*f**1.6
        if phase in ('pause','align'):x[0]=.27375
        yield phase,x,g,u

def run(m,kind,history='nominal',correct=True,centre=False,save=False,depth_bias=0.,stock=None):
    b=scene(m,kind,centre,stock)
    b.depth+=depth_bias
    air=[];off={};release=[];frames=[];hands=[];Q=[];worst=0
    weak={}
    def observe(phase,load,bad,d):
        nonlocal worst
        if phase in AIR:
            air.append(load.copy())
            if min(load[:2])<1.:
                weak.setdefault(phase,[]).append(d.time)
        if phase in ('lower','unload','release','withdraw','rest'):release.append((d.time,*load))
        for key in bad:off.setdefault(key,[phase,round(d.time,4)])
        if len(d.contact):worst=max(worst,-float(d.contact.dist.min()))
    moves=stock_commands(b) if stock else stream(b,history,correct,hands)
    for phase,cmd,truth,z,loads,bad,t,q in simulate(b,moves,monitor=observe):
        fk=estimate(b)
        frames.append((phase,cmd.copy(),truth.copy(),fk,z,t))
        Q.append(q)
    trial=kind+'_'+('pad' if centre else history)+('' if correct else '_hold')
    if stock:trial=kind+'_stock_'+stock
    if depth_bias:trial+='_offset_%+.1f'%(depth_bias*1000)
    a=np.stack(air)
    landing=np.array(release)
    # First loss of 1 N on either side during unloading, audited at solver rate.
    loss=np.flatnonzero(landing[:,1:3].min(axis=1)<1)
    idx=int(loss[0]) if len(loss) else 0
    weight=b.mass*9.81
    window=round(.010/m.opt.timestep)
    sustained=landing[idx-window:idx,-1].min()/weight if idx>=window else -1.
    box=np.stack([r[2] for r in frames if r[0] in AIR])
    zmin=min(r[4] for r in frames if r[0] in AIR)
    roll=Rot.from_rotvec(box[:,3:]).as_matrix()[:,2,2]
    last=frames[-1][2]
    settle=np.stack([r[2] for r in frames[-12:]])
    settled=np.max(np.linalg.norm(settle[:,:3]-last[:3],axis=1))<.0002 and np.max(np.linalg.norm(settle[:,3:]-last[3:],axis=1))<.002
    # Outcomes, not prescribed angles, speeds or route labels, define placement.
    result=dict(trial=trial,unexpected=off,weak_samples={p:len(v) for p,v in weak.items()},
                air_min_pad_n=a[:,:2].min(),air_min_up_n=a[:,2:4].min(),
                nominal_mass_kg=b.mass,support_contacts_sorted=sorted(getattr(b,'support',[])),
                air_support_peak_n=abs(a[:,4]).max(),clearance_plane_mm=1000*zmin,
                peak_tilt_deg=np.rad2deg(np.arccos(np.clip(roll.min(),-1,1))),
                landing_peak_weight=landing[:,-1].max()/weight,supported_fraction=sustained,
                end_xy_mm=1000*np.linalg.norm(last[:2]),end_deg=np.rad2deg(np.linalg.norm(last[3:])),
                final_support_n=landing[-1,-1],held_at_end_n=landing[-1,1:3].sum(),stable=bool(settled),
                penetration_mm=1000*worst)
    if history!='nominal':
        for label in ('steady','endfix'):
            row=[r for r in frames if r[0]==label][-1]
            for symbol,i in [('ref',1),('box',2),('fk',3)]:
                result[label+'_'+symbol+'_far_mm']=(1000*point(row[i],b)).tolist()
                result[label+'_'+symbol+'_yaw_deg']=np.rad2deg(np.arctan2(*Rot.from_rotvec(row[i][3:]).as_matrix()[1::-1,0]))
    result['transfer_ok']=bool(not off and a[:,:2].min()>1. and a[:,2:4].min()>0 and
                            abs(a[:,4]).max()<.1 and sustained>.9 and settled and
                            landing[-1,1:3].sum()<.1 and landing[-1,-1]>.9*weight and
                            result['end_xy_mm']<5. and result['end_deg']<2.)
    if save:
        with (OUT/(trial+'.csv')).open('w',newline='') as f:
            wr=csv.writer(f)
            wr.writerow(['time','label']+[prefix+'_'+k for prefix in ('reference','box','fk') for k in ('x','y','z','rx','ry','rz')]+['zmin'])
            for key,x,y,h,z,t in frames:wr.writerow([round(t,5),key,*np.round(np.r_[x,y,h,z],8)])
        if history!='nominal' and correct:
            with (OUT/(trial+'_hands.csv')).open('w',newline='') as f:
                wr=csv.writer(f)
                wr.writerow(['label','xl','yl','zl','xr','yr','zr','qxl','qyl','qzl','qwl','qxr','qyr','qzr','qwr','x','y','z','rx','ry','rz'])
                wr.writerows(hands)
        if history=='nominal':
            np.savez_compressed(OUT/(trial+'.npz'),q=np.stack(Q),phase=[r[0] for r in frames],
                                dock=b.d.mocap_pos,quat=b.d.mocap_quat)
    return result

def blocked(m):
    """Recenter base on original source and test entry, no cargo force phase."""
    b=scene(m,'sealed',stock='occupied')
    for stage,pose,_,_,_,bad,t,_ in simulate(b,stock_commands(b)):
        if bad:return dict(phase=stage,contacts=sorted(bad),t=t)
        if stage=='close':break
    return None

def main():
    m=lab.load_model()
    OUT.mkdir(exist_ok=True)
    records={}
    def save(r):
        records[r['trial']]=r
        print(r['trial'],round(r['end_xy_mm'],2),r['transfer_ok'],list(r['unexpected']),flush=True)
    for key in ITEMS:save(run(m,key,save=True))
    save(run(m,'sealed',stock='cleared',save=True))
    save(run(m,'sealed',centre=True))
    for mm in (-5.,5.):save(run(m,'sealed',depth_bias=mm*.001))
    probes={}
    for kind in ('sealed','tote'):
        for history in ('linear','arc'):
            case,hold=[run(m,kind,history,c,save=True) for c in (True,False)]
            save(case)
            save(hold)
            def diff(q):
                key='endfix_'+q+'_far_mm'
                assert np.allclose(case['steady_'+q+'_far_mm'],hold['steady_'+q+'_far_mm'],atol=1e-8)
                return (np.array(case[key])-hold[key]).tolist()
            rest='steady_box_far_mm'
            probes[case['trial']]=dict(ref_mm=diff('ref'),box_mm=diff('box'),fk_mm=diff('fk'),
                          drift_during_hold_mm=(np.array(hold['endfix_box_far_mm'])-hold[rest]).tolist(),
                          end_box_minus_fk_mm=(np.array(case['endfix_box_far_mm'])-case['endfix_fk_far_mm']).tolist())
    report=dict(mujoco=mj.__version__,crowded_entry=blocked(m),cases=records,probes=probes)
    assert report["crowded_entry"] is not None
    assert all(records[k+'_nominal']['transfer_ok'] for k in ITEMS)
    # Sensitivity only. Do not use the refined step to replace the default model results.
    m.opt.timestep=.001
    report['step_1ms']=[run(m,k,h) for k,h in [('sealed','nominal'),('tote','nominal'),('tote','linear')]]
    (OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(report['crowded_entry'])
if __name__=='__main__':main()

import csv,sys,math,collections
import numpy as np
S=sys.argv[1]
def wrap(a): return (a+math.pi)%(2*math.pi)-math.pi
for n in sys.argv[2:]:
    R=list(csv.DictReader(open(f"{S}/{n}/log.csv"))); R=[r for r in R if r['defects'] is not None]
    g=lambda k:np.array([float(r[k]) for r in R]); t=g('sim_time_s'); x=g('gt_x');y=g('gt_y')
    path=np.concatenate([[0],np.cumsum(np.hypot(np.diff(x),np.diff(y)))])
    e=np.hypot(g('ekf_x')-x,g('ekf_y')-y); ye=np.degrees([wrap(a) for a in g('ekf_yaw')-g('yaw')])
    rl=np.degrees(g('roll'));pt=np.degrees(g('pitch'))
    st=collections.Counter(r['state'] for r in R)
    print(f"\n{n}: t={t[-1]:.0f}s path={path[-1]:.1f}m x={x[-1]:.1f} y={y[-1]:.1f} mean v={path[-1]/t[-1]:.3f} defects={R[-1]['defects']}")
    print("  at t:",[(T,round(float(np.interp(T,t,path)),1),round(float(np.interp(T,t,e)),2)) for T in (30,60,100,150,200,250,300) if T<=t[-1]],"(t,path,ekfErr)")
    print(f"  roll std {rl.std():.2f} max {abs(rl).max():.1f} | pitch mean {pt.mean():.2f} std {pt.std():.2f} max {abs(pt).max():.1f} | ekf yaw err mean {ye.mean():.2f} std {ye.std():.2f} max {abs(ye).max():.1f} | ekf z err max {abs(g('ekf_z')-g('gt_z')).max():.2f}")
    # along / cross error
    yaw=g('yaw'); dx=g('ekf_x')-x; dy=g('ekf_y')-y
    dl=np.hypot(np.diff(x),np.diff(y)); ex=np.hypot(np.diff(g('ekf_x')),np.diff(g('ekf_y')))
    print(f"  ekf end err dx={dx[-1]:.2f} dy={dy[-1]:.2f}; net ekf disp/gt disp={math.hypot(g('ekf_x')[-1]-g('ekf_x')[0],g('ekf_y')[-1]-g('ekf_y')[0])/math.hypot(x[-1]-x[0],y[-1]-y[0]):.3f}")
    print("  states",dict(st))

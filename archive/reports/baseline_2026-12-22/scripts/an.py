import numpy as np,sys,os
S=sys.argv[1]; d=57.29578
for n in "free_level free_roll30 free_pitch30 surge sway heave yaw stabgt_roll30 stabgt_surge stabekf_hover stabekf_surge".split():
    a=np.genfromtxt(f"{S}/probe/{n}.csv",delimiter=',',names=True)
    t=a['t']; print(f"\n== {n} T={t[-1]:.1f}")
    for tt in [0,1,2,4,7,11.9,15,20,30]:
        if tt>t[-1]+.5: continue
        i=np.argmin(abs(t-tt)); r=a[i]
        th=sum(abs(r[f'f{k}']) for k in range(8))/8
        print(f" t={r['t']:5.2f} pos=({r['x']:+.3f},{r['y']:+.3f},{r['z']-20:+.3f}) rpy=({r['roll']*d:+.1f},{r['pitch']*d:+.1f},{r['yaw']*d:+.1f}) v=({r['vx']:+.3f},{r['vy']:+.3f},{r['vz']:+.3f}) w=({r['wx']*d:+.1f},{r['wy']*d:+.1f},{r['wz']*d:+.1f}) |F|avg={th:.2f} Fbz={r['Fbz']:.2f}")
    if 'stab' in n:
        m=t>3
        print("  std rpy deg",[round(float(np.std(a[k][m])*d),2) for k in('roll','pitch','yaw')],"max|roll,pitch|",[round(float(np.max(abs(a[k][m]))*d),1) for k in('roll','pitch')],"rms u",round(float(np.sqrt(np.mean([a[f'u{k}'][m]**2 for k in range(8)]))),3),"ekf err rp std",[round(float(np.std((a['ekf_'+k]-a[k])[m])*d),2) for k in('roll','pitch')])

import numpy as np,sys
S=sys.argv[1]; q=0.5**0.5; rho=1031
# thruster axes (x fwd,y right,z down), same table as code
T=[(.3,-.182,-.105,-45,-135),(.3,-.182,.105,45,-135),(.3,.182,-.105,-45,135),(.3,.182,.105,45,135),(-.3,-.182,-.105,45,135),(-.3,-.182,.105,-45,135),(-.3,.182,-.105,45,-135),(-.3,.182,.105,-45,-135)]
ax=[]
for x,y,z,p,w in T:
    p,w=np.radians(p),np.radians(w); ax.append((np.cos(p)*np.cos(w),np.cos(p)*np.sin(w),-np.sin(p)))
ax=np.array(ax)
box=dict(surge=.51*.44,sway=.70*.44,heave=.70*.51)
for n,k in (('surge','vx'),('sway','vy'),('heave','vz')):
    a=np.genfromtxt(f"{S}/probe/{n}.csv",delimiter=',',names=True); m=(a['t']>8)&(a['t']<11.8)
    f=np.array([a[f'f{i}'][m].mean() for i in range(8)]); u=np.array([a[f'u{i}'][m].mean() for i in range(8)])
    F=f@ax; v=a[k][m].mean(); i='vx vy vz'.split().index(k)
    print(n,"F body=",F.round(1),"N v=%.3f"%v,"CdA=%.3f"%(abs(F[i])/(.5*rho*v*v)),"box A=%.3f -> Cd=%.1f"%(box[n],abs(F[i])/(.5*rho*v*v)/box[n]),"u",u.round(2),"f",f.round(1))

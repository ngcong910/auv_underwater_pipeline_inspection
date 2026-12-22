import sys,numpy as np
sys.path.insert(0,sys.argv[1]); import importlib.util as iu
sp=iu.spec_from_file_location("ta",sys.argv[1]+"/thruster_allocation.py"); ta=iu.module_from_spec(sp); sp.loader.exec_module(ta)
B=[]
for x,y,z,p,w in ta.THRUSTER_SPECS:
    p,w=np.radians(p),np.radians(w); f=np.array([np.cos(p)*np.cos(w),np.cos(p)*np.sin(w),-np.sin(p)]); B.append(np.r_[f,np.cross([x,y,z],f)])
B=np.array(B).T; al=ta.ThrusterAllocator(); rng=np.random.default_rng(0); worst=0
thr=lambda s: np.where(s>0,s*s*.08/.11,-s*s)*15.8
for i in range(20000):
    c=rng.uniform(-1,1,6) if i>5 else np.eye(6)[i]
    s=al.solve(c); assert np.max(abs(s))<=1+1e-9
    w=B@thr(s); want=c*np.sqrt([ta.MASS_KG]*3+[ta.IXX,ta.IYY,ta.IZZ])
    if np.min(np.abs(s))>.1: # exact region
        worst=max(worst,1-w@want/np.linalg.norm(w)/np.linalg.norm(want))
    if i<6: print(np.eye(6)[i].astype(int),"wrench",w.round(2),"set",s.round(2))
print("worst direction error (1-cos):",worst)

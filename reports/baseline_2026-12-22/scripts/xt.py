import csv,sys,math,numpy as np
S,R=sys.argv[1:3]; W=np.array([[float(v) for v in l.split(',')[1:3]] for l in open(R+"/config/pipeline_waypoints.csv").read().split('\n')[1:] if l])
def d(p):
    a,b=W[:-1],W[1:]; ab=b-a; t=np.clip(((p-a)*ab).sum(1)/(ab*ab).sum(1),0,1); return np.linalg.norm(a+t[:,None]*ab-p,axis=1).min()
for n in sys.argv[3:]:
    r=[x for x in csv.DictReader(open(f"{S}/{n}/log.csv")) if x['defects']]; e=np.array([d(np.array([float(x['gt_x']),float(x['gt_y'])])) for x in r])
    print(n,"true cross-track m: mean %.3f p95 %.3f max %.3f"%(e.mean(),np.percentile(e,95),e.max()),"last state",r[-1]['state'])

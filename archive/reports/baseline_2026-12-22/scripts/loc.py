import json,yaml,math,sys
S,R=sys.argv[1:3]; G=yaml.safe_load(open(R+"/config/defects_ground_truth.yaml",encoding="utf-8"))["defects"]
for n in sys.argv[3:]:
    print("##",n)
    for d in json.load(open(f"{S}/{n}/rep/inspection_report.json"))["detections"]:
        p=d["position_ned"]; g=min(G,key=lambda g:math.dist(g["position_ned"],p)); q=g["position_ned"]
        print(f"  {d['type']:9s} t={d['first_t']:.0f} hits={d['hits']} conf={d['confidence']:.2f} near {g['id']}:{g['type']:9s} dist={math.dist(p,q):.2f} d=({p[0]-q[0]:+.2f},{p[1]-q[1]:+.2f},{p[2]-q[2]:+.2f})")

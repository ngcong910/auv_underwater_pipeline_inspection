import sys,json,yaml,math
S,R=sys.argv[1:3]; G=yaml.safe_load(open(R+"/config/defects_ground_truth.yaml",encoding="utf-8"))["defects"]
for n in sys.argv[3:]+["HEAD"]:
    d=json.load(open(f"{S}/old_head.json" if n=="HEAD" else f"{S}/{n}/rep/inspection_report.json")); D=d["detections"]
    for lim in (None,26.0):
        g=[x for x in G if lim is None or x["s_m"]<=lim]; e=[x for x in D if lim is None or x["position_ned"][0]<=27.9]
        P=sorted((math.dist(a["position_ned"],b["position_ned"]),i,j) for i,a in enumerate(g) for j,b in enumerate(e) if a["type"]==b["type"])
        ug=set();ud=set()
        for r,i,j in P:
            if r<=.5 and i not in ug and j not in ud: ug.add(i);ud.add(j)
        tp=len(ug); print(f"{n:18s} {'full' if lim is None else 'D01-D05'} insp={d['pipe_inspected_m']}m t={d['duration_s']}s GT={len(g)} det={len(e)} TP={tp} FP={len(e)-tp} FN={len(g)-tp} F1={2*tp/(len(g)+len(e)) if g or e else 0:.3f}",[g[i]['id'] for i in sorted(ug)])

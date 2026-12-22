import sys,re
K,out=sys.argv[1:3]
s=open(K+"/scenarios/pipeline_inspection_white.scn",encoding="utf-8").read()
r=open(K+"/scenarios/mola_auv_inspection_white.scn",encoding="utf-8").read()
b=r[r.index("<scenario>")+10:r.rindex("</scenario>")]
i=b.index('type="imu"'); m=re.compile(r'<noise[^>]*angle="([^"]*)"').search(b,i)
new=" ".join(f"{float(v)*3.14159265/180:.6f}" for v in m.group(1).split())
print("angle",m.group(1),"->",new)
b=b[:m.start(1)]+new+b[m.end(1):]
inc=re.search(r'<include file="[^"]*mola_auv_inspection_white.scn"/>',s)
open(out,"w",encoding="utf-8").write(s[:inc.start()]+b+s[inc.end():])

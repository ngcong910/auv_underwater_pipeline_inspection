import sys,re
K,S=sys.argv[1:3]
s=open(K+"/scenarios/pipeline_inspection_white.scn",encoding="utf-8").read()
w=open(K+"/scenarios/mola_auv_inspection_white.scn",encoding="utf-8").read()
o=open(K+"/scenarios/mola_auv_inspection.scn",encoding="utf-8").read()
blk=lambda t,n: re.search(r'<light name="%s">.*?</light>'%n,t,re.S).group(0)
def inline(r): 
    b=r[r.index("<scenario>")+10:r.rindex("</scenario>")]
    m=re.search(r'<include file="[^"]*mola_auv_inspection_white.scn"/>',s); return s[:m.start()]+b+s[m.end():]
a=w;b=w
for n in("Light_R","Light_L"):
    a=a.replace(blk(w,n),blk(o,n)); b=b.replace(blk(w,n),blk(w,n).replace('radius="0.015"','radius="0.14"'))
assert a!=w and b!=w
open(S+"/pipeline_inspection_lightpos.scn","w",encoding="utf-8").write(inline(a))
open(S+"/pipeline_inspection_lightrad.scn","w",encoding="utf-8").write(inline(b))

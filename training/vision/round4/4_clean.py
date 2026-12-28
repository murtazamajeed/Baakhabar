"""Remove doubtful labels made by the round 3 model. Writes d6.json."""
import json,pickle
P=pickle.load(open('v2/boxes.pkl','rb'));d=json.load(open('v2/d5.json'));N={n:i for i,n in enumerate(d['names'])}
KW={N['key'],N['wallet']};EASY={N[n] for n in ['cell phone','remote','scissors','toothbrush','knife','spoon','fork','suitcase','handbag','mouse','tie','clock','tv','laptop','keyboard','book','cup','bottle','sports ball','frisbee','kite','bird','cat','dog','teddy bear','umbrella','vase','parking meter','toilet','sink']}
def inter(a,b):
    w=min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]);h=min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]);return max(0,w)*max(0,h)
drop=0
for r in d['train']:
    if not r['file'].startswith('v2'): continue
    n=len(P['B'].get(r['id'],()));own=r['ann'];mine=[];w,h=r['w'],r['h']
    ref={(N[k],round(a*w,1),round(b*h,1)) for k,(a,b,_,_) in P['B'][r['id']]}
    for c,b in own: mine.append((c,round(b[0],1),round(b[1],1)) in ref)
    keep=[]
    for (c,b),m in zip(own,mine):
        if not m:
            A=b[2]*b[3]
            if c in KW or (c in EASY and any(q and inter(b,o)>.6*A for (_,o),q in zip(own,mine))) or any(c==k and inter(b,o)>.7*min(A,o[2]*o[3]) for k,o in keep): drop+=1;continue
        keep.append([c,b])
    r['ann']=keep
json.dump(d,open('v2/d6.json','w'));print('dropped',drop)

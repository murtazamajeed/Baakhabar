"""Remove doubtful round 4 labels: a new name on top of an object that people labelled as something else, and every 'coin'."""
import json,pickle,collections
P=pickle.load(open('v2/boxes5.pkl','rb'));d=json.load(open('v2/d7.json'));N={n:i for i,n in enumerate(d['names'])}
BIG={N[n] for n in 'person,house,tree,cupboard,shelf,window,door,stairs,train,bus,car,truck,boat,bench,dining table,couch,bed,chair,curtain,refrigerator'.split(',') if n in N}
def inter(a,b):
    w=min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]);h=min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]);return max(0,w)*max(0,h)
C=collections.Counter()
for r in d['train']:
    if not r.get('r5'): continue
    n=len(P['B'].get(r['id'],()));ref={(N[k],round(a*r['w'],1),round(b*r['h'],1)) for k,(a,b,_,_) in P['B'][r['id']]}
    M=[(c,round(b[0],1),round(b[1],1)) in ref for c,b in r['ann']];keep=[];ign=set(r['ign'])
    for (c,b),m in zip(r['ann'],M):
        if not m and c>=80 and (c==N['coin'] or any(q and o not in BIG and inter(b,ob)>.6*b[2]*b[3] for (o,ob),q in zip(r['ann'],M))): C[d['names'][c]]+=1;ign.add(c);continue
        keep.append([c,b])
    r['ann']=keep;r['ign']=sorted(ign)
json.dump(d,open('v2/d7.json','w'));print(sum(C.values()),C.most_common(12))

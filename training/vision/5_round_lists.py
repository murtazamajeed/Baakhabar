"""Make d3.json (round 2) and d4.json (round 3) from d2.json."""
import json,random
random.seed(5);d=json.load(open('d2.json'));N=d['names'];T=[]
big=lambda r,c:any(a[0]==c and min(a[1][2:])>=14 and max(a[1][2:])>=26 for a in r['ann'])
oi=[r for r in d['train'] if r['file'].startswith('oi')];co=[r for r in d['train'] if not r['file'].startswith('oi')]
for r in oi: r['rep']=8 if {80,81}&{a[0] for a in r['ann']} else 2;T.append(r)
for r in co:
    c={a[0] for a in r['ann']}
    if c&{80,81}: T.append({**r,'rep':1})
    else: T.append({**r,'gen':1})
    for k,rep in((80,6),(81,8)):
        if k in c and big(r,k): T.append({**r,'focus':k,'rep':rep,'close':1})
for n,m in dict(scissors=130,remote=160,book=110,toothbrush=110,mouse=70,cup=90,bottle=90,handbag=80,knife=60,spoon=60,laptop=40,glasses=250,**{'cell phone':240}).items():
    k=N.index(n);q=[r for r in co if big(r,k)];random.shuffle(q)
    for r in q[:m]: T.append({**r,'focus':k,'rep':1,**({'close':1} if n in('scissors','remote','cell phone','toothbrush') else {})})
d['train']=T;json.dump(d,open('d3.json','w'))
random.seed(9);d=json.load(open('d3.json'))
for r in d['train']:
    if r['file'].startswith('oi') and {80,81}&{a[0] for a in r['ann']}: r['rep']=6
bg=[r for r in d['train'] if r.get('gen')];random.shuffle(bg);ph=[r for r in d['train'] if r['file'].startswith('oi') and 80 not in {a[0] for a in r['ann']}]
d['train']+=[{k:v for k,v in {**r,'paste':1,'rep':1}.items() if k not in('gen','focus','close')} for r in bg[:900]+ph]
json.dump(d,open('d4.json','w'))

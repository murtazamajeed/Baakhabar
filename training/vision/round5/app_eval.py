"""What would the app say on each test photo? app_eval2.py LIST.json SPLIT MODEL.pth [CLASSES]"""
import os,sys,json,collections;sys.path[:0]=[os.environ['BAAKHABAR_SRC'],'.']
import numpy as np
from ev import load,predict
from baakhabar_app.vision.detector import select,UNKNOWN,_iou
d=json.load(open(sys.argv[1]));R=d[sys.argv[2]];N=d['names'];K=int(sys.argv[4]) if len(sys.argv)>4 else len(N)
PAIR=[{N.index(x) for x in p.split('+')} for p in ('duck+goose','duck+swan','goose+swan','lamp+street light','jug+kettle','jug+vase','kettle+vase','cup+jug','cow+goat','goat+sheep','clock+watch','rabbit+squirrel','lamp+light bulb','cell phone+tablet','cell phone+camera','cupboard+shelf')]
TWO=0;C=collections.defaultdict(collections.Counter);bird=N.index('bird');SP=set(range(N.index('chicken'),N.index('penguin')+1)) if 'chicken' in N else set()
for r,(l,b,s) in zip(R,predict(load(sys.argv[3],K,512),R,512)):
    D=select(l,b/np.array([r['w'],r['h']]*2),s,N[:K]);t=r['tgt']
    g=[(x/r['w'],y/r['h'],(x+w)/r['w'],(y+h)/r['h']) for c,(x,y,w,h) in r['ann'] if c==t]
    ov=[k for k in D if any(_iou(k.box,q)>.4 for q in g)];nm={k.name for k in ov}
    # people gave this very object two names: either is right
    two={N[c] for c,(x,y,w,h) in r['ann'] if {c,t} in PAIR and any(_iou((x/r['w'],y/r['h'],(x+w)/r['w'],(y+h)/r['h']),q)>.75 for q in g)};TWO+=bool(two and N[t] not in nm and nm&two)
    C[t]['right' if N[t] in nm or nm&two else 'bird' if t in SP and 'bird' in nm else 'nothing' if not nm else 'unknown' if nm=={UNKNOWN} else 'wrong:'+max((k.score,k.name) for k in ov if k.name!=UNKNOWN)[1]]+=1
T=collections.Counter()
for t in sorted(C,key=lambda t:-C[t]['right']/sum(C[t].values())):
    n=sum(C[t].values());print(f"{N[t]:16}{C[t]['right']:3}/{n:<3}",dict((k,v) for k,v in C[t].most_common(4) if k!='right'));q='new' if t>=83 else 'old';T[q]+=C[t]['right'];T[q+'n']+=n
    if t>=83:
        for k,v in C[t].items(): T['new_'+k.split(':')[0]]+=v
print(dict(T),'right through a second name',TWO)

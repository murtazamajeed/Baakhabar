"""Shrink the pictures, let the round 3 model label the old objects, and write d5.json."""
import json,pickle,random,collections,os,sys
from multiprocessing import Pool
from PIL import Image
import numpy as np,torch
sys.path.insert(0,'.')
def shrink(i):
    try:
        im=Image.open(f'v2/raw/{i}.jpg').convert('RGB');im.thumbnail((768,768),Image.BICUBIC);im.save(f'v2/img/{i}.jpg',quality=90);return i,im.width,im.height
    except Exception as e: return i,0,0
P=pickle.load(open('v2/boxes.pkl','rb'));S=json.load(open('v2/sel.json'))
if __name__=='__main__':
    with Pool(2) as p: Z={i:(w,h) for i,w,h in p.imap_unordered(shrink,list(P['W']),50)}
    print('unreadable',sum(w==0 for w,_ in Z.values()),flush=True)
    d2=json.load(open('d2.json'));names=d2['names']+S['new'];N={n:k for k,n in enumerate(names)};K=len(names);print('classes',K)
    SPEC=[N[n] for n in 'chicken duck goose swan eagle owl parrot sparrow penguin'.split()]
    UB=[N[n] for n in ['tree','flower','house','street light','flag','door','window','stairs','lamp','mirror','pillow','curtain','shelf','cupboard','candle','box','plate','kettle','jug','frying pan','washing machine','fan','light bulb','picture frame','bin','ladder','tap','shoe','hat','watch','pen','headphones','camera','coin','tablet','printer','guitar','drum','piano','fish']]
    def rec(i):
        w,h=Z[i];return dict(id=i,file=f'v2/img/{i}.jpg',w=w,h=h,tgt=N[P['tgt'][i]],ann=[[N[k],[a*w,b*h,(c-a)*w,(e-b)*h]] for k,(a,b,c,e) in P['B'][i]])
    sp={s:[rec(i) for q in m.values() for i in q if Z[i][0]] for s,m in S['sel'].items()}
    from ev import load,predict
    torch.set_num_threads(2);T=load('r3/ep6.pth',83,512);tr=sp['train'];added=0
    def iou(a,b):
        w=min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]);h=min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]);return 0 if w<=0 or h<=0 else w*h/(a[2]*a[3]+b[2]*b[3]-w*h)
    for s in range(0,len(tr),400):
        for r,(L,B,Sc) in zip(tr[s:s+400],predict(T,tr[s:s+400],512)):
            V=P['V'].get(r['id'],{});ign={N[k] for k in P['G'].get(r['id'],())}|{c for c in UB if names[c] not in V}
            own=list(r['ann']);have={c for c,_ in own}
            for l,b,q in zip(L,B,Sc):
                l=int(l)
                if q<.2: break
                if names[l] in V and (V[names[l]]==0 or l in have): continue     # people checked this name already
                x0,y0,x1,y1=max(0,float(b[0])),max(0,float(b[1])),min(r['w'],float(b[2])),min(r['h'],float(b[3]));z=[x0,y0,x1-x0,y1-y0]
                if min(z[2:])<2: continue
                if any(iou(z,o)>.5 for _,o in own): continue
                if q>=.5: r['ann'].append([l,z]);added+=1
                else: ign.add(l)
            a={c for c,_ in r['ann']}
            if a&set(SPEC): r['ann']=[x for x in r['ann'] if x[0]!=N['bird'] or not any(iou(x[1],o)>.3 for c,o in r['ann'] if c in SPEC)];ign.add(N['bird'])
            if a&{N['bird']}: ign|=set(SPEC)
            ign-={c for c,_ in own if c not in {N[k] for k in P['G'].get(r['id'],())}}
            r['ign']=sorted(ign)
        if s%2000==0: print(s,added,flush=True)
    # old pictures: common new things are there without a label
    d4=json.load(open('d4.json'));random.seed(2);R=[]
    for r in d4['train']:
        c={a[0] for a in r['ann']};g=set(UB)
        if N['bird'] in c: g|=set(SPEC)
        if N['sheep'] in c: g.add(N['goat'])
        r={**r,'ign':sorted(g)}
        if r.get('gen') or r.get('paste'): r['pool']='old'
        elif r.get('focus') in (80,81): r['rep']=3
        elif r.get('focus') is not None: r['pool']='focus'
        elif r['file'].startswith('oi'): r['rep']=4 if c&{80,81} else 1
        else: r['rep']=1
        R.append(r)
    print(collections.Counter(r.get('pool','fix') for r in R),sum(r['rep'] for r in R if 'pool' not in r))
    for r in tr:
        r['rep']=1
    json.dump(dict(names=names,train=R+tr,val=sp['validation'],test=sp['test']),open('v2/d5.json','w'))
    print('teacher boxes',added,{s:len(q) for s,q in sp.items()},'median ign',np.median([len(r['ign']) for r in tr]))

"""Round 5 list: 7,351 more pictures of the weak names, other labels from the round 4 model, plus all earlier training pictures."""
import json,pickle,random,collections,sys
from multiprocessing import Pool
from PIL import Image
import numpy as np,torch
sys.path.insert(0,'.')
def shrink(i):
    try:
        im=Image.open(f'v2/raw/{i}.jpg').convert('RGB');im.thumbnail((768,768),Image.BICUBIC);im.save(f'v2/img/{i}.jpg',quality=90);return i,im.width,im.height
    except Exception: return i,0,0
def inter(a,b):
    w=min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]);h=min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]);return max(0,w)*max(0,h)
def iou(a,b): q=inter(a,b);return q/(a[2]*a[3]+b[2]*b[3]-q)
if __name__=='__main__':
    P=pickle.load(open('v2/boxes5.pkl','rb'));d=json.load(open('v2/d6.json'));names=d['names'];N={n:k for k,n in enumerate(names)};K=len(names)
    held={r['id'] for s in('val','test') for r in d[s]}|{r['id'][:-4] if r['id'].endswith('.jpg') else r['id'] for s in('val','test','test_oi') for r in json.load(open('d2.json'))[s] if isinstance(r['id'],str)}
    ids=[i for i in P['tgt'] if i not in held];print('left out (held back)',len(P['tgt'])-len(ids))
    with Pool(2) as p: Z={i:(w,h) for i,w,h in p.imap_unordered(shrink,ids,50)}
    print('unreadable',sum(w==0 for w,_ in Z.values()),flush=True)
    SP=[N[n] for n in 'chicken duck goose swan eagle owl parrot sparrow penguin'.split()];bird=N['bird']
    UB=[k for k in range(83,K)];KW={N['key'],N['wallet']}
    EASY={N[n] for n in ['cell phone','remote','scissors','toothbrush','knife','spoon','fork','suitcase','handbag','mouse','tie','clock','tv','laptop','keyboard','book','cup','bottle','sports ball','frisbee','kite','bird','cat','dog','teddy bear','umbrella','vase','parking meter','toilet','sink']}
    tr=[]
    for i in ids:
        w,h=Z[i]
        if w: tr.append(dict(id=i,file=f'v2/img/{i}.jpg',w=w,h=h,tgt=N[P['tgt'][i]],r5=1,rep=1,ann=[[N[k],[a*w,b*h,(c-a)*w,(e-b)*h]] for k,(a,b,c,e) in P['B'][i]]))
    from ev import load,predict
    torch.set_num_threads(2);T=load('r4/ep6.pth',K,512);added=drop=0
    for s in range(0,len(tr),400):
        for r,(L,B,Sc) in zip(tr[s:s+400],predict(T,tr[s:s+400],512)):
            V=P['V'].get(r['id'],{});grp={N[k] for k in P['G'].get(r['id'],())};ign=grp|{c for c in UB if names[c] not in V}
            own=list(r['ann']);have={c for c,_ in own}
            for l,b,q in zip(L,B,Sc):
                l=int(l)
                if q<.2: break
                if names[l] in V and (V[names[l]]==0 or l in have): continue
                x0,y0,x1,y1=max(0,float(b[0])),max(0,float(b[1])),min(r['w'],float(b[2])),min(r['h'],float(b[3]));z=[x0,y0,x1-x0,y1-y0]
                if min(z[2:])<2 or any(iou(z,o)>.5 for _,o in own): continue
                A=z[2]*z[3]
                doubt=l in KW or (l in EASY and any(inter(z,o)>.6*A for _,o in own)) or any(c==l and inter(z,o)>.7*min(A,o[2]*o[3]) for c,o in r['ann'])
                if q>=.5 and not doubt: r['ann'].append([l,z]);added+=1
                else: ign.add(l);drop+=doubt
            a={c for c,_ in r['ann']}
            if a&set(SP): r['ann']=[x for x in r['ann'] if x[0]!=bird or not any(iou(x[1],o)>.3 for c,o in r['ann'] if c in SP)];ign.add(bird)
            if bird in a: ign|=set(SP)
            ign-={c for c in have if c not in grp};r['ign']=sorted(ign)
        if s%2000==0: print(s,added,drop,flush=True)
    # round 4 pictures: always the weak names, the others take turns
    weak={N[k] for k in json.load(open('v2/sel5.json'))};n4=0
    for r in d['train']:
        if r['file'].startswith('v2') and r['tgt'] not in weak: r['pool']='r4'
        elif r['file'].startswith('v2'): n4+=1
    d['train']+=tr
    json.dump(d,open('v2/d7.json','w'))
    q=collections.Counter(r.get('pool','fix') for r in d['train']);print('teacher boxes',added,'doubtful',drop,'new',len(tr),dict(q),'fixed with repeats',sum(r['rep'] for r in d['train'] if not r.get('pool')),'round 4 weak',n4)

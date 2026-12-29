"""Round 6: adds 4,300 pictures to the round 5 list, stops counting vehicle windows and doors as window and door, writes d9.json."""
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
    P=pickle.load(open('v2/boxes7.pkl','rb'));d=json.load(open('v2/d8.json'));names=d['names'];N={n:k for k,n in enumerate(names)};K=len(names)
    held={r['id'] for s in('val','test') for r in d[s]}|{r['id'][:-4] if r['id'].endswith('.jpg') else r['id'] for s in('val','test','test_oi') for r in json.load(open('d2.json'))[s] if isinstance(r['id'],str)}
    ids=[i for i in P['tgt'] if i not in held];print('left out (held back)',len(P['tgt'])-len(ids))
    with Pool(2) as p: Z={i:(w,h) for i,w,h in p.imap_unordered(shrink,ids,50)}
    print('unreadable',sum(w==0 for w,_ in Z.values()),flush=True)
    SP=[N[n] for n in 'chicken duck goose swan eagle owl parrot sparrow penguin'.split()];bird=N['bird']
    UB=[k for k in range(83,K)];KW={N['key'],N['wallet']}
    EASY={N[n] for n in ['cell phone','remote','scissors','toothbrush','knife','spoon','fork','suitcase','handbag','mouse','tie','clock','tv','laptop','keyboard','book','cup','bottle','sports ball','frisbee','kite','bird','cat','dog','teddy bear','umbrella','vase','parking meter','toilet','sink']}
    BIG={N[n] for n in 'person,house,tree,cupboard,shelf,window,door,stairs,train,bus,car,truck,boat,bench,dining table,couch,bed,chair,curtain,refrigerator'.split(',')}
    tr=[]
    for i in ids:
        w,h=Z[i]
        if w: tr.append(dict(id=i,file=f'v2/img/{i}.jpg',w=w,h=h,tgt=N[P['tgt'][i]],r7=1,pool='r7',rep=1,ann=[[N[k],[a*w,b*h,(c-a)*w,(e-b)*h]] for k,(a,b,c,e) in P['B'][i]]))
    from ev import load,predict
    torch.set_num_threads(2);T=load('r5/ep7.pth',K,512);added=drop=0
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
                doubt=l in KW or l==N['coin'] or (l>=80 and any(o not in BIG and inter(z,ob)>.6*A for o,ob in own)) or (l in EASY and any(inter(z,o)>.6*A for _,o in own)) or any(c==l and inter(z,o)>.7*min(A,o[2]*o[3]) for c,o in r['ann'])
                if q>=.5 and not doubt: r['ann'].append([l,z]);added+=1
                else: ign.add(l);drop+=doubt
            a={c for c,_ in r['ann']}
            if a&set(SP): r['ann']=[x for x in r['ann'] if x[0]!=bird or not any(iou(x[1],o)>.3 for c,o in r['ann'] if c in SP)];ign.add(bird)
            if bird in a: ign|=set(SP)
            ign-={c for c in have if c not in grp};r['ign']=sorted(ign)
        if s%2000==0: print(s,added,drop,flush=True)
    d['train']+=tr
    # one object, two names from people: water birds become 'bird'; otherwise the name the picture was chosen for stays
    ALL={}
    for f in('boxes','boxes5','boxes6','boxes7'): ALL.update(pickle.load(open(f'v2/{f}.pkl','rb'))['B'])
    WB={N[n] for n in('duck','goose','swan')};PAIR=[{N[x] for x in p.split('+')} for p in ('lamp+street light','jug+kettle','jug+vase','kettle+vase','cup+jug','cow+goat','goat+sheep','clock+watch','rabbit+squirrel','lamp+light bulb','cell phone+tablet','cell phone+camera','cupboard+shelf')];n1=n2=0
    for r in d['train']:
        if not r['file'].startswith('v2'): continue
        if r.get('r5') or r.get('pool')=='r4w' or r.get('r6') or r.get('r7'): r['zoom']=1
        H={(N[k],round(a*r['w'],1),round(b*r['h'],1)) for k,(a,b,_,_) in ALL.get(r['id'],())};ign=set(r['ign']);A=[(c,b,(c,round(b[0],1),round(b[1],1)) in H) for c,b in r['ann']];out=[]
        for i,(c,b,m) in enumerate(A):
            tw=[(e,f) for j,(e,f,n) in enumerate(A) if j!=i and n and m and e!=c and iou(b,f)>.75]
            if c in WB and any(e in WB for e,_ in tw):
                n1+=1;ign|=WB
                if not any(k==bird and iou(b,o)>.75 for k,o in out): out.append([bird,b])
                continue
            q=[e for e,_ in tw if {c,e} in PAIR]
            if q and c!=r['tgt'] and (r['tgt'] in q or c<q[0] or (c==N['lamp'] and N['street light'] in q)): n2+=1;ign.add(c);continue
            out.append([c,b])
        r['ann']=out;h={c for c,_ in out};r['ign']=sorted(ign-(h-{bird}) if not h&{bird} else (ign-h)|(WB&ign))
    VE={N[n] for n in('car','bus','truck','train','boat','airplane','motorcycle')};DW={N['window'],N['door']};n3=0
    for r in d['train']:
        if not r['file'].startswith('v2'): continue
        v=[b for c,b in r['ann'] if c in VE];bad=[a for a in r['ann'] if a[0] in DW and any(inter(a[1],b)>.7*a[1][2]*a[1][3] for b in v)]
        if bad: n3+=len(bad);r['ann']=[a for a in r['ann'] if a not in bad];r['ign']=sorted(set(r['ign'])|{a[0] for a in bad})
    print('vehicle windows and doors removed',n3)
    json.dump(d,open('v2/d9.json','w'));C=collections.Counter(r.get('pool','fix') for r in d['train'])
    print('teacher boxes',added,'doubtful',drop,'new',len(tr),dict(C),'water birds with two names',n1,'other second names removed',n2)

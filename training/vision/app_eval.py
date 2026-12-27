# What would the app say? Uses the app's own select() and limits.
import os,sys,json,collections;sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../src'))
import numpy as np
from ev import load,predict
from baakhabar_app.vision.detector import select,UNKNOWN,_iou
d=json.load(open('d2.json'));N=d['names']
def crops(split,cl):      # one object, large in the picture, as when held up to a camera
    import os;from PIL import Image
    out=[];os.makedirs('crops',exist_ok=True)
    for r in d[split]:
        if r['file'].startswith('oi'): continue
        for j,(c,(x,y,w,h)) in enumerate(r['ann']):
            if c==cl and min(w,h)>=20 and max(w,h)>=45:
                q=max(w,h)*2;L=int(max(0,x+w/2-q/2));T=int(max(0,y+h/2-q/2));R=int(min(r['w'],x+w/2+q/2));B=int(min(r['h'],y+h/2+q/2));f=f"crops/{split}_{r['id']}_{cl}_{j}.png"
                if not os.path.exists(f): Image.open(r['file']).convert('RGB').crop((L,T,R,B)).save(f)
                out.append(dict(file=f,w=R-L,h=B-T,ann=[[c,[x-L,y-T,w,h]]]));break
    return out
def say(m,recs,S,cl,K):
    C=collections.Counter()
    for r,(l,b,s) in zip(recs,predict(m,recs,S)):
        dets=select(l,b/np.array([r['w'],r['h']]*2),s,N[:K])
        g=[(x/r['w'],y/r['h'],(x+w)/r['w'],(y+h)/r['h']) for c,(x,y,w,h) in r['ann'] if c==cl]
        ov=[(k.score,k.name) for k in dets if any(_iou(k.box,q)>.4 for q in g)]
        nm={n for _,n in ov}
        C['right' if N[cl] in nm else ('unknown' if nm=={UNKNOWN} else 'wrong:'+max((o for o in ov if o[1]!=UNKNOWN))[1]) if nm else 'nothing']+=1
    return C
if __name__=='__main__':
    split,toi=sys.argv[1],sys.argv[2]
    for ck,K,S in [(os.environ['DFINE_DIR']+'/dfine_n_coco.pth',80,640)]+[(c,83,512) for c in sys.argv[3:]]:
        m=load(ck,K,S);print('##',ck,S)
        for n in('key','wallet'):
            c=N.index(n);q=[r for r in d[toi] if r['file'].startswith('oi') and any(a[0]==c for a in r['ann'])]
            if q: print(' photo',n,len(q),dict(say(m,q,S,c,K).most_common(6)))
        for n in('key','wallet','glasses','cell phone','scissors','remote','book','cup','bottle','toothbrush'):
            q=crops(split,N.index(n))[:60]
            if q: C=say(m,q,S,N.index(n),K);print(' crop ',n,len(q),dict(C.most_common(5)))
        neg=[r for r in d[toi] if r['file'].startswith('oi') and not {80,81}&{a[0] for a in r['ann']}]
        f=collections.Counter()
        for r,(l,b,s) in zip(neg,predict(m,neg,S)):
            for x in {k.name for k in select(l,b/np.array([r['w'],r['h']]*2),s,N[:K])}&{'key','wallet','scissors','cell phone'}: f[x]+=1
        print(' keychains without key',len(neg),dict(f),flush=True)

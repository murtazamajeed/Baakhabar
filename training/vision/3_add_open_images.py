"""Add the hand-boxed Open Images pictures. Writes d2.json."""
import json,os,random,torch;torch.set_num_threads(1)
from ev import load,predict
d=json.load(open('d1.json'));R=json.load(open('open_images_boxes.json'));N=d['names']
OK={N.index(n) for n in 'person,bottle,cup,wine glass,cell phone,laptop,tv,keyboard,mouse,book,spoon,knife,fork,clock,chair,dining table,cat,dog,car,banana'.split(',')}
def iou(a,b):
    w=min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]);h=min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1])
    return 0 if w<=0 or h<=0 else w*h/(a[2]*a[3]+b[2]*b[3]-w*h)
P=predict(load(os.environ['DFINE_DIR']+'/dfine_n_coco.pth',80,640),R,640);n=0
for r,(L,B,S) in zip(R,P):
    own=[a[1] for a in r['ann']]
    for l,b,s in zip(L,B,S):
        if s<.6 or int(l) not in OK: continue
        x0,y0,x1,y1=[float(v) for v in b];x0=max(0,x0);y0=max(0,y0);x1=min(r['w'],x1);y1=min(r['h'],y1);q=[x0,y0,x1-x0,y1-y0]
        if any(iou(q,o)>.4 for o in own): continue
        r['ann'].append([int(l),q]);n+=1
print('teacher labels',n)
random.seed(3);out={'train':[],'val':[],'test':[]}
for c in(80,81,None):
    q=[r for r in R if ((c in {a[0] for a in r['ann']}) if c else not {80,81}&{a[0] for a in r['ann']}) and not r.get('u')]
    random.shuffle(q)
    for i,r in enumerate(q):
        r['u']=1;f=i/len(q);s='test' if f<.27 else 'val' if f<.35 else 'train';out[s].append(r)
for r in R: r.pop('u',None)
for r in out['train']: r['rep']=5 if {80,81}&{a[0] for a in r['ann']} else 2
d['train']+=out['train'];d['val']+=out['val'];d['test_oi']=out['test']
json.dump(d,open('d2.json','w'))
for s,q in out.items(): print(s,len(q),'key',sum(any(a[0]==80 for a in r['ann']) for r in q),'wallet',sum(any(a[0]==81 for a in r['ann']) for r in q))

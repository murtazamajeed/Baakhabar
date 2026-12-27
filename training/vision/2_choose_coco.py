"""Choose COCO pictures and split them. Writes d1.json and the download list."""
import json,pickle,random,collections,os
random.seed(7)
im,an=pickle.load(open('ann/lvis.pkl','rb'))
co={}
for s in('train','val'):
    d=json.load(open(f'ann/annotations/instances_{s}2017.json'))
    if s=='train': cats=sorted(d['categories'],key=lambda c:c['id']);cid={c['id']:k for k,c in enumerate(cats)}
    A=collections.defaultdict(list);crowd=set()
    for a in d['annotations']:
        if a['iscrowd']: crowd.add(a['image_id'])
        elif min(a['bbox'][2:])>1: A[a['image_id']].append((cid[a['category_id']],a['bbox']))
    for i in d['images']: co[i['id']]=dict(file=f"{s}2017/{i['file_name']}",w=i['width'],h=i['height'],a=A[i['id']],crowd=i['id'] in crowd,s=s)
    del d
names=[c['name'] for c in cats]+['key','wallet','glasses']
N={n:i for i,n in enumerate(names)};X={'key':80,'wallet':81,'glasses':82}
def rec(k):
    c=co[k];l=im.get(k);b=list(c['a'])+[(X[n],bb) for n,bb in an.get(k,[]) if n in X]
    return dict(id=k,file='coco/'+c['file'],w=c['w'],h=c['h'],ann=b)
def okglasses(k):   # no unlabelled glasses
    l=im.get(k)
    if l is None: return False
    if 'glasses' in l['ne']: return False
    if any(n=='glasses' for n,_ in an.get(k,[])): return True
    return 'glasses' in l['neg'] or not any(c==0 for c,_ in co[k]['a'])
S={'train':[],'val':[],'test':[]};used=set()
def split(ks,f=(.7,.15)):
    ks=sorted(ks);random.shuffle(ks);n=len(ks)
    return ks[:int(n*f[0])],ks[int(n*f[0]):int(n*(f[0]+f[1]))],ks[int(n*(f[0]+f[1])):]
for n in('wallet','key'):
    ks=[k for k,v in an.items() if any(a==n for a,_ in v) and k not in used]
    for s,q in zip(S,split(ks)): S[s]+=q
    used|=set(ks)
def take(s,pool,m):
    pool=[k for k in pool if k not in used];random.shuffle(pool);q=pool[:m];S[s]+=q;used.update(q)
G=[k for k in co if okglasses(k) and not co[k]['crowd']]
tr=[k for k in G if co[k]['s']=='train'];va=[k for k in G if co[k]['s']=='val']
print('pool',len(tr),len(va))
has=lambda k,c:any(a==c for a,_ in co[k]['a'])
gl=lambda k:any(a=='glasses' for a,_ in an.get(k,[]))
take('train',[k for k in tr if gl(k)],700)
take('val',[k for k in va if gl(k)],60);take('test',[k for k in va if gl(k)],150)
conf='cell phone,scissors,remote,book,cup,bottle,toothbrush,mouse,handbag,knife,spoon,fork,laptop,clock,keyboard,backpack,umbrella,chair,tv,bird,cat,dog'.split(',')
for n in conf:
    take('train',[k for k in tr if has(k,N[n])],150 if n in conf[:7] else 60)
    take('val',[k for k in va if has(k,N[n])],10);take('test',[k for k in va if has(k,N[n])],30)
take('train',tr,700);take('val',va,100);take('test',va,400)
json.dump(dict(names=names,**{s:[rec(k) for k in v] for s,v in S.items()}),open('d1.json','w'))
u=set()
for s,v in S.items():
    c=collections.Counter(a for k in v for a in {x[0] for x in rec(k)['ann']});print(s,len(v),{n:c[N[n]] for n in ['key','wallet','glasses']+conf[:7]});u|={co[k]['file'] for k in v}
open('coco.cfg','w').write(''.join(f'url=http://images.cocodataset.org/{f}\noutput=coco/{f}\n' for f in u))

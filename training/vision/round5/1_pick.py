"""More training pictures for the weak names. Writes sel5.json, boxes5.pkl and dl5.cfg."""
import json,random,collections,subprocess,pickle
s=json.load(open('sel.json'));M=s['M'];used={i for m in s['sel'].values() for q in m.values() for i in q}|{r['id'][:-4] for q in('train','val','test_oi') for r in json.load(open('../d2.json'))[q] if r['file'].startswith('oi')}
want=dict(swan=260,goose=260,window=260,stairs=260,guitar=260,door=260,drum=260,lamp=260,fish=200,tree=200,parrot=220,lizard=200,headphones=200,cupboard=200,shelf=200,tap=150,watch=180,house=200,plate=200,bee=150,spider=150,piano=160,tablet=160,curtain=160,chicken=160,camel=160,squirrel=80,butterfly=100,jug=100,penguin=80,rabbit=80,monkey=80,book=150,clock=100,spoon=100,laptop=100,knife=60,handbag=60,pen=100,kettle=100)
want.update({'street light':260,'light bulb':150,'cell phone':220,'cup':80,'bottle':80})
small={'shoe','watch','pen','glasses','street light','tap','light bulb','window','spoon','fork','hat'}
random.seed(21);G='https://storage.googleapis.com/openimages'
p=subprocess.Popen(['curl','-s',f'{G}/v6/oidv6-train-annotations-bbox.csv'],stdout=subprocess.PIPE,text=True);h=p.stdout.readline().strip().split(',')
x={n:h.index(n) for n in('ImageID','LabelName','XMin','XMax','YMin','YMax','IsGroupOf','IsDepiction','IsInside')}
ok=collections.defaultdict(set);bad=set()
for l in p.stdout:
    r=l.rstrip().split(',');m=M.get(r[x['LabelName']])
    if m not in want or r[0] in used: continue
    a=(float(r[x['XMax']])-float(r[x['XMin']]))*(float(r[x['YMax']])-float(r[x['YMin']]))
    if '1' in (r[x['IsGroupOf']],r[x['IsDepiction']],r[x['IsInside']]): bad.add((r[0],m))
    elif a>(.05 if m in small else .1): ok[m].add(r[0])
sel={};got=set()
for m in sorted(want,key=lambda m:len(ok[m])):
    q=sorted(i for i in ok[m] if (i,m) not in bad and i not in got);random.shuffle(q);sel[m]=q[:want[m]];got|=set(sel[m])
print(len(got),{m:len(q) for m,q in sel.items() if len(q)<want[m]},flush=True)
B=collections.defaultdict(list);Gp=collections.defaultdict(set);V=collections.defaultdict(dict)
p=subprocess.Popen(['curl','-s',f'{G}/v6/oidv6-train-annotations-bbox.csv'],stdout=subprocess.PIPE,text=True);p.stdout.readline()
for l in p.stdout:
    r=l.rstrip().split(',')
    if r[0] not in got: continue
    k=M.get(r[x['LabelName']])
    if not k: continue
    if r[x['IsGroupOf']]=='1': Gp[r[0]].add(k);continue
    b=[float(r[x[n]]) for n in('XMin','YMin','XMax','YMax')]
    if b[2]>b[0] and b[3]>b[1]: B[r[0]].append((k,b))
for l in open('hl_train.csv'):
    i,_,c,v=l.rstrip().split(',')
    if i in got and c in M: V[i][M[c]]=max(V[i].get(M[c],0),float(v))
pickle.dump(dict(tgt={i:k for k,q in sel.items() for i in q},B=dict(B),G=dict(Gp),V=dict(V)),open('boxes5.pkl','wb'));json.dump(sel,open('sel5.json','w'))
open('dl5.cfg','w').write(''.join(f'url=https://open-images-dataset.s3.amazonaws.com/train/{i}.jpg\noutput=raw/{i}.jpg\n' for i in sorted(got)))

"""Pictures of weak names without people in them (most earlier ones showed people). Writes sel6.json, boxes6.pkl and dl6.cfg."""
import json,random,collections,subprocess,pickle
s=json.load(open('sel.json'));M=s['M'];used={i for m in s['sel'].values() for q in m.values() for i in q}|{r['id'][:-4] for q in('train','val','test_oi') for r in json.load(open('../d2.json'))[q] if r['file'].startswith('oi')}
want=dict(guitar=220,piano=160,headphones=120,drum=100,door=140,window=120,curtain=120,shelf=100,cupboard=100,lamp=100,snake=130,rabbit=100,lion=60,goat=80,camera=120,tablet=100,mirror=80,watch=80,hat=60,candle=60,jug=100,kettle=60,goose=140,swan=140,duck=140)
used|={i for q in json.load(open('sel5.json')).values() for i in q};person={k for k,v in M.items() if v=='person'};WB={'duck','goose','swan'}
small={'shoe','watch','pen','glasses','street light','tap','light bulb','window','spoon','fork','hat'}
random.seed(21);G='https://storage.googleapis.com/openimages'
p=subprocess.Popen(['curl','-s',f'{G}/v6/oidv6-train-annotations-bbox.csv'],stdout=subprocess.PIPE,text=True);h=p.stdout.readline().strip().split(',')
x={n:h.index(n) for n in('ImageID','LabelName','XMin','XMax','YMin','YMax','IsGroupOf','IsDepiction','IsInside')}
ok=collections.defaultdict(set);bad=set();ppl=set();wb=collections.defaultdict(set)
for l in p.stdout:
    r=l.rstrip().split(',')
    if r[2] in person: ppl.add(r[0])
    m=M.get(r[x['LabelName']])
    if m in WB: wb[r[0]].add(m)
    if m not in want or r[0] in used: continue
    a=(float(r[x['XMax']])-float(r[x['XMin']]))*(float(r[x['YMax']])-float(r[x['YMin']]))
    if '1' in (r[x['IsGroupOf']],r[x['IsDepiction']],r[x['IsInside']]): bad.add((r[0],m))
    elif a>(.05 if m in small else .1): ok[m].add(r[0])
sel={};got=set()
for m in sorted(want,key=lambda m:len(ok[m])):
    q=sorted(i for i in ok[m] if (i,m) not in bad and i not in got and i not in ppl and not (m in WB and len(wb[i])>1));random.shuffle(q);sel[m]=q[:want[m]];got|=set(sel[m])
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
pickle.dump(dict(tgt={i:k for k,q in sel.items() for i in q},B=dict(B),G=dict(Gp),V=dict(V)),open('boxes6.pkl','wb'));json.dump(sel,open('sel6.json','w'))
open('dl6.cfg','w').write(''.join(f'url=https://open-images-dataset.s3.amazonaws.com/train/{i}.jpg\noutput=raw/{i}.jpg\n' for i in sorted(got)))

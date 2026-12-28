"""Collect the boxes and checked names of the chosen pictures. Run in v2/."""
# all mapped boxes + verified labels of the chosen pictures
import json,subprocess,collections,pickle
s=json.load(open('sel.json'));M=s['M'];G='https://storage.googleapis.com/openimages'
W={i:sp for sp,m in s['sel'].items() for q in m.values() for i in q};tgt={i:k for m in s['sel'].values() for k,q in m.items() for i in q}
B=collections.defaultdict(list);Gp=collections.defaultdict(set);V=collections.defaultdict(dict)
for sp,u in(('train','v6/oidv6-train-annotations-bbox.csv'),('validation','v5/validation-annotations-bbox.csv'),('test','v5/test-annotations-bbox.csv')):
    p=subprocess.Popen(['curl','-s',f'{G}/{u}'],stdout=subprocess.PIPE,text=True);h=p.stdout.readline().strip().split(',');x={n:h.index(n) for n in('ImageID','LabelName','XMin','XMax','YMin','YMax','IsGroupOf')}
    for l in p.stdout:
        r=l.rstrip().split(',');i=r[x['ImageID']]
        if W.get(i)!=sp: continue
        k=M.get(r[x['LabelName']])
        if not k: continue
        if r[x['IsGroupOf']]=='1': Gp[i].add(k);continue
        b=[float(r[x[n]]) for n in('XMin','YMin','XMax','YMax')]
        if b[2]>b[0] and b[3]>b[1]: B[i].append((k,b))
    for l in open(f'hl_{sp}.csv'):
        i,_,c,v=l.rstrip().split(',')
        if W.get(i)==sp and c in M: V[i][M[c]]=max(V[i].get(M[c],0),float(v))
pickle.dump(dict(W=W,tgt=tgt,B=dict(B),G=dict(Gp),V=dict(V)),open('boxes.pkl','wb'));print(len(W),len(B),sum(map(len,B.values())),len(V))

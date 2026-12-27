"""Cut single keys out of training photos for pasting on other photos."""
import cv2,glob,json,os,numpy as np
fs=sorted(glob.glob('oi/key/*.jpg'));J=[]
A={25:((0,0),900/1024,[(228,112,290,224),(128,216,214,344),(518,244,580,336),(704,288,788,460),(402,370,480,540),(494,376,566,534),(288,374,386,530),(74,385,236,538)]),
14:((900,0),700/1024,[(1098,400,1166,674),(1178,374,1236,514),(1042,380,1096,530),(1244,284,1302,434),(978,278,1042,406),(1022,336,1070,432)]),
3:((900,700),700/1024,[(964,800,1082,980),(1395,724,1498,930),(1336,926,1446,1206),(1272,780,1386,990),(1216,864,1298,1070)])}
for i,((ox,oy),s,B) in A.items():
    for b in B: J.append((fs[i],[(b[0]-ox)/s,(b[1]-oy)/s,(b[2]-ox)/s,(b[3]-oy)/s]))
for r in json.load(open('d2.json'))['train']:
    if r['file'].startswith('oi'):
        for c,(x,y,w,h) in r['ann']:
            if c==80 and max(w,h)>150: J.append((r['file'],[x,y,x+w,y+h]))
os.makedirs('cut',exist_ok=True);[os.remove(f) for f in glob.glob('cut/*')]
sh=np.zeros((5*230,8*230,3),np.uint8)
for n,(f,b) in enumerate(J):
    im=cv2.imread(f);H,W=im.shape[:2];w,h=b[2]-b[0],b[3]-b[1];p=.18*max(w,h)
    X0,Y0,X1,Y1=int(max(0,b[0]-p)),int(max(0,b[1]-p)),int(min(W,b[2]+p)),int(min(H,b[3]+p));c=im[Y0:Y1,X0:X1].copy()
    m=np.zeros(c.shape[:2],np.uint8);rc=(max(1,int(b[0]-X0)),max(1,int(b[1]-Y0)),int(min(w,c.shape[1]-2)),int(min(h,c.shape[0]-2)))
    cv2.grabCut(c,m,rc,np.zeros((1,65)),np.zeros((1,65)),6,cv2.GC_INIT_WITH_RECT)
    a=((m==1)|(m==3)).astype(np.uint8);k,l,st,_=cv2.connectedComponentsWithStats(a)
    if k<2: continue
    g=1+np.argmax(st[1:,4]);a=np.isin(l,[q for q in range(1,k) if st[q,4]>.12*st[g,4]]).astype(np.uint8)
    ys,xs=np.where(a);y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1
    al=cv2.GaussianBlur(a*255,(3,3),0);o=np.dstack([c,al])[y0:y1,x0:x1];cv2.imwrite(f'cut/{n:02d}.png',o)
    if n<40:
        q=min(224/o.shape[0],224/o.shape[1]);z=cv2.resize(o,None,fx=q,fy=q,interpolation=cv2.INTER_AREA);bg=np.full(z.shape[:2]+(3,),(200,80,200),np.uint8);t=z[...,3:]/255.;v=(z[...,:3]*t+bg*(1-t)).astype(np.uint8)
        cv2.putText(v,str(n),(3,18),0,.6,(0,255,0),2);sh[n//8*230:n//8*230+v.shape[0],n%8*230:n%8*230+v.shape[1]]=v
cv2.imwrite('/tmp/cut.jpg',sh);print(len(J))

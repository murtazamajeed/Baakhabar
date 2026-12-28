"""How often does the name of one still object change on screen, without and with vision/steady.py?

steady_eval.py LIST.json MODEL.onnx [PHOTOS]   (set BAAKHABAR_SRC to this repository's src/)
Each test photo becomes 20 pictures, 0.1 s apart, that shake, change in brightness and have noise, like a hand-held
object in front of a laptop camera. This is a simulation, not a real camera.
"""
import json,os,random,sys
sys.path.insert(0,os.environ.get('BAAKHABAR_SRC','src'))
import cv2,numpy as np
from baakhabar_app.vision.detector import Detector,UNKNOWN,_iou
from baakhabar_app.vision.steady import Steady
d=json.load(open(sys.argv[1]));N=d['names'];R=[r for r in d['test'] if r['w']>=300]
random.seed(4);rng=np.random.default_rng(4);R=random.sample(R,int(sys.argv[3]) if len(sys.argv)>3 else 150);D=Detector(sys.argv[2]);S=512
T={k:dict(changes=0,right=0,wrong=0,unknown=0,none=0,boxes=0,ghost=0) for k in('without','with')}
for r in R:
    im=cv2.cvtColor(cv2.imread(r['file']),cv2.COLOR_BGR2RGB);h,w=im.shape[:2];st=Steady();old={}
    g=max((b for c,b in r['ann'] if c==r['tgt']),key=lambda b:b[2]*b[3]);x=y=a=0.;z=1.
    for k in range(20):
        x,y,a,z=.8*x+rng.normal(0,.008),.8*y+rng.normal(0,.008),.8*a+rng.normal(0,.8),1+.8*(z-1)+rng.normal(0,.01)
        M=cv2.getRotationMatrix2D((w/2,h/2),a,z);M[:,2]+=[x*w,y*h];f=cv2.warpAffine(im,M,(w,h),borderMode=cv2.BORDER_REPLICATE)
        f=cv2.resize(f,(S,S),interpolation=cv2.INTER_AREA);f=cv2.convertScaleAbs(f,alpha=rng.uniform(.88,1.12));f=cv2.add(f.astype(np.int16),rng.normal(0,5,f.shape).astype(np.int16)).clip(0,255).astype(np.uint8)
        q=M@np.array([[g[0],g[0]+g[2]],[g[1],g[1]+g[3]],[1,1]]);box=tuple(np.clip([q[0,0]/w,q[1,0]/h,q[0,1]/w,q[1,1]/h],0,1))
        raw=D.detect(f)
        for how,out in(('without',raw),('with',st.update(raw,k*.1))):
            hit=[o for o in out if _iou(o.box,box)>.4];n=max(hit,key=lambda o:_iou(o.box,box)).name if hit else None
            t=T[how];t['none' if n is None else 'unknown' if n==UNKNOWN else 'right' if n==N[r['tgt']] else 'wrong']+=1
            t['boxes']+=len(out);t['changes']+=k>0 and n!=old.get(how);old[how]=n;t['ghost']+=sum(o.name==UNKNOWN for o in out)
n=len(R)
for how,t in T.items(): print(how,f"name changes per photo in 2 s: {t['changes']/n:.2f}; pictures right {t['right']/n/20:.1%} wrong {t['wrong']/n/20:.1%} unknown {t['unknown']/n/20:.1%} nothing {t['none']/n/20:.1%}; boxes {t['boxes']/n/20:.2f}, of them unknown {t['ghost']/n/20:.2f}")

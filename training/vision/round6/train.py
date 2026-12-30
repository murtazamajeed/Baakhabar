import sys,os,time,json,random,math,copy
D=os.environ['DFINE_DIR'];sys.path.insert(0,D+'/src')
import torch,numpy as np
from PIL import Image
from torchvision.transforms import v2 as T
from torchvision import tv_tensors as tv
from src.core import YAMLConfig
data,out,init,EP,LR,BUDGET=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),float(sys.argv[5]),float(sys.argv[6])
S=512;B=8;torch.manual_seed(1);random.seed(1);np.random.seed(1);torch.set_num_threads(2)
d=json.load(open(data));K=len(d['names'])
import glob
from PIL import ImageEnhance,ImageFilter
KEYS=[Image.open(f).convert('RGBA') for f in sorted(glob.glob('keys/*.png'))]
def paste(im,an):       # real keys, cut out of licensed photos, on another photo
    if random.random()<.5:      # a plainer, closer background
        q=random.uniform(.3,.7);w,h=int(im.width*q),int(im.height*q);L=random.randint(0,im.width-w);T_=random.randint(0,im.height-h);im=im.crop((L,T_,L+w,T_+h));n=[]
        for c,(x,y,a,b) in an:
            x0,y0,x1,y1=max(0,x-L),max(0,y-T_),min(w,x+a-L),min(h,y+b-T_)
            if x1-x0>3 and y1-y0>3 and (x1-x0)*(y1-y0)>.3*a*b: n.append([c,[x0,y0,x1-x0,y1-y0]])
        an=n
    im=im.copy();an=list(an);M=min(im.size)
    for _ in range(random.choice([1,1,1,2,3])):
        k=random.choice(KEYS)
        if random.random()<.5: k=k.transpose(Image.FLIP_LEFT_RIGHT)
        z=M*random.uniform(.18,.85)/max(k.size);k=k.resize((max(6,int(k.width*z*random.uniform(.8,1.2))),max(6,int(k.height*z*random.uniform(.8,1.2)))),Image.LANCZOS)
        a=k.getchannel('A');c=ImageEnhance.Brightness(k.convert('RGB')).enhance(random.uniform(.5,1.35));c=ImageEnhance.Color(c).enhance(random.uniform(0,1.3));c=ImageEnhance.Contrast(c).enhance(random.uniform(.7,1.3))
        c.putalpha(a);k=c.rotate(random.uniform(0,360),Image.BICUBIC,expand=True)
        if random.random()<.35: k=k.filter(ImageFilter.GaussianBlur(random.uniform(.4,1.6)))
        bb=k.getchannel('A').point(lambda v:255 if v>90 else 0).getbbox()
        if not bb: continue
        k=k.crop(bb);X=random.randint(0,max(0,im.width-k.width));Y=random.randint(0,max(0,im.height-k.height))
        if random.random()<.5: sh=Image.new('RGBA',k.size,(0,0,0,0));sh.putalpha(k.getchannel('A').point(lambda v:v//3));im.paste(sh,(X+k.width//25,Y+k.height//25),sh)
        im.paste(k,(X,Y),k);x1,y1=min(im.width,X+k.width),min(im.height,Y+k.height)
        def cov(q): return max(0,min(q[0]+q[2],x1)-max(q[0],X))*max(0,min(q[1]+q[3],y1)-max(q[1],Y))/(q[2]*q[3])
        an=[q for q in an if cov(q[1])<.55]+[[80,[X,Y,x1-X,y1-Y]]]
    return im,an
import torch.nn.functional as F
from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy as XY,box_iou
def vfl(self,outputs,targets,indices,num_boxes,values=None):
    # As in D-FINE, but where a picture has no label for a name ('ign'), an answer with that name away from the labelled
    # objects counts only a little as wrong: the thing may really be there.
    idx=self._get_src_permutation_idx(indices)
    if values is None: ious=torch.diag(box_iou(XY(outputs['pred_boxes'][idx]),XY(torch.cat([t['boxes'][i] for t,(_,i) in zip(targets,indices)])))[0]).detach()
    else: ious=values
    lo=outputs['pred_logits'];tc=torch.full(lo.shape[:2],self.num_classes,dtype=torch.int64);tc[idx]=torch.cat([t['labels'][J] for t,(_,J) in zip(targets,indices)])
    tg=F.one_hot(tc,self.num_classes+1)[...,:-1];so=torch.zeros_like(tc,dtype=lo.dtype);so[idx]=ious.to(so.dtype);ts=so.unsqueeze(-1)*tg
    w=self.alpha*F.sigmoid(lo).detach().pow(self.gamma)*(1-tg)+ts
    with torch.no_grad():
        ig=torch.stack([t['ign'] for t in targets])            # B,K
        far=tc==self.num_classes
        for b,t in enumerate(targets):
            if len(t['boxes']): far[b]&=box_iou(XY(outputs['pred_boxes'][b]),XY(t['boxes']))[0].max(1).values<.5
        w=w*torch.where(far.unsqueeze(-1)&ig.unsqueeze(1),.05,1.)
        # on a labelled bird of a known kind, plain 'bird' is not wrong (and the other way round)
        if len(idx[0]) and PARENT:
            lab=tc[idx];
            for a,q in PARENT:
                m=lab==a
                if m.any(): w[idx[0][m],idx[1][m],q]=0
    l=F.binary_cross_entropy_with_logits(lo,ts,weight=w,reduction='none')
    return {'loss_vfl':l.mean(1).sum()*lo.shape[1]/num_boxes}
_n=d['names'];PARENT=[(_n.index(a),_n.index('bird')) for a in 'chicken duck goose swan eagle owl parrot sparrow penguin'.split()];PARENT+=[(q,a) for a,q in PARENT]
def make():
    cfg=YAMLConfig(D+'/src/configs/dfine/dfine_hgnetv2_n_coco.yml',resume='x',eval_spatial_size=[S,S],num_classes=K,remap_mscoco_category=False)
    cfg.yaml_cfg['HGNetv2']['pretrained']=False;return cfg
if __name__=='__main__':
    os.makedirs(out,exist_ok=True);cfg=make();m=cfg.model;crit=cfg.criterion
    crit.loss_labels_vfl=__import__('types').MethodType(vfl,crit)
    ck=torch.load(init,map_location='cpu',weights_only=False)
    sd=ck['ema']['module'] if 'ema' in ck and 'module' in ck['ema'] else ck['model']
    cur=m.state_dict();new={}
    for k,v in sd.items():
        if k not in cur: continue
        if v.shape==cur[k].shape: new[k]=v
        elif 'anchors' in k or 'valid_mask' in k: pass
        else:       # class rows: 80 old kept, new ones start from the mean
            t=cur[k].clone();n=v.shape[0]-(1 if 'denoising' in k else 0);t[:n]=v[:n]
            if 'denoising' in k: t[n:K]=v[:n].mean(0);t[K]=v[n]
            else: t[n:]=v.mean(0) if v.dim()>1 else v.mean()
            new[k]=t;print('extended',k,tuple(v.shape),tuple(t.shape))
    print('missing',[k for k in m.load_state_dict(new,strict=False).missing_keys if 'anchor' not in k and 'valid' not in k][:3])
    bb=[];rest=[];cls=[]
    for n,p in m.named_parameters():
        if n.startswith('backbone.') and any(x in n for x in os.environ.get('FREEZE','stem,stages.0,stages.1').split(',')): p.requires_grad_(False)
        elif n.startswith('backbone.'): bb.append(p)
        elif 'score_head' in n or 'denoising' in n: cls.append(p)
        else: rest.append(p)
    opt=torch.optim.AdamW([{'params':bb,'lr':LR*.5},{'params':rest,'lr':LR},{'params':cls,'lr':LR*4}],betas=(.9,.999),weight_decay=1e-4)
    base=[g['lr'] for g in opt.param_groups];ema=copy.deepcopy(m).eval();[p.requires_grad_(False) for p in ema.parameters()]
    tf=T.Compose([T.ColorJitter(.35,.35,.35,.03),T.RandomZoomOut(fill=0,side_range=(1,2),p=.2),T.RandomApply([T.RandomIoUCrop()],p=.5),T.SanitizeBoundingBoxes(min_size=2),T.RandomHorizontalFlip(),T.Resize((S,S),antialias=True)])
    rot=T.RandomApply([T.RandomRotation(180,expand=True)],p=.5)
    idx=[]
    for i,r in enumerate(d['train']):
        if r.get('pool'): continue
        c={a[0] for a in r['ann']};idx+=[i]*r['rep']
    class DS(torch.utils.data.Dataset):
        def __init__(s,ix): s.ix=ix
        def __len__(s): return len(s.ix)
        def __getitem__(s,j):
            r=d['train'][s.ix[j]];im=Image.open(r['file']).convert('RGB')
            an=r['ann']
            if r.get('paste'): im,an=paste(im,an)
            b=torch.tensor([[x,y,x+w,y+h] for _,(x,y,w,h) in an],dtype=torch.float32).reshape(-1,4)
            t={'boxes':tv.BoundingBoxes(b,format='XYXY',canvas_size=(im.height,im.width)),'labels':torch.tensor([a[0] for a in an],dtype=torch.long)}
            x=tv.Image(im)
            fo=r.get('focus') if r.get('focus') is not None else r['tgt'] if r.get('zoom') and random.random()<.4 else None
            if fo is not None:      # look closely at one object, as when it is held up to a camera
                c=[q for q in range(len(b)) if int(t['labels'][q])==fo and min(b[q][2]-b[q][0],b[q][3]-b[q][1])>=14 and max(b[q][2]-b[q][0],b[q][3]-b[q][1])>=26]
                if c:
                    x0,y0,x1,y1=b[random.choice(c)].tolist();q=max(x1-x0,y1-y0)*random.uniform(1.3,4.5);cx,cy=(x0+x1)/2+random.uniform(-.3,.3)*(q-(x1-x0)),(y0+y1)/2+random.uniform(-.3,.3)*(q-(y1-y0))
                    L_=int(max(0,cx-q/2));T_=int(max(0,cy-q/2));R_=int(min(im.width,cx+q/2));B_=int(min(im.height,cy+q/2))
                    x,t=T.functional.crop(x,T_,L_,B_-T_,R_-L_),{'boxes':T.functional.crop(t['boxes'],T_,L_,B_-T_,R_-L_),'labels':t['labels']}
                    a0=((b[:,2]-b[:,0])*(b[:,3]-b[:,1])).clamp(min=1);n_=T.functional.clamp_bounding_boxes(t['boxes']);a1=(n_[:,2]-n_[:,0]).clamp(min=0)*(n_[:,3]-n_[:,1]).clamp(min=0)
                    k_=a1/a0>.3;t={'boxes':tv.BoundingBoxes(torch.as_tensor(n_)[k_],format='XYXY',canvas_size=(B_-T_,R_-L_)),'labels':t['labels'][k_]}
            if r.get('close') and random.random()<.6:      # a close-up may lie at any angle; near 90-degree steps keep boxes tight
                g=random.choice([0,90,180,270])+random.uniform(-12,12);x=T.functional.rotate(x,g,expand=True);q=T.functional.rotate(t['boxes'],g,expand=True)
                t={'boxes':tv.BoundingBoxes(torch.as_tensor(q),format='XYXY',canvas_size=tuple(x.shape[-2:])),'labels':t['labels']}
            x,t=tf(x,t);bx=torch.as_tensor(t['boxes']).float()/S
            bx=torch.stack([(bx[:,0]+bx[:,2])/2,(bx[:,1]+bx[:,3])/2,bx[:,2]-bx[:,0],bx[:,3]-bx[:,1]],1).clamp(0,1) if len(bx) else bx.reshape(0,4)
            ig=torch.zeros(K,dtype=torch.bool);ig[r.get('ign',[])]=True
            return torch.as_tensor(x).float()/255,{'boxes':bx,'labels':t['labels'],'ign':ig}
    if os.environ.get('PEEK'):
        from PIL import ImageDraw
        q=[i for i,z in enumerate(d['train']) if z['file'].startswith('v2')];random.shuffle(q);o=Image.new('RGB',(8*230,6*230));D_=DS(q)
        for i in range(48):
            x,t=D_[i];im=Image.fromarray((x.permute(1,2,0).numpy()*255).astype('uint8')).resize((228,228));w=ImageDraw.Draw(im)
            for l,b in zip(t['labels'],t['boxes']*228): w.rectangle((float(b[0]-b[2]/2),float(b[1]-b[3]/2),float(b[0]+b[2]/2),float(b[1]+b[3]/2)),outline='lime');w.text((float(b[0]-b[2]/2)+2,float(b[1]-b[3]/2)),d['names'][int(l)],fill='yellow')
            o.paste(im,(i%8*230,i//8*230))
        o.save('peek.jpg');[D_[i] for i in range(48,600)];sys.exit('ok')
    if os.environ.get('CL'): m=m.to(memory_format=torch.channels_last)
    st=0;step=0;P=out+'/last.pth'
    if os.path.exists(P):
        c=torch.load(P,map_location='cpu',weights_only=False);m.load_state_dict(c['m']);ema.load_state_dict(c['e']);opt.load_state_dict(c['o']);st=c['ep'];step=c['step'];print('resume',st)
    POOL={q:[i for i,z in enumerate(d['train']) if z.get('pool')==q] for q in('old','focus')};TAKE={'old':1200,'focus':500}
    # every name gets the same number of its own pictures in a pass; names still weak on validation get more
    WEAK=set('window door stairs shelf curtain tree piano fan street light bulb house ladder spider fish squirrel lizard shoe guitar rabbit tap flag'.replace('street light bulb','street_light light_bulb').split());n_=lambda i:d['names'][i].replace(' ','_')
    for i,z in enumerate(d['train']):
        if z['file'].startswith('v2'): POOL.setdefault('t%d'%z['tgt'],[]).append(i)
    for q in POOL:
        if q[0]=='t': TAKE[q]=min(len(POOL[q]),190 if n_(int(q[1:])) in WEAK else 125)
    NG=sum(TAKE.values());idx0=idx;spe=(len(idx0)+NG)//B;tot=EP*spe;T0=time.time();last=0;print('photos per pass',NG+len(idx0),len(POOL),flush=True)
    for ep in range(st,EP):
        idx=sorted(idx0+sum((random.Random(ep).sample(POOL[q],TAKE[q]) for q in POOL),[]));random.Random(ep).shuffle(idx);random.seed(ep);torch.manual_seed(ep)
        dl=torch.utils.data.DataLoader(DS(idx),B,num_workers=1,drop_last=True,collate_fn=lambda b:(torch.stack([x[0] for x in b]),[x[1] for x in b]))
        m.train();[x.eval() for x in m.modules() if isinstance(x,torch.nn.BatchNorm2d)]
        t0=time.time();L=0
        for i,(x,t) in enumerate(dl):
            f=min(1,(step+1)/150)*(.05+.95*.5*(1+math.cos(math.pi*step/tot)))
            for g,b0 in zip(opt.param_groups,base): g['lr']=b0*f
            if os.environ.get('CL'): x=x.contiguous(memory_format=torch.channels_last)
            o=m(x,targets=t);l=sum(crit(o,t,epoch=ep,step=i,global_step=step,epoch_step=spe).values())
            if not torch.isfinite(l): print('bad loss',step);opt.zero_grad();continue
            opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],.1);opt.step();step+=1;L+=float(l)
            a=min(.999,(1+step)/(20+step))
            with torch.no_grad():
                for (k,e),v in zip(ema.state_dict().items(),m.state_dict().values()):
                    if e.dtype.is_floating_point: e.mul_(a).add_(v,alpha=1-a)
            if i%int(os.environ.get("PR","50"))==0: print(f'ep {ep} {i}/{spe} loss {L/(i+1):.2f} {(time.time()-t0)/(i+1)/B:.3f} s/img',flush=True)
        torch.save(dict(m=m.state_dict(),e=ema.state_dict(),o=opt.state_dict(),ep=ep+1,step=step),P)
        torch.save(dict(model=ema.state_dict()),f'{out}/ep{ep+1}.pth');last=time.time()-t0;print(f'== epoch {ep+1} done {last/60:.1f} min',flush=True)
        if time.time()-T0+last*1.05>BUDGET*60: print('budget reached');break

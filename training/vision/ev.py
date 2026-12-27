"""Precision figures. ev.py LIST.json MODEL.pth SIZE val|test|test_oi [CLASSES]"""
import sys,json,io,contextlib,os
import torch,numpy as np
from PIL import Image
D=os.environ['DFINE_DIR'];sys.path.insert(0,D+'/src')
from src.core import YAMLConfig
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
def load(p,K,S):
    cfg=YAMLConfig(D+'/src/configs/dfine/dfine_hgnetv2_n_coco.yml',resume='x',eval_spatial_size=[S,S],num_classes=K,remap_mscoco_category=False);cfg.yaml_cfg['HGNetv2']['pretrained']=False
    c=torch.load(p,map_location='cpu',weights_only=False);sd=c['ema']['module'] if 'ema' in c else c['model']
    cfg.model.load_state_dict({k:v for k,v in sd.items() if 'anchors' not in k and 'valid_mask' not in k},strict=False)
    class M(torch.nn.Module):
        def __init__(s): super().__init__();s.m=cfg.model.deploy();s.p=cfg.postprocessor.deploy()
        def forward(s,x,z): return s.p(s.m(x),z)
    return M().eval()
def predict(m,recs,S,B=8):
    out=[]
    with torch.no_grad():
        for i in range(0,len(recs),B):
            q=recs[i:i+B];x=torch.stack([torch.from_numpy(np.asarray(Image.open(r['file']).convert('RGB').resize((S,S),2)).copy()).permute(2,0,1).float()/255 for r in q])
            l,b,s=m(x,torch.tensor([[r['w'],r['h']] for r in q]))
            out+=[(l[j].numpy(),b[j].numpy(),s[j].numpy()) for j in range(len(q))]
    return out
def coco(recs,pred,names):
    g=dict(images=[dict(id=i,width=r['w'],height=r['h']) for i,r in enumerate(recs)],categories=[dict(id=i,name=n) for i,n in enumerate(names)],annotations=[])
    for i,r in enumerate(recs):
        for c,b in r['ann']: g['annotations'].append(dict(id=len(g['annotations'])+1,image_id=i,category_id=c,bbox=b,area=b[2]*b[3],iscrowd=0))
    dt=[dict(image_id=i,category_id=int(c),bbox=[float(b[0]),float(b[1]),float(b[2]-b[0]),float(b[3]-b[1])],score=float(s)) for i,(L,Bx,Sc) in enumerate(pred) for c,b,s in zip(L,Bx,Sc) if s>.01 and c<len(names)]
    with contextlib.redirect_stdout(io.StringIO()):
        G=COCO();G.dataset=g;G.createIndex();E=COCOeval(G,G.loadRes(dt),'bbox');E.evaluate();E.accumulate();E.summarize()
    P=E.eval['precision'];ap=lambda c,t=slice(None):(lambda v:float(v[v>-1].mean()) if (v>-1).any() else float('nan'))(P[t,:,c,0,2])
    return E.stats,ap
if __name__=='__main__':
    data,ck,S,split=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4];d=json.load(open(data));K=int(sys.argv[5]) if len(sys.argv)>5 else len(d['names'])
    r=d[split];p=predict(load(ck,K,S),r,S);import pickle;pickle.dump(p,open(f'/tmp/p_{os.path.basename(os.path.dirname(ck)) or "x"}_{os.path.basename(ck)}_{split}_{S}.pkl','wb'))
    st,ap=coco(r,p,d['names']);N=d['names']
    old=[ap(c) for c in range(80)];print(f'{ck} {split} S{S}: 80 old mAP {np.nanmean(old):.3f} AP50 {np.nanmean([ap(c,0) for c in range(80)]):.3f} |',' '.join(f'{n} {ap(N.index(n)):.2f}/{ap(N.index(n),0):.2f}' for n in ['key','wallet','glasses','cell phone','scissors','remote','book','cup','bottle']))

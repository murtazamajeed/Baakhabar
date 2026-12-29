"""Mixes two trained models: 70% round 6 pass 5, 30% round 5 pass 7. Run in the work folder."""
import torch
L=lambda p:torch.load(p,map_location='cpu',weights_only=False)['model']
a,b=L('r5/ep7.pth'),L('r6/ep5.pth');w=.7
torch.save(dict(model={k:(1-w)*a[k]+w*v if v.dtype.is_floating_point else v for k,v in b.items()}),'r6/avg70.pth')

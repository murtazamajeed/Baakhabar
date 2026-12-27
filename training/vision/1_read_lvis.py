"""Read keys, wallets and glasses from the LVIS files. Run in the folder ann/."""
import ijson,pickle,collections
W={'key':'key','wallet':'wallet','billfold':'wallet','spectacles':'glasses','sunglasses':'glasses','goggles':'g?'}
im={};ann=collections.defaultdict(list)
for s in('val','train'):
    f=f'lvis_v1_{s}.json';cid={}
    for c in ijson.items(open(f,'rb'),'categories.item'):
        if c['name'] in W: cid[c['id']]=W[c['name']]; print(c['name'],c['synonyms'],c['image_count']) if s=='val' else 0
    for i in ijson.items(open(f,'rb'),'images.item',use_float=True):
        im[i['id']]=dict(split=s,file=i['coco_url'].split('/',3)[3],w=i['width'],h=i['height'],neg=[cid[c] for c in i['neg_category_ids'] if c in cid],ne=[cid[c] for c in i['not_exhaustive_category_ids'] if c in cid])
    # stream only needed annotation fields
    iid=cat=None;bb=[]
    for p,e,v in ijson.parse(open(f,'rb'),use_float=True):
        if p=='annotations.item.image_id': iid=v
        elif p=='annotations.item.category_id': cat=v
        elif p=='annotations.item.bbox.item': bb.append(v)
        elif p=='annotations.item' and e=='end_map':
            if cat in cid: ann[iid].append((cid[cat],bb))
            bb=[]
pickle.dump((im,dict(ann)),open('lvis.pkl','wb'))
for n in('key','wallet','glasses'):
    print(n,{s:sum(any(a[0]==n for a in v) and im[k]['split']==s for k,v in ann.items()) for s in('train','val')},'boxes',sum(a[0]==n for v in ann.values() for a in v))

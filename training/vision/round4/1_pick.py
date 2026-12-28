"""Choose Open Images pictures for each name. Run in v2/. Writes sel.json."""
import csv,random,collections,subprocess,json,sys
NEW={ # our name: Open Images names
'chicken':'Chicken','duck':'Duck','goose':'Goose','swan':'Swan','eagle':'Eagle','owl':'Owl','parrot':'Parrot','sparrow':'Sparrow','penguin':'Penguin',
'goat':'Goat','camel':'Camel','monkey':'Monkey','lion':'Lion','tiger':'Tiger','rabbit':'Rabbit','squirrel':'Squirrel','lizard':'Lizard','snake':'Snake','fish':'Fish|Goldfish','butterfly':'Butterfly','bee':'Bee','spider':'Spider',
'tree':'Tree|Palm tree','flower':'Flower|Rose|Common sunflower|Lily','house':'House','street light':'Street light','flag':'Flag','helicopter':'Helicopter',
'door':'Door','window':'Window','stairs':'Stairs','lamp':'Lamp','mirror':'Mirror','pillow':'Pillow','curtain':'Curtain','shelf':'Shelf|Bookcase','cupboard':'Cupboard|Wardrobe|Closet|Cabinetry|Chest of drawers','candle':'Candle','box':'Box','plate':'Plate|Platter','kettle':'Kettle','jug':'Jug|Pitcher (Container)','frying pan':'Frying pan|Wok','washing machine':'Washing machine','fan':'Mechanical fan|Ceiling fan','light bulb':'Light bulb','picture frame':'Picture frame','bin':'Waste container','ladder':'Ladder','tap':'Tap',
'shoe':'Footwear|Boot|Sandal|High heels','hat':'Hat|Sun hat|Fedora|Cowboy hat|Sombrero','watch':'Watch','pen':'Pen','headphones':'Headphones','camera':'Camera','coin':'Coin','tablet':'Tablet computer','printer':'Printer','guitar':'Guitar','drum':'Drum','piano':'Piano'}
OLD={'cell phone':'Mobile phone','remote':'Remote control','scissors':'Scissors','toothbrush':'Toothbrush','book':'Book','cup':'Mug|Coffee cup','laptop':'Laptop','handbag':'Handbag','clock':'Clock|Wall clock|Alarm clock|Digital clock','glasses':'Glasses|Sunglasses','bottle':'Bottle','umbrella':'Umbrella','knife':'Knife|Kitchen knife','spoon':'Spoon','fork':'Fork',
'person':'Person|Man|Woman|Boy|Girl','bird':'Bird','cat':'Cat','dog':'Dog','horse':'Horse','cow':'Cattle|Bull','sheep':'Sheep','car':'Car|Taxi|Van','truck':'Truck','bus':'Bus','bicycle':'Bicycle','motorcycle':'Motorcycle','boat':'Boat','train':'Train','chair':'Chair','couch':'Couch|Studio couch|Loveseat|Sofa bed','bed':'Bed','tv':'Television','keyboard':'Computer keyboard','mouse':'Computer mouse','vase':'Vase','potted plant':'Houseplant','wine glass':'Wine glass','bowl':'Bowl|Mixing bowl','sink':'Sink','toilet':'Toilet','refrigerator':'Refrigerator','oven':'Oven','microwave':'Microwave oven','backpack':'Backpack','suitcase':'Suitcase','tie':'Tie','teddy bear':'Teddy bear','banana':'Banana','apple':'Apple','orange':'Orange (fruit)','elephant':'Elephant','bear':'Bear|Brown bear|Polar bear','zebra':'Zebra','giraffe':'Giraffe','bench':'Bench','traffic light':'Traffic light','airplane':'Airplane|Fixed-wing aircraft','sports ball':'Ball (Object)|Football|Tennis ball|Volleyball (Ball)','dining table':'Kitchen & dining room table|Table'}
c={}
for l in open('cls.csv'):
    a,b=l.rstrip('\r\n').split(',',1);c[b.strip('"')]=a
M={}
for D in(NEW,OLD):
    for k,v in D.items():
        for n in v.split('|'):
            if n not in c: print('no class',n);continue
            M[c[n]]=k
want={**{k:(130,10,25) for k in NEW},'cell phone':(260,15,30),'remote':(170,8,20),'scissors':(220,8,20),'toothbrush':(90,6,15),'book':(80,8,25),'cup':(90,8,25),'laptop':(40,4,15),'handbag':(80,8,20),'clock':(60,6,20),'glasses':(130,8,25),'bottle':(60,8,25),'umbrella':(20,4,10),'knife':(80,6,20),'spoon':(60,5,15)}
random.seed(11);G='https://storage.googleapis.com/openimages'
out={}
for si,(s,u) in enumerate((('train','v6/oidv6-train-annotations-bbox.csv'),('validation','v5/validation-annotations-bbox.csv'),('test','v5/test-annotations-bbox.csv'))):
    ok=collections.defaultdict(set);bad=set();B=collections.defaultdict(list)
    keep=set(M)
    p=subprocess.Popen(['curl','-s',f'{G}/{u}'],stdout=subprocess.PIPE,text=True);h=p.stdout.readline().strip().split(',');ix={n:h.index(n) for n in('ImageID','LabelName','XMin','XMax','YMin','YMax','IsGroupOf','IsDepiction','IsInside')}
    # pass 1: candidates only
    for l in p.stdout:
        r=l.rstrip().split(',')
        m=M.get(r[ix['LabelName']])
        if m is None or m not in want: continue
        i=r[ix['ImageID']];a=(float(r[ix['XMax']])-float(r[ix['XMin']]))*(float(r[ix['YMax']])-float(r[ix['YMin']]))
        if r[ix['IsGroupOf']]=='1' or r[ix['IsDepiction']]=='1' or r[ix['IsInside']]=='1': bad.add((i,m))
        elif a>(.05 if m in('shoe','watch','pen','glasses','street light','key','tap','light bulb','window','spoon','fork','hat') else .1): ok[m].add(i)
    used=set();sel={}
    for m in sorted(want,key=lambda m:len(ok[m])):
        q=sorted(i for i in ok[m] if (i,m) not in bad and i not in used);random.shuffle(q);q=q[:want[m][si]];sel[m]=q;used|=set(q)
    print(s,len(used),{m:len(q) for m,q in sel.items() if len(q)<want[m][si]},flush=True)
    out[s]=sel
json.dump(dict(sel=out,M=M,new=list(NEW)),open('sel.json','w'))

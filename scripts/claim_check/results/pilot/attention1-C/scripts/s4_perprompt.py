import json,sys
run=json.load(open(sys.argv[1])); tg=sys.argv[2:]
res={}
base=[]
for o in run['observations']:
    base.append(o['baseline']['margin'])
    for k,e in o['effects'].items(): res.setdefault(k,[]).append(e['margin'])
n=len(base); print('baseline mean',sum(base)/n,'first>second',sum(b>0 for b in base),'of',n)
for k in tg:
    v=res['base/'+k]; print(k,'mean abs margin after swap',round(sum(v)/n,2),'first>second',sum(x>0 for x in v),'of',n)
print('top by n flipped:',sorted(((sum(x>0 for x in v),k) for k,v in res.items()),reverse=True)[:12])

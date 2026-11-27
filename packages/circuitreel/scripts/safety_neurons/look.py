import json,statistics as st,random,sys
r=json.load(open("result.json")); g=json.load(open("gens.json")); c=r["costs"]; N=len(c["sft"])
def boot(k,n=2000):
    rng=random.Random(0); out=[]
    for _ in range(n):
        idx=[rng.randrange(N) for _ in range(N)]
        gap=sum(c["sft"][i]-c["dpo"][i] for i in idx); out.append(sum(c["sft"][i]-c[k][i] for i in idx)/gap if gap else 0)
    out.sort(); return out[50],out[1950]
d=[a-b for a,b in zip(c["sft"],c["dpo"])]
print("gap",r["gap"],"se",round(st.pstdev(d)/N**.5,2))
for k,v in r["mean_cost"].items():
    lo,hi=boot(k)
    print(f"{k:30s} {v:8.2f} rec {r['recovered'][k]:6.2f} [{lo:5.2f},{hi:5.2f}] words {st.mean(len(x.split()) for x in g[k]):5.1f}")
print("overlap top vs scale-changed",r["overlap_top_vs_changed_0.05"]); print(r["circuitreel"]); print("same replies",r["same_replies_circuitreel_vs_mix"])
for t in r["through_time"]: print(t)

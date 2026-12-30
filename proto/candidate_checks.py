"""Quick checks on stored data for experiment-candidates-55.md: no training, one processor core, about a minute in all.

    ../.venv/bin/python candidate_checks.py [diversity removed near share ceiling stack blend]
"""
import collections
import glob
import json
import os
import re
import sys
from math import comb

import numpy as np

import champion as c

HERE = os.path.dirname(os.path.abspath(__file__))
C = HERE + "/cache/"
F = list(c.FAMS)


def diversity():
    """Do the Diversity texts state their own answer?"""
    print("== Diversity: label = no negated verdict sentence")
    for f in sorted(glob.glob(C+"mteb_texts/**/*iversity*.json",recursive=True)):
      n=os.path.basename(f)[:-5]; t=json.load(open(f))
      z=next((p for p in [q for q in glob.glob(C+"mteb*/**/"+n+".npz",recursive=True) if "ytr" in np.load(q)]),None)
      if not z: print(n,"no arrays"); continue
      z=np.load(z); T=t["tr"]+t["te"]; y=np.r_[z["ytr"],z["yte"]]
      two=np.array([bool(re.search(r"[Pp]arties are (not )?diverse",s)) and bool(re.search(r"mount-in-controversy was (not )?met",s)) for s in T])
      rule=np.array([not re.search(r"are not diverse|was not met",s) for s in T]).astype(int)
      print(n,len(T),"rows; both verdicts present %.3f; rule accuracy %.4f; majority %.3f"%(two.mean(),(rule==y).mean(),max(y.mean(),1-y.mean())))


def removed():
    """Test rows that the loader drops because their class has no training row."""
    print("== rows removed because the class is missing from the three quarters of the training half that define the classes (split 0) / from the whole training half")
    seen=set(); tot=[]
    for f in sorted(glob.glob(C+"mteb*/**/*.npz",recursive=True)):
      n=os.path.basename(f)
      if n in seen: continue
      try: z=np.load(f); a,b=z["ytr"],z["yte"]
      except Exception: continue
      seen.add(n); q=set(a[np.random.default_rng(31_000).permutation(len(a))[len(a)//4:]]); w=set(a)  # the split of ideas_x.texts and sslr
      d1=np.mean([v not in q for v in b]); d2=np.mean([v not in w for v in b])
      if d1>0: tot.append((d1,d2,len(b),len(set(np.r_[a,b])),f[len(C):]))
    print(len(seen),"tasks,",len(tot),"with removed rows"); 
    for t in sorted(tot,reverse=True)[:14]: print("%.3f %.3f n=%d K=%d %s"%t)
    print("tasks losing 5 or more rows:",sum(t[0]*t[2]>=4.5 for t in tot))


def near():
    """Near-copies of test rows among the training rows of the same task."""
    print("== near-copies across the split: share of test rows with a training row sharing >=50% of its 5-word sequences")
    import collections
    def sh(s): w=re.findall(r"\w+",s.lower()); return {tuple(w[i:i+5]) for i in range(len(w)-4)}
    res=[]
    for f in sorted(glob.glob(C+"mteb_texts/**/*.json",recursive=True)):
      t=json.load(open(f))
      if not isinstance(t,dict) or "tr" not in t: continue
      ix=collections.defaultdict(set); 
      for i,s in enumerate(t["tr"]):
        for g in sh(s[:20000]): ix[g].add(i)
      h=[]
      for s in t["te"]:
        g=sh(s[:20000]); c=collections.Counter(i for x in g for i in ix.get(x,()))
        h.append(max(c.values())/len(g) if g and c else 0)
      h=np.array(h); res.append(((h>=.5).mean(),(h>=.2).mean(),len(h),f[len(C):]))
    print(len(res),"tasks; with over 10%% near-copies: %d"%sum(r[0]>.1 for r in res))
    for r in sorted(res,reverse=True)[:22]: print("%.3f %.3f n=%d %s"%r)


def share():
    """Texts that the other pools share with the 100 development tasks."""
    import hashlib
    print("== tasks sharing texts across pools")
    norm=lambda s:hashlib.md5(re.sub(r"\W+"," ",s.lower()).strip().encode()).digest()
    T={}
    for f in glob.glob(C+"mteb_texts/*.json"):
      t=json.load(open(f))
      if "tr" in t: T[os.path.basename(f)[:-5]]=(set(map(norm,t["tr"])),set(map(norm,t["te"])))
    dev=set((c.HERE/"cache/mteb/tasks.txt").read_text().split())
    D=collections.defaultdict(set)
    for n in dev&set(T):
      for h in T[n][0]|T[n][1]: D[h].add(n)
    rows=[]
    for n,(a,b) in T.items():
      if n in dev: continue
      u=a|b; k=collections.Counter(m for h in u for m in D.get(h,())); s=np.mean([h in D for h in u]); rows.append((s,n,k.most_common(1)))
    print(len(dev&set(T)),"dev tasks with texts,",len(rows),"others; sharing over 10%%: %d, over 2%%: %d"%(sum(r[0]>.1 for r in rows),sum(r[0]>.02 for r in rows)))
    for r in sorted(rows,key=lambda r:-r[0])[:26]: print("%.3f %s %s"%r)


def ceiling():
    """How much could any other weighting of the seven stored families gain?"""
    R={}; pairs=[]
    for f in sorted(glob.glob(str(c.OUT)+"/loo/**/*.npz",recursive=True)):
      z=np.load(f)
      if int(z["K"])<2 or any("P_"+n not in z for n in F): continue
      y=z["y_test"].astype(int); y=y.argmax(1) if y.ndim>1 else y
      P=np.stack([np.clip(z["P_"+n][np.arange(len(y)),y],1e-12,1) for n in F],1)
      if P.shape[0]!=len(y): continue
      e=np.array([np.logaddexp.reduce(z["ll_"+n])-np.log(len(z["ll_"+n])) for n in F]); N=int(z["N"])
      sm=lambda v:(lambda u:u/u.sum())(np.exp(v-v.max())); b=lambda w:-np.log2(P@w).mean()
      w=np.ones(len(F))/len(F)
      for _ in range(3000): w=(P*w/(P@w)[:,None]).mean(0)           # EM: the best fixed mixture, seen with the test labels
      L=-np.log2(P).mean(0); W=sm(e)
      g="fresh" if "FR_" in f else "multilingual" if "/ml_" in f or "ML" in f.split("/")[-1][:2] else ("dev split "+f[-5] if "/loo/bge/" in f and "nl_" not in f else "other")
      R.setdefault(g,[]).append([b(W),L[-1],b(np.ones(len(F))/len(F)),b(sm(e/10)),L.min(),b(w),W.max()>.99])
      for i in range(len(F)):
        for j in range(len(F)):
          if e[i]-e[j]>0: pairs.append((e[i]-e[j],L[i]<L[j],(L[j]-L[i])*N*np.log(2)))
    print("%-14s %4s %8s %8s %8s %8s %8s %8s %s"%("pool","n","weighted","single","equal","temper10","bestfam*","bestmix*","top weight>0.99"))
    for g,r in R.items(): m=np.mean(r,0); print("%-14s %4d "%(g,len(r))+" ".join("%8.4f"%v for v in m[:6])+" %.2f"%m[6])
    q=np.array(pairs)
    print("evidence lead in nats -> how often the favoured family is better on the test rows")
    for a,b in [(0,1),(1,3),(3,10),(10,30),(30,100),(100,1e9)]:
      s=q[(q[:,0]>=a)&(q[:,0]<b)]; print("%4g-%-6g pairs %4d  better %.3f  promised >= %.4f"%(a,b,len(s),s[:,1].mean(),1/(1+np.exp(-a))))


def stack():
    """Stacking weights learnt with test labels on half of each task."""
    print("== stacking weights learnt on half of each task's test rows, scored on the other half")
    R=collections.defaultdict(list)
    for f in sorted(glob.glob(str(c.OUT)+"/loo/**/*.npz",recursive=True)):
      z=np.load(f)
      if int(z["K"])<2 or any("P_"+n not in z for n in F): continue
      y=z["y_test"].astype(int)
      if y.ndim>1: continue
      P=np.stack([np.clip(z["P_"+n][np.arange(len(y)),y],1e-12,1) for n in F],1)
      e=np.array([np.logaddexp.reduce(z["ll_"+n])-np.log(len(z["ll_"+n])) for n in F]); W=np.exp(e-e.max()); W/=W.sum()
      h=np.random.default_rng(1).permutation(len(y))%2; s=0
      for a in (0,1):
        Q=P[h==a]; w=np.ones(7)/7
        for _ in range(1000): w=(Q*w/(Q@w)[:,None]).mean(0)*.98+.02/7
        s+=-np.log2(P[h!=a]@w).sum()
      g=os.path.relpath(f,str(c.OUT)+"/loo").split("/")[0]+("_FR" if "FR_" in f else "")+f[-7:-4]
      R[g].append((s/len(y),-np.log2(P@W).mean(),-np.log2(P[:,-1]).mean()))
    for g,r in R.items(): r=np.array(r); d=r[:,0]-r[:,2]; print("%-14s n=%3d stacked %.4f weighted %.4f single %.4f; stacked-single %+.4f +- %.4f"%(g,len(r),*r.mean(0),d.mean(),d.std(ddof=1)/len(d)**.5 if len(d)>1 else 0))


def blend():
    """Stored answers of the local language model (runs 335 and 336) times the fused model."""
    fam=lambda n: next((k for k in ("CUAD","ContractNLI","OPP115","LearnedHands","Wikipedia","SCD","Diversity","MAUD","Toxic","Emotion","SDS") if n.startswith(k)),n)
    WS=np.linspace(0,1,21); ls=lambda L:L-np.logaddexp.reduce(L,1,keepdims=True)
    for ex in ("335","336"):
      D=[];rng=np.random.default_rng(3)
      for f in sorted(glob.glob(f"{HERE}/results/xp/{ex}/bge__*.npz")):
        n=os.path.basename(f)[5:-4]; q=c.OUT/"loo"/"bge"/f"{n}_s0.npz"
        if not q.exists(): continue
        z=np.load(q); a=np.load(f); m=len(a["P"])
        if "P_lexlr" not in z or a["P"].shape[1]!=int(z["K"]): continue
        y=z["y_test"][:m].astype(int); P=a["P"]; 
        ch=np.log(np.clip(z["P_j_me5l_m3_tap"][:m],1e-12,1)); lm=np.log(np.clip(P,1e-4,1)); lm=ls(lm/float(a["T"]))
        pred=ch.argmax(1); sh=lm.copy()
        for k in set(pred): i=np.where(pred==k)[0]; sh[i]=lm[rng.permutation(i)]
        lx=np.log(np.clip(z["P_lexlr"][:m],1e-12,1)); r=np.arange(m)
        D.append((n,[np.array([-(ls(ch+w*o)[r,y]).mean()/np.log(2) for w in WS]) for o in (lm,lx,sh)],(P.argmax(1)==y).mean()))
      for keep,nm in ((lambda n:True,"all"),(lambda n:not n.startswith("Div"),"without Diversity")):
        E=[d for d in D if keep(d[0])]
        for j,o in enumerate(("language model","words (lexlr)","shuffled answers")):
          A=np.array([d[1][j] for d in E]); g=np.array([fam(d[0]) for d in E]); x=[];wb=[]
          for i in range(len(E)): b=A[g!=g[i]].mean(0).argmin(); x.append(A[i,b]-A[i,0]); wb.append(WS[b])
          x=np.array(x); print(ex,nm,len(x),"%-17s base %.4f change %+.4f +- %.4f better %d worse %d weight %.2f"%(o,A[:,0].mean(),x.mean(),x.std(ddof=1)/len(x)**.5,(x<0).sum(),(x>0).sum(),np.median(wb)))
    print("== 336 by family: change at the weight learnt on the other families, and the accuracy of the language model")
    from math import comb
    E=D; A=np.array([d[1][0] for d in E]); g=np.array([fam(d[0]) for d in E])
    x=np.array([A[i,A[g!=g[i]].mean(0).argmin()]-A[i,0] for i in range(len(E))])
    F=[x[g==k].mean() for k in sorted(set(g))]
    for k in sorted(set(g)): print("%-45s n=%2d %+.4f  model accuracy %.2f"%(k[:45],(g==k).sum(),x[g==k].mean(),np.mean([d[2] for d,h in zip(E,g) if h==k])))
    F=np.array(F); u=(F<0).sum(); n=len(F); print("families %d, better %d, mean of family means %+.4f +- %.4f"%(n,u,F.mean(),F.std(ddof=1)/n**.5))
    b=(x<0).sum(); m=len(x); print("sign test p = %.1e"%(2*sum(comb(m,k) for k in range(b,m+1))/2**m))
    print("mean curve over weight:"," ".join("%.2f:%+.4f"%(w,v) for w,v in zip(WS[::2],(A-A[:,:1]).mean(0)[::2])))


if __name__ == "__main__":
    for name in sys.argv[1:] or ["diversity", "removed", "near", "share", "ceiling", "stack", "blend"]:
        {f.__name__: f for f in (diversity, removed, near, share, ceiling, stack, blend)}[name]()

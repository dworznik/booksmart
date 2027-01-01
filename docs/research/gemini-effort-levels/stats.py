import json,glob,collections
P_IN,P_OUT=1.5,7.5
for stage in ("extraction","summaries"):
  for eff in sorted({f.split("/")[2] for f in glob.glob(f"out/{stage}/*/*.json")}):
    for doc in ("origin","NIST","all"):
        rs=[json.load(open(f)) for f in sorted(glob.glob(f"out/{stage}/{eff}/*.json"))]
        rs=[r for r in rs if doc=="all" or r["doc"].startswith(doc)]
        i=o=th=0; secs=0; errs=0; mx=0
        for r in rs:
            for a in r["attempts"]:
                u=a["usage"]; i+=u["prompt_tokens"]; o+=u["completion_tokens"]; t=u["total_tokens"]-u["prompt_tokens"]-u["completion_tokens"]; th+=t; secs+=a["secs"]; errs+= "error" in a; mx=max(mx,t+u["completion_tokens"])
        line=f"{stage:10} {eff:7} {doc:6} n={len(rs)} in={i} out={o} think={th} cost=${(i*P_IN+(o+th)*P_OUT)/1e6:.2f} secs={secs:.0f} maxout={mx} errs={errs}"
        if stage=="extraction":
            objs=[x for r in rs for x in r.get("objects",[])]
            q=[s for x in objs for s in x["spans"]]
            loc=sum(any(not isinstance(s,str) for s in x["spans"]) for x in objs)
            ty=collections.Counter(x["type"] for x in objs)
            line+=f" objs={len(objs)} located={loc} quotes={len(q)} nf={q.count('not found')} amb={q.count('ambiguous')} meanlen={sum(len(x['content']) for x in objs)/max(1,len(objs)):.0f} minconf={min([x['confidence'] for x in objs] or [0])} dropped={sum(len(r.get('dropped',[])) for r in rs)} noobj={sum('objects' not in r for r in rs)}\n      {dict(ty.most_common())}"
        else:
            line+=f" meanlen={sum(len(r.get('summary') or '') for r in rs)/max(1,len(rs)):.0f} nosum={sum('summary' not in r for r in rs)}"
        print(line)

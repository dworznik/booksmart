import json,glob,os,random,re
from concurrent.futures import ThreadPoolExecutor
import openai
cl=openai.OpenAI(api_key=os.environ["GEMINI_API_KEY"],base_url="https://generativelanguage.googleapis.com/v1beta/openai/",max_retries=4,timeout=300)
SYS=("You check knowledge objects extracted from a book against the quotes they rest on. For each item you get the object's content and the quotes (the book's own words). "
"Judge from the quotes alone, not from what you know. Verdict 'supported' only if the quotes state or directly entail everything the content claims; 'partly' if some claim in the content goes beyond the quotes; "
"'unsupported' if the quotes do not carry the content's main claim. Respond with a JSON array only, one element per item in order: {\"id\": <id>, \"verdict\": \"supported\"|\"partly\"|\"unsupported\", \"missing\": <short note or null>}.")
items=[]
for f in sorted(glob.glob("out/extraction/*/*.json")):
    r=json.load(open(f))
    for k,o in enumerate(r.get("objects",[])):
        located=[q for q,s in zip(o["quotes"],o["spans"]) if not isinstance(s,str)]
        if located: items.append(dict(key=f"{r['effort']}/{r['unit']}/{k}",content=o["content"],quotes=located))
random.Random(7).shuffle(items)
batches=[items[i:i+10] for i in range(0,len(items),10)]
def run(bi):
    p=f"out/judge/{bi:03d}.json"
    if os.path.exists(p): return
    b=batches[bi]
    prompt="\n\n".join(f"Item {j}\nContent: {x['content']}\nQuotes:\n"+"\n".join("- "+q for q in x["quotes"]) for j,x in enumerate(b))
    r=cl.chat.completions.create(model="gemini-4-neon",max_completion_tokens=16000,messages=[{"role":"system","content":SYS},{"role":"user","content":prompt}])
    t=r.choices[0].message.content or ""
    t=re.sub(r"^```\w*\n|\n```$","",t.strip())
    try: v=json.loads(t)
    except Exception as e: print(bi,"bad",e); return
    if len(v)!=len(b): print(bi,"len"); return
    json.dump([dict(key=x["key"],verdict=y["verdict"],missing=y.get("missing")) for x,y in zip(b,v)],open(p,"w"))
os.makedirs("out/judge",exist_ok=True)
with ThreadPoolExecutor(12) as ex: list(ex.map(run,range(len(batches))))
import collections
c=collections.defaultdict(collections.Counter)
for f in glob.glob("out/judge/*.json"):
    for x in json.load(open(f)): c[x["key"].split("/")[0]][x["verdict"]]+=1
for e,v in sorted(c.items()): n=sum(v.values()); print(e,n,{k:f"{x/n:.0%}" for k,x in v.items()})

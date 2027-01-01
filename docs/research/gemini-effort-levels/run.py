import json,os,sys,time,types
from concurrent.futures import ThreadPoolExecutor
import openai
from booksmart_core.llm import GEMINI_BASE_URL, strip_fences
from booksmart_core.extraction import EXTRACTION_SYSTEM_PROMPT, EXTRACTION_PROMPT_VERSION, build_extraction_prompt, parse_extraction_response
from booksmart_core.summaries import SUMMARY_SYSTEM_PROMPT, build_summary_prompt, parse_summary_response
from booksmart_core.evidence import locate_quote, LocatedSpan
stage=sys.argv[1]; efforts=sys.argv[2].split(",")
MODEL="gemini-helium"
cl=openai.OpenAI(api_key=os.environ["GEMINI_API_KEY"],base_url=GEMINI_BASE_URL,max_retries=4,timeout=300)
raw=json.load(open("chapters.json"))
units=[]
for x in raw:
    if x["doc"]=="origin" and 3<=x["pos"]<=17: units.append(x)
nist=[x for x in raw if x["doc"].startswith("NIST")][4]
cuts=[0,27831,47533,74782,len(nist["body"])]
for i in range(4):
    units.append(dict(nist,pos=i,title=f"Part {i+1}",sections=[],body=nist["body"][cuts[i]:cuts[i+1]]))
def ns(u):
    book=types.SimpleNamespace(title=u["book"],author=u["author"])
    ch=types.SimpleNamespace(position=u["pos"],title=u["title"],sections=[types.SimpleNamespace(title=t) for t in u["sections"]])
    return book,ch
def call(job):
    ui,eff=job; u=units[ui]; book,ch=ns(u)
    path=f"out/{stage}/{eff}/{ui:02d}.json"
    if os.path.exists(path): return
    if stage=="extraction": sysm,prompt=EXTRACTION_SYSTEM_PROMPT,build_extraction_prompt(book,ch,u["body"])
    else: sysm,prompt=SUMMARY_SYSTEM_PROMPT,build_summary_prompt(book,ch,u["body"])
    rec=dict(unit=ui,doc=u["doc"],title=u["title"],effort=eff,model=MODEL,stage=stage,prompt_version=EXTRACTION_PROMPT_VERSION if stage=="extraction" else None,attempts=[])
    for attempt in range(2):
        t=time.time()
        r=cl.chat.completions.create(model=MODEL,max_completion_tokens=32000,messages=[{"role":"system","content":sysm},{"role":"user","content":prompt}],extra_body=None if eff=="unset" else {"reasoning_effort":eff.split("-")[0]})
        text=r.choices[0].message.content if r.choices else None
        a=dict(secs=round(time.time()-t,2),usage=r.usage.model_dump() if r.usage else None,finish=r.choices[0].finish_reason if r.choices else None,text=text)
        rec["attempts"].append(a)
        try:
            if text is None: raise ValueError("empty")
            if stage=="extraction":
                objs,dropped=parse_extraction_response(text)
                rec["dropped"]=dropped; rec["objects"]=[]
                for o in objs:
                    spans=[]
                    for q in o.quotes:
                        s=locate_quote(u["body"],q)
                        spans.append([s.start_char,s.end_char] if isinstance(s,LocatedSpan) else s.value)
                    rec["objects"].append(dict(type=o.type,title=o.title,content=o.content,summary=o.summary,confidence=o.confidence,quotes=list(o.quotes),spans=spans))
            else:
                s,_=parse_summary_response(text,len(u["sections"])); rec["summary"]=s
            break
        except Exception as e:
            a["error"]=f"{type(e).__name__}: {e}"[:300]
    os.makedirs(os.path.dirname(path),exist_ok=True)
    json.dump(rec,open(path,"w"))
    print(stage,eff,ui,a["secs"],a.get("error"),flush=True)
jobs=[(i,e) for e in efforts for i in range(len(units))]
if len(sys.argv)>3: jobs=[j for j in jobs if j[0] in (0,16)]
with ThreadPoolExecutor(10) as ex: list(ex.map(call,jobs))

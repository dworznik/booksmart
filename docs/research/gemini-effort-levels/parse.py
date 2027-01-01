import json
from pathlib import Path
from booksmart_core.parsing.router import build_default_router
from booksmart_core.structure import detect_structure
from booksmart_core.extraction import _chapter_bounds
out=[]
for n,fmt,title,author in (("origin.epub","epub","On the Origin of Species","Charles Darwin"),("NIST.SP.800-204.pdf","pdf","Security Strategies for Microservices-based Application Systems","Ramaswamy Chandramouli")):
    p=Path("/tmp/src")/n
    md=build_default_router().extract(p,fmt,lambda s:None).markdown
    ch=detect_structure(md)
    for i,c in enumerate(ch):
        s,e=_chapter_bounds(md,c.line,ch[i+1].line if i+1<len(ch) else None)
        out.append(dict(doc=p.stem,book=title,author=author,pos=i,title=c.title,sections=[x.title for x in c.sections],body=md[s:e]))
        print(p.stem,i,c.kind,repr(c.title)[:60],e-s,len(c.sections))
json.dump(out,open("/home/user/eff/chapters.json","w"))

"""Run the booksmart CLI with every Gemini call recorded (harness only, not product code)."""
import json, logging, os, sys, time
OUT = os.environ["INGEST_LOG_DIR"]
logging.basicConfig(filename=f"{OUT}/http.log", level=logging.INFO,
                    format="%(asctime)s %(name)s %(levelname)s %(message)s")
logging.getLogger("openai").setLevel(logging.DEBUG if os.environ.get("OPENAI_DEBUG") else logging.INFO)
import openai
from openai.resources.chat.completions import Completions
from openai.resources.embeddings import Embeddings

def rec(**kw):
    with open(f"{OUT}/calls.jsonl", "a") as f:
        f.write(json.dumps(kw) + "\n")

def wrap(cls, kind):
    orig = cls.create
    def create(self, *a, **kw):
        t = time.time(); err = None; r = None
        try:
            r = orig(self, *a, **kw); return r
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:500]}"; raise
        finally:
            d = dict(kind=kind, t=t, secs=round(time.time() - t, 2), model=kw.get("model"), error=err)
            if kind == "chat":
                d["prompt_chars"] = sum(len(m["content"]) for m in kw["messages"])
                d["extra_body"] = kw.get("extra_body"); d["max"] = kw.get("max_completion_tokens")
                if r is not None:
                    u = r.usage
                    d.update(resp_model=r.model, finish=r.choices[0].finish_reason if r.choices else None,
                             out_chars=len(r.choices[0].message.content or "") if r.choices else None,
                             usage=u.model_dump() if u else None)
            else:
                inp = kw["input"]
                d.update(n=len(inp), chars=sum(map(len, inp)), max_chars=max(map(len, inp)))
                if r is not None:
                    d.update(usage=r.usage.model_dump() if r.usage else None, returned=len(r.data),
                             dims=len(r.data[0].embedding))
            rec(**d)
    cls.create = create
wrap(Completions, "chat"); wrap(Embeddings, "embed")
from booksmart_cli.main import app
sys.argv[0] = "booksmart"
app()

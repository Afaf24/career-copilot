import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(errors="replace")

from app import db
from app.adzuna import search_jobs
from app.ollama_client import OLLAMA_MODEL, check_ollama, stream_chat
from app.plan import parse_plan, prepare_plan, reconcile

ap = argparse.ArgumentParser()
ap.add_argument("--role", default="Data Scientist")
ap.add_argument("--skills", default="python,sql")
ap.add_argument("--level", default="student")
ap.add_argument("--generate", action="store_true", help="also run the fine-tuned model (about 1 minute)")
args = ap.parse_args()
skills = [s.strip() for s in args.skills.split(",") if s.strip()]

print("Roles in database:", len(db.list_roles()), "| skills:", len(db.all_skills()))
p = prepare_plan(args.role, skills, args.level)
gap = p["gap"]
print()
print("1) DATABASE:", gap["n_jobs"], "postings for", args.role)
print("   median salary:", gap["salary_median"], "(from", gap["salary_n"], "postings with a salary)")
print("   top skills:", ", ".join(n + " " + str(s) + "%" for n, s in gap["market"][:6]))
print("   matched:", gap["matched"])
print("   missing:", gap["missing"])
print()
print("2) QUERY REWRITING:", p["query"])
print()
print("3) RETRIEVED EVIDENCE (hybrid + rerank), prepared in", p["seconds"], "seconds")
for i, s in enumerate(p["sources"], start=1):
    print("   [" + str(i) + "]", s["title"][:40], "p." + str(s["page"]), "|", s["text"][:90].replace("\n", " "))
print()
jobs = search_jobs(args.role)
print("4) ADZUNA:", "ok" if jobs["ok"] else jobs["error"], "|", jobs["count"], "openings")
for j in jobs["jobs"][:3]:
    print("   -", j["title"], "|", j["company"], "|", j["location"])
print()
print("5) PROMPT SIZE:", len(p["messages"][1]["content"]), "characters")

if args.generate:
    ok, msg = check_ollama()
    print("6) OLLAMA:", OLLAMA_MODEL, "-", msg)
    if ok:
        t0 = time.time()
        text = ""
        for piece in stream_chat(p["messages"]):
            text += piece
            print(piece, end="", flush=True)
        print()
        print("generated in", round(time.time() - t0), "seconds")
        plan = parse_plan(text)
        print("valid plan:", plan is not None)
        if plan:
            fixed, notes = reconcile(plan, gap)
            print("corrections by the database check:", notes or "none")
            print("final matched:", fixed["matched_skills"])
            print("final missing:", [m["skill"] for m in fixed["missing_skills"]])
else:
    print("(add --generate to also run the fine-tuned model)")

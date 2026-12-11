import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(errors="replace")
R = ROOT / "eval" / "results"

runs = json.loads((R / "retrieval_runs.json").read_text(encoding="utf-8"))
names = list(runs.keys())
qs = {}
for line in open(ROOT / "eval" / "questions.jsonl", encoding="utf-8"):
    if line.strip():
        q = json.loads(line)
        qs[q["id"]] = q

print("PAGE HIT per question (1 = the source page was in the top 5)")
for i, n in enumerate(names, start=1):
    print("  C%d = %s" % (i, n))
print()
ids = sorted(set().union(*[set(v.keys()) for v in runs.values()]))
print("id   " + "  ".join("C%d" % i for i in range(1, len(names) + 1)) + "   question")
for qid in ids:
    cells = []
    for n in names:
        rec = runs[n].get(qid, {})
        if "flags" in rec:
            cells.append(" 1" if any(f["page"] for f in rec["flags"]) else " 0")
        else:
            cells.append(" ?")
    print(qid + "  " + "  ".join(cells) + "   " + qs[qid]["question"][:70])

print()
print("PROMPT ANSWERS THAT WERE NOT FULLY CORRECT")
data = json.loads((R / "prompt_answers.json").read_text(encoding="utf-8"))
for p, recs in data.items():
    print()
    print("== prompt:", p)
    for qid in sorted(recs):
        r = recs[qid]
        if r["score"] is None or r["score"] < 1.0:
            print(qid, qs[qid]["type"], "score", r["score"], "refused", r["refused"])
            print("   Q:", qs[qid]["question"][:100])
            print("   gold:", qs[qid]["gold_answer"][:100])
            print("   A:", re.sub(r"\s+", " ", r["answer"])[:170])

import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(errors="replace")

from app import db
from app.llm import generate

try:
    from app.retrieval import is_noise
except ImportError:
    def is_noise(t):
        return t.count("....") > 2 or "table of contents" in t.lower()

OUT = ROOT / "eval" / "questions.jsonl"
OUT.parent.mkdir(exist_ok=True)
rng = random.Random(11)

OOH = [
    ("Data Scientists", "Data Scientist"),
    ("Information Security Analysts", "Information Security Analyst"),
    ("Software Developers", "Software Developer"),
    ("Web Developers", "Web Developer"),
]
SOFT = {"communication", "leadership", "collaboration", "teamwork", "problem solving"}
SYSTEM = "You write evaluation questions for a career-advice assistant. Output ONLY valid JSON."


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


with open(ROOT / "data" / "chunks_recursive.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f if line.strip()]


def usable(c):
    t = c["text"]
    if not 500 <= len(t) <= 1200 or is_noise(t):
        return False
    return sum(ch.isdigit() for ch in t) / len(t) < 0.12


pools = {}
for c in chunks:
    if usable(c):
        pools.setdefault(c["title"], []).append(c)
for lst in pools.values():
    rng.shuffle(lst)


def make_question(chunk):
    prompt = (
        "Passage (from '" + chunk["title"] + "'):\n" + chunk["text"] + "\n\n"
        "Write ONE question a student or job seeker might ask that can be answered using ONLY this passage. "
        "Do not mention the passage. Also give the short correct answer (max 25 words) and 2 or 3 key phrases "
        "copied EXACTLY from the passage (3 to 8 words each) that contain the answer.\n"
        'JSON format: {"question": "...", "answer": "...", "difficulty": "easy", "key_phrases": ["...", "..."]}\n'
        "Use difficulty easy when one fact answers it and medium when two or more facts must be combined."
    )
    try:
        text = generate(prompt, system=SYSTEM, temperature=0.4, max_tokens=800)
    except RuntimeError as err:
        print("   Gemini error:", str(err)[:100])
        return None
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except Exception:
        return None
    q = str(obj.get("question", "")).strip()
    a = str(obj.get("answer", "")).strip()
    phrases = [p for p in obj.get("key_phrases", []) if isinstance(p, str) and norm(p) and norm(p) in norm(chunk["text"])]
    diff = obj.get("difficulty") if obj.get("difficulty") in ("easy", "medium") else "easy"
    if not 15 <= len(q) <= 220 or "passage" in q.lower() or not a or not phrases:
        return None
    return {
        "question": q, "gold_answer": a, "difficulty": diff, "key_phrases": phrases,
        "source_title": chunk["title"], "source": chunk["source"], "page": chunk["page"],
    }


def collect(prefix, n):
    candidates = [c for t in pools if t.startswith(prefix) for c in pools[t]]
    used, out = set(), []
    for c in candidates:
        if len(out) >= n:
            break
        if (c["source"], c["page"]) in used:
            continue
        item = make_question(c)
        time.sleep(1.5)
        if item:
            used.add((c["source"], c["page"]))
            out.append(item)
    if len(out) < n:
        print("   warning: only", len(out), "questions for", prefix)
    return out


def top_skill(m):
    for name, share in m["skills"]:
        if name not in SOFT:
            return name, share
    return m["skills"][0]


items = []


def add(kind, **kw):
    items.append({"id": "q%02d" % (len(items) + 1), "type": kind, **kw})


print("Generating document questions (about 1-2 minutes)...")
reserved = {}
for prefix, role in OOH:
    qs = collect(prefix, 3)
    for q in qs[:2]:
        add("document", **q)
    if len(qs) > 2:
        reserved[role] = qs[2]
for prefix in ("Resume Guide", "WEF"):
    for q in collect(prefix, 3):
        add("document", **q)

for role, q in reserved.items():
    m = db.role_market(role)
    if m["salary_median"]:
        clause = ", and what is the median yearly salary for " + role + " postings in the job-postings database?"
        values = {"salary_median": m["salary_median"]}
        extra = "database: median yearly salary USD " + format(m["salary_median"], ",")
    else:
        skill, share = top_skill(m)
        clause = ", and what share of " + role + " postings in the job-postings database mention " + skill + "?"
        values = {"skill": skill, "share": share}
        extra = "database: " + skill + " in " + str(share) + "% of postings"
    q = dict(q)
    q["question"] = q["question"].rstrip("?. ") + clause
    q["gold_answer"] = q["gold_answer"] + " | " + extra
    q["difficulty"] = "hard"
    add("multi", role=role, db_values=values, **q)

for role in ("Data Scientist", "Web Developer", "DevOps Engineer"):
    m = db.role_market(role)
    if m["n_jobs"] >= 20:
        skill, share = top_skill(m)
        add("database", difficulty="easy", role=role,
            question="What share of " + role + " job postings in the database mention " + skill + "?",
            gold_answer=str(share) + "%", db_values={"skill": skill, "share": share})
for role in ("Software Developer", "Data Analyst"):
    m = db.role_market(role)
    if m["salary_median"]:
        add("database", difficulty="easy", role=role,
            question="What is the median yearly salary for " + role + " postings in the database?",
            gold_answer="USD " + format(m["salary_median"], ","), db_values={"salary_median": m["salary_median"]})

for role in ("Data Scientist", "Web Developer"):
    add("api", difficulty="easy", role=role,
        question="How many " + role + " job openings are currently listed on the live job board?",
        gold_answer="(live count from the Adzuna API)", expect_source="Adzuna")

for q in ("What is the capital of Australia?", "Who won the FIFA World Cup in 2022?", "What is a good recipe for chocolate cake?"):
    add("refusal", difficulty="hard", question=q, gold_answer="I could not find this in the provided sources.", expect="refuse")

with open(OUT, "w", encoding="utf-8") as f:
    for it in items:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")

print()
print("Total questions:", len(items), "(the assignment needs at least 20)")
print("By type:", dict(Counter(i["type"] for i in items)))
print("By difficulty:", dict(Counter(i["difficulty"] for i in items)))
print()
for i in items:
    print(i["id"], "|", i["type"], "|", i["difficulty"], "|", i["question"][:105])
print()
print("Saved:", OUT)

"""Part 6 experiments (retrieval comparisons + prompt comparison).

Usage (from the project folder):
    python scripts\run_experiments.py all          # everything (about 30 min)
    python scripts\run_experiments.py retrieval    # only the retrieval tables
    python scripts\run_experiments.py prompts      # only the prompt comparison
    python scripts\run_experiments.py summary      # rebuild the tables from saved data
Progress is saved after every item, so you can stop and re-run safely.
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(errors="replace")

from app.llm import generate
from app.qa import LIVE_WORDS, api_source, build_context, database_source, detect_role
from app.query_rewrite import rewrite_question
from app.rag import PROMPTS
from app.retrieval import retrieve

OUT = ROOT / "eval" / "results"
OUT.mkdir(parents=True, exist_ok=True)
QFILE = ROOT / "eval" / "questions.jsonl"
PROMPT_NAMES = [p for p in ("strict", "basic") if p in PROMPTS]

RET_CONFIGS = [
    ("fixed 600/100 | hybrid+rerank | rewrite", "fixed", "hybrid_rerank", True),
    ("recursive 1000/150 | hybrid+rerank | rewrite", "recursive", "hybrid_rerank", True),
    ("recursive | dense only | rewrite", "recursive", "dense", True),
    ("recursive | hybrid, no rerank | rewrite", "recursive", "hybrid", True),
    ("recursive | dense + rerank | rewrite", "recursive", "dense_rerank", True),
    ("recursive | hybrid+rerank | NO rewrite", "recursive", "hybrid_rerank", False),
]

REFUSAL = re.compile(
    r"could not find|cannot find|can't find|couldn't find|not in the provided|"
    r"not covered|no information|unable to find|do not contain|does not contain",
    re.I,
)


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def load_json(path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def load_questions():
    with open(QFILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def pct(v):
    return "n/a" if v != v else str(int(round(100 * v))) + "%"


def get_rewrites(questions):
    path = OUT / "rewrites.json"
    cache = load_json(path, {})
    for q in questions:
        if q["id"] not in cache:
            cache[q["id"]] = rewrite_question(q["question"])
            save_json(path, cache)
            time.sleep(1.5)
    return cache


# ---------------------------------------------------------------- retrieval
def flag_chunks(q, chunks):
    phrases = [norm(p) for p in q["key_phrases"]]
    flags = []
    for c in chunks:
        text = norm(c["text"])
        flags.append({
            "phrase": any(p in text for p in phrases),
            "page": c.get("source") == q["source"] and c.get("page") == q["page"],
        })
    return flags


def metrics(rows, key):
    n = len(rows)
    hit = sum(1 for r in rows if any(f[key] for f in r["flags"])) / n
    mrr = 0.0
    for r in rows:
        for i, f in enumerate(r["flags"], start=1):
            if f[key]:
                mrr += 1.0 / i
                break
    prec = sum(sum(1 for f in r["flags"] if f[key]) / max(len(r["flags"]), 1) for r in rows) / n
    return hit, mrr / n, prec


def run_retrieval():
    questions = [q for q in load_questions() if q["type"] in ("document", "multi")]
    rewrites = get_rewrites(questions)
    path = OUT / "retrieval_runs.json"
    runs = load_json(path, {})
    for name, strategy, mode, use_rw in RET_CONFIGS:
        done = runs.setdefault(name, {})
        print("\n==", name)
        for q in questions:
            if "flags" in done.get(q["id"], {}):
                continue
            query = rewrites[q["id"]] if use_rw else q["question"]
            t0 = time.time()
            try:
                res = retrieve(query, strategy=strategy, mode=mode, top_k=5)
            except Exception as e:
                print("  ", q["id"], "error:", str(e)[:100])
                done[q["id"]] = {"error": str(e)[:200]}
                save_json(path, runs)
                continue
            sec = round(time.time() - t0, 2)
            if mode.endswith("rerank") and res["final"] and "rerank_score" not in res["final"][0]:
                print("  ", q["id"], "rerank fell back, will retry on next run")
                done[q["id"]] = {"error": "rerank fell back"}
                save_json(path, runs)
                continue
            done[q["id"]] = {"flags": flag_chunks(q, res["final"]), "sec": sec}
            save_json(path, runs)
            print("  ", q["id"], "ok", sec, "s")
            if mode.endswith("rerank"):
                time.sleep(1.0)


def summarize_retrieval():
    runs = load_json(OUT / "retrieval_runs.json", {})
    lines = [
        "| Configuration | n | Page Hit@5 | Page MRR | Phrase Hit@5 | Phrase P@5 | Avg sec |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, _, _, _ in RET_CONFIGS:
        rows = [r for r in runs.get(name, {}).values() if "flags" in r]
        if not rows:
            continue
        ph, pm, _ = metrics(rows, "page")
        fh, _, fp = metrics(rows, "phrase")
        sec = sum(r["sec"] for r in rows) / len(rows)
        lines.append("| %s | %d | %.2f | %.2f | %.2f | %.2f | %.1f |" % (name, len(rows), ph, pm, fh, fp, sec))
    text = "\n".join(lines)
    (OUT / "results_retrieval.md").write_text(text, encoding="utf-8")
    print("\n" + text)


# ------------------------------------------------------------------ prompts
def get_sources(questions, rewrites):
    path = OUT / "sources.json"
    cache = load_json(path, {})
    for q in questions:
        if q["id"] in cache:
            continue
        question = q["question"]
        res = retrieve(rewrites.get(q["id"], question), strategy="recursive", mode="hybrid_rerank", top_k=4)
        src = [dict(c, kind="document") for c in res["final"]]
        role = detect_role(question)
        if role:
            src.append(database_source(role))
        if role and any(w in question.lower() for w in LIVE_WORDS):
            extra = api_source(role)
            if extra:
                src.append(extra)
        cache[q["id"]] = src
        save_json(path, cache)
        print("   sources ready:", q["id"])
        time.sleep(1.0)
    return cache


def generate_answer(p, q, sources):
    cfg = PROMPTS[p]
    text = cfg["template"].format(context=build_context(sources), question=q["question"])
    last = None
    for attempt in range(3):
        try:
            return generate(text, system=cfg["system"], max_tokens=1200)
        except Exception as e:
            last = e
            time.sleep(10 * (attempt + 1))
    raise last


def judge(q, answer):
    prompt = (
        "You are grading an answer from a career-advice assistant.\n"
        "Question: " + q["question"] + "\n"
        "Reference answer: " + q["gold_answer"] + "\n"
        "Candidate answer: " + answer[:1500] + "\n\n"
        "Does the candidate answer contain the key facts of the reference answer? "
        "Reply with ONLY one word: correct, partial or incorrect."
    )
    try:
        out = generate(prompt, temperature=0.0, max_tokens=30).lower()
    except Exception:
        return None
    time.sleep(1.5)
    if "incorrect" in out:
        return 0.0
    if "partial" in out:
        return 0.5
    if "correct" in out:
        return 1.0
    return None


def number_in_answer(answer, vals):
    text = answer.replace(",", "")
    cands = []
    if "salary_median" in vals:
        cands.append(str(int(round(float(vals["salary_median"])))))
    if "share" in vals:
        s = vals["share"]
        cands += [str(s), str(int(round(float(s))))]
    return any(re.search(r"(?<![\d.])" + re.escape(c) + r"(?!\d)", text) for c in cands)


def api_count_in_answer(answer, sources):
    for s in sources:
        if s.get("kind") == "api":
            m = re.search(r"([\d,]+) openings found", s["text"])
            if m:
                num = m.group(1)
                return num in answer or num.replace(",", "") in answer.replace(",", "")
    return False


def citation_info(answer, n_sources):
    nums = []
    for grp in re.findall(r"\[([\d,\s]+)\]", answer):
        nums += [int(x) for x in re.findall(r"\d+", grp)]
    has = len(nums) > 0
    valid = has and all(1 <= n <= n_sources for n in nums)
    return has, valid


def score_answer(q, answer, sources):
    refused = bool(REFUSAL.search(answer))
    has_c, valid_c = citation_info(answer, len(sources))
    t = q["type"]
    if t == "refusal":
        score = 1.0 if refused else 0.0
    elif refused:
        score = 0.0
    elif t == "database":
        score = 1.0 if number_in_answer(answer, q["db_values"]) else 0.0
    elif t == "api":
        score = 1.0 if api_count_in_answer(answer, sources) else 0.0
    else:
        score = judge(q, answer)
    return {"score": score, "refused": refused, "has_citation": has_c, "valid_citation": valid_c}


def run_prompts():
    questions = load_questions()
    rewrites = get_rewrites(questions)
    sources = get_sources(questions, rewrites)
    path = OUT / "prompt_answers.json"
    data = load_json(path, {})
    for p in PROMPT_NAMES:
        store = data.setdefault(p, {})
        print("\n== prompt:", p)
        for q in questions:
            if store.get(q["id"], {}).get("score") is not None:
                continue
            src = sources[q["id"]]
            try:
                t0 = time.time()
                answer = generate_answer(p, q, src)
                sec = round(time.time() - t0, 1)
            except Exception as e:
                print("  ", q["id"], "generation error:", str(e)[:100])
                continue
            rec = score_answer(q, answer, src)
            rec.update({"answer": answer, "seconds": sec})
            store[q["id"]] = rec
            save_json(path, data)
            print("  ", q["id"], q["type"], "score", rec["score"], "refused", rec["refused"])
            time.sleep(2)


def summarize_prompts():
    data = load_json(OUT / "prompt_answers.json", {})
    qs = {q["id"]: q for q in load_questions()}
    lines = [
        "| Prompt | Document | Multi-source | Database | API | Refusal | Overall | Valid citations | False refusals |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for p in PROMPT_NAMES:
        recs = data.get(p, {})
        if not recs:
            continue
        by_type = {}
        for qid, r in recs.items():
            by_type.setdefault(qs[qid]["type"], []).append(r["score"])
        overall = mean([r["score"] for r in recs.values()])
        answered = [r for qid, r in recs.items() if qs[qid]["type"] != "refusal" and not r["refused"]]
        valid = mean([1.0 if r["valid_citation"] else 0.0 for r in answered])
        nonref = [r for qid, r in recs.items() if qs[qid]["type"] != "refusal"]
        false_ref = sum(1 for r in nonref if r["refused"])
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %d/%d |" % (
            p, pct(mean(by_type.get("document", []))), pct(mean(by_type.get("multi", []))),
            pct(mean(by_type.get("database", []))), pct(mean(by_type.get("api", []))),
            pct(mean(by_type.get("refusal", []))), pct(overall), pct(valid), false_ref, len(nonref)))
    text = "\n".join(lines)
    (OUT / "results_prompts.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    if len(PROMPT_NAMES) == 2:
        a, b = (data.get(PROMPT_NAMES[0], {}), data.get(PROMPT_NAMES[1], {}))
        diff = [qid for qid in sorted(set(a) & set(b)) if a[qid]["score"] != b[qid]["score"]]
        print("\nQuestions where the prompts differ:", len(diff))
        for qid in diff:
            print("  ", qid, qs[qid]["type"], PROMPT_NAMES[0], a[qid]["score"], "|", PROMPT_NAMES[1], b[qid]["score"])


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("retrieval", "all"):
        run_retrieval()
    if stage in ("prompts", "all"):
        run_prompts()
    if stage in ("retrieval", "all", "summary"):
        summarize_retrieval()
    if stage in ("prompts", "all", "summary"):
        summarize_prompts()

import time

from app import db
from app.adzuna import search_jobs
from app.ft_format import market_text
from app.llm import generate
from app.query_rewrite import rewrite_question
from app.rag import PROMPTS
from app.retrieval import retrieve

LIVE_WORDS = (
    "opening", "hiring", "vacanc", "job market", "available job",
    "right now", "currently", "live job", "jobs available",
)


def detect_role(question):
    q = question.lower()
    for role in sorted(db.list_roles(), key=len, reverse=True):
        r = role.lower()
        if r in q or r + "s" in q:
            return role
    return None


def database_source(role):
    gap = db.skill_gap(role, [])
    text = market_text(gap["n_jobs"], gap["market"])
    if gap["salary_median"]:
        text += (" Median yearly salary: USD " + format(gap["salary_median"], ",")
                 + " (from " + str(gap["salary_n"]) + " postings that list a salary).")
    return {"title": "Job postings database", "page": None, "text": text, "kind": "database"}


def api_source(role):
    res = search_jobs(role, limit=3)
    if not res["ok"]:
        return None
    examples = "; ".join(
        str(j["title"]) + " at " + str(j["company"]) + " (" + str(j["location"]) + ")" for j in res["jobs"]
    )
    text = ("Live job openings from the Adzuna API: " + format(res["count"], ",")
            + " openings found for " + role + ". Examples: " + examples + ".")
    return {"title": "Adzuna live job openings", "page": None, "text": text, "kind": "api"}


def build_context(sources):
    blocks = []
    for i, s in enumerate(sources, start=1):
        if s.get("page") is None:
            header = "[" + str(i) + "] (" + s["title"] + ")"
        else:
            header = "[" + str(i) + "] (" + s["title"] + ", page " + str(s["page"]) + ")"
        blocks.append(header + "\n" + s["text"])
    return "\n\n".join(blocks)


def answer_question(question, strategy="recursive", mode="hybrid_rerank", prompt="strict",
                    use_rewrite=True, use_db=True, use_api=True, top_k=4):
    t0 = time.time()
    query = rewrite_question(question) if use_rewrite else question
    result = retrieve(query, strategy=strategy, mode=mode, top_k=top_k)
    sources = [dict(c, kind="document") for c in result["final"]]

    role = detect_role(question)
    if role and use_db:
        sources.append(database_source(role))
    if role and use_api and any(w in question.lower() for w in LIVE_WORDS):
        extra = api_source(role)
        if extra:
            sources.append(extra)

    cfg = PROMPTS[prompt]
    text = generate(
        cfg["template"].format(context=build_context(sources), question=question),
        system=cfg["system"],
        max_tokens=1200,
    )
    return {
        "question": question,
        "query": query,
        "role": role,
        "answer": text,
        "sources": sources,
        "candidates": result["candidates"],
        "seconds": round(time.time() - t0, 1),
    }

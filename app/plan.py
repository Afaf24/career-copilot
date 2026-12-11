import json
import time

from app import db
from app.ft_format import SYSTEM_PROMPT, build_user_prompt, market_text
from app.query_rewrite import rewrite_plan_query, template_plan_query
from app.retrieval import retrieve

LEVELS = ["student", "career switcher", "junior professional"]
NEEDED = ("target_role", "summary", "matched_skills", "missing_skills", "roadmap", "citations")


def prepare_plan(role, skills, level, use_rewrite=True, strategy="recursive", mode="hybrid_rerank"):
    t0 = time.time()
    skills = db.clean_skills(skills)
    gap = db.skill_gap(role, skills)
    query = rewrite_plan_query(role, skills, level) if use_rewrite else template_plan_query(role)
    retrieval = retrieve(query, strategy=strategy, mode=mode, top_k=3)
    sources = [
        {"title": c["title"], "page": c["page"], "text": c["text"], "source": c["source"]}
        for c in retrieval["final"]
    ]
    user_prompt = build_user_prompt(role, skills, level, sources, market_text(gap["n_jobs"], gap["market"]))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return {
        "role": role, "skills": skills, "level": level, "gap": gap, "query": query,
        "retrieval": retrieval, "sources": sources, "messages": messages,
        "seconds": round(time.time() - t0, 1),
    }


def parse_plan(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except Exception:
        return None
    if not isinstance(obj, dict) or not all(k in obj for k in NEEDED):
        return None
    if not isinstance(obj["missing_skills"], list) or not isinstance(obj["roadmap"], list):
        return None
    return obj


def reconcile(plan, gap):
    """Skills are checked against the database; the model keeps the wording."""
    notes = []
    model_matched = {str(s).lower() for s in plan.get("matched_skills", [])}
    if model_matched != set(gap["matched"]):
        notes.append("matched skills corrected from the database")

    by_skill = {}
    for m in plan.get("missing_skills", []):
        if isinstance(m, dict) and "skill" in m:
            by_skill[str(m["skill"]).lower()] = m
    if set(by_skill) != set(gap["missing"]):
        notes.append("missing skills corrected from the database")

    share = dict(gap["market"])
    priorities = ["high", "high", "medium", "medium", "low"]
    fixed = []
    for i, skill in enumerate(gap["missing"]):
        entry = by_skill.get(skill)
        if entry is None:
            entry = {
                "skill": skill,
                "priority": priorities[min(i, 4)],
                "why": "Requested in " + str(share.get(skill, 0)) + "% of the analysed job postings [4].",
            }
        fixed.append(entry)

    out = dict(plan)
    out["matched_skills"] = list(gap["matched"])
    out["missing_skills"] = fixed
    return out, notes

import sqlite3
import statistics

from app.config import DATA_DIR
from app.roles import ROLES

DB_PATH = DATA_DIR / "career.db"


def _con():
    return sqlite3.connect(DB_PATH)


def _where(patterns):
    return " OR ".join(["LOWER(j.title) LIKE ?"] * len(patterns))


def list_roles():
    return sorted(ROLES)


def all_skills():
    con = _con()
    try:
        return [r[0] for r in con.execute("SELECT name FROM skills ORDER BY name")]
    finally:
        con.close()


def clean_skills(skills):
    out = []
    for s in skills:
        s = str(s).strip().lower()
        if s and s not in out:
            out.append(s)
    return out


def role_market(role):
    patterns = ROLES[role]
    where = _where(patterns)
    con = _con()
    try:
        n = con.execute("SELECT COUNT(*) FROM jobs j WHERE " + where, patterns).fetchone()[0]
        if n == 0:
            return {"n_jobs": 0, "skills": [], "salary_median": None, "salary_n": 0}
        rows = con.execute(
            "SELECT s.name, COUNT(*) AS c FROM jobs j "
            "JOIN job_skills js ON js.job_id = j.job_id JOIN skills s ON s.skill_id = js.skill_id "
            "WHERE (" + where + ") GROUP BY s.name ORDER BY c DESC LIMIT 20",
            patterns,
        ).fetchall()
        sal = [
            r[0]
            for r in con.execute(
                "SELECT salary_yearly FROM jobs j WHERE (" + where + ") AND salary_yearly IS NOT NULL",
                patterns,
            )
        ]
    finally:
        con.close()
    sal = [x for x in sal if 15000 <= x <= 600000]
    return {
        "n_jobs": n,
        "skills": [(name, round(100.0 * c / n)) for name, c in rows],
        "salary_median": round(statistics.median(sal)) if len(sal) >= 5 else None,
        "salary_n": len(sal),
    }


def skill_gap(role, skills, k_market=12, k_missing=5):
    """Same rule as the fine-tuning data: top 12 market skills, 5 missing."""
    market = role_market(role)
    market12 = market["skills"][:k_market]
    top = [name for name, _ in market12]
    skills = clean_skills(skills)
    return {
        "role": role,
        "n_jobs": market["n_jobs"],
        "market": market12,
        "matched": [s for s in skills if s in top],
        "missing": [s for s in top if s not in skills][:k_missing],
        "salary_median": market["salary_median"],
        "salary_n": market["salary_n"],
    }


def sample_postings(role, limit=5):
    patterns = ROLES[role]
    where = _where(patterns)
    con = _con()
    try:
        rows = con.execute(
            "SELECT title, company_name, location, salary_yearly, url FROM jobs j WHERE ("
            + where + ") ORDER BY listed_date DESC LIMIT ?",
            patterns + [limit],
        ).fetchall()
    finally:
        con.close()
    return [
        {"title": r[0], "company": r[1], "location": r[2], "salary": r[3], "url": r[4]}
        for r in rows
    ]

import re

import requests

from app.config import env


def _clean(text):
    return re.sub(r"<[^>]+>", "", text or "").strip()


def search_jobs(role, country="us", limit=5):
    app_id, app_key = env("ADZUNA_APP_ID"), env("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {"ok": False, "error": "Adzuna keys are missing in .env", "jobs": [], "count": 0}
    try:
        r = requests.get(
            "https://api.adzuna.com/v1/api/jobs/" + country + "/search/1",
            params={
                "app_id": app_id,
                "app_key": app_key,
                "results_per_page": limit,
                "what": role,
                "content-type": "application/json",
            },
            timeout=20,
        )
    except requests.exceptions.RequestException as e:
        return {"ok": False, "error": "Adzuna request failed (" + type(e).__name__ + ")", "jobs": [], "count": 0}
    if not r.ok:
        return {"ok": False, "error": "Adzuna returned HTTP " + str(r.status_code), "jobs": [], "count": 0}
    data = r.json()
    jobs = []
    for j in data.get("results", []):
        jobs.append({
            "title": _clean(j.get("title")),
            "company": (j.get("company") or {}).get("display_name"),
            "location": (j.get("location") or {}).get("display_name"),
            "salary_min": j.get("salary_min"),
            "salary_max": j.get("salary_max"),
            "url": j.get("redirect_url"),
            "created": (j.get("created") or "")[:10],
        })
    return {"ok": True, "error": "", "jobs": jobs, "count": data.get("count", 0)}

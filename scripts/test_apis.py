import os
import requests
from dotenv import load_dotenv

load_dotenv()

def env(name):
    return os.getenv(name, "").strip().strip('"').strip("'")

def report(name, ok, detail):
    print(("[OK]   " if ok else "[FAIL] ") + name + " - " + detail)

TIMEOUT = 30

# ---------- Gemini: embeddings ----------
key = env("GEMINI_API_KEY")
gem_model = None
if not key:
    report("Gemini", False, "GEMINI_API_KEY is empty in .env")
else:
    try:
        r = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent",
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json={"model": "models/gemini-embedding-001",
                  "content": {"parts": [{"text": "python developer skills"}]}},
            timeout=TIMEOUT,
        )
        if r.ok:
            size = len(r.json()["embedding"]["values"])
            report("Gemini embeddings", True, "vector size " + str(size))
        else:
            report("Gemini embeddings", False, "HTTP " + str(r.status_code) + " " + r.text[:200])
    except Exception as e:
        report("Gemini embeddings", False, repr(e)[:200])

    # ---------- Gemini: generation (auto-pick a flash model) ----------
    try:
        r = requests.get(
            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
            headers={"x-goog-api-key": key}, timeout=TIMEOUT,
        )
        names = []
        if r.ok:
            for m in r.json().get("models", []):
                n = m["name"].replace("models/", "")
                if ("flash" in n and "generateContent" in m.get("supportedGenerationMethods", [])
                        and not any(bad in n for bad in ["image", "tts", "live", "audio", "embedding", "lite"])):
                    names.append(n)
        if not names:
            report("Gemini generation", False, "no flash model found. HTTP " + str(r.status_code))
        else:
            gem_model = sorted(names)[0]
            r = requests.post(
                "https://generativelanguage.googleapis.com/v1beta/models/" + gem_model + ":generateContent",
                headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                json={"contents": [{"parts": [{"text": "Reply with exactly: ready"}]}]},
                timeout=TIMEOUT,
            )
            if r.ok:
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                report("Gemini generation", True, "model " + gem_model + " replied: " + text[:40])
            else:
                report("Gemini generation", False, gem_model + " HTTP " + str(r.status_code) + " " + r.text[:200])
    except Exception as e:
        report("Gemini generation", False, repr(e)[:200])

# ---------- Adzuna ----------
app_id, app_key = env("ADZUNA_APP_ID"), env("ADZUNA_APP_KEY")
if not app_id or not app_key:
    report("Adzuna", False, "ADZUNA_APP_ID or ADZUNA_APP_KEY is empty in .env")
else:
    try:
        r = requests.get(
            "https://api.adzuna.com/v1/api/jobs/us/search/1",
            params={"app_id": app_id, "app_key": app_key, "results_per_page": 3, "what": "python developer"},
            timeout=TIMEOUT,
        )
        if r.ok:
            data = r.json()
            first = data["results"][0]["title"] if data.get("results") else "(no results)"
            report("Adzuna", True, str(data.get("count")) + " jobs found, first: " + first[:50])
        else:
            report("Adzuna", False, "HTTP " + str(r.status_code) + " " + r.text[:200])
    except Exception as e:
        report("Adzuna", False, repr(e)[:200])

# ---------- Jina reranker ----------
jkey = env("JINA_API_KEY")
if not jkey:
    report("Jina rerank", False, "JINA_API_KEY is empty in .env")
else:
    try:
        r = requests.post(
            "https://api.jina.ai/v1/rerank",
            headers={"Authorization": "Bearer " + jkey, "Content-Type": "application/json"},
            json={"model": "jina-reranker-v2-base-multilingual",
                  "query": "learn python for data science",
                  "documents": ["Python is used in data science.",
                                "Cooking pasta takes ten minutes.",
                                "Pandas is a data analysis library."],
                  "top_n": 3},
            timeout=TIMEOUT,
        )
        if r.ok:
            best = r.json()["results"][0]
            report("Jina rerank", True, "top document index " + str(best["index"]) + ", score " + str(round(best["relevance_score"], 3)))
        else:
            report("Jina rerank", False, "HTTP " + str(r.status_code) + " " + r.text[:200])
    except Exception as e:
        report("Jina rerank", False, repr(e)[:200])

# ---------- Qdrant Cloud ----------
qurl, qkey = env("QDRANT_URL").rstrip("/"), env("QDRANT_API_KEY")
if not qurl or not qkey:
    report("Qdrant", False, "QDRANT_URL or QDRANT_API_KEY is empty in .env")
elif not qurl.startswith("https://"):
    report("Qdrant", False, "QDRANT_URL must start with https://")
else:
    try:
        r = requests.get(qurl + "/collections", headers={"api-key": qkey}, timeout=TIMEOUT)
        if r.ok:
            n = len(r.json()["result"]["collections"])
            report("Qdrant", True, "connected, " + str(n) + " collections")
        else:
            report("Qdrant", False, "HTTP " + str(r.status_code) + " " + r.text[:200])
    except Exception as e:
        report("Qdrant", False, repr(e)[:200])

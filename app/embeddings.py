
import hashlib
import sqlite3
import time

import numpy as np
import requests

from app.config import DATA_DIR, EMBED_DIM, EMBED_MODEL, GEMINI_API_KEY

BASE = "https://generativelanguage.googleapis.com/v1beta/models/"
CACHE_PATH = DATA_DIR / "embed_cache.db"


def _cache():
    con = sqlite3.connect(CACHE_PATH)
    con.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")
    return con


def _key(text, task):
    raw = EMBED_MODEL + str(EMBED_DIM) + task + text
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _call_batch(texts, task):
    body = {"requests": [{
        "model": "models/" + EMBED_MODEL,
        "content": {"parts": [{"text": t}]},
        "taskType": task,
        "outputDimensionality": EMBED_DIM,
    } for t in texts]}

    headers = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Content-Type": "application/json"
    }

    wait = 20

    for _ in range(8):
        r = requests.post(
            BASE + EMBED_MODEL + ":batchEmbedContents",
            headers=headers,
            json=body,
            timeout=120
        )

        if r.ok:
            return [e["values"] for e in r.json()["embeddings"]]

        if r.status_code in (429, 500, 503):
            if "PerDay" in r.text:
                raise SystemExit(
                    "Gemini daily quota is used up. Run again tomorrow."
                )

            print("Rate limited, waiting", wait, "seconds...")
            time.sleep(wait)
            wait = min(wait * 2, 120)
            continue

        raise RuntimeError(
            "Gemini error " + str(r.status_code) + ": " + r.text[:300]
        )

    raise RuntimeError("Gemini kept failing after 8 retries")


def embed_texts(texts, task="RETRIEVAL_DOCUMENT", batch_size=16, pause=3.0):
    con = _cache()
    keys = [_key(t, task) for t in texts]
    found = {}

    for k in set(keys):
        row = con.execute(
            "SELECT v FROM emb WHERE k=?", (k,)
        ).fetchone()

        if row:
            found[k] = np.frombuffer(row[0], dtype=np.float32)

    missing = []
    seen = set()

    for text, k in zip(texts, keys):
        if k not in found and k not in seen:
            missing.append((text, k))
            seen.add(k)

    for i in range(0, len(missing), batch_size):
        part = missing[i:i + batch_size]
        vectors = _call_batch([t for t, _ in part], task)

        for (text, k), vec in zip(part, vectors):
            arr = np.array(vec, dtype=np.float32)
            con.execute(
                "INSERT OR REPLACE INTO emb VALUES (?, ?)",
                (k, arr.tobytes())
            )
            found[k] = arr

        con.commit()

        print(
            "Embedded",
            min(i + batch_size, len(missing)),
            "of",
            len(missing),
            "new chunks"
        )

        if i + batch_size < len(missing):
            time.sleep(pause)

    con.close()

    return [found[k].tolist() for k in keys]

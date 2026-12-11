import re
import time

import requests

from app import qdrant_store
from app.bm25_store import bm25_search
from app.config import COLLECTION_PREFIX, JINA_API_KEY, RERANK_MODEL, RRF_K
from app.embeddings import embed_texts

DOT_LEADERS = re.compile(r"\.{6,}")


def is_noise(text):
    """Table-of-contents style chunks (long dot leaders) carry no useful evidence."""
    return len(DOT_LEADERS.findall(text)) >= 2


def dense_search(query, strategy, k=20):
    vector = embed_texts([query], task="RETRIEVAL_QUERY")[0]
    hits = qdrant_store.search(COLLECTION_PREFIX + strategy, vector, limit=k)
    out = []
    for h in hits:
        chunk = dict(h["payload"])
        chunk["dense_score"] = h["score"]
        out.append(chunk)
    return out


def hybrid_search(query, strategy, k=20, pool=30):
    """Dense + BM25, merged with Reciprocal Rank Fusion."""
    dense = dense_search(query, strategy, pool)
    sparse = bm25_search(query, strategy, pool)
    fused = {}
    for rank, chunk in enumerate(dense):
        entry = fused.setdefault(chunk["id"], dict(chunk))
        entry["dense_score"] = chunk["dense_score"]
        entry["rrf"] = entry.get("rrf", 0.0) + 1.0 / (RRF_K + rank + 1)
    for rank, chunk in enumerate(sparse):
        entry = fused.setdefault(chunk["id"], dict(chunk))
        entry["bm25_score"] = chunk["bm25_score"]
        entry["rrf"] = entry.get("rrf", 0.0) + 1.0 / (RRF_K + rank + 1)
    ranked = sorted(fused.values(), key=lambda c: c["rrf"], reverse=True)
    return ranked[:k]


def rerank(query, candidates, top_n=5):
    if not candidates:
        return []
    body = {
        "model": RERANK_MODEL,
        "query": query,
        "documents": [c["text"] for c in candidates],
        "top_n": top_n,
    }
    headers = {"Authorization": "Bearer " + JINA_API_KEY, "Content-Type": "application/json"}
    wait = 5
    for _ in range(5):
        r = requests.post("https://api.jina.ai/v1/rerank", headers=headers, json=body, timeout=60)
        if r.ok:
            out = []
            for item in r.json()["results"]:
                chunk = dict(candidates[item["index"]])
                chunk["rerank_score"] = item["relevance_score"]
                out.append(chunk)
            return out
        if r.status_code in (429, 500, 503):
            time.sleep(wait)
            wait *= 2
            continue
        raise RuntimeError("Jina error " + str(r.status_code) + ": " + r.text[:300])
    raise RuntimeError("Jina rerank failed after retries")


def retrieve(query, strategy="recursive", mode="hybrid_rerank", top_k=5, n_candidates=20):
    """mode: dense | hybrid | dense_rerank | hybrid_rerank"""
    if mode.startswith("hybrid"):
        candidates = hybrid_search(query, strategy, k=n_candidates)
    else:
        candidates = dense_search(query, strategy, k=n_candidates)

    clean = [c for c in candidates if not is_noise(c["text"])]
    if len(clean) >= top_k:
        candidates = clean

    if mode.endswith("rerank"):
        try:
            final = rerank(query, candidates, top_n=top_k)
        except Exception as e:
            print("   (rerank failed, using unranked results:", str(e)[:120], ")")
            final = candidates[:top_k]
    else:
        final = candidates[:top_k]
    return {"candidates": candidates, "final": final}

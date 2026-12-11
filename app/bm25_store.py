import json
import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

from app.config import DATA_DIR

STOP = set(
    "a an the and or of to in for on with is are be as at by from that this it its "
    "you your can will what which who how do does".split()
)


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+(?:[+#]+)?", text.lower()) if t not in STOP]


@lru_cache(maxsize=None)
def _load(strategy):
    path = DATA_DIR / ("chunks_" + strategy + ".jsonl")
    with open(path, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    return chunks, bm25


def bm25_search(query, strategy, k=20):
    chunks, bm25 = _load(strategy)
    scores = bm25.get_scores(tokenize(query))
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:k]
    out = []
    for i in order:
        if scores[i] <= 0:
            break
        chunk = dict(chunks[i])
        chunk["bm25_score"] = float(scores[i])
        out.append(chunk)
    return out

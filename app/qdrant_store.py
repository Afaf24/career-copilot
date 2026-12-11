import requests

from app.config import EMBED_DIM, QDRANT_API_KEY, QDRANT_URL

HEADERS = {"api-key": QDRANT_API_KEY, "Content-Type": "application/json"}


def _check(r):
    if not r.ok:
        raise RuntimeError("Qdrant error " + str(r.status_code) + ": " + r.text[:300])
    return r.json()


def recreate_collection(name):
    requests.delete(QDRANT_URL + "/collections/" + name, headers=HEADERS, timeout=60)
    body = {"vectors": {"size": EMBED_DIM, "distance": "Cosine"}}
    _check(requests.put(QDRANT_URL + "/collections/" + name,
                        headers=HEADERS, json=body, timeout=60))


def upsert(name, ids, vectors, payloads, batch=50):
    for i in range(0, len(ids), batch):
        points = [
            {"id": ids[j], "vector": vectors[j], "payload": payloads[j]}
            for j in range(i, min(i + batch, len(ids)))
        ]
        _check(requests.put(QDRANT_URL + "/collections/" + name + "/points?wait=true",
                            headers=HEADERS, json={"points": points}, timeout=120))


def count(name):
    r = _check(requests.post(QDRANT_URL + "/collections/" + name + "/points/count",
                             headers=HEADERS, json={"exact": True}, timeout=60))
    return r["result"]["count"]


def search(name, vector, limit=5):
    body = {"vector": vector, "limit": limit, "with_payload": True}
    r = _check(requests.post(QDRANT_URL + "/collections/" + name + "/points/search",
                             headers=HEADERS, json=body, timeout=60))
    return r["result"]

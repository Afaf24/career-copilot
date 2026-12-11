import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import qdrant_store
from app.config import COLLECTION_PREFIX, STRATEGIES
from app.embeddings import embed_texts

query = " ".join(sys.argv[1:]) or "What skills do data scientists need?"
print("Query:", query)
vector = embed_texts([query], task="RETRIEVAL_QUERY")[0]

for strategy in STRATEGIES:
    print()
    print("=== " + strategy + " ===")
    for hit in qdrant_store.search(COLLECTION_PREFIX + strategy, vector, limit=3):
        p = hit["payload"]
        snippet = p["text"][:200].replace("\n", " ")
        line = "[" + format(hit["score"], ".3f") + "] " + p["title"][:40] + " p." + str(p["page"]) + " | " + snippet
        print(line.encode("ascii", "replace").decode())

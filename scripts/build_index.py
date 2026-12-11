import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import qdrant_store
from app.chunking import build_chunks
from app.config import COLLECTION_PREFIX, DATA_DIR, STRATEGIES
from app.embeddings import embed_texts
from app.pdf_loader import load_documents

print("Loading PDFs...")
docs = load_documents()
for d in docs:
    print("  ", len(d["pages"]), "pages kept |", d["title"][:60])

for strategy, cfg in STRATEGIES.items():
    print()
    print("=== Strategy:", strategy, cfg, "===")
    chunks = build_chunks(docs, strategy, cfg["size"], cfg["overlap"])
    avg = sum(len(c["text"]) for c in chunks) / max(len(chunks), 1)
    print("Chunks:", len(chunks), "| average length:", round(avg), "chars")

    out = DATA_DIR / ("chunks_" + strategy + ".jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print("Embedding (chunks already cached are skipped)...")
    vectors = embed_texts([c["text"] for c in chunks])

    name = COLLECTION_PREFIX + strategy
    qdrant_store.recreate_collection(name)
    qdrant_store.upsert(name, [c["id"] for c in chunks], vectors, chunks)
    print("Qdrant collection", name, "now holds", qdrant_store.count(name), "points")

print()
print("Done.")

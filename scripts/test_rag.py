import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(errors="replace")

from app.rag import answer

question = " ".join(sys.argv[1:]) or "What skills do I need to become a data scientist?"
print("Question:", question)

result = answer(question)


def show(title, items, score_key):
    print()
    print(title)
    for i, c in enumerate(items[:5], start=1):
        snippet = c["text"][:110].replace("\n", " ")
        print(" ", i, "[" + format(c.get(score_key, 0), ".3f") + "]", c["title"][:35], "p." + str(c["page"]), "|", snippet)


show("BEFORE rerank (hybrid search, RRF score):", result["candidates"], "rrf")
show("AFTER rerank (Jina score):", result["sources"], "rerank_score")

print()
print("ANSWER:")
print(result["answer"])
print()
print("SOURCES:")
for i, s in enumerate(result["sources"], start=1):
    print(" [" + str(i) + "]", s["title"], "- page", s["page"], "(" + s["source"] + ")")

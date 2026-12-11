import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(errors="replace")

from app.qa import answer_question

question = " ".join(sys.argv[1:]) or "What skills do I need to become a data scientist, and how many job openings are there right now?"
r = answer_question(question)
print("Question:", question)
print("Rewritten query:", r["query"])
print("Role detected:", r["role"])
print()
print("ANSWER:")
print(r["answer"])
print()
print("SOURCES:")
for i, s in enumerate(r["sources"], start=1):
    where = s["title"] + (", page " + str(s["page"]) if s.get("page") is not None else "")
    print(" [" + str(i) + "]", where, "|", s["text"][:90].replace("\n", " "))
print()
print("seconds:", r["seconds"])

import json
import sys
import time
from pathlib import Path

import requests

sys.stdout.reconfigure(errors="replace")
ROOT = Path(__file__).resolve().parent.parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else "career-copilot"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 2

with open(ROOT / "data" / "finetune" / "test.jsonl", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

print("Model:", MODEL, "| testing", N, "examples")
for row in rows[:N]:
    t0 = time.time()
    r = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": MODEL,
            "messages": row["messages"][:2],
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 1000},
        },
        timeout=900,
    )
    r.raise_for_status()
    text = r.json()["message"]["content"]
    secs = time.time() - t0

    obj = None
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
        except Exception:
            obj = None

    meta = row["meta"]
    print()
    print("=" * 70)
    print(meta["id"], "|", meta["role"], "|", meta["kind"], "|", round(secs), "seconds")
    print("valid JSON:", obj is not None)
    if obj is not None:
        pred_missing = [m.get("skill") for m in obj.get("missing_skills", []) if isinstance(m, dict)]
        print("matched   predicted:", obj.get("matched_skills"), "| expected:", meta["matched"])
        print("missing   predicted:", pred_missing, "| expected:", meta["missing"])
        print("citations:", obj.get("citations"))
        print("summary:", str(obj.get("summary"))[:300])
    else:
        print("raw output (first 400 chars):", text[:400])

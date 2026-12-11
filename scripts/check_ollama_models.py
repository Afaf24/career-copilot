"""Base vs fine-tuned through Ollama on held-out test examples.
Usage:  python scripts\check_ollama_models.py 12
"""
import json
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(errors="replace")

MODELS = [("base", "qwen2.5:1.5b"), ("finetuned", "career-copilot-ft")]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
OUT = ROOT / "eval" / "results"
OUT.mkdir(parents=True, exist_ok=True)
STORE = OUT / "ollama_check.json"
URL = "http://localhost:11434/api/chat"
KEYS = ["target_role", "summary", "matched_skills", "missing_skills", "roadmap", "citations"]


def load_examples():
    rows = []
    with open(ROOT / "data" / "finetune" / "test.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            ex = json.loads(line)
            meta = ex.get("meta") or {}
            msgs = {m["role"]: m["content"] for m in ex["messages"]}
            try:
                gold = json.loads(msgs["assistant"])
            except Exception:
                gold = {}
            kind = "refusal" if not gold.get("roadmap") and not gold.get("missing_skills") else "normal"
            rows.append({"id": str(meta.get("id") or ("ex%03d" % i)), "kind": kind,
                         "system": msgs["system"], "user": msgs["user"], "gold_obj": gold})
    refusals = [r for r in rows if r["kind"] == "refusal"][:2]
    normals = [r for r in rows if r["kind"] == "normal"][: max(N - len(refusals), 0)]
    return refusals + normals


def parse_strict(text):
    try:
        return json.loads(text.strip())
    except Exception:
        return None


def parse_lenient(text):
    t = re.sub(r"^```(?:json)?", "", text.strip()).strip()
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(t[start:end + 1])
    except Exception:
        return None


def schema_ok(o):
    if not isinstance(o, dict) or any(k not in o for k in KEYS):
        return False
    if not isinstance(o["target_role"], str) or not isinstance(o["summary"], str):
        return False
    if not isinstance(o["matched_skills"], list) or not all(isinstance(x, str) for x in o["matched_skills"]):
        return False
    if not isinstance(o["missing_skills"], list):
        return False
    for x in o["missing_skills"]:
        if not (isinstance(x, dict) and "skill" in x and "priority" in x and "why" in x):
            return False
    if not isinstance(o["roadmap"], list) or not isinstance(o["citations"], list):
        return False
    return all(isinstance(c, int) for c in o["citations"])


def names_of(items):
    out = set()
    if not isinstance(items, list):
        return out
    for x in items:
        if isinstance(x, dict):
            x = x.get("skill", "")
        if isinstance(x, str) and x.strip():
            out.add(x.strip().lower())
    return out


def f1(pred, gold):
    if not pred and not gold:
        return 1.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def score(ex, text):
    gold = ex["gold_obj"]
    strict = parse_strict(text)
    obj = strict if isinstance(strict, dict) else parse_lenient(text)
    ok = isinstance(obj, dict)
    rec = {"kind": ex["kind"], "json_strict": isinstance(strict, dict), "json_lenient": ok}
    rec["schema"] = bool(ok and schema_ok(obj))
    if ex["kind"] == "refusal":
        rec["correct_refusal"] = bool(ok and not obj.get("roadmap") and not obj.get("missing_skills")
                                      and not obj.get("matched_skills"))
        return rec
    src = {int(x) for x in re.findall(r"^\[(\d+)\]", ex["user"], flags=re.M)} or {1, 2, 3, 4}
    cits = obj.get("citations") if ok else None
    rec["citation_valid"] = bool(isinstance(cits, list) and cits and all(isinstance(c, int) and c in src for c in cits))
    rec["matched_exact"] = bool(ok and names_of(obj.get("matched_skills")) == names_of(gold.get("matched_skills")))
    rec["missing_f1"] = f1(names_of(obj.get("missing_skills")), names_of(gold.get("missing_skills"))) if ok else 0.0
    rec["has_plan"] = bool(ok and obj.get("roadmap"))
    return rec


def call(model, ex):
    body = {
        "model": model,
        "messages": [{"role": "system", "content": ex["system"]}, {"role": "user", "content": ex["user"]}],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 1000, "num_ctx": 4096},
    }
    t0 = time.time()
    r = requests.post("http://localhost:11434/api/chat", json=body, timeout=900)
    r.raise_for_status()
    j = r.json()
    return j["message"]["content"], round(time.time() - t0, 1), j.get("eval_count")


def rate(rs, key):
    if not rs:
        return "n/a"
    return "%d%%" % round(100 * sum(1 for r in rs if r.get(key)) / len(rs))


def summarize(store, examples):
    ids = [e["id"] for e in examples]
    head = ("| Model | n | JSON strict | JSON lenient | Schema | Valid citations | Matched exact | "
            "Missing F1 | Plan present | Refusals correct | Avg sec | Avg tokens |")
    lines = [head, "|" + "---|" * 12]
    for label, model in MODELS:
        recs = [store.get(label, {}).get(i) for i in ids]
        recs = [r for r in recs if r]
        if not recs:
            continue
        normal = [r for r in recs if r["kind"] == "normal"]
        ref = [r for r in recs if r["kind"] == "refusal"]
        mf1 = sum(r.get("missing_f1", 0.0) for r in normal) / len(normal) if normal else 0.0
        sec = sum(r["seconds"] for r in recs) / len(recs)
        tok = sum((r.get("tokens") or 0) for r in recs) / len(recs)
        ok_ref = sum(1 for r in ref if r.get("correct_refusal"))
        lines.append("| %s | %d | %s | %s | %s | %s | %s | %.2f | %s | %d/%d | %.0f | %.0f |" % (
            model, len(recs), rate(recs, "json_strict"), rate(recs, "json_lenient"), rate(recs, "schema"),
            rate(normal, "citation_valid"), rate(normal, "matched_exact"), mf1, rate(normal, "has_plan"),
            ok_ref, len(ref), sec, tok))
    text = "\n".join(lines)
    (OUT / "results_ollama_check.md").write_text(text, encoding="utf-8")
    print("\n" + text)


def main():
    examples = load_examples()
    print("examples:", len(examples), "| refusal cases:", sum(1 for e in examples if e["kind"] == "refusal"))
    store = {}
    if STORE.exists():
        store = json.loads(STORE.read_text(encoding="utf-8"))
    for label, model in MODELS:
        done = store.setdefault(label, {})
        print("\n== model:", model)
        for ex in examples:
            if ex["id"] in done:
                continue
            try:
                text, sec, n_out = call(model, ex)
            except Exception as e:
                print("  ", ex["id"], "error:", str(e)[:120])
                continue
            rec = score(ex, text)
            rec.update({"seconds": sec, "tokens": n_out, "output": text})
            done[ex["id"]] = rec
            STORE.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
            print("  ", ex["id"], rec["kind"], "| strict JSON:", rec["json_strict"], "| schema:", rec["schema"], "|", sec, "s")
    summarize(store, examples)


main()

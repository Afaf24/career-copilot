from app.llm import generate
from app.retrieval import retrieve

PROMPTS = {
    "basic": {
        "system": "You are a helpful career advisor.",
        "template": "Context:\n{context}\n\nQuestion: {question}\n\nAnswer the question.",
    },
    "strict": {
        "system": (
            "You are Career & Skills Copilot, an assistant that helps students and job seekers "
            "plan their careers.\n"
            "Rules:\n"
            "1. Use ONLY the numbered sources provided in the context.\n"
            "2. After every claim, cite the source number like [1] or [2][3].\n"
            "3. If the sources do not contain the answer, reply exactly: "
            "I could not find this in the provided sources.\n"
            "4. Never invent statistics, salaries, or job requirements.\n"
            "5. Format: one short summary sentence, then 3-6 bullet points."
        ),
        "template": "Sources:\n{context}\n\nQuestion: {question}\n\nAnswer following the rules.",
    },
}


def build_context(sources):
    blocks = []
    for i, s in enumerate(sources, start=1):
        header = "[" + str(i) + "] (" + s["title"] + ", page " + str(s["page"]) + ")"
        blocks.append(header + "\n" + s["text"])
    return "\n\n".join(blocks)


def answer(question, strategy="recursive", mode="hybrid_rerank", prompt="strict", top_k=5):
    result = retrieve(question, strategy=strategy, mode=mode, top_k=top_k)
    sources = result["final"]
    cfg = PROMPTS[prompt]
    text = generate(
        cfg["template"].format(context=build_context(sources), question=question),
        system=cfg["system"],
    )
    return {
        "question": question,
        "answer": text,
        "sources": sources,
        "candidates": result["candidates"],
    }

from app.llm import generate

SYSTEM = (
    "You rewrite user requests into one short search query for a library of career documents "
    "(occupation guides, required skills, education, job outlook, CV and interview advice). "
    "Output only the query: one line, at most 20 words, no quotes, no explanation."
)


def template_plan_query(role):
    return "skills and education needed to become a " + role


def _ask(prompt, fallback):
    try:
        text = generate(prompt, system=SYSTEM, temperature=0.0, max_tokens=400)
    except Exception:
        return fallback
    text = text.strip()
    line = text.splitlines()[0].strip().strip('"').strip("'") if text else ""
    if line.startswith("(") or not 3 <= len(line) <= 200:
        return fallback
    return line


def rewrite_plan_query(role, skills, level):
    prompt = (
        "Target role: " + role + "\n"
        "Current skills: " + (", ".join(skills) if skills else "none") + "\n"
        "Experience level: " + level + "\n\n"
        "Write the search query."
    )
    return _ask(prompt, template_plan_query(role))


def rewrite_question(question):
    return _ask("User question: " + question + "\n\nWrite the search query.", question)

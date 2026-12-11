SYSTEM_PROMPT = (
    "You are Career & Skills Copilot. You receive a target role, the user's current skills "
    "and numbered sources. Reply with ONE JSON object and nothing else, with keys: "
    "target_role, summary, matched_skills, missing_skills (a list of objects with skill, "
    "priority and why), roadmap (a list of objects with step, focus, action and weeks) and "
    "citations (a list of source numbers). Use only the numbered sources, cite them as [n] "
    "inside the text fields, and never invent facts. If the sources do not contain enough "
    "information about the role, return empty matched_skills, missing_skills, roadmap and "
    "citations, with a summary saying the information could not be found."
)


def trim(text, limit=900):
    text = text.replace("\n", " ").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " ..."


def market_text(n_jobs, market):
    if not n_jobs or not market:
        return "No matching job postings were found for this role."
    parts = [name + " " + str(share) + "%" for name, share in market]
    return (
        "Analysed " + str(n_jobs) + " job postings matching this role. "
        "Share of postings mentioning each skill: " + ", ".join(parts) + "."
    )


def build_user_prompt(role, skills, level, sources, market_line):
    lines = [
        "Target role: " + role,
        "Current skills: " + (", ".join(skills) if skills else "none listed"),
        "Experience level: " + level,
        "",
        "Sources:",
    ]
    for i, s in enumerate(sources, start=1):
        lines.append("[" + str(i) + "] (" + s["title"] + ", page " + str(s["page"]) + ") " + trim(s["text"]))
    lines.append("[" + str(len(sources) + 1) + "] (Job postings database) " + market_line)
    return "\n".join(lines)

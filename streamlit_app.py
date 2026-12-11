import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import db
from app.adzuna import search_jobs
from app.ollama_client import OLLAMA_MODEL, check_ollama, stream_chat
from app.plan import LEVELS, parse_plan, prepare_plan, reconcile
from app.qa import answer_question

st.set_page_config(page_title="Career & Skills Copilot", layout="wide")
s = st.session_state


def money(x):
    return "USD " + format(int(x), ",") if x else "n/a"


def snippet(text, n=180):
    return text[:n].replace("\n", " ") + ("..." if len(text) > n else "")


def salary_text(j):
    lo, hi = j.get("salary_min"), j.get("salary_max")
    if lo and hi:
        if int(lo) == int(hi):
            return " - " + money(lo) + " (estimated)"
        return " - " + money(lo) + " to " + money(hi)
    return ""


def retrieval_panel(candidates, final, caption):
    with st.expander("Retrieval details: before vs after reranking"):
        st.caption(caption)
        left, right = st.columns(2)
        left.markdown("**Before reranking** (candidates from the search)")
        for i, c in enumerate(candidates[:5], start=1):
            score = c.get("rrf", c.get("dense_score", 0))
            left.markdown(str(i) + ". [" + format(score, ".3f") + "] " + c["title"] + ", p." + str(c["page"]))
            left.caption(snippet(c["text"], 140))
        right.markdown("**After reranking** (what is used as evidence)")
        for i, c in enumerate(final, start=1):
            score = c.get("rerank_score")
            label = format(score, ".3f") if score is not None else "no rerank"
            right.markdown(str(i) + ". [" + label + "] " + c["title"] + ", p." + str(c["page"]))
            right.caption(snippet(c["text"], 140))


def render_prep():
    prep, jobs = s["prep"], s["jobs"]
    gap = prep["gap"]
    cfg = s["settings"]

    st.header("1. Job market (structured database)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Job postings analysed", gap["n_jobs"])
    c2.metric("Median yearly salary", money(gap["salary_median"]),
              help="from " + str(gap["salary_n"]) + " postings that list a salary")
    c3.metric("Top skills you already have", str(len(gap["matched"])) + " of " + str(len(gap["market"])))
    for name, share in gap["market"]:
        have = name in gap["matched"]
        a, b = st.columns([1, 3])
        a.write(("HAVE  " if have else "**GAP**  ") + name + "  " + str(share) + "%")
        b.progress(min(share, 100) / 100)
    if gap["matched"]:
        st.success("You already have: " + ", ".join(gap["matched"]))
    st.warning("Biggest gaps: " + (", ".join(gap["missing"]) if gap["missing"] else "none"))

    st.header("2. Live job openings (Adzuna API)")
    if jobs["ok"]:
        st.caption(format(jobs["count"], ",") + " openings found. Showing the first " + str(len(jobs["jobs"])) + ".")
        for j in jobs["jobs"]:
            st.markdown("- [" + str(j["title"]) + "](" + str(j["url"]) + ") - " + str(j["company"])
                        + ", " + str(j["location"]) + salary_text(j))
    else:
        st.info("Live openings are unavailable right now: " + jobs["error"])

    st.header("3. Evidence from career documents")
    st.caption("Search query: " + prep["query"] + ("  (rewritten by Gemini)" if cfg["use_rewrite"] else "  (template, no rewriting)"))
    for i, src in enumerate(prep["sources"], start=1):
        st.markdown("**[" + str(i) + "] " + src["title"] + ", page " + str(src["page"]) + "**")
        st.caption(snippet(src["text"], 420))
    st.markdown("**[4] Job postings database** - the market figures in section 1")
    retrieval_panel(
        prep["retrieval"]["candidates"], prep["retrieval"]["final"],
        "Chunking: " + cfg["strategy"] + " | mode: " + cfg["mode"] + " | prepared in " + str(prep["seconds"]) + " s",
    )


def render_plan():
    st.header("4. Personalised plan (" + s["model"] + ")")
    plan = s.get("plan")
    raw = s.get("raw", "")
    if plan is None:
        st.warning("The model did not return a complete plan in the expected format, so its raw output is shown.")
        st.code(raw or "(empty)", language="json")
        return
    fixed = s["fixed"]
    st.write(fixed["summary"])
    if s["notes"]:
        st.info("Database check: " + "; ".join(s["notes"]) + ".")
    else:
        st.success("Database check: the model's skill lists match the database.")
    st.markdown("**Skills to learn first**")
    for m in fixed["missing_skills"]:
        st.markdown("- **" + str(m.get("skill")) + "** (" + str(m.get("priority")) + " priority): " + str(m.get("why")))
    st.markdown("**Learning roadmap**")
    for step in fixed["roadmap"]:
        st.markdown("**Step " + str(step.get("step")) + ": " + str(step.get("focus")) + "** ("
                    + str(step.get("weeks")) + " weeks) - " + str(step.get("action")))
    st.caption("Citations: [1]-[3] are the document excerpts above, [4] is the job-postings database. Generated in "
               + str(s.get("gen_seconds")) + " s.")
    with st.expander("Raw model output"):
        st.code(raw, language="json")


def run_generation():
    st.info("The model is writing your plan. On a laptop CPU this takes about a minute.")
    box = st.empty()
    raw = ""
    t0 = time.time()
    try:
        for piece in stream_chat(s["prep"]["messages"], model=s["model"]):
            raw += piece
            box.code(raw, language="json")
    except Exception as e:
        box.empty()
        st.error("The model call failed (" + type(e).__name__ + "). Is Ollama running?")
    box.empty()
    s["raw"] = raw
    s["gen_seconds"] = round(time.time() - t0)
    plan = parse_plan(raw)
    s["plan"] = plan
    if plan:
        fixed, notes = reconcile(plan, s["prep"]["gap"])
        s["fixed"], s["notes"] = fixed, notes


def render_qa(r):
    st.subheader("Answer")
    st.write(r["answer"])
    st.caption("Written by Gemini from the numbered sources below | prompt: " + r["prompt"]
               + " | search query: " + r["query"] + " | " + str(r["seconds"]) + " s")
    st.markdown("**Sources**")
    for i, src in enumerate(r["sources"], start=1):
        if src.get("page") is None:
            st.markdown("**[" + str(i) + "] " + src["title"] + "**")
        else:
            st.markdown("**[" + str(i) + "] " + src["title"] + ", page " + str(src["page"]) + "**")
        st.caption(snippet(src["text"], 420))
    docs = [x for x in r["sources"] if x.get("kind") == "document"]
    retrieval_panel(r["candidates"], docs, "Chunking: " + r["strategy"] + " | mode: " + r["mode"])


with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Language model (plan tab)", [OLLAMA_MODEL, "qwen2.5:1.5b"],
                         help="career-copilot-ft is the fine-tuned model. qwen2.5:1.5b is the original base model.")
    generate_plan = st.checkbox("Write the plan with the model", value=True)
    st.subheader("Retrieval (both tabs)")
    strategy = st.selectbox("Chunking strategy", ["recursive", "fixed"])
    mode = st.selectbox("Retrieval mode", ["hybrid_rerank", "hybrid", "dense_rerank", "dense"])
    use_rewrite = st.checkbox("Query rewriting", value=True)
    ok, msg = check_ollama(model)
    if ok:
        st.success("Model ready: " + model)
    else:
        st.error(msg)

st.title("Career & Skills Copilot")
st.caption("Compare your skills with real job postings, find your gaps, and get answers grounded in career documents.")

tab_plan, tab_qa = st.tabs(["Career plan", "Ask a question"])

with tab_plan:
    c1, c2, c3 = st.columns([2, 3, 2])
    role = c1.selectbox("Target role", db.list_roles())
    picked = c2.multiselect("Skills you already have", db.all_skills(), default=["python", "sql"])
    level = c3.selectbox("Experience level", LEVELS)
    extra = st.text_input("Other skills not in the list (comma separated, optional)")
    analyze = st.button("Analyze my profile", type="primary", key="analyze")

    if analyze:
        for key in ["prep", "jobs", "raw", "plan", "fixed", "notes", "gen_seconds", "settings", "model", "pending"]:
            s.pop(key, None)
        skills = picked + [x.strip() for x in extra.split(",") if x.strip()]
        prep_ok = True
        try:
            with st.spinner("Reading the database, rewriting the query, searching the documents, calling the job API..."):
                s["prep"] = prepare_plan(role, skills, level, use_rewrite=use_rewrite, strategy=strategy, mode=mode)
                s["jobs"] = search_jobs(role)
        except Exception as e:
            prep_ok = False
            s.pop("prep", None)
            st.error("Preparation failed (" + type(e).__name__ + "): " + str(e)[:200])
        if prep_ok:
            s["settings"] = {"strategy": strategy, "mode": mode, "use_rewrite": use_rewrite}
            s["model"] = model
            s["pending"] = bool(generate_plan and ok)
            if generate_plan and not ok:
                st.warning("The plan was skipped because the model is not available: " + msg)

    if "prep" in s:
        render_prep()
        box = st.container()
        if s.get("pending"):
            s["pending"] = False
            with box:
                run_generation()
                render_plan()
        elif s.get("raw") is not None:
            with box:
                render_plan()

with tab_qa:
    st.caption("Ask about careers, skills, CVs and interviews. Answers combine the career documents with the job-postings "
               "database and live openings when the question names a role. They are written by Gemini; the fine-tuned "
               "model writes the plans in the other tab.")
    question = st.text_area(
        "Your question",
        value="What skills do I need to become a data scientist, and how many job openings are there right now?",
        height=80,
    )
    q1, q2, q3 = st.columns(3)
    prompt_name = q1.selectbox("Prompt", ["strict", "basic"],
                               help="strict = answer only from numbered sources, cite them, refuse when unsure")
    use_db = q2.checkbox("Use the job-postings database", value=True)
    use_api = q3.checkbox("Use live Adzuna openings", value=True)
    ask = st.button("Ask", type="primary", key="ask")

    if ask:
        s.pop("qa", None)
        try:
            with st.spinner("Rewriting the query, searching, reranking, writing the answer..."):
                result = answer_question(question, strategy=strategy, mode=mode, prompt=prompt_name,
                                         use_rewrite=use_rewrite, use_db=use_db, use_api=use_api)
            result["prompt"], result["strategy"], result["mode"] = prompt_name, strategy, mode
            s["qa"] = result
        except Exception as e:
            st.error("The question failed (" + type(e).__name__ + "): " + str(e)[:200])
    if "qa" in s:
        render_qa(s["qa"])

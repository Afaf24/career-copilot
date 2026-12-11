
import argparse
import json
import random
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(errors="replace")

from app.config import DATA_DIR
from app.ft_format import SYSTEM_PROMPT, build_user_prompt, market_text
from app.llm import generate
from app.retrieval import retrieve


OUT_DIR = DATA_DIR / "finetune"
OUT_DIR.mkdir(exist_ok=True)

RAW = OUT_DIR / "raw_examples.jsonl"
POOLS = OUT_DIR / "pools.json"
DB_PATH = DATA_DIR / "career.db"

N_NORMAL = 380
N_REFUSAL = 40

LEVELS = [
    "student",
    "career switcher",
    "junior professional",
]

GENERAL_SKILLS = [
    "communication",
    "teamwork",
    "python",
    "sql",
    "excel",
    "java",
    "git",
    "leadership",
]

NO_DATA_ROLES = [
    "Marine Biologist",
    "Pastry Chef",
    "Commercial Pilot",
    "Veterinarian",
    "Dentist",
    "Wedding Photographer",
    "Civil Engineer",
    "Professional Footballer",
    "Opera Singer",
    "Elementary School Teacher",
]

ROLES = {
    "Data Scientist": ["%data scientist%"],
    "Data Analyst": ["%data analyst%"],
    "Data Engineer": ["%data engineer%"],
    "Machine Learning Engineer": ["%machine learning%"],
    "Software Developer": [
        "%software developer%",
        "%software engineer%",
    ],
    "Web Developer": [
        "%web developer%",
        "%front end%",
        "%frontend%",
        "%front-end%",
    ],
    "Full-Stack Developer": [
        "%full stack%",
        "%full-stack%",
        "%fullstack%",
    ],
    "Backend Developer": [
        "%backend%",
        "%back end%",
        "%back-end%",
    ],
    "QA Engineer": [
        "%quality assurance%",
        "%qa engineer%",
        "%test engineer%",
        "%software tester%",
    ],
    "DevOps Engineer": [
        "%devops%",
        "%site reliability%",
    ],
    "Cloud Engineer": [
        "%cloud engineer%",
        "%cloud architect%",
    ],
    "Information Security Analyst": [
        "%security analyst%",
        "%cybersecurity%",
        "%information security%",
    ],
    "Database Administrator": [
        "%database administrator%",
        "%dba%",
    ],
    "Business Intelligence Analyst": [
        "%business intelligence%",
        "%bi developer%",
    ],
    "Mobile App Developer": [
        "%mobile developer%",
        "%ios developer%",
        "%android developer%",
    ],
    "Systems Analyst": [
        "%systems analyst%",
        "%system analyst%",
    ],
    "Java Developer": ["%java developer%"],
    "Python Developer": ["%python developer%"],
    "AI Engineer": [
        "%ai engineer%",
        "%artificial intelligence%",
    ],
}

FENCE = chr(96) * 3


# --------------------------------------------------
# SKILL NORMALIZATION
# --------------------------------------------------

def normalize_skill(skill):
    """
    Normalize skill names for case-insensitive,
    whitespace-insensitive comparison.

    Original display names are preserved separately.
    """
    return " ".join(
        str(skill).casefold().strip().split()
    )


# --------------------------------------------------
# JOB MARKET DATA
# --------------------------------------------------

def role_market(con, patterns):
    where = " OR ".join(
        ["LOWER(j.title) LIKE ?"] * len(patterns)
    )

    n = con.execute(
        "SELECT COUNT(*) FROM jobs j WHERE " + where,
        patterns,
    ).fetchone()[0]

    if n == 0:
        return 0, []

    rows = con.execute(
        "SELECT s.name, COUNT(*) AS c FROM jobs j "
        "JOIN job_skills js ON js.job_id = j.job_id "
        "JOIN skills s ON s.skill_id = js.skill_id "
        "WHERE (" + where + ") "
        "GROUP BY s.name "
        "ORDER BY c DESC LIMIT 20",
        patterns,
    ).fetchall()

    return n, [
        (name, round(100.0 * c / n))
        for name, c in rows
    ]


# --------------------------------------------------
# RETRIEVAL SOURCE POOLS
# --------------------------------------------------

def build_pools(roles):
    pools = {}

    for role in roles:
        seen = {}

        queries = [
            "skills and education needed to become a " + role,
            "what does a " + role + " do and how to get started",
        ]

        for q in queries:
            results = retrieve(
                q,
                strategy="recursive",
                mode="hybrid_rerank",
                top_k=6,
            )

            for c in results["final"]:
                seen[c["id"]] = {
                    "title": c["title"],
                    "page": c["page"],
                    "text": c["text"],
                }

        pools[role] = list(seen.values())

        print(
            "  source pool:",
            role,
            len(pools[role]),
            "chunks",
        )

    return pools


# --------------------------------------------------
# NORMAL TRAINING EXAMPLE PLAN
# --------------------------------------------------

def make_plan(roles_info, pools):
    rng = random.Random(42)

    role_names = sorted(roles_info)
    plan = []

    if not role_names:
        raise RuntimeError(
            "No eligible roles found. Check your career database."
        )

    for i in range(N_NORMAL):
        role = role_names[i % len(role_names)]

        n_jobs, market = roles_info[role]
        market12 = market[:12]

        names = [m for m, _ in market]

        skills = rng.sample(
            names,
            min(rng.randint(1, 5), len(names)),
        )

        if rng.random() < 0.3:
            extra = rng.choice(GENERAL_SKILLS)

            existing = {
                normalize_skill(s)
                for s in skills
            }

            if normalize_skill(extra) not in existing:
                skills.append(extra)

        rng.shuffle(skills)

        sources = rng.sample(pools[role], 3)
        level = rng.choice(LEVELS)

        # Normalized market skill lookup.
        market_keys = {
            normalize_skill(m)
            for m in market12
        }

        # Preserve the original user-provided skill spelling.
        matched = []
        matched_keys = set()

        for skill in skills:
            key = normalize_skill(skill)

            if key in market_keys and key not in matched_keys:
                matched.append(skill)
                matched_keys.add(key)

        # Missing skills are market skills not possessed
        # by the user.
        missing = [
            m
            for m in market12
            if normalize_skill(m) not in matched_keys
        ][:5]

        prompt = build_user_prompt(
            role,
            skills,
            level,
            sources,
            market_text(n_jobs, market12),
        )

        plan.append({
            "id": "n_%04d" % i,
            "role": role,
            "user_prompt": prompt,
            "matched": matched,
            "missing": missing,
        })

    return plan


# --------------------------------------------------
# TEACHER MODEL PROMPT
# --------------------------------------------------

def teacher_prompt(p):
    return (
        "You are writing the ideal answer for a Career & Skills "
        "Copilot training example.\n"
        "Use ONLY the numbered sources in the input. "
        "Source [4] is a job-postings database summary.\n"
        "Return ONLY valid JSON, no markdown, with exactly these keys:\n"
        '{"summary": "...", "why": {"<missing skill>": "..."}, '
        '"roadmap": [{"focus": "...", "action": "...", "weeks": 2}]}\n'
        "Rules:\n"
        "- summary: at most 2 sentences, tailored to the user's "
        "current skills and level, with at least one citation like [1] or [4].\n"
        "- why: one entry for EACH missing skill listed below, "
        "using the skill name exactly as the key. "
        "Each value is one sentence of at most 25 words on why "
        "the skill matters for this role, ending with a citation [n] "
        "to a source that supports it (use [4] for demand figures).\n"
        "- roadmap: 3 or 4 steps in learning order that cover "
        "the missing skills. focus is a short title, action is one "
        "concrete sentence of at most 25 words, weeks is an integer "
        "from 1 to 6.\n"
        "- Never invent statistics, salaries or facts that are not in the sources.\n\n"
        "INPUT:\n"
        + p["user_prompt"]
        + "\n\nMatched skills: "
        + (", ".join(p["matched"]) or "none")
        + "\nMissing skills (use exactly these as keys in why): "
        + ", ".join(p["missing"])
        + "\n"
    )


# --------------------------------------------------
# JSON PARSING
# --------------------------------------------------

def parse_json(text):
    text = text.strip()

    if text.startswith(FENCE):
        text = re.sub(
            r"^" + FENCE + r"[a-z]*\s*",
            "",
            text,
        )

        text = re.sub(
            r"\s*" + FENCE + r"$",
            "",
            text,
        )

    start = text.find("{")
    end = text.rfind("}")

    if start < 0 or end <= start:
        return None

    try:
        return json.loads(text[start:end + 1])
    except Exception:
        return None


# --------------------------------------------------
# CITATION VALIDATION
# --------------------------------------------------

def cite_numbers(text):
    return [
        int(x)
        for x in re.findall(r"\[(\d)\]", text)
    ]


def has_cite(text):
    if not isinstance(text, str):
        return False

    nums = cite_numbers(text)

    return (
        len(nums) > 0
        and all(1 <= n <= 4 for n in nums)
    )


# --------------------------------------------------
# TEACHER OUTPUT VALIDATION
# --------------------------------------------------

def validate(t, missing):
    if not isinstance(t, dict):
        return "not a JSON object"

    summary = t.get("summary")
    why = t.get("why")
    road = t.get("roadmap")

    if not isinstance(summary, str) or not has_cite(summary):
        return "summary needs a valid citation"

    if not isinstance(why, dict):
        return "why is missing"

    normalized_why = {}

    for key, value in why.items():
        normalized_key = normalize_skill(key)

        if normalized_key in normalized_why:
            return "duplicate why skill key"

        normalized_why[normalized_key] = value

    expected = {
        normalize_skill(s)
        for s in missing
    }

    if set(normalized_why) != expected:
        return "why keys differ from missing skills"

    for skill in missing:
        key = normalize_skill(skill)
        value = normalized_why[key]

        if not isinstance(value, str) or not has_cite(value):
            return "why needs a valid citation for " + skill

    if not isinstance(road, list) or not 3 <= len(road) <= 4:
        return "roadmap must have 3-4 steps"

    for r in road:
        if not isinstance(r, dict):
            return "roadmap step fields"

        if not all(
            k in r
            for k in ("focus", "action", "weeks")
        ):
            return "roadmap step fields"

        try:
            weeks = int(r["weeks"])
        except Exception:
            return "weeks is not a number"

        if not 1 <= weeks <= 6:
            return "weeks out of range"

        if not isinstance(r["action"], str):
            return "roadmap text"

        if not isinstance(r["focus"], str):
            return "roadmap text"

    return None


# --------------------------------------------------
# FINAL TRAINING EXAMPLE ASSEMBLY
# --------------------------------------------------

def assemble(role, matched, missing, t):
    why = {
        normalize_skill(k): v
        for k, v in t["why"].items()
    }

    priorities = [
        "high",
        "high",
        "medium",
        "medium",
        "low",
    ]

    missing_items = [
        {
            "skill": s,
            "priority": priorities[i],
            "why": why[normalize_skill(s)].strip(),
        }
        for i, s in enumerate(missing)
    ]

    roadmap = [
        {
            "step": i + 1,
            "focus": r["focus"].strip(),
            "action": r["action"].strip(),
            "weeks": int(r["weeks"]),
        }
        for i, r in enumerate(t["roadmap"])
    ]

    all_text = " ".join(
        [t["summary"]]
        + [m["why"] for m in missing_items]
        + [
            r["focus"] + " " + r["action"]
            for r in roadmap
        ]
    )

    obj = {
        "target_role": role,
        "summary": t["summary"].strip(),
        "matched_skills": matched,
        "missing_skills": missing_items,
        "roadmap": roadmap,
        "citations": sorted(set(cite_numbers(all_text))),
    }

    return json.dumps(
        obj,
        ensure_ascii=False,
    )


# --------------------------------------------------
# LOAD EXISTING RAW EXAMPLES
# --------------------------------------------------

def load_raw():
    if not RAW.exists():
        return []

    with open(RAW, encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


# --------------------------------------------------
# REFUSAL EXAMPLES
# --------------------------------------------------

def make_refusals(pools):
    rng = random.Random(7)

    all_chunks = [
        c
        for pool in pools.values()
        for c in pool
    ]

    if len(all_chunks) < 3:
        raise RuntimeError(
            "Not enough retrieval chunks to build refusal examples."
        )

    records = []

    for i in range(N_REFUSAL):
        role = NO_DATA_ROLES[
            i % len(NO_DATA_ROLES)
        ]

        skills = rng.sample(
            GENERAL_SKILLS,
            rng.randint(1, 4),
        )

        level = rng.choice(LEVELS)

        sources = rng.sample(all_chunks, 3)

        prompt = build_user_prompt(
            role,
            skills,
            level,
            sources,
            market_text(0, []),
        )

        answer = {
            "target_role": role,
            "summary": (
                "I could not find enough information about "
                "this role in the provided sources."
            ),
            "matched_skills": [],
            "missing_skills": [],
            "roadmap": [],
            "citations": [],
        }

        records.append({
            "id": "r_%04d" % i,
            "kind": "refusal",
            "role": role,
            "user_prompt": prompt,
            "assistant": json.dumps(
                answer,
                ensure_ascii=False,
            ),
            "meta": {
                "matched": [],
                "missing": [],
            },
        })

    return records


# --------------------------------------------------
# FINALIZE TRAIN / VALIDATION / TEST
# --------------------------------------------------

def finalize(pools):
    records = load_raw() + make_refusals(pools)

    # Check for duplicate IDs.
    ids = [r["id"] for r in records]

    if len(ids) != len(set(ids)):
        raise RuntimeError(
            "Duplicate example IDs detected. "
            "Finalization stopped to protect dataset integrity."
        )

    random.Random(123).shuffle(records)

    n = len(records)

    n_test = max(int(n * 0.1), 1)
    n_val = max(int(n * 0.1), 1)

    splits = {
        "test": records[:n_test],
        "val": records[n_test:n_test + n_val],
        "train": records[n_test + n_val:],
    }

    for name, items in splits.items():
        with open(
            OUT_DIR / (name + ".jsonl"),
            "w",
            encoding="utf-8",
        ) as f:

            for r in items:
                row = {
                    "messages": [
                        {
                            "role": "system",
                            "content": SYSTEM_PROMPT,
                        },
                        {
                            "role": "user",
                            "content": r["user_prompt"],
                        },
                        {
                            "role": "assistant",
                            "content": r["assistant"],
                        },
                    ],
                    "meta": {
                        "id": r["id"],
                        "kind": r["kind"],
                        "role": r["role"],
                        "matched": r["meta"]["matched"],
                        "missing": r["meta"]["missing"],
                    },
                }

                f.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                    ) + "\n"
                )

        kinds = {}

        for r in items:
            kinds[r["kind"]] = (
                kinds.get(r["kind"], 0) + 1
            )

        print(
            "  ",
            name + ".jsonl:",
            len(items),
            "examples",
            kinds,
        )

    print("Saved in", OUT_DIR)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="max new examples in this run",
    )

    ap.add_argument(
        "--finalize",
        action="store_true",
        help="build train/val/test from what exists",
    )

    args = ap.parse_args()

    con = sqlite3.connect(DB_PATH)

    roles_info = {}

    for role, patterns in ROLES.items():
        n, market = role_market(con, patterns)

        if n >= 15 and len(market) >= 12:
            roles_info[role] = (n, market)
        else:
            print(
                "  skipping role (too few postings):",
                role,
                n,
            )

    con.close()

    print("Roles used:", len(roles_info))

    pools = (
        json.load(open(POOLS, encoding="utf-8"))
        if POOLS.exists()
        else {}
    )

    missing_pools = [
        r
        for r in roles_info
        if r not in pools
    ]

    if missing_pools:
        print(
            "Building source pools (about 2-4 minutes)..."
        )

        pools.update(
            build_pools(missing_pools)
        )

        with open(
            POOLS,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                pools,
                f,
                ensure_ascii=False,
            )

    roles_info = {
        r: v
        for r, v in roles_info.items()
        if len(pools.get(r, [])) >= 3
    }

    if args.finalize:
        finalize(pools)
        return

    plan = make_plan(
        roles_info,
        pools,
    )

    done = {
        r["id"]
        for r in load_raw()
    }

    todo = [
        p
        for p in plan
        if p["id"] not in done
    ]

    print(
        "Planned:",
        len(plan),
        "| done:",
        len(done),
        "| remaining:",
        len(todo),
    )

    made = 0
    shown = False

    for p in todo:

        if args.limit and made >= args.limit:
            break

        record = None

        for attempt in range(3):
            try:
                response = generate(
                    teacher_prompt(p),
                    temperature=0.7,
                    max_tokens=1500,
                )

            except RuntimeError as e:
                print(
                    "Gemini stopped:",
                    str(e)[:200],
                )

                print(
                    "Run the script again later "
                    "to continue (progress is saved)."
                )

                return

            parsed = parse_json(response)

            err = (
                validate(parsed, p["missing"])
                if parsed
                else "no valid JSON"
            )

            if err is None:
                record = {
                    "id": p["id"],
                    "kind": "normal",
                    "role": p["role"],
                    "user_prompt": p["user_prompt"],
                    "assistant": assemble(
                        p["role"],
                        p["matched"],
                        p["missing"],
                        parsed,
                    ),
                    "meta": {
                        "matched": p["matched"],
                        "missing": p["missing"],
                    },
                }

                break

            print("   retry (" + err + ")")
            time.sleep(2)

        if record:
            with open(
                RAW,
                "a",
                encoding="utf-8",
            ) as f:

                f.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                    ) + "\n"
                )

            made += 1

            print(
                "["
                + str(len(done) + made)
                + "/"
                + str(len(plan))
                + "]",
                p["role"],
                "OK",
            )

            if not shown:
                shown = True

                print()
                print("--- first example of this run ---")
                print(p["user_prompt"])
                print()

                print(
                    json.dumps(
                        json.loads(record["assistant"]),
                        indent=2,
                        ensure_ascii=False,
                    )
                )

                print("---------------------------------")

        else:
            print(
                "[skipped]",
                p["id"],
                p["role"],
            )

        time.sleep(4)

    current_ids = {
        r["id"]
        for r in load_raw()
    }

    remaining = len([
        p
        for p in plan
        if p["id"] not in current_ids
    ])

    if remaining == 0:
        print()
        print(
            "All examples generated. "
            "Building train / val / test files..."
        )

        finalize(pools)

    else:
        print()
        print(
            "Remaining:",
            remaining,
            "- run the script again to continue.",
        )


if __name__ == "__main__":
    main()

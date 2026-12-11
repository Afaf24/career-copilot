import re
import sqlite3
from pathlib import Path

import pandas as pd

CSV_PATH = Path("data/postings.csv")
DB_PATH = Path("data/career.db")
MAX_ROWS = 40000
MIN_SKILLS = 2

SKILLS = {
    "language": ["python", "java", "javascript", "typescript", "c++", "c#", "golang", "rust", "kotlin", "swift", "php", "ruby", "scala", "sql", "bash", "matlab"],
    "web": ["react", "angular", "vue", "next.js", "node.js", "django", "flask", "fastapi", "spring boot", "asp.net", ".net", "html", "css", "rest api", "graphql"],
    "data_ai": ["machine learning", "deep learning", "nlp", "computer vision", "pytorch", "tensorflow", "scikit-learn", "pandas", "numpy", "spark", "hadoop", "tableau", "power bi", "etl", "data analysis", "data engineering", "statistics", "llm", "generative ai", "mlops"],
    "cloud_devops": ["aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ci/cd", "jenkins", "git", "linux", "ansible", "microservices"],
    "database": ["postgresql", "mysql", "mongodb", "redis", "oracle", "sql server", "sqlite", "elasticsearch", "snowflake", "nosql"],
    "practice": ["agile", "scrum", "unit testing", "system design", "api design", "cybersecurity", "devops"],
    "soft": ["communication", "leadership", "problem solving", "teamwork", "collaboration"],
}

NEEDED = [
    "job_id", "title", "company_name", "location", "description", "skills_desc",
    "formatted_experience_level", "formatted_work_type", "remote_allowed",
    "normalized_salary", "listed_time", "job_posting_url",
]

if not CSV_PATH.exists():
    raise SystemExit("Missing data/postings.csv - move the CSV into the data folder first.")

header = list(pd.read_csv(CSV_PATH, nrows=0).columns)
for required in ["job_id", "title", "description"]:
    if required not in header:
        raise SystemExit("CSV is missing required column: " + required + ". Columns found: " + ", ".join(header))

cols = [c for c in NEEDED if c in header]
print("Reading CSV (first", MAX_ROWS, "rows)...")
df = pd.read_csv(CSV_PATH, usecols=cols, nrows=MAX_ROWS, on_bad_lines="skip")
for c in NEEDED:
    if c not in df.columns:
        df[c] = None

df["job_id"] = pd.to_numeric(df["job_id"], errors="coerce")
df = df.dropna(subset=["job_id", "title", "description"]).copy()
df["job_id"] = df["job_id"].astype("int64")
df = df.drop_duplicates(subset=["job_id"])
df["listed_date"] = pd.to_datetime(df["listed_time"], unit="ms", errors="coerce").dt.strftime("%Y-%m-%d")
print("Rows scanned:", len(df))

patterns = []
for category, names in SKILLS.items():
    for name in names:
        pat = re.compile(r"(?<![a-z0-9+#.])" + re.escape(name) + r"(?![a-z0-9+#])")
        patterns.append((name, category, pat))

def clean(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value

jobs_rows = []
job_skill_pairs = []
print("Extracting skills (this can take 1-3 minutes)...")
for row in df.itertuples(index=False):
    text = (str(row.title) + " " + str(clean(row.skills_desc) or "") + " " + str(row.description)).lower()
    found = [name for name, category, pat in patterns if pat.search(text)]
    if len(found) < MIN_SKILLS:
        continue
    remote = clean(row.remote_allowed)
    salary = clean(row.normalized_salary)
    jobs_rows.append((
        int(row.job_id), str(row.title), clean(row.company_name), clean(row.location),
        clean(row.formatted_experience_level), clean(row.formatted_work_type),
        int(remote) if remote is not None else None,
        float(salary) if salary is not None else None,
        clean(row.listed_date), str(row.description)[:6000], clean(row.job_posting_url),
    ))
    for name in found:
        job_skill_pairs.append((int(row.job_id), name))

if DB_PATH.exists():
    DB_PATH.unlink()
con = sqlite3.connect(DB_PATH)
cur = con.cursor()
cur.executescript("""
CREATE TABLE jobs (
    job_id INTEGER PRIMARY KEY, title TEXT, company_name TEXT, location TEXT,
    experience_level TEXT, work_type TEXT, remote_allowed INTEGER,
    salary_yearly REAL, listed_date TEXT, description TEXT, url TEXT
);
CREATE TABLE skills (skill_id INTEGER PRIMARY KEY, name TEXT UNIQUE, category TEXT);
CREATE TABLE job_skills (job_id INTEGER, skill_id INTEGER, PRIMARY KEY (job_id, skill_id));
""")
cur.executemany("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?)", jobs_rows)
skill_ids = {}
for i, (name, category, pat) in enumerate(patterns, start=1):
    skill_ids[name] = i
    cur.execute("INSERT INTO skills VALUES (?,?,?)", (i, name, category))
cur.executemany("INSERT INTO job_skills VALUES (?,?)", [(j, skill_ids[n]) for j, n in job_skill_pairs])
cur.executescript("""
CREATE INDEX idx_jobs_title ON jobs(title);
CREATE INDEX idx_job_skills_skill ON job_skills(skill_id);
""")
con.commit()

print()
print("Jobs kept (>= 2 skills found):", len(jobs_rows))
print("Jobs with salary:", cur.execute("SELECT COUNT(*) FROM jobs WHERE salary_yearly IS NOT NULL").fetchone()[0])
print()
print("Top 15 skills overall:")
for name, n in cur.execute("""
    SELECT s.name, COUNT(*) AS n FROM job_skills js JOIN skills s ON s.skill_id = js.skill_id
    GROUP BY s.name ORDER BY n DESC LIMIT 15"""):
    print("  ", name, n)
print()
print("Top 8 skills for titles containing 'data':")
for name, n in cur.execute("""
    SELECT s.name, COUNT(*) AS n FROM jobs j
    JOIN job_skills js ON js.job_id = j.job_id JOIN skills s ON s.skill_id = js.skill_id
    WHERE LOWER(j.title) LIKE '%data%' GROUP BY s.name ORDER BY n DESC LIMIT 8"""):
    print("  ", name, n)
con.close()
print()
print("Saved:", DB_PATH)

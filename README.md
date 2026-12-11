# Career & Skills Copilot

A Streamlit application that compares a student's skills with real job postings, finds the gaps,
and writes a personalised learning plan that cites its evidence.

It combines three data sources (PDF documents, a SQLite job-postings database, the live Adzuna API),
a retrieval stack (two chunking strategies, Gemini embeddings, Qdrant, hybrid search, query rewriting,
Jina reranking), two prompts (strict and basic), and a QLoRA fine-tuned Qwen2.5-1.5B-Instruct model
served locally through Ollama. The technical report is in `docs/report.pdf`.

## Requirements

- Python 3.11 (tested with 3.11.9)
- Ollama (https://ollama.com) and about 4 GB of free RAM for the local model
- Internet access (Gemini, Jina, Qdrant Cloud and Adzuna are hosted services)
- Free accounts and keys: Google AI Studio (Gemini), Adzuna developer, Jina AI, Qdrant Cloud

Note: on Windows with Smart App Control enforced, native libraries such as torch, faiss and chromadb
can be blocked. The project therefore uses hosted services for embeddings, reranking and vector
search, and only the fine-tuned model runs locally. For the same reason the app is meant to run
locally and is not deployed to a hosting service.

## Setup

1. Create a virtual environment and install the packages (PowerShell):

   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   macOS or Linux: use `source .venv/bin/activate` instead of the second line.

2. Create your key file and fill it in (see `.env.example`; the real `.env` is never submitted):

   ```
   Copy-Item .env.example .env
   ```

3. Check that the keys work:

   ```
   python scripts\test_apis.py
   ```

4. Build the vector index once. This chunks the PDFs in `data/docs` two ways, embeds the chunks with
   Gemini and uploads them to your own Qdrant Cloud cluster (collections `career_fixed` and
   `career_recursive`). Embeddings are cached in `data/embed_cache.db`, and free-tier rate limits can
   make the first run slow:

   ```
   python scripts\build_index.py
   ```

5. The job-postings database `data/career.db` is included. To rebuild it, download the Kaggle
   LinkedIn job postings file as `data/postings.csv` and run `python scripts\build_db.py`.

6. Set up the fine-tuned model in Ollama.

   Option A (fast): download `career-copilot-v2-q8.gguf` (1.6 GB) from
   https://drive.google.com/file/d/1nrNedqAzB5XHtNPYtdohr8IlzVyHO21n/view?usp=sharing into `finetune/model/`, then run:

   ```
   cd finetune\model
   ollama create career-copilot-ft -f Modelfile.v2
   cd ..\..
   ```

   Option B (rebuild from the adapter): the LoRA adapter is in
   `finetune/results/kaggle_run/adapter.zip`. Unzip it, merge it into `Qwen/Qwen2.5-1.5B-Instruct`
   (`PeftModel.from_pretrained(...).merge_and_unload()`, then `save_pretrained`), convert the merged
   folder with llama.cpp (`python llama.cpp/convert_hf_to_gguf.py <merged> --outfile
   finetune/model/career-copilot-v2-q8.gguf --outtype q8_0`), then run the `ollama create` commands
   from option A.

   Optional, only for the base-versus-fine-tuned check: `ollama pull qwen2.5:1.5b`.

7. Test the model:

   ```
   python scripts\test_ollama.py career-copilot-ft
   ```

## Run the application

```
python -m streamlit run streamlit_app.py
```

Open http://localhost:8501. The sidebar shows "Model ready: career-copilot-ft" when Ollama is
running with the model registered.

## Demo instructions (20 minutes)

Before the demo:

- Plug in the laptop and close other heavy programs.
- Warm the model: `ollama run career-copilot-ft "hi"` (then type /bye).
- Run `python scripts\test_apis.py`, start the app, and run one plan beforehand so everything is cached.
- A full plan takes about one minute on a CPU laptop. Start it first and talk while it writes.
- Backup: keep screenshots or a short screen recording in case the internet fails.

| Time | Action | What to show or say |
| --- | --- | --- |
| 0:00 | Problem and value | Students do not know which skills employers ask for. The app compares their skills with real postings and writes a cited plan. |
| 1:00 | Technical architecture | Three sources feed one context for two models (Figure 1 in the report): the retrieval stack, Gemini and the local fine-tuned model. |
| 2:00 | Career plan tab: AI Engineer, skills python and sql, level student, click Analyze my profile | Section 1: share of postings per skill, marked HAVE or GAP. Section 2: live Adzuna openings. |
| 4:00 | Section 3 while the model writes | Evidence with page citations. Open "Retrieval details: before vs after reranking". |
| 6:00 | Section 4 appears | The fine-tuned model's plan, citations [1] to [4], and the "Database check" line. |
| 9:00 | Ask a question tab, strict prompt: "How long should an undergraduate student's resume be?" | Answer with a page citation. |
| 10:30 | "What share of Data Scientist job postings in the database mention python?" | A figure from the database. |
| 11:30 | "How many Data Scientist job openings are currently listed on the live job board?" | A live count from Adzuna. |
| 12:30 | "Who won the FIFA World Cup in 2022?" | Refusal: "I could not find this in the provided sources." |
| 13:30 | Switch the prompt to basic and repeat the resume question | Same answer without reliable citations. |
| 15:00 | Sidebar: change Retrieval mode, Chunking strategy, Query rewriting | The effect of each setting on the evidence shown. |
| 17:00 | Fine-tuning and evaluation | Fine-tuning: valid citations 2.5% to 100%, loss curve. Reranking did not help on our questions (negative result). Limitations. |
| 19:00 | Questions | |

## Reproduce the experiments

```
python scripts\build_questions.py          # 28 evaluation questions -> eval/questions.jsonl
python scripts\run_experiments.py all      # retrieval and prompt comparisons -> eval/results/
python scripts\check_ollama_models.py 12   # base vs fine-tuned through Ollama
```

Fine-tuning data: `python scripts\make_finetune_data.py` generates the examples with Gemini (`--limit N` caps a run), then `python scripts\make_finetune_data.py --finalize` builds the train, validation and test files in `data/finetune/` (already included). Training code with its
output: `finetune/train_qlora_kaggle.ipynb` (Kaggle T4 GPU). Training log, loss curve and the
42-example evaluation: `finetune/results/kaggle_run/`.

## Key results

- Fine-tuning, 42 held-out examples (base vs fine-tuned): valid citations 2.5% to 100%,
  missing-skills F1 0.01 to 0.97, matched skills exactly right 0% to 50%, correct refusals 0 of 2 to 2 of 2.
- Retrieval, 18 questions, source page in the top 5: fixed chunks 13, recursive hybrid + rerank 14,
  recursive dense 16, recursive hybrid without rerank 16. Reranking lowered page hit; hybrid ranked best.
- Prompts, 28 questions: strict 86% overall with 100% valid citations; basic 91% with 44% valid citations.

## Project layout

```
app/                 retrieval, RAG, database, API and model code
scripts/             build, index, data, experiment and test scripts
streamlit_app.py     the application
data/docs/           the 6 PDF documents
data/career.db       SQLite job-postings database
data/finetune/       train, validation and test examples (336 / 42 / 42)
finetune/            training notebook, Modelfile, results of both training runs
eval/                28 questions and all experiment results
docs/report.pdf      technical report
```

## Limitations

The system covers technology roles only. Evaluation sets are small, so differences of one or two
questions are not significant. A plan takes about one minute on a CPU laptop. See section 9 of the report.

## Data sources

U.S. Bureau of Labor Statistics Occupational Outlook Handbook (four occupation pages), World Economic
Forum Future of Jobs Report 2025, a resume guide, a Kaggle LinkedIn job postings dataset, and the Adzuna job search API.
## Responsible AI, privacy and AI assistance

- **Grounding and refusal:** answers cite numbered sources, and the strict prompt and the fine-tuned model refuse when the evidence is missing instead of guessing.
- **Privacy and security:** the job-postings data are public, and the app asks for no personal data (only a role, a skill list and an experience level). API keys are read from `.env`, which is never submitted; `.env.example` lists the names.
- **Resource use:** a 1.5B-parameter model fine-tuned with QLoRA (1.18% of the weights trained) runs locally on a CPU laptop, and embeddings are cached in `data/embed_cache.db`.
- **AI assistance:** AI coding assistants were used while building this project, including for drafting the report and README. The student reviewed the work and is responsible for the code, the experiments and the results.
- **Limits:** technology roles only, and small evaluation sets (see section 9 of the report).
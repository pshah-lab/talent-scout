# Talent Market Scout Agent

A human-in-the-loop agent, built with **LangGraph** and **LangChain**, that turns a hiring request
like *"Data Analyst, Bangalore"* into an evidence-backed talent market brief: how many jobs are open,
what they pay, which skills employers want, and how hard the role will be to hire.

It reads live postings from the [Adzuna](https://developer.adzuna.com/) jobs API. Every number in the
brief is computed in Python from those postings, and each insight lists the posting ids behind it.

## How it works

```
                 ┌──────────── clarify (interrupt) ◄───┐
                 ▼                                      │ not clear
  START ──► intake ──────────────────────────────────── ┤
                                                        │ clear
                                                        ▼
                         [review_plan (interrupt)] ◄── plan_search
                                    │                   │
                                    ▼                   ▼
                     tools ◄──► fetch_agent ◄── broaden_search
                                    │                   ▲
                                    ▼                   │ too few (max 2 retries)
                             collect_postings ──────────┘
                                    │ enough, or retries used up
                                    ▼  (Send: one per batch, in parallel)
                          analyse_batch x N ──► aggregate ──► write_brief ──► END
```

| Node | What it does |
|---|---|
| `intake` | LLM reads the request (and any answers) into role, location, country, seniority, work mode. Decides if it is clear. |
| `clarify` | **Pause.** `interrupt()` shows 1-3 questions; the run resumes with `Command(resume=answers)` and goes back to `intake`. At most 2 rounds, then it proceeds and records its assumptions. |
| `plan_search` | LLM drafts title variants, location, date range and a target count. |
| `review_plan` | *Optional second pause* (`--review-plan`): approve or edit the plan before fetching. |
| `fetch_agent` ⇄ `tools` | The model, with the `search_jobs` tool bound, decides which searches to run. `ToolNode` executes them. |
| `collect_postings` | Gathers results, removes duplicates (same id, or same title + employer + location + text). |
| `broaden_search` | If fewer than `MIN_POSTINGS` were found: more titles → older postings → wider area → description matching. At most 2 retries. |
| `analyse_batch` | Runs **in parallel** via the `Send` API, one per batch of 40 postings. The LLM marks each posting relevant or not and lists its skills. |
| `aggregate` | Pure Python: counts, recency, top employers, salary median and middle 50% (one currency, yearly), skills counted once per posting with variants merged. |
| `write_brief` | LLM writes the summary, insights, recommendations and outlook from the computed stats only. Code then adds confidence tags, the salary band and run notes, and flags any number in the text it cannot trace to the stats. |

The two required routing decisions are conditional edges: `route_after_intake` (clarify or skip)
and `route_after_collect` (enough postings, or broaden and fetch again).

### Design choices

- **The LLM reads, the code counts.** The model's job is per-posting judgement (is this a Data Analyst
  job? which skills does it ask for?). Medians, shares and counts are computed in Python, so numbers are
  exact and traceable. The brief-writing prompt gets only these numbers, and an audit step lists any
  number in the text that does not match them.
- **Structured output everywhere.** Every LLM call returns a Pydantic model (`scout/schemas.py`).
  Malformed output is retried with the validation error fed back, then sent to an optional fallback model.
- **Confidence tags** are set in code from how many postings back a finding: High ≥ 30, Medium 10-29,
  Low < 10, lowered one level when the search came back short of the target.
- **Salary hygiene.** Adzuna's *estimated* salaries are excluded (they are not employer data). Hourly,
  daily and monthly figures are converted to yearly; obvious outliers (over 5× from the median) are dropped.
- **Failures don't crash the run.** API errors are retried with backoff, then returned to the model as
  tool errors; if the model makes no tool calls, the plan's searches run directly; if a batch analysis
  fails, keyword matching is used for that batch. The brief notes keyword fallback and too few postings;
  API errors and skipped tool calls are recorded in `run_log.md`.
- **Long-term memory.** A LangGraph Store remembers each user's country and currency between runs
  (SQLite in the CLI, in-memory in the web UI).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then add your keys
```

You need an Adzuna key (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`) and an API key for one chat model. A new
Adzuna key is limited to 25 test calls; more access needs a card on file.
`LLM_MODEL` uses LangChain's `provider:model` format; install the matching provider package.

## Run

```bash
# Command line
python -m scout "Data Analyst, Bangalore"
python -m scout "Engineer, Texas"                       # asks clarifying questions
python -m scout "Data Analyst, Bangalore" --review-plan  # approve/edit the search plan first
python -m scout "Engineer, Texas" --answers "Software" "Austin" --out samples/engineer-texas

# Web UI
streamlit run app.py
```

Each run writes `brief.json`, `brief.md`, `postings.json` (every posting used, with links) and
`run_log.md` (questions asked and the search log) to `outputs/<request>/` or `--out`.

## Tests

```bash
pytest -q
```

The tests replace the chat model and the Adzuna API with offline fakes, so they need no keys. They cover
the clear path, the clarifying pause and resume, vague answers, few postings (broaden twice), more than
200 postings (batched), malformed LLM output, batch failure, API errors, a model that makes no tool calls,
the plan-review pause and the memory store.

## Samples

`samples/` holds two real runs: a clear request that goes straight through and an ambiguous one that
triggers the clarifying pause. Each folder has the brief (JSON and Markdown) and the run log.

## Known limitations

- Adzuna returns description excerpts (about 500 characters), not full ads, so skill counts undercount.
- Postings measure employer demand only; the hiring outlook cannot see candidate supply.
- Salary periods are inferred from the size of the number when an ad does not say.
- Pay is reported in the currency of the country searched; there is no currency conversion.
- Relevance and skill extraction depend on the LLM; a different model can give slightly different counts.
- The memory store remembers country and currency only.

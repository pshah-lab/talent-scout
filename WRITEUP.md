# Talent Market Scout Agent: write-up

## Architecture

The agent is one LangGraph `StateGraph` over a typed `ScoutState` (`scout/state.py`). The state is grouped
by stage: the raw request; what intake understood (role, location, country, seniority, currency,
assumptions); the clarification history; the search plan and every plan tried; the tool-calling messages
for the current fetch; the de-duplicated postings; the per-posting LLM extraction from parallel batches;
the computed stats; and the final brief. Fields that several steps add to (Q&A history, plans, batch
results, logs) use list-append reducers, so parallel batches can write without overwriting each other.

The main idea is to split judgement from arithmetic. The LLM does what needs reading: understanding the
request, planning searches, choosing tool calls, and deciding per posting whether it is relevant and
which skills it asks for. Python does everything numeric: counts, recency, the salary median and middle
50%, skill frequencies. The brief-writing step gets only those computed numbers plus the request context (role, location, your
answers, assumptions and search totals), and code then sets the
confidence tags, the salary band and run notes, and lists any number in the text it cannot trace back to
the stats. That is how every figure in the brief maps to specific posting ids.

The two required decisions are conditional edges. `route_after_intake` sends unclear requests to
`clarify`. `route_after_collect` either broadens the search (at most twice) or fans out analysis with
the `Send` API, one `analyse_batch` per 40 postings, running in parallel and merged by `aggregate`.
Fetching is a small `fetch_agent` ⇄ `ToolNode` loop: the jobs API is a `@tool` bound to the model, and the
model decides which title variants and how many pages to search.

## Human-in-the-loop

The agent pauses in `clarify` when intake cannot pin down the role or the location ("Engineer, Texas").
`interrupt()` stores the state through the `MemorySaver` checkpointer and returns the questions to the
caller. The CLI or web UI collects answers and calls `invoke(Command(resume=answers), config)` with the
same `thread_id`; the node re-runs, `interrupt()` now returns the answers, they are added to state and
the graph goes back to `intake`, which re-reads the request with them. A vague answer can trigger one more
round; after two rounds the agent proceeds with the most likely reading and records that as an assumption
in the brief. An optional second pause (`--review-plan`) lets the user approve or edit the search plan.

## Failure modes (honest)

- **Thin text.** Adzuna returns ~500-character excerpts, so skills mentioned late in an ad are missed and
  skill shares are understated.
- **Demand, not supply.** The hiring outlook reasons from posting volume, employer spread and pay, not
  from how many candidates exist, so "Hard to fill" is an informed guess.
- **Salary periods are inferred** from the size of the number when an ad does not state them; a low
  annual salary can be mistaken for a monthly one. Estimated salaries are excluded, which can leave few
  data points.
- **Relevance depends on the model.** Borderline titles (e.g. "Business Analyst" in a Data Analyst run)
  may be judged differently by different models, which changes counts.
- **Location matching** is Adzuna's: a city search can include nearby areas.
- **Free-tier limits can stop a run.** During testing, Gemini 3.8 Flash allowed 20 requests a day, which
  ran out partway through the samples, so the model was changed to Gemini 3.5 Flash-Lite.
- **Results vary between runs.** The model plans the searches, so the same request can fetch a different
  number of postings: two Texas runs returned 196 and 100.

## What's next

Full job descriptions (from a second source) for better skill extraction; candidate-supply signals for
the outlook; currency conversion; caching API results between runs; an evaluation set of hand-labelled
postings to measure relevance and skill-extraction accuracy; deployment of the web UI.

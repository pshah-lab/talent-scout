"""Graph nodes. Each node takes the state (or a Send payload) and returns a partial update.

Flow (see graph.py for the wiring):
  intake -> [clarify -> intake]* -> plan_search -> [review_plan] -> fetch_agent <-> tools
  -> collect_postings -> [broaden_search -> fetch_agent ...] -> analyse_batch (parallel) -> aggregate -> write_brief
"""
from __future__ import annotations

import copy
import json
import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from . import prompts
from .analysis import compute_stats
from .brief import assemble_brief, fallback_draft, render_markdown
from .config import ADZUNA_COUNTRIES, get_settings
from .llm import StructuredOutputError, get_chat_model, structured_call
from .normalize import canonical_skill, dedupe, keyword_skills
from .schemas import BatchAnalysis, BriefDraft, IntakeResult, SearchPlan
from .state import BatchInput, ScoutState
from .tools import search_jobs

log = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 3        # model turns with tool calls allowed per fetch attempt
MAX_POSTINGS_TO_ANALYSE = 600  # cost guard; most recent postings are kept
PREFS_NAMESPACE = "preferences"


def _user_id(config: RunnableConfig | None) -> str:
    return ((config or {}).get("configurable") or {}).get("user_id", "default")


# ====================================================================== 1. intake
def intake(state: ScoutState, config: RunnableConfig, *, store: BaseStore) -> dict[str, Any]:
    # `store` is injected by LangGraph (None when the graph was compiled without a store)
    """Read the request (and any clarification answers) into structured fields and
    decide whether we need to ask the user anything."""
    settings = get_settings()
    rounds = state.get("clarify_rounds", 0)

    # Long-term memory: preferences remembered from earlier runs for this user
    prefs: dict[str, Any] = {}
    if store is not None:
        item = store.get((PREFS_NAMESPACE, _user_id(config)), "defaults")
        prefs = item.value if item else {}

    qa = "\n".join(f"Q: {c['question']}\nA: {c['answer']}" for c in state.get("clarifications", []))
    user_msg = f"Hiring request: {state['request']}"
    if qa:
        user_msg += f"\n\nClarification answers so far:\n{qa}"
    if prefs:
        user_msg += f"\n\nThis user's saved preferences (use unless the request says otherwise): {json.dumps(prefs)}"

    system = prompts.INTAKE_SYSTEM.format(countries=", ".join(sorted(ADZUNA_COUNTRIES)))
    try:
        result = structured_call(IntakeResult, [SystemMessage(system), HumanMessage(user_msg)])
    except StructuredOutputError as exc:
        log.error("Intake failed: %s", exc)
        # Without the LLM, treat "role, location" literally and ask once if we have not asked yet
        role, _, loc = state["request"].partition(",")
        result = IntakeResult(role=role.strip() or None, location=loc.strip(), country_code=prefs.get("country"),
                              is_clear=rounds > 0, questions=["Which role, city and country should I research?"],
                              assumptions=["Request read literally because the language model was unavailable"])

    assumptions = list(result.assumptions)
    country = (result.country_code or "").lower() or None
    if country and country not in ADZUNA_COUNTRIES:
        assumptions.append(f"Country '{country}' is not covered by the jobs API")
        country = None
    is_clear = bool(result.is_clear and result.role and country)
    questions = [q for q in result.questions if q.strip()][:3]
    if not is_clear and not questions:
        questions = ["Which exact role and which city (or whole country) should I research?"]

    # Out of clarification rounds: proceed with the best reading and say so in the brief
    if not is_clear and rounds >= settings.max_clarify_rounds:
        country = country or prefs.get("country") or "in"
        assumptions.append(
            f"Request still ambiguous after {rounds} round(s) of questions; proceeded with "
            f"role '{result.role or state['request']}' in '{result.location or country.upper()}'"
        )
        is_clear = True

    currency = ADZUNA_COUNTRIES.get(country or "", None)
    if result.currency and currency and result.currency.upper() != currency:
        assumptions.append(f"Pay reported in {currency} (the jobs API's currency for this country); "
                           f"no conversion to {result.currency.upper()}")
    return {
        "role": result.role or state["request"],
        "location": result.location or "",
        "country": country,
        "seniority": result.seniority,
        "work_mode": result.work_mode,
        "currency": currency,
        "assumptions": assumptions,
        "is_clear": is_clear,
        "pending_questions": [] if is_clear else questions,
    }


def route_after_intake(state: ScoutState) -> str:
    """Decision 1: is the request clear? If not, pause and ask."""
    return "plan_search" if state.get("is_clear") else "clarify"


# ====================================================================== 2. clarify (HITL)
def clarify(state: ScoutState) -> dict[str, Any]:
    """Pause the graph and show the questions. `interrupt()` saves the state through
    the checkpointer and stops the run. When the caller resumes with
    Command(resume=answers), this node runs again from the top and interrupt()
    returns those answers instead of pausing."""
    questions = state["pending_questions"]
    answers = interrupt({"type": "clarify", "questions": questions, "round": state.get("clarify_rounds", 0) + 1})

    # Accept a dict {question: answer}, a list of answers, or one free-text answer
    if isinstance(answers, dict):
        pairs = [(q, str(answers.get(q, answers.get(str(i), "")))) for i, q in enumerate(questions)]
    elif isinstance(answers, (list, tuple)):
        pairs = [(q, str(a)) for q, a in zip(questions, answers)]
    else:
        pairs = [(" / ".join(questions), str(answers))]
    pairs = [(q, a.strip() or "(no answer)") for q, a in pairs]
    return {
        "clarifications": [{"question": q, "answer": a} for q, a in pairs],
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
    }


# ====================================================================== 3. plan
def _seed_fetch(plan: dict[str, Any], state: ScoutState) -> list:
    """Start a fresh tool-calling conversation for this fetch attempt."""
    brief = {"role": state.get("role"), "seniority": state.get("seniority"), "plan": plan}
    return [RemoveMessage(id=REMOVE_ALL_MESSAGES),
            SystemMessage(prompts.FETCH_SYSTEM),
            HumanMessage(f"Search plan:\n{json.dumps(brief, indent=2)}")]


def _clean_plan(plan: SearchPlan, state: ScoutState) -> dict[str, Any]:
    titles = []
    for t in plan.title_variants:
        if t.strip() and t.strip().lower() not in [x.lower() for x in titles]:
            titles.append(t.strip())
    d = plan.model_dump()
    d["title_variants"] = titles[:5] or [state.get("role") or state["request"]]
    d["country_code"] = state.get("country") or plan.country_code  # intake's country wins
    d["max_days_old"] = max(1, min(int(plan.max_days_old or 30), 90))
    d["target_postings"] = max(20, min(int(plan.target_postings or 100), 500))
    return d


def plan_search(state: ScoutState) -> dict[str, Any]:
    context = {k: state.get(k) for k in ("role", "location", "country", "seniority", "work_mode")}
    try:
        plan = structured_call(SearchPlan, [SystemMessage(prompts.PLAN_SYSTEM),
                                            HumanMessage(json.dumps(context))])
    except StructuredOutputError:
        plan = SearchPlan(title_variants=[state.get("role") or state["request"]], where=state.get("location") or "",
                          country_code=state.get("country") or "in", rationale="Default plan (LLM unavailable)")
    d = _clean_plan(plan, state)
    return {"plan": d, "plan_history": [d], "messages": _seed_fetch(d, state)}


def route_after_plan(state: ScoutState) -> str:
    return "review_plan" if state.get("review_plan") else "fetch_agent"


def review_plan(state: ScoutState) -> dict[str, Any]:
    """Optional second pause: the user approves the plan or edits it before we fetch.
    Resume with "approve" (or an empty value) or with a dict of fields to change,
    e.g. {"title_variants": ["data analyst", "bi analyst"], "where": "Pune"}."""
    decision = interrupt({"type": "plan_review", "plan": state["plan"]})
    if not isinstance(decision, dict) or not decision:
        return {}
    allowed = {"title_variants", "where", "max_days_old", "target_postings", "title_only"}
    edited = {**state["plan"], **{k: v for k, v in decision.items() if k in allowed}}
    if isinstance(edited["title_variants"], str):
        edited["title_variants"] = [t.strip() for t in edited["title_variants"].split(",") if t.strip()]
    edited = _clean_plan(SearchPlan(**edited), state)
    return {"plan": edited, "plan_history": [edited], "messages": _seed_fetch(edited, state)}


# ====================================================================== 4. fetch (tool calling)
def _tool_rounds(messages: list) -> int:
    return sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)


def fetch_agent(state: ScoutState) -> dict[str, Any]:
    """The model, with search_jobs bound as a tool, decides which searches to run."""
    messages = state.get("messages", [])
    if _tool_rounds(messages) >= MAX_TOOL_ROUNDS:
        return {}
    model = get_chat_model().bind_tools([search_jobs])
    try:
        response = model.invoke(messages)
    except Exception as exc:  # provider error: collect_postings falls back to direct searches
        log.error("Search model failed: %s", exc)
        response = AIMessage(content=f"Search model unavailable: {exc}")
    return {"messages": [response]}


def route_after_fetch_agent(state: ScoutState) -> str:
    last = state["messages"][-1] if state.get("messages") else None
    if isinstance(last, AIMessage) and last.tool_calls and _tool_rounds(state["messages"]) <= MAX_TOOL_ROUNDS:
        return "tools"
    return "collect_postings"


def collect_postings(state: ScoutState) -> dict[str, Any]:
    """Gather postings from this attempt's tool results, de-duplicate, and log."""
    plan = state["plan"]
    tool_msgs = [m for m in state.get("messages", []) if isinstance(m, ToolMessage)]
    log_lines: list[str] = []

    if not tool_msgs:
        # The model made no tool calls: run the plan's searches directly so the run still gets data
        log_lines.append("Model made no tool calls; ran the plan's searches directly")
        for i, title in enumerate(plan["title_variants"]):
            call = {"type": "tool_call", "id": f"direct-{i}", "name": "search_jobs",
                    "args": {"title": title, "where": plan["where"], "country": plan["country_code"],
                             "max_days_old": plan["max_days_old"], "title_only": plan.get("title_only", True),
                             "pages": max(1, min(5, plan["target_postings"] // 50))}}
            tool_msgs.append(search_jobs.invoke(call))

    new, totals = [], []
    for m in tool_msgs:
        art = m.artifact if isinstance(m.artifact, dict) else {}
        if art.get("error") or m.status == "error":
            log_lines.append(f"Search error: {art.get('error') or m.content}")
            continue
        new.extend(art.get("postings", []))
        totals.append({"query": art.get("query"), "where": art.get("where"), "total": art.get("total", 0)})
        log_lines.append(f"'{art.get('query')}' in '{art.get('where') or plan['country_code']}': "
                         f"{len(art.get('postings', []))} fetched of {art.get('total', 0)} matches")

    merged, dropped = dedupe(state.get("postings") or {}, new)
    attempt = state.get("fetch_attempts", 0) + 1
    log_lines.append(f"Attempt {attempt}: {len(new)} postings returned, {dropped} duplicates removed, "
                     f"{len(merged)} unique in total")
    return {"postings": merged, "fetch_attempts": attempt, "fetch_log": log_lines, "adzuna_totals": totals}


def route_after_collect(state: ScoutState):
    """Decision 2: enough postings? If not, broaden and fetch again (at most
    max_fetch_retries times). Otherwise fan out one analyse_batch per batch with Send."""
    settings = get_settings()
    postings = state.get("postings") or {}
    if len(postings) < settings.min_postings and state.get("fetch_attempts", 0) <= settings.max_fetch_retries:
        return "broaden_search"
    if not postings:
        return "aggregate"
    ordered = sorted(postings.values(), key=lambda p: p.get("created") or "", reverse=True)[:MAX_POSTINGS_TO_ANALYSE]
    size = settings.batch_size
    return [Send("analyse_batch", BatchInput(batch_index=i // size, role=state.get("role") or "",
                                             postings=ordered[i:i + size]))
            for i in range(0, len(ordered), size)]


def broaden_search(state: ScoutState) -> dict[str, Any]:
    prev = state["plan"]
    found = len(state.get("postings") or {})
    msg = (f"Role: {state.get('role')}. Previous plan: {json.dumps(prev)}. It found {found} unique postings; "
           f"we want at least {get_settings().min_postings}. This is retry {state.get('fetch_attempts', 1)}.")
    try:
        plan = _clean_plan(structured_call(SearchPlan, [SystemMessage(prompts.BROADEN_SYSTEM), HumanMessage(msg)]), state)
    except StructuredOutputError:
        plan = dict(prev)
    # Guarantee the new plan is at least as broad as the old one
    plan["title_variants"] = list(dict.fromkeys(prev["title_variants"] + plan["title_variants"]))[:6]
    plan["max_days_old"] = max(plan["max_days_old"], prev["max_days_old"])
    if plan == prev:  # nothing changed: apply the next step of a fixed ladder
        if prev["max_days_old"] < 90:
            plan["max_days_old"] = min(90, prev["max_days_old"] * 2)
        elif prev["where"]:
            plan["where"] = ""
        else:
            plan["title_only"] = False
        plan["rationale"] = "Broadened automatically"
    return {"plan": plan, "plan_history": [plan], "messages": _seed_fetch(plan, state)}


# ====================================================================== 5. analyse (parallel)
def analyse_batch(batch: BatchInput) -> dict[str, Any]:
    """Runs once per batch, in parallel. The LLM reads each posting; counting happens later in code."""
    postings = batch["postings"]
    listing = "\n\n".join(
        f"posting_id: {p['id']}\ntitle: {p['title']}\ncompany: {p['company']}\nlocation: {p['location']}\n"
        f"excerpt: {p['description'][:500]}" for p in postings)
    results: dict[str, dict[str, Any]] = {}
    try:
        out = structured_call(BatchAnalysis, [SystemMessage(prompts.BATCH_SYSTEM.format(role=batch["role"])),
                                              HumanMessage(listing)])
        ids = {p["id"] for p in postings}
        for a in out.postings:
            if a.posting_id in ids:  # ignore ids the model invented
                results[a.posting_id] = {**a.model_dump(), "skills": sorted({canonical_skill(s) for s in a.skills}),
                                         "method": "llm"}
    except StructuredOutputError as exc:
        log.error("Batch %s failed, using keyword fallback: %s", batch["batch_index"], exc)
    for p in postings:  # anything the model skipped (or the whole batch on failure)
        if p["id"] not in results:
            results[p["id"]] = {"posting_id": p["id"], "relevant": True, "seniority": "unknown",
                                "work_mode": "unknown", "method": "keyword",
                                "skills": keyword_skills(p["title"] + " " + p["description"])}
    return {"batch_results": list(results.values())}


def aggregate(state: ScoutState) -> dict[str, Any]:
    return {"stats": compute_stats(state.get("postings") or {}, state.get("batch_results", []),
                                   state.get("currency") or "?")}


# ====================================================================== 6. brief
def write_brief(state: ScoutState, config: RunnableConfig, *, store: BaseStore) -> dict[str, Any]:
    settings = get_settings()
    stats = state["stats"]
    # The LLM sees the numbers but not the long id lists (deep copy so state is not changed)
    llm_stats = copy.deepcopy({k: v for k, v in stats.items() if k != "relevant_posting_ids"})
    for s in llm_stats.get("skills", []):
        s.pop("posting_ids", None)
    for e in llm_stats.get("employers", {}).get("top", []):
        e.pop("posting_ids", None)
    llm_stats.get("salary", {}).pop("posting_ids", None)
    context = {"role": state.get("role"), "location": state.get("location") or "whole country",
               "country": state.get("country"), "seniority": state.get("seniority"),
               "clarifications": state.get("clarifications", []), "assumptions": state.get("assumptions", []),
               "search_attempts": state.get("fetch_attempts"), "adzuna_total_matches": state.get("adzuna_totals", [])}
    try:
        draft = structured_call(BriefDraft, [
            SystemMessage(prompts.BRIEF_SYSTEM),
            HumanMessage(f"CONTEXT:\n{json.dumps(context, indent=2)}\n\nSTATS:\n{json.dumps(llm_stats, indent=2)}")])
    except StructuredOutputError:
        draft = fallback_draft(stats, state.get("role") or "", state.get("location") or "")
    if stats.get("postings_relevant", 0) == 0:
        draft = fallback_draft(stats, state.get("role") or "", state.get("location") or "")

    brief = assemble_brief(draft, state, stats, settings)

    if store is not None and state.get("country"):  # remember this user's market for next time
        store.put((PREFS_NAMESPACE, _user_id(config)), "defaults",
                  {"country": state["country"], "currency": state.get("currency")})
    return {"brief": brief.model_dump(), "brief_markdown": render_markdown(brief, stats)}

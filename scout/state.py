"""The graph's shared state.

Every node receives the current state and returns a dict with only the fields it
changes. LangGraph merges that dict into the state. Fields wrapped in Annotated[...,
reducer] are merged with that reducer instead of being overwritten:
  - operator.add appends lists (used where several nodes or parallel batches add items)
  - add_messages appends chat messages and understands RemoveMessage (used to reset)
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class Clarification(TypedDict):
    question: str
    answer: str


class ScoutState(TypedDict, total=False):
    # ---- 1. Input -------------------------------------------------------------
    request: str                   # the raw hiring request, e.g. "Data Analyst, Bangalore"
    review_plan: bool              # if True, pause so the user can approve/edit the search plan

    # ---- 2. Understanding of the request (written by intake) -------------------
    role: str | None               # normalised role title
    location: str | None           # city/region as the user means it ("" = whole country)
    country: str | None            # Adzuna country code, e.g. "in", "us"
    seniority: str | None
    work_mode: str | None          # remote / hybrid / onsite / any
    currency: str | None           # currency we report pay in
    assumptions: list[str]         # anything we decided on the user's behalf

    # ---- 3. Human-in-the-loop clarification ------------------------------------
    is_clear: bool                 # intake's verdict: can we search without asking?
    pending_questions: list[str]   # 1-3 questions to show at the pause
    clarifications: Annotated[list[Clarification], operator.add]  # Q&A history
    clarify_rounds: int            # how many times we have paused to ask

    # ---- 4. Search plan and fetching --------------------------------------------
    plan: dict[str, Any]           # current SearchPlan (as a dict)
    plan_history: Annotated[list[dict[str, Any]], operator.add]  # every plan tried
    messages: Annotated[list[AnyMessage], add_messages]  # tool-calling conversation for the current attempt
    postings: dict[str, dict[str, Any]]  # deduplicated postings, keyed by posting id
    fetch_attempts: int            # 1 = first fetch, 2-3 = broadened retries
    fetch_log: Annotated[list[str], operator.add]  # one line per search call / error
    adzuna_totals: Annotated[list[dict[str, Any]], operator.add]  # Adzuna's total match count per query

    # ---- 5. Analysis -------------------------------------------------------------
    batch_results: Annotated[list[dict[str, Any]], operator.add]  # per-posting LLM extraction, from parallel batches
    stats: dict[str, Any]          # numbers computed in Python from postings + batch results

    # ---- 6. Output ----------------------------------------------------------------
    brief: dict[str, Any]          # final MarketBrief (as a dict)
    brief_markdown: str


class BatchInput(TypedDict):
    """What each parallel analyse_batch node receives through the Send API."""
    batch_index: int
    role: str
    postings: list[dict[str, Any]]

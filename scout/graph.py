"""Wires the nodes into a LangGraph StateGraph.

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
"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from . import nodes
from .state import ScoutState
from .tools import search_jobs


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState)

    g.add_node("intake", nodes.intake)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("review_plan", nodes.review_plan)
    g.add_node("fetch_agent", nodes.fetch_agent)
    # ToolNode runs the tool calls in the model's last message and appends ToolMessages.
    # handle_tool_errors turns unexpected exceptions into an error ToolMessage instead of crashing.
    g.add_node("tools", ToolNode([search_jobs], handle_tool_errors=True))
    g.add_node("collect_postings", nodes.collect_postings)
    g.add_node("broaden_search", nodes.broaden_search)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("aggregate", nodes.aggregate)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "intake")
    # Decision 1: clarify or skip
    g.add_conditional_edges("intake", nodes.route_after_intake, ["clarify", "plan_search"])
    g.add_edge("clarify", "intake")  # re-read the request with the answers added

    g.add_conditional_edges("plan_search", nodes.route_after_plan, ["review_plan", "fetch_agent"])
    g.add_edge("review_plan", "fetch_agent")

    # Tool-calling loop
    g.add_conditional_edges("fetch_agent", nodes.route_after_fetch_agent, ["tools", "collect_postings"])
    g.add_edge("tools", "fetch_agent")

    # Decision 2: enough postings, or broaden and fetch again; fan out batches with Send
    g.add_conditional_edges("collect_postings", nodes.route_after_collect,
                            ["broaden_search", "analyse_batch", "aggregate"])
    g.add_edge("broaden_search", "fetch_agent")

    g.add_edge("analyse_batch", "aggregate")  # waits for every parallel batch
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", END)

    # The checkpointer saves state after every step, which is what lets an interrupted
    # run resume on the same thread_id.
    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store)

"""Minimal web UI (Streamlit) that handles the clarifying pause and the optional plan review.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import uuid

import streamlit as st
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout.graph import build_graph

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="centered")


@st.cache_resource
def get_graph():
    # One graph (with its MemorySaver checkpointer and memory store) shared across reruns
    return build_graph(store=InMemoryStore())


graph = get_graph()
ss = st.session_state
ss.setdefault("thread_id", None)
ss.setdefault("result", None)


def advance(value):
    config = {"configurable": {"thread_id": ss.thread_id, "user_id": "web"}}
    with st.spinner("Working: searching postings and analysing the market..."):
        ss.result = graph.invoke(value, config)


st.title("Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed talent market brief from live job postings.")

with st.form("request"):
    request = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore")
    review = st.checkbox("Let me review the search plan before fetching")
    if st.form_submit_button("Research") and request.strip():
        ss.thread_id = str(uuid.uuid4())
        advance({"request": request.strip(), "review_plan": review})

result = ss.result
if result and result.get("__interrupt__"):
    payload = result["__interrupt__"][0].value
    if payload["type"] == "clarify":
        st.info("I need a bit more detail before searching.")
        with st.form("clarify"):
            answers = {q: st.text_input(q, key=f"q{i}-{payload['round']}") for i, q in enumerate(payload["questions"])}
            if st.form_submit_button("Continue"):
                advance(Command(resume=answers))
                st.rerun()
    elif payload["type"] == "plan_review":
        st.info("Here is the search plan. Approve it or edit it.")
        plan = payload["plan"]
        with st.form("plan"):
            titles = st.text_input("Job titles (comma separated)", ", ".join(plan["title_variants"]))
            where = st.text_input("Location (blank = whole country)", plan["where"])
            days = st.number_input("Postings from the last N days", 1, 90, plan["max_days_old"])
            if st.form_submit_button("Run search"):
                advance(Command(resume={"title_variants": titles, "where": where, "max_days_old": int(days)}))
                st.rerun()
elif result and result.get("brief_markdown"):
    st.markdown(result["brief_markdown"])
    st.download_button("Download brief (JSON)", json.dumps(result["brief"], indent=2, ensure_ascii=False),
                       file_name="brief.json")
    with st.expander("Search log"):
        st.write("\n".join(f"- {line}" for line in result.get("fetch_log", [])))

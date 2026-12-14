"""Command-line runner.

  python -m scout "Data Analyst, Bangalore"
  python -m scout "Engineer, Texas" --out samples/engineer-texas
  python -m scout "Data Analyst, Bangalore" --review-plan
  python -m scout "Engineer, Texas" --answers "Software engineer" "Austin only"   # scripted answers
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import uuid
from pathlib import Path

from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command

from .graph import build_graph


def _ask(payload: dict, scripted: list[str]):
    if payload["type"] == "clarify":
        print(f"\nI need a bit more detail (round {payload['round']}):")
        answers = {}
        for q in payload["questions"]:
            print(f"  ? {q}")
            if scripted:
                a = scripted.pop(0)
                print(f"    > {a}")
            else:
                a = input("    > ")
            answers[q] = a
        return answers
    if payload["type"] == "plan_review":
        print("\nSearch plan:\n" + json.dumps(payload["plan"], indent=2))
        titles = input("Press Enter to approve, or type comma-separated job titles to use instead: ").strip()
        where = input("Location (Enter to keep): ").strip()
        edits = {}
        if titles:
            edits["title_variants"] = titles
        if where:
            edits["where"] = where
        return edits or "approve"
    raise ValueError(f"Unknown pause type {payload['type']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("request", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--out", help="Folder for brief.json, brief.md, postings.json, run_log.md")
    parser.add_argument("--review-plan", action="store_true", help="Pause to approve or edit the search plan")
    parser.add_argument("--answers", nargs="*", default=None, help="Scripted answers to clarifying questions")
    parser.add_argument("--user", default="default", help="User id for remembered preferences")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    # httpx logs full request URLs at INFO, which include the Adzuna keys
    logging.getLogger("httpx").setLevel(logging.WARNING)

    out = Path(args.out or Path("outputs") / re.sub(r"[^a-z0-9]+", "-", args.request.lower()).strip("-"))
    out.mkdir(parents=True, exist_ok=True)
    scripted = list(args.answers) if args.answers is not None else []

    # The SQLite store keeps user preferences (country, currency) between runs
    with SqliteStore.from_conn_string(str(Path("outputs") / "memory.sqlite")) as store:
        store.setup()
        graph = build_graph(store=store)
        config = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": args.user}}

        result = graph.invoke({"request": args.request, "review_plan": args.review_plan}, config)
        while result.get("__interrupt__"):
            payload = result["__interrupt__"][0].value
            result = graph.invoke(Command(resume=_ask(payload, scripted)), config)

    (out / "brief.json").write_text(json.dumps(result["brief"], indent=2, ensure_ascii=False))
    (out / "brief.md").write_text(result["brief_markdown"])
    relevant = set(result["stats"].get("relevant_posting_ids", []))
    postings = [{**p, "relevant": p["id"] in relevant} for p in result.get("postings", {}).values()]
    (out / "postings.json").write_text(json.dumps(postings, indent=2, ensure_ascii=False))
    log_md = ["# Run log", "", f"Request: {args.request}", "", "## Questions asked"]
    log_md += [f"- Q: {c['question']}\n  A: {c['answer']}" for c in result.get("clarifications", [])] or ["- none"]
    log_md += ["", "## Search log"] + [f"- {line}" for line in result.get("fetch_log", [])]
    (out / "run_log.md").write_text("\n".join(log_md) + "\n")

    print("\n" + result["brief_markdown"])
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()

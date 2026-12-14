"""Offline stand-ins for the chat model and the Adzuna API, so the whole graph can be
tested without API keys or network access."""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from scout.schemas import BatchAnalysis, BriefDraft, InsightDraft, IntakeResult, PostingAnalysis, SearchPlan


def _text(messages) -> str:
    return "\n".join(str(m.content) for m in messages)


class FakeStructured:
    def __init__(self, model, schema):
        self.model, self.schema = model, schema

    def invoke(self, messages):
        self.model.calls.append(self.schema.__name__)
        if self.model.fail_schemas.get(self.schema.__name__, 0) > 0:
            self.model.fail_schemas[self.schema.__name__] -= 1
            raise ValueError("malformed output (simulated)")
        return getattr(self, "_" + self.schema.__name__)(messages)

    def _IntakeResult(self, messages):
        human = [m for m in messages if isinstance(m, HumanMessage)][-1].content
        request = human.split("\n")[0].replace("Hiring request: ", "")
        answers = re.findall(r"A: (.*)", human)
        if "Engineer, Texas" in request:
            useful = [a for a in answers if a.lower() not in ("not sure", "(no answer)", "")]
            if len(useful) < 2:
                return IntakeResult(role=None, location="Texas", country_code="us", is_clear=False,
                                    ambiguities=["engineer type", "state or city"],
                                    questions=["Which kind of engineer: software, civil or mechanical?",
                                               "The whole of Texas, or one city such as Austin or Houston?"])
            return IntakeResult(role="Software Engineer", location="Austin", country_code="us", is_clear=True,
                                assumptions=["Any seniority"])
        role, _, loc = request.partition(",")
        country = "us" if any(c in loc for c in ("Austin", "Texas", "Boise")) else "in"
        return IntakeResult(role=role.strip(), location=loc.strip(), country_code=country, is_clear=True,
                            assumptions=["Any seniority"])

    def _SearchPlan(self, messages):
        text = _text(messages)
        data = json.loads(re.search(r"\{.*\}", text, re.S).group(0)) if "Previous plan" not in text else None
        if data:  # plan_search
            return SearchPlan(title_variants=[data["role"], data["role"] + " II"], where=data["location"] or "",
                              country_code=data["country"], max_days_old=30, target_postings=100)
        prev = json.loads(re.search(r"Previous plan: (\{.*?\})\. It found", text, re.S).group(1))
        return SearchPlan(**{**prev, "max_days_old": min(90, prev["max_days_old"] * 2)})

    def _BatchAnalysis(self, messages):
        text = messages[-1].content
        out = []
        for block in text.split("posting_id: ")[1:]:
            fields = dict(line.split(": ", 1) for line in ("posting_id: " + block).strip().split("\n") if ": " in line)
            excerpt = fields.get("excerpt", "").lower()
            skills = [s for s in ("SQL", "Python", "Excel", "PowerBI", "Postgres", "Tableau") if s.lower() in excerpt]
            out.append(PostingAnalysis(posting_id=fields["posting_id"], relevant="driver" not in fields["title"].lower(),
                                       skills=skills, seniority="mid", work_mode="onsite"))
        return BatchAnalysis(postings=out)

    def _BriefDraft(self, messages):
        content = next(m.content for m in messages if "STATS:" in str(m.content))
        stats = json.loads(content.split("STATS:\n", 1)[1])
        n = stats["postings_relevant"]
        sal = stats["salary"]
        insights = [InsightDraft(dimension="demand", finding=f"{n} relevant postings found.", postings_count=n)]
        if sal.get("disclosed_count"):
            insights.append(InsightDraft(dimension="compensation",
                                         finding=f"Median pay is {sal['median_display']}.",
                                         postings_count=sal["disclosed_count"]))
        if stats["skills"]:
            s = stats["skills"][0]
            insights.append(InsightDraft(dimension="skills", finding=f"{s['skill']} appears in {s['postings']} postings.",
                                         postings_count=s["postings"]))
        return BriefDraft(summary=f"There are {n} relevant postings.", insights=insights,
                          recommended_title=stats.get("top_titles", ["Role"])[0],
                          top_skills=[s["skill"] for s in stats["skills"][:3]], outlook="Competitive",
                          outlook_reason=f"{n} postings from {stats['employers'].get('distinct_employers', 0)} employers.")


class FakeToolModel:
    """Imitates a model with tools bound: on a fresh attempt it calls search_jobs once
    per title variant, and after seeing the results it answers DONE."""

    def __init__(self, model):
        self.model = model

    def invoke(self, messages):
        if self.model.no_tool_calls:
            return AIMessage(content="I will not call tools.")
        if any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(content="DONE")
        plan = json.loads(messages[-1].content.split("Search plan:\n", 1)[1])["plan"]
        calls = [{"name": "search_jobs", "id": f"call_{i}", "type": "tool_call",
                  "args": {"title": t, "where": plan["where"], "country": plan["country_code"],
                           "max_days_old": plan["max_days_old"], "pages": 5,
                           "title_only": plan.get("title_only", True)}}
                 for i, t in enumerate(plan["title_variants"])]
        return AIMessage(content="", tool_calls=calls)


class FakeChatModel:
    def __init__(self):
        self.calls: list[str] = []
        self.fail_schemas: dict[str, int] = {}
        self.no_tool_calls = False

    def with_structured_output(self, schema):
        return FakeStructured(self, schema)

    def bind_tools(self, tools):
        return FakeToolModel(self)


# ---------------------------------------------------------------- fake Adzuna
SKILL_TEXT = ["SQL and Python", "Excel, PowerBI", "Postgres, SQL", "Tableau and Excel", "Python"]


def make_fake_search_page(volume: dict[str, int], fail: bool = False):
    """volume maps a location to how many postings exist there (default 120).
    Each title variant returns its own postings, plus some duplicates across variants."""
    now = datetime.now(timezone.utc)

    def fake(*, what, where, country, page=1, max_days_old=30, title_only=True, **_):
        if fail:
            from scout.adzuna import AdzunaError
            raise AdzunaError("HTTP 429 rate limited (simulated)")
        total = volume.get(where, 120)
        if not title_only:
            total += 10
        start = (page - 1) * 50
        results = []
        for i in range(start, min(start + 50, total)):
            dup = i % 10 == 0  # every 10th posting is the same ad under every title variant
            key = f"{where}-{i}" if dup else f"{where}-{what}-{i}"
            salary = {}
            if i % 3 == 0:
                salary = {"salary_min": 500_000 + 1000 * (i % 40), "salary_max": 800_000 + 1000 * (i % 40)}
            elif i % 3 == 1:
                salary = {"salary_min": 40_000, "salary_max": 40_000}   # monthly figure
            if i % 7 == 0:
                salary["salary_is_predicted"] = "1"
            results.append({
                "id": key if not dup else f"dup-{where}-{i}",
                "title": ("Delivery Driver" if i % 25 == 0 else what.title()) if not dup else "Shared Title",
                "company": {"display_name": f"Company {i % 12}"},
                "location": {"display_name": where or "Country"},
                "created": (now - timedelta(days=i % 40)).isoformat(),
                "description": f"Opening {i}. " + SKILL_TEXT[i % len(SKILL_TEXT)] + " required." if not dup
                               else "Shared ad. SQL required.",
                **salary,
            })
        return {"count": total, "results": results}

    return fake

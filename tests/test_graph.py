"""End-to-end graph tests with a fake model and fake jobs API (no keys, no network)."""
import uuid

from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout.graph import build_graph


def run(request, answers=None, review_plan=False, plan_edit=None, store=None):
    graph = build_graph(store=store)
    config = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": "u1"}}
    result = graph.invoke({"request": request, "review_plan": review_plan}, config)
    pauses = []
    answers = list(answers or [])
    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        pauses.append(payload)
        if payload["type"] == "clarify":
            resume = answers.pop(0) if answers else "not sure"
        else:
            resume = plan_edit or "approve"
        result = graph.invoke(Command(resume=resume), config)
    return result, pauses


def test_clear_request_goes_straight_through(fake_env):
    result, pauses = run("Data Analyst, Bangalore")
    assert pauses == []
    brief = result["brief"]
    assert brief["hiring_outlook"]["rating"] in ("Favourable", "Competitive", "Hard to fill")
    assert brief["run_notes"]["questions_and_answers"] == []
    assert result["fetch_attempts"] == 1
    stats = result["stats"]
    # every insight's count comes from the stats, and its evidence ids are real postings
    for ins in brief["insights"]:
        assert ins["postings_count"] <= stats["postings_relevant"]
        assert all(pid in result["postings"] for pid in ins["evidence_posting_ids"])
        assert ins["confidence"] in ("High", "Medium", "Low")
    # the irrelevant "Delivery Driver" ads were filtered out
    assert stats["postings_irrelevant"] > 0
    # predicted salaries excluded, monthly figures annualised
    assert stats["salary"]["predicted_excluded"] > 0
    assert stats["salary"]["periods_detected"].get("monthly", 0) > 0
    assert "## Insights" in result["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes(fake_env):
    answers = {"Which kind of engineer: software, civil or mechanical?": "Software",
               "The whole of Texas, or one city such as Austin or Houston?": "Austin"}
    result, pauses = run("Engineer, Texas", answers=[answers])
    assert len(pauses) == 1 and len(pauses[0]["questions"]) == 2
    assert result["role"] == "Software Engineer" and result["location"] == "Austin"
    qa = result["brief"]["run_notes"]["questions_and_answers"]
    assert [q["answer"] for q in qa] == ["Software", "Austin"]


def test_vague_answers_ask_again_then_proceed_with_assumption(fake_env):
    result, pauses = run("Engineer, Texas", answers=["not sure", "not sure"])
    assert len(pauses) == 2  # MAX_CLARIFY_ROUNDS
    assert any("still ambiguous" in a for a in result["brief"]["run_notes"]["assumptions"])
    assert "brief" in result


def test_few_postings_broadens_at_most_twice(fake_env):
    _, set_volume = fake_env
    set_volume({"Boise": 4})
    result, _ = run("Glassblower, Boise")
    assert result["fetch_attempts"] == 3          # first fetch + 2 retries
    assert len(result["plan_history"]) == 3
    assert result["plan_history"][1]["max_days_old"] > result["plan_history"][0]["max_days_old"]
    caveats = " ".join(result["brief"]["run_notes"]["data_caveats"])
    assert "directional" in caveats
    assert all(i["confidence"] != "High" for i in result["brief"]["insights"])


def test_large_volume_is_batched(fake_env):
    _, set_volume = fake_env
    set_volume({"Bangalore": 250})
    result, _ = run("Data Analyst, Bangalore")
    assert result["stats"]["postings_fetched"] > 200
    assert len(result["batch_results"]) == result["stats"]["postings_analysed"]
    model = fake_env[0]
    assert model.calls.count("BatchAnalysis") >= 5  # > 200 postings / 40 per batch


def test_malformed_llm_output_is_retried(fake_env):
    model, _ = fake_env
    model.fail_schemas = {"BriefDraft": 2, "SearchPlan": 1}
    result, _ = run("Data Analyst, Bangalore")
    assert model.calls.count("BriefDraft") == 3
    assert result["brief"]["summary"].startswith("There are")


def test_batch_failure_falls_back_to_keywords(fake_env):
    model, _ = fake_env
    model.fail_schemas = {"BatchAnalysis": 999}
    result, _ = run("Data Analyst, Bangalore")
    assert result["stats"]["keyword_fallback_used"] == result["stats"]["postings_analysed"]
    assert result["stats"]["skills"]  # keyword matching still finds skills


def test_api_errors_do_not_crash(fake_env):
    _, set_volume = fake_env
    set_volume(fail=True)
    result, _ = run("Data Analyst, Bangalore")
    assert result["stats"]["postings_fetched"] == 0
    assert result["brief"]["hiring_outlook"]["rating"]
    assert any("Search error" in line for line in result["fetch_log"])


def test_model_without_tool_calls_still_fetches(fake_env):
    model, _ = fake_env
    model.no_tool_calls = True
    result, _ = run("Data Analyst, Bangalore")
    assert result["stats"]["postings_fetched"] > 0
    assert any("no tool calls" in line for line in result["fetch_log"])


def test_plan_review_pause_applies_edits(fake_env):
    result, pauses = run("Data Analyst, Bangalore", review_plan=True,
                         plan_edit={"title_variants": "data analyst, bi analyst", "where": "Pune"})
    assert pauses[0]["type"] == "plan_review"
    assert result["plan_history"][-1]["title_variants"] == ["data analyst", "bi analyst"]
    assert result["plan_history"][-1]["where"] == "Pune"


def test_store_remembers_country(fake_env):
    store = InMemoryStore()
    run("Data Analyst, Bangalore", store=store)
    item = store.get(("preferences", "u1"), "defaults")
    assert item.value == {"country": "in", "currency": "INR"}

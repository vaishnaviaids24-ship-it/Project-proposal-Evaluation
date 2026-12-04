import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import rag  # noqa: E402
from app.constraints import CONFIG_CITATION, check_hard_constraints  # noqa: E402
from app.rubric import get_topics, load_rubric  # noqa: E402
from app.scoring import compute_scores, decide  # noqa: E402
from app.validation import build_valid_set, unsupported_criteria, validate_review  # noqa: E402

RUBRIC = load_rubric()


def test_rubric_weights_sum_to_100():
    assert sum(c["weight"] for c in RUBRIC["criteria"]) == 100
    assert {t["owner"] for t in get_topics(RUBRIC)} == {"analyst", "technical", "budget"}


def test_markdown_sections_and_citations():
    text = "# Guide\n\n## 3. Budget\n\n### 3.2 Caps\nThe cap is 50,000.\n"
    chunks = rag.chunk_sections("Guide.md", rag.sections_from_text(text, markdown=True))
    cites = {c["citation"] for c in chunks}
    assert "[Source: Guide.md, Section 3.2]" in cites


def test_page_citation():
    assert rag.citation_for("A.pdf", 5, None) == "[Source: A.pdf, Page 5]"


def test_chunk_split_respects_size():
    pieces = rag.split_text("word " * 1000, 300, 50)
    assert all(len(p) <= 300 for p in pieces) and len(pieces) > 1


def test_hard_constraints_flag_budget_duration_and_sections():
    p = {"content": "Problem only.", "budget_total": 90000, "duration_weeks": 24}
    v, missing = check_hard_constraints(p, RUBRIC)
    ids = {x["id"] for x in v}
    assert {"budget_cap", "duration_cap", "missing_section_budget"} <= ids
    assert missing == []


def test_missing_budget_is_missing_info_not_violation():
    v, missing = check_hard_constraints({"content": "", "duration_weeks": 5}, RUBRIC)
    assert any("budget" in m.lower() for m in missing)


def test_validation_removes_invented_citations():
    docs = [{"citation": "[Source: Budget_Policy.md, Section 1]"}]
    review = {"criterion_scores": {"budget_feasibility": {"score": 7, "citations": [
        "Source: budget_policy.md, section 1", "[Source: Fake.pdf, Page 9]"]}},
        "risks": [], "violations": [{"text": "x", "citations": ["[Source: Fake.pdf, Page 9]"]}],
        "document_conflicts": []}
    removed = validate_review(review, build_valid_set(docs))
    assert removed.count("[Source: Fake.pdf, Page 9]") == 2
    assert review["criterion_scores"]["budget_feasibility"]["citations"] == ["[Source: Budget_Policy.md, Section 1]"]
    assert review["violations"][0]["citations"] == []

    review2 = {"criterion_scores": {"a": {"score": 5, "citations": []}}}
    validate_review(review2, build_valid_set([]))
    assert unsupported_criteria(review2) == ["a"]
    assert CONFIG_CITATION


def _review(score):
    return {"criterion_scores": {c["id"]: {"score": score, "justification": "", "citations": []} for c in RUBRIC["criteria"]}}


def test_weighted_total_and_unscored():
    owners = {"analyst": _review(10), "technical": _review(10), "budget": _review(10)}
    assert compute_scores(RUBRIC, owners)["weighted_total"] == 100.0
    s = compute_scores(RUBRIC, {"analyst": _review(10), "technical": None, "budget": _review(10)})
    assert "technical_feasibility" in s["unscored"] and s["weighted_total"] < 100


def test_never_auto_approve_with_blocking_or_review_needed():
    th = RUBRIC["thresholds"]
    assert decide(95, 0, False, False, th) == "recommend_approve"
    assert decide(95, 1, False, False, th) == "revise_and_resubmit"
    assert decide(95, 0, True, False, th) == "needs_human_review"
    assert decide(95, 0, False, True, th) == "needs_human_review"
    assert decide(40, 0, False, False, th) == "reject"


def test_a2a_server_protocol(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from a2a_server import server

    monkeypatch.setattr(server, "_run_review", lambda payload: {"verdict": "revise", "summary": "ok"})
    c = TestClient(server.app)
    assert c.get("/.well-known/agent-card.json").json()["skills"][0]["id"] == "technical_review"
    assert c.post("/", json={"jsonrpc": "2.0", "id": "1", "method": "nope"}).json()["error"]["code"] == -32601
    assert c.post("/", json={"jsonrpc": "2.0", "id": "2", "method": "message/send",
                             "params": {"message": {"parts": []}}}).json()["error"]["code"] == -32602
    body = {"jsonrpc": "2.0", "id": "3", "method": "message/send", "params": {
        "message": {"parts": [{"kind": "data", "data": {"proposal": {}, "topics": []}}]},
        "configuration": {"blocking": True}}}
    res = c.post("/", json=body).json()
    assert res["id"] == "3" and res["result"]["status"]["state"] == "completed"
    assert res["result"]["artifacts"][0]["parts"][0]["data"]["verdict"] == "revise"
    got = c.post("/", json={"jsonrpc": "2.0", "id": "4", "method": "tasks/get",
                            "params": {"id": res["result"]["id"]}}).json()
    assert got["result"]["status"]["state"] == "completed"
    miss = c.post("/", json={"jsonrpc": "2.0", "id": "5", "method": "tasks/get", "params": {"id": "x"}}).json()
    assert miss["error"]["code"] == -32001

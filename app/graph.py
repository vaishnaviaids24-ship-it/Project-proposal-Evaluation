"""LangGraph workflow: shared state, nodes, conditional routing, human-in-the-loop interrupt."""
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import a2a_client, config, rag
from .constraints import check_hard_constraints
from .reviewers import run_review
from .rubric import get_topics, load_rubric, topics_for
from .scoring import compute_scores, decide
from .validation import build_valid_set, unsupported_criteria, validate_review

RUBRIC = load_rubric()
TOPICS = get_topics(RUBRIC)
SCALE = RUBRIC.get("scale_max", 10)
OWNERS = {"analyst": "proposal_analysis", "technical": "technical_review", "budget": "budget_review"}


class EvalState(TypedDict, total=False):
    proposal_id: str
    student_details: Dict[str, Any]
    proposal_content: Dict[str, Any]
    retrieved_documents: List[dict]
    retrieved_evidence: Dict[str, List[dict]]
    proposal_analysis: Optional[dict]
    technical_review: Optional[dict]
    budget_review: Optional[dict]
    a2a_response: Optional[dict]
    evaluation_scores: Optional[dict]
    identified_constraints: List[dict]
    conflicting_verdicts: List[dict]
    final_recommendation: Optional[dict]
    human_approval_status: str
    workflow_status: str
    # extras
    escalation_reasons: List[str]
    missing_info: List[str]
    errors: List[str]
    mentor_feedback: Optional[dict]


def _uniq(items):
    seen, out = set(), []
    for i in items:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def _evidence_for(state, topics):
    ev = state.get("retrieved_evidence", {})
    return {t["id"]: ev.get(t["id"], []) for t in topics}


def _compact(review: Optional[dict]) -> Optional[dict]:
    if not review:
        return None
    return {"verdict": review["verdict"], "summary": review["summary"],
            "risks": [r["text"] for r in review["risks"]],
            "violations": [v["text"] for v in review["violations"]],
            "missing_information": review["missing_information"],
            "scores": {k: v["score"] for k, v in review["criterion_scores"].items()}}


# ------------------------------------------------------------------ nodes
def n_submission(state: EvalState):
    violations, missing = check_hard_constraints(state["proposal_content"], RUBRIC)
    return {"workflow_status": "submitted", "identified_constraints": violations, "missing_info": missing,
            "escalation_reasons": [], "errors": [], "conflicting_verdicts": [],
            "human_approval_status": "pending"}


def n_retrieval(state: EvalState):
    evidence, seen, errors = {}, {}, list(state.get("errors", []))
    for t in TOPICS:
        try:
            chunks = rag.retrieve(t["query"], config.TOP_K)
        except Exception as e:  # noqa: BLE001
            chunks = []
            errors.append(f"Retrieval failed for '{t['name']}': {e}")
        evidence[t["id"]] = chunks
        for c in chunks:
            seen[c["id"]] = c
    reasons = list(state.get("escalation_reasons", []))
    if not seen:
        reasons.append("No departmental documents could be retrieved; evaluation would be unsupported. "
                       "Ingest the guidelines, rubric, budget policy and resources documents first.")
    return {"retrieved_evidence": evidence, "retrieved_documents": list(seen.values()),
            "workflow_status": "evidence_retrieved", "errors": errors, "escalation_reasons": reasons}


def route_after_retrieval(state: EvalState) -> str:
    return "proposal_analyst" if state.get("retrieved_documents") else "human_escalation"


def _local_or_fail(state, owner, prior, label):
    topics = topics_for(RUBRIC, owner)
    try:
        review = run_review(owner, state["proposal_content"], topics, _evidence_for(state, topics), prior, SCALE)
        return review, None
    except Exception as e:  # noqa: BLE001
        return None, f"{label} failed: {e}"


def n_analyst(state: EvalState):
    review, err = _local_or_fail(state, "analyst", None, "Proposal Analyst")
    out = {"proposal_analysis": review, "workflow_status": "analysis_done"}
    if err:
        out["errors"] = state.get("errors", []) + [err]
        out["escalation_reasons"] = state.get("escalation_reasons", []) + [err]
    return out


def n_technical(state: EvalState):
    topics = topics_for(RUBRIC, "technical")
    res = a2a_client.request_review(
        state["proposal_content"], topics, _evidence_for(state, topics),
        {"analyst": _compact(state.get("proposal_analysis"))}, SCALE)
    review = res.pop("review", None)
    out = {"technical_review": review, "a2a_response": res, "workflow_status": "technical_review_done"}
    if review is None:
        msg = f"Remote Technical Reviewer unavailable ({res['status']}): {res['error']}"
        out["errors"] = state.get("errors", []) + [msg]
        out["escalation_reasons"] = state.get("escalation_reasons", []) + [msg]
    return out


def route_after_technical(state: EvalState) -> str:
    if state.get("technical_review") is None and config.A2A_FALLBACK_LOCAL:
        return "technical_local_fallback"
    return "budget_reviewer"


def n_technical_fallback(state: EvalState):
    review, err = _local_or_fail(state, "technical", {"analyst": _compact(state.get("proposal_analysis"))},
                                 "Local technical fallback")
    reasons = state.get("escalation_reasons", []) + ["Technical review was produced by the LOCAL fallback, not the remote A2A specialist."]
    out = {"technical_review": review, "escalation_reasons": reasons}
    if err:
        out["errors"] = state.get("errors", []) + [err]
        out["escalation_reasons"] = reasons + [err]
    return out


def n_budget(state: EvalState):
    prior = {"analyst": _compact(state.get("proposal_analysis")), "technical": _compact(state.get("technical_review"))}
    review, err = _local_or_fail(state, "budget", prior, "Budget Reviewer")
    out = {"budget_review": review, "workflow_status": "budget_review_done"}
    if err:
        out["errors"] = state.get("errors", []) + [err]
        out["escalation_reasons"] = state.get("escalation_reasons", []) + [err]
    return out


def n_combine(state: EvalState):
    reviews = {o: state.get(k) for o, k in OWNERS.items()}
    return {"evaluation_scores": compute_scores(RUBRIC, reviews), "workflow_status": "reviews_combined"}


def n_conflicts(state: EvalState):
    reviews = {o: state.get(k) for o, k in OWNERS.items() if state.get(k)}
    conflicts, reasons = [], list(state.get("escalation_reasons", []))
    has_constraint = bool(state.get("identified_constraints")) or any(r["violations"] for r in reviews.values())

    verdicts = {o: r["verdict"] for o, r in reviews.items()}
    for a in verdicts:
        for b in verdicts:
            if a < b and {verdicts[a], verdicts[b]} == {"approve", "reject"}:
                res = "resolved: most restrictive verdict applies because a mandatory constraint is violated" \
                    if has_constraint else "unresolved"
                conflicts.append({"type": "verdict", "between": [a, b],
                                  "detail": f"{a} says '{verdicts[a]}', {b} says '{verdicts[b]}'", "resolution": res})
                if res == "unresolved":
                    reasons.append(f"Unresolved verdict conflict between {a} and {b}.")
    for o, r in reviews.items():
        for c in r["document_conflicts"]:
            conflicts.append({"type": "document", "reported_by": o, "detail": c["text"],
                              "citations": c["citations"], "resolution": "unresolved"})
            reasons.append(f"Conflicting requirements in documents (reported by {o}): {c['text']}")
        for text in r["conflicts_with_other_reviewers"]:
            conflicts.append({"type": "cross_reviewer", "reported_by": o, "detail": text, "resolution": "unresolved"})
            reasons.append(f"{o} disagrees with another reviewer: {text}")
    for m in state.get("missing_info", []):
        reasons.append(f"Missing information: {m}")
    for o, r in reviews.items():
        for m in r["missing_information"]:
            reasons.append(f"Missing information noted by {o}: {m}")
    return {"conflicting_verdicts": conflicts, "escalation_reasons": _uniq(reasons),
            "workflow_status": "conflicts_checked"}


def n_validate(state: EvalState):
    valid = build_valid_set(state.get("retrieved_documents", []))
    reasons = list(state.get("escalation_reasons", []))
    reviews = {o: state.get(k) for o, k in OWNERS.items() if state.get(k)}
    out: Dict[str, Any] = {}
    for o, r in reviews.items():
        removed = validate_review(r, valid)
        if removed:
            reasons.append(f"{o}: removed {len(removed)} citation(s) that do not match any retrieved passage: {removed}")
        uns = unsupported_criteria(r)
        if uns:
            reasons.append(f"{o}: no supporting evidence for criteria: {', '.join(uns)}")
        out[OWNERS[o]] = r
    empty = [t["name"] for t in TOPICS if not state.get("retrieved_evidence", {}).get(t["id"])]
    if empty:
        reasons.append("No relevant passages retrieved for: " + "; ".join(empty))

    constraints = [c for c in state.get("identified_constraints", []) if c["origin"] == "deterministic"]
    for o, r in reviews.items():
        for i, v in enumerate(r["violations"]):
            cited = bool(v["citations"])
            constraints.append({"id": f"{o}_violation_{i + 1}", "text": v["text"], "origin": o,
                                "citations": v["citations"], "severity": "blocking" if cited else "unverified"})
            if not cited:
                reasons.append(f"{o} claimed a violation without a verifiable citation: {v['text']}")

    # recompute scores after citation cleanup so evidence_status is reflected
    scores = compute_scores(RUBRIC, {o: state.get(k) if o not in reviews else reviews[o] for o, k in OWNERS.items()})
    blocking = [c for c in constraints if c["severity"] == "blocking"]
    reasons = _uniq(reasons)
    decision = decide(scores["weighted_total"], len(blocking), bool(reasons), bool(scores["unscored"]),
                      RUBRIC["thresholds"])
    rationale = f"Weighted score {scores['weighted_total']}/100."
    if blocking:
        rationale += f" {len(blocking)} mandatory constraint violation(s) prevent approval."
    if scores["unscored"]:
        rationale += f" Unscored criteria: {', '.join(scores['unscored'])}."
    if reasons:
        rationale += f" {len(reasons)} item(s) need human attention."
    out.update({
        "evaluation_scores": scores, "identified_constraints": constraints, "escalation_reasons": reasons,
        "final_recommendation": {"decision": decision, "weighted_score": scores["weighted_total"],
                                 "rationale": rationale, "blocking_constraints": [c["text"] for c in blocking],
                                 "requires_human_review": bool(reasons), "auto_approved": False,
                                 "reviewer_verdicts": {o: r["verdict"] for o, r in reviews.items()}},
        "workflow_status": "awaiting_mentor_approval",
    })
    return out


def route_after_validation(state: EvalState) -> str:
    return "human_escalation" if state.get("escalation_reasons") else "mentor_approval"


def n_escalation(state: EvalState):
    rec = state.get("final_recommendation") or {
        "decision": "needs_human_review", "weighted_score": None,
        "rationale": "Automated evaluation could not be completed; " + "; ".join(state.get("escalation_reasons", [])),
        "blocking_constraints": [], "requires_human_review": True, "auto_approved": False, "reviewer_verdicts": {}}
    return {"final_recommendation": rec, "workflow_status": "escalated_awaiting_mentor"}


def n_mentor(state: EvalState):
    """Runs only after the human decision was injected via update_state (graph interrupts before this node)."""
    status = state.get("human_approval_status", "pending")
    return {"workflow_status": "completed" if status != "pending" else state.get("workflow_status", "awaiting_mentor_approval")}


def build_graph():
    g = StateGraph(EvalState)
    g.add_node("proposal_submission", n_submission)
    g.add_node("document_retrieval", n_retrieval)
    g.add_node("proposal_analyst", n_analyst)
    g.add_node("technical_reviewer", n_technical)
    g.add_node("technical_local_fallback", n_technical_fallback)
    g.add_node("budget_reviewer", n_budget)
    g.add_node("combine_reviews", n_combine)
    g.add_node("conflict_resolution", n_conflicts)
    g.add_node("evidence_validation", n_validate)
    g.add_node("human_escalation", n_escalation)
    g.add_node("mentor_approval", n_mentor)

    g.add_edge(START, "proposal_submission")
    g.add_edge("proposal_submission", "document_retrieval")
    g.add_conditional_edges("document_retrieval", route_after_retrieval,
                            {"proposal_analyst": "proposal_analyst", "human_escalation": "human_escalation"})
    g.add_edge("proposal_analyst", "technical_reviewer")
    g.add_conditional_edges("technical_reviewer", route_after_technical,
                            {"technical_local_fallback": "technical_local_fallback", "budget_reviewer": "budget_reviewer"})
    g.add_edge("technical_local_fallback", "budget_reviewer")
    g.add_edge("budget_reviewer", "combine_reviews")
    g.add_edge("combine_reviews", "conflict_resolution")
    g.add_edge("conflict_resolution", "evidence_validation")
    g.add_conditional_edges("evidence_validation", route_after_validation,
                            {"human_escalation": "human_escalation", "mentor_approval": "mentor_approval"})
    g.add_edge("human_escalation", "mentor_approval")
    g.add_edge("mentor_approval", END)
    # The graph pauses here; a mentor decision resumes it (see service.apply_approval).
    return g.compile(checkpointer=MemorySaver(), interrupt_before=["mentor_approval"])

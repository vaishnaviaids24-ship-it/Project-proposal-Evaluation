"""Service layer: run evaluations and apply mentor decisions."""
import uuid
from datetime import datetime, timezone

from . import store
from .graph import build_graph

GRAPH = build_graph()
DECISIONS = {"approved", "rejected", "changes_requested"}
AWAITING = {"awaiting_mentor_approval", "escalated_awaiting_mentor"}


def _cfg(pid: str) -> dict:
    return {"configurable": {"thread_id": pid}}


def new_proposal_id() -> str:
    return f"PROP-{datetime.now(timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"


def register(proposal: dict) -> str:
    pid = new_proposal_id()
    student = {"name": proposal.get("student_name"), "email": proposal.get("student_email"),
               "student_id": proposal.get("student_id"), "department": proposal.get("department"),
               "mentor_email": proposal.get("mentor_email")}
    store.save_result(pid, {"proposal_id": pid, "student_details": student, "proposal_content": proposal,
                            "workflow_status": "queued", "human_approval_status": "pending"})
    return pid


def run_evaluation(pid: str) -> dict:
    saved = store.load_result(pid)
    init = {"proposal_id": pid, "student_details": saved["student_details"],
            "proposal_content": saved["proposal_content"], "workflow_status": "running"}
    store.save_result(pid, {**saved, "workflow_status": "running"})
    try:
        result = GRAPH.invoke(init, _cfg(pid))
    except Exception as e:  # noqa: BLE001
        result = {**saved, "workflow_status": "failed", "errors": [f"{type(e).__name__}: {e}"]}
    store.save_result(pid, result)
    store.append_csv(result, "evaluated")
    return result


def apply_approval(pid: str, decision: str, mentor: str, comments: str, override_reason: str = "") -> dict:
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {sorted(DECISIONS)}")
    saved = store.load_result(pid)
    if saved is None:
        raise KeyError(pid)
    if saved.get("workflow_status") not in AWAITING:
        raise ValueError(f"proposal is not awaiting mentor approval (status: {saved.get('workflow_status')})")
    blocking = [c for c in saved.get("identified_constraints", []) if c.get("severity") == "blocking"]
    if decision == "approved" and blocking and not override_reason.strip():
        raise PermissionError("Mandatory constraints are violated; approval requires an explicit override_reason.")
    cfg = _cfg(pid)
    if not GRAPH.get_state(cfg).next:  # checkpoint lost (e.g. server restart): rebuild from the saved result
        GRAPH.update_state(cfg, saved, as_node="human_escalation")
    GRAPH.update_state(cfg, {
        "human_approval_status": decision,
        "mentor_feedback": {"mentor": mentor, "comments": comments, "override_reason": override_reason or None,
                            "decided_at": datetime.now(timezone.utc).isoformat()}})
    result = GRAPH.invoke(None, cfg)
    store.save_result(pid, result)
    store.append_csv(result, f"mentor_{decision}")
    return result

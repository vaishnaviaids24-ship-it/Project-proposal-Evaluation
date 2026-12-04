"""Persistence: one JSON file per proposal + a CSV log of evaluation outcomes."""
import csv
import json
import re
import threading
from datetime import datetime, timezone
from typing import List, Optional

from . import config

_LOCK = threading.Lock()
CSV_PATH = config.RESULTS_DIR / "evaluations.csv"


def _path(pid: str):
    return config.RESULTS_DIR / f"{re.sub(r'[^A-Za-z0-9_.-]', '', pid)}.json"


def save_result(pid: str, state: dict) -> None:
    with _LOCK:
        _path(pid).write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")


def load_result(pid: str) -> Optional[dict]:
    p = _path(pid)
    if not p.exists():
        return None
    with _LOCK:
        return json.loads(p.read_text(encoding="utf-8"))


def list_results() -> List[dict]:
    out = []
    for p in sorted(config.RESULTS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        rec = s.get("final_recommendation") or {}
        out.append({"proposal_id": s.get("proposal_id"), "title": (s.get("proposal_content") or {}).get("title"),
                    "workflow_status": s.get("workflow_status"), "decision": rec.get("decision"),
                    "weighted_score": rec.get("weighted_score"), "human_approval_status": s.get("human_approval_status")})
    return out


def append_csv(state: dict, event: str) -> None:
    rec = state.get("final_recommendation") or {}
    student = state.get("student_details") or {}
    row = [datetime.now(timezone.utc).isoformat(), event, state.get("proposal_id"),
           (state.get("proposal_content") or {}).get("title"), student.get("name"), student.get("email"),
           rec.get("weighted_score"), rec.get("decision"), bool(state.get("escalation_reasons")),
           state.get("human_approval_status"), state.get("workflow_status")]
    with _LOCK:
        new = not CSV_PATH.exists()
        with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["timestamp", "event", "proposal_id", "title", "student", "email", "weighted_score",
                            "recommendation", "escalated", "human_status", "workflow_status"])
            w.writerow(row)

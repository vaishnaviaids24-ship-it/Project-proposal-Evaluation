"""CrewAI agents (Proposal Analyst, Technical Reviewer, Budget Reviewer).

run_review() is used by the main app (analyst, budget) and by the separate A2A service (technical).
"""
from __future__ import annotations

import json
import re
from typing import List, Optional

from crewai import Agent, Crew, Process, Task

from .llm import get_llm

SPECS = {
    "analyst": {
        "role": "Proposal Analyst",
        "goal": "Understand the student proposal and judge it against departmental guidelines and the rubric, using only retrieved evidence.",
        "backstory": "You are a senior faculty reviewer who reads project proposals for a university department. You never judge without citing the supplied documents.",
        "focus": [
            "Identify the problem statement and objectives and whether they are clear and measurable.",
            "Evaluate innovation, originality and practical usefulness.",
            "Examine the proposed solution.",
            "Identify expected outcomes and deliverables.",
            "Check compliance with departmental guidelines and submission requirements.",
        ],
    },
    "technical": {
        "role": "Technical Reviewer",
        "goal": "Judge technical feasibility, technology choices, timeline realism and whether departmental infrastructure supports the project.",
        "backstory": "You are a senior engineer who mentors student projects and knows what a student team can realistically build in one term.",
        "focus": [
            "Evaluate technical feasibility and whether the proposed stack is suitable.",
            "Identify technical risks and implementation difficulties.",
            "Evaluate the timeline and milestones.",
            "Check that available hardware/software/infrastructure supports the project.",
            "List missing technical information.",
        ],
    },
    "budget": {
        "role": "Budget Reviewer",
        "goal": "Judge the cost estimate against departmental budget policy and available resources.",
        "backstory": "You are a department finance officer who checks project budgets for policy compliance and avoidable spending.",
        "focus": [
            "Analyze hardware, software, cloud, API and deployment costs.",
            "Compare costs with resources the department already provides.",
            "Identify unnecessary expenses and free/open-source alternatives.",
            "Identify budget policy violations.",
        ],
    },
}

SCHEMA = """Return ONLY one JSON object (no markdown fences, no commentary) shaped exactly like:
{
  "summary": "2-4 sentence assessment",
  "verdict": "approve" | "revise" | "reject",
  "criterion_scores": {
    "<criterion_id>": {"score": <number 0-%(scale)s>, "justification": "...", "citations": ["[Source: ...]"]}
  },
  "strengths": ["..."],
  "risks": [{"text": "...", "citations": []}],
  "violations": [{"text": "breach of a MANDATORY requirement stated in the documents", "citations": ["[Source: ...]"]}],
  "missing_information": ["..."],
  "document_conflicts": [{"text": "two retrieved passages contradict each other", "citations": ["[Source: ...]", "[Source: ...]"]}],
  "conflicts_with_other_reviewers": ["..."],
  "recommendations": ["..."]
}"""

RULES = """RULES
- Ground every judgement in the EVIDENCE below. Cite using the citation strings EXACTLY as printed (e.g. [Source: file.md, Section 3.2]).
- NEVER invent documents, page numbers, sections or citations. Only cite strings that appear in the EVIDENCE.
- If a topic says EVIDENCE UNAVAILABLE, say so in the justification, leave citations empty, and do not claim the documents say anything.
- If retrieved passages contradict each other, report it under document_conflicts.
- Score only the criteria listed under SCORED CRITERIA (use their ids). Use the full 0-%(scale)s range; 0 means unacceptable.
- Use "violations" only for a breach of a mandatory requirement that is stated in a cited passage."""


def format_proposal(p: dict) -> str:
    lines = [
        f"Title: {p.get('title', '')}",
        f"Estimated total budget: {p.get('budget_total')}",
        f"Duration (weeks): {p.get('duration_weeks')}",
        f"Technology stack: {', '.join(p.get('tech_stack') or []) or 'not stated'}",
    ]
    if p.get("budget_breakdown"):
        lines.append("Budget breakdown: " + json.dumps(p["budget_breakdown"]))
    lines += ["", "PROPOSAL TEXT:", (p.get("content") or "")[:12000]]
    return "\n".join(lines)


def format_evidence(topics: List[dict], evidence: dict) -> str:
    out = []
    for t in topics:
        out.append(f"### Topic: {t['name']} (id={t['id']})")
        chunks = evidence.get(t["id"]) or []
        if not chunks:
            out.append("EVIDENCE UNAVAILABLE: no relevant passage was retrieved.")
        for c in chunks:
            out.append(f"{c['citation']}\n{c['text']}")
        out.append("")
    return "\n".join(out)


def build_prompt(kind, proposal, topics, evidence, prior, scale_max) -> str:
    spec = SPECS[kind]
    scored = [t for t in topics if t["scored"]]
    parts = [
        f"You are the {spec['role']}.",
        "YOUR RESPONSIBILITIES:\n- " + "\n- ".join(spec["focus"]),
        RULES % {"scale": scale_max},
        "SCORED CRITERIA:\n" + "\n".join(f"- id={t['id']}: {t['name']}" for t in scored),
        "EVIDENCE (retrieved from departmental documents):\n" + format_evidence(topics, evidence),
        "PROPOSAL:\n" + format_proposal(proposal),
    ]
    if prior:
        parts.append(
            "FINDINGS FROM OTHER REVIEWERS (collaborate: build on them, and list anything you disagree with "
            "under conflicts_with_other_reviewers):\n" + json.dumps(prior, indent=2)[:6000]
        )
    parts.append(SCHEMA % {"scale": scale_max})
    return "\n\n".join(parts)


def extract_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start:end + 1])
    raise ValueError("no JSON object in model output")


def _clamp(v, hi) -> Optional[float]:
    try:
        return max(0.0, min(float(hi), float(v)))
    except (TypeError, ValueError):
        return None


def _items(lst) -> List[dict]:
    out = []
    for it in lst or []:
        if isinstance(it, str):
            out.append({"text": it, "citations": []})
        elif isinstance(it, dict):
            out.append({"text": str(it.get("text", "")), "citations": [str(c) for c in it.get("citations") or []]})
    return out


def normalize_review(raw: dict, topics: List[dict], scale_max: float) -> dict:
    scored_ids = {t["id"] for t in topics if t["scored"]}
    scores = {}
    for cid, entry in (raw.get("criterion_scores") or {}).items():
        if cid not in scored_ids:
            continue
        if not isinstance(entry, dict):
            entry = {"score": entry}
        sc = _clamp(entry.get("score"), scale_max)
        if sc is None:
            continue
        scores[cid] = {
            "score": round(sc, 1),
            "justification": str(entry.get("justification", "")),
            "citations": [str(c) for c in entry.get("citations") or []],
        }
    verdict = str(raw.get("verdict", "revise")).lower()
    if verdict not in ("approve", "revise", "reject"):
        verdict = "revise"
    return {
        "summary": str(raw.get("summary", "")),
        "verdict": verdict,
        "criterion_scores": scores,
        "strengths": [str(s) for s in raw.get("strengths") or []],
        "risks": _items(raw.get("risks")),
        "violations": _items(raw.get("violations")),
        "missing_information": [str(s) for s in raw.get("missing_information") or []],
        "document_conflicts": _items(raw.get("document_conflicts")),
        "conflicts_with_other_reviewers": [str(s) for s in raw.get("conflicts_with_other_reviewers") or []],
        "recommendations": [str(s) for s in raw.get("recommendations") or []],
    }


def run_review(kind: str, proposal: dict, topics: List[dict], evidence: dict,
               prior: Optional[dict] = None, scale_max: float = 10) -> dict:
    spec = SPECS[kind]
    prompt = build_prompt(kind, proposal, topics, evidence, prior, scale_max)
    agent = Agent(role=spec["role"], goal=spec["goal"], backstory=spec["backstory"],
                  llm=get_llm(), allow_delegation=False, verbose=False)
    last_err = None
    for attempt in range(2):
        desc = prompt if attempt == 0 else prompt + "\n\nYour previous reply was not valid JSON. Reply with ONLY the JSON object."
        task = Task(description=desc, expected_output="One valid JSON object following the schema.", agent=agent)
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        out = crew.kickoff()
        text = getattr(out, "raw", None) or str(out)
        try:
            review = normalize_review(extract_json(text), topics, scale_max)
            review["agent"] = spec["role"]
            return review
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise RuntimeError(f"{spec['role']} did not return valid JSON: {last_err}")

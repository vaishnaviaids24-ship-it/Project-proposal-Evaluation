"""Deterministic hard-constraint checks (from config/rubric.json), independent of any LLM."""
from typing import List, Tuple

CONFIG_CITATION = "[Source: rubric.json, hard_constraints]"


def check_hard_constraints(proposal: dict, rubric: dict) -> Tuple[List[dict], List[str]]:
    hc = rubric.get("hard_constraints", {})
    cur = rubric.get("currency", "")
    violations, missing = [], []

    def add(cid, text):
        violations.append(
            {"id": cid, "text": text, "severity": "blocking", "origin": "deterministic",
             "citations": [CONFIG_CITATION]}
        )

    budget = proposal.get("budget_total")
    if budget is None:
        missing.append("Total estimated budget was not provided.")
    elif "max_budget" in hc and float(budget) > float(hc["max_budget"]):
        add("budget_cap", f"Estimated budget {budget:,.0f} {cur} exceeds the maximum of {hc['max_budget']:,.0f} {cur}.")

    weeks = proposal.get("duration_weeks")
    if weeks is None:
        missing.append("Project duration (weeks) was not provided.")
    elif "max_duration_weeks" in hc and int(weeks) > int(hc["max_duration_weeks"]):
        add("duration_cap", f"Duration {weeks} weeks exceeds the maximum of {hc['max_duration_weeks']} weeks.")

    text = (proposal.get("content") or "").lower()
    for section, keywords in hc.get("required_sections", {}).items():
        if not any(k in text for k in keywords):
            add(f"missing_section_{section.replace(' ', '_')}", f"Required section '{section}' appears to be missing.")
    return violations, missing

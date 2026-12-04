"""Markdown report for a finished evaluation."""


def to_markdown(s: dict) -> str:
    p = s.get("proposal_content") or {}
    rec = s.get("final_recommendation") or {}
    lines = [f"# Evaluation report: {p.get('title', s.get('proposal_id'))}",
             f"- Proposal ID: {s.get('proposal_id')}",
             f"- Student: {(s.get('student_details') or {}).get('name')}",
             f"- Status: {s.get('workflow_status')} | Mentor decision: {s.get('human_approval_status')}",
             f"- Recommendation: **{rec.get('decision')}** (score {rec.get('weighted_score')}/100, never auto-approved)",
             f"- Rationale: {rec.get('rationale')}", ""]
    sc = s.get("evaluation_scores") or {}
    if sc:
        lines += ["## Scores", "| Criterion | Weight | Score /10 | Evidence | Citations |", "|---|---:|---:|---|---|"]
        for c in sc["criteria"]:
            lines.append(f"| {c['name']} | {c['weight']}% | {c['score']} | {c['evidence_status']} | {' '.join(c['citations']) or '—'} |")
        lines.append("")
    if s.get("identified_constraints"):
        lines.append("## Constraints / violations")
        for c in s["identified_constraints"]:
            lines.append(f"- [{c['severity']}] {c['text']} {' '.join(c.get('citations', []))}")
        lines.append("")
    for key, title in (("proposal_analysis", "Proposal Analyst"), ("technical_review", "Technical Reviewer (A2A)"),
                       ("budget_review", "Budget Reviewer")):
        r = s.get(key)
        if r:
            lines += [f"## {title}", f"Verdict: **{r['verdict']}**", r["summary"], ""]
            for rec_ in r.get("recommendations", []):
                lines.append(f"- {rec_}")
            lines.append("")
    if s.get("conflicting_verdicts"):
        lines.append("## Conflicts")
        lines += [f"- ({c['type']}) {c['detail']} → {c['resolution']}" for c in s["conflicting_verdicts"]]
        lines.append("")
    if s.get("escalation_reasons"):
        lines.append("## Escalated to human reviewer because")
        lines += [f"- {r}" for r in s["escalation_reasons"]]
    a2a = s.get("a2a_response")
    if a2a:
        lines += ["", "## A2A exchange",
                  f"request_id={a2a.get('request_id')} response_id={a2a.get('response_id')} task_id={a2a.get('task_id')} "
                  f"status={a2a.get('status')} latency={a2a.get('latency_s')}s"]
    return "\n".join(lines)

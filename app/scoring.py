"""Weighted scoring and the (never-automatic) recommendation rule."""


def compute_scores(rubric: dict, reviews: dict) -> dict:
    scale = rubric.get("scale_max", 10)
    rows, total, unscored = [], 0.0, []
    for c in rubric["criteria"]:
        review = reviews.get(c["owner"]) or {}
        entry = (review.get("criterion_scores") or {}).get(c["id"])
        if entry is None:
            unscored.append(c["id"])
            rows.append({"id": c["id"], "name": c["name"], "weight": c["weight"], "owner": c["owner"],
                         "score": None, "weighted": 0.0, "justification": "Not scored by reviewer.",
                         "citations": [], "evidence_status": "unavailable"})
            continue
        weighted = c["weight"] * entry["score"] / scale
        total += weighted
        rows.append({"id": c["id"], "name": c["name"], "weight": c["weight"], "owner": c["owner"],
                     "score": entry["score"], "weighted": round(weighted, 2),
                     "justification": entry.get("justification", ""),
                     "citations": entry.get("citations", []),
                     "evidence_status": entry.get("evidence_status", "unchecked")})
    return {"criteria": rows, "weighted_total": round(total, 1), "max": 100, "unscored": unscored}


def decide(total: float, blocking: int, needs_review: bool, unscored: bool, thresholds: dict) -> str:
    """Returns the recommendation. A mentor must still approve every proposal."""
    if total >= thresholds["approve"]:
        decision = "recommend_approve"
    elif total >= thresholds["revise"]:
        decision = "revise_and_resubmit"
    else:
        decision = "reject"
    if blocking and decision == "recommend_approve":
        decision = "revise_and_resubmit"  # mandatory constraint violated -> never approve
    if unscored:
        decision = "needs_human_review"
    elif needs_review and decision == "recommend_approve":
        decision = "needs_human_review"
    return decision

"""Evidence validation: every citation must match a retrieved chunk (or the config source)."""
import re
from typing import Dict, List

from .constraints import CONFIG_CITATION


def norm(c: str) -> str:
    return re.sub(r"\s+", " ", c.strip().strip("[]")).lower()


def build_valid_set(retrieved_documents: List[dict]) -> Dict[str, str]:
    valid = {norm(d["citation"]): d["citation"] for d in retrieved_documents}
    valid[norm(CONFIG_CITATION)] = CONFIG_CITATION
    return valid


def validate_review(review: dict, valid: Dict[str, str]) -> List[str]:
    """Strips unknown citations in place; returns the list of removed (invented) ones."""
    invalid: List[str] = []

    def clean(cites):
        out = []
        for c in cites or []:
            key = norm(str(c))
            if key in valid:
                if valid[key] not in out:
                    out.append(valid[key])
            else:
                invalid.append(str(c))
        return out

    for entry in (review.get("criterion_scores") or {}).values():
        entry["citations"] = clean(entry.get("citations"))
        entry["evidence_status"] = "supported" if entry["citations"] else "unsupported"
    for key in ("risks", "violations", "document_conflicts"):
        for item in review.get(key) or []:
            item["citations"] = clean(item.get("citations"))
    return invalid


def unsupported_criteria(review: dict) -> List[str]:
    return [cid for cid, e in (review.get("criterion_scores") or {}).items()
            if e.get("evidence_status") == "unsupported"]

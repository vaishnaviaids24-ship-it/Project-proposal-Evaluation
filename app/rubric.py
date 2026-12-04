"""Rubric loading and evidence-topic helpers."""
import json
from pathlib import Path

from . import config


def load_rubric(path=None) -> dict:
    rubric = json.loads(Path(path or config.RUBRIC_PATH).read_text(encoding="utf-8"))
    total = sum(c["weight"] for c in rubric["criteria"])
    if abs(total - 100) > 1e-6:
        raise ValueError(f"Rubric weights must sum to 100, got {total}")
    return rubric


def get_topics(rubric: dict) -> list:
    """Every retrieval topic: scored rubric criteria plus unscored extra topics."""
    topics = [
        {"id": c["id"], "name": c["name"], "owner": c["owner"], "query": c["query"], "scored": True}
        for c in rubric["criteria"]
    ]
    topics += [
        {"id": t["id"], "name": t["name"], "owner": t["owner"], "query": t["query"], "scored": False}
        for t in rubric.get("extra_topics", [])
    ]
    return topics


def topics_for(rubric: dict, owner: str) -> list:
    return [t for t in get_topics(rubric) if t["owner"] == owner]

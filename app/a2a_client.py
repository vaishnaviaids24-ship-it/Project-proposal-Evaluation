"""A2A client: talks JSON-RPC 2.0 over HTTP to the remote Technical Reviewer (separate process).

Flow: fetch Agent Card -> message/send (non-blocking) -> poll tasks/get until terminal state or timeout.
Never raises; always returns a metadata dict so the workflow can route on it.
"""
import time
import uuid
from typing import Optional

import httpx

from . import config

TERMINAL = {"completed", "failed", "canceled", "rejected"}


class A2AError(Exception):
    pass


def _headers() -> dict:
    h = {"Content-Type": "application/json"}
    if config.A2A_API_KEY:
        h["Authorization"] = f"Bearer {config.A2A_API_KEY}"
    return h


def _get_card(client: httpx.Client, base: str) -> dict:
    last = None
    for path in ("/.well-known/agent-card.json", "/.well-known/agent.json"):
        try:
            r = client.get(base + path)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
        except httpx.HTTPError:
            raise
    raise A2AError(f"agent card not found ({last})")


def _rpc(client: httpx.Client, base: str, method: str, params: dict, rpc_id: str, retries: int = 2) -> dict:
    body = {"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params}
    for attempt in range(retries + 1):
        try:
            r = client.post(base + "/", json=body)
            break
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if attempt == retries:
                raise
            time.sleep(1.5 * (attempt + 1))
    if r.status_code in (401, 403):
        raise A2AError(f"remote agent rejected credentials (HTTP {r.status_code})")
    try:
        data = r.json()
    except ValueError:
        raise A2AError(f"non-JSON response (HTTP {r.status_code})")
    if "error" in data:
        err = data["error"]
        raise A2AError(f"JSON-RPC error {err.get('code')}: {err.get('message')}")
    if data.get("id") != rpc_id:
        raise A2AError("response id does not match request id")
    return data["result"]


def request_review(proposal: dict, topics: list, evidence: dict, prior: Optional[dict], scale_max: float) -> dict:
    base = config.A2A_URL.rstrip("/")
    request_id = str(uuid.uuid4())
    started = time.time()
    meta = {"request_id": request_id, "response_id": None, "task_id": None, "status": "unavailable",
            "error": None, "remote_agent": None, "latency_s": None}
    review = None
    try:
        with httpx.Client(timeout=httpx.Timeout(20.0, connect=5.0), headers=_headers()) as client:
            card = _get_card(client, base)
            meta["remote_agent"] = card.get("name")
            params = {
                "message": {
                    "kind": "message",
                    "role": "user",
                    "messageId": str(uuid.uuid4()),
                    "parts": [
                        {"kind": "text", "text": f"Technical review request for proposal: {proposal.get('title', '')}"},
                        {"kind": "data", "data": {"proposal": proposal, "topics": topics, "evidence": evidence,
                                                  "prior": prior, "scale_max": scale_max}},
                    ],
                },
                "configuration": {"blocking": False},
            }
            task = _rpc(client, base, "message/send", params, request_id)
            meta["task_id"] = task.get("id")
            deadline = started + config.A2A_TIMEOUT
            while task["status"]["state"] not in TERMINAL:
                if time.time() > deadline:
                    meta["status"] = "timeout"
                    meta["error"] = f"remote reviewer did not finish within {config.A2A_TIMEOUT:.0f}s"
                    try:
                        _rpc(client, base, "tasks/cancel", {"id": task["id"]}, str(uuid.uuid4()), retries=0)
                    except Exception:  # noqa: BLE001
                        pass
                    return {**meta, "latency_s": round(time.time() - started, 1), "review": None}
                time.sleep(2)
                task = _rpc(client, base, "tasks/get", {"id": task["id"]}, str(uuid.uuid4()))
            state = task["status"]["state"]
            msg = task["status"].get("message") or {}
            meta["response_id"] = msg.get("messageId")
            if state == "completed":
                for art in task.get("artifacts", []):
                    for part in art.get("parts", []):
                        if part.get("kind") == "data":
                            review = part["data"]
                if review is None:
                    meta["status"], meta["error"] = "failed", "completed task carried no data artifact"
                else:
                    meta["status"] = "completed"
            else:
                meta["status"] = "failed"
                texts = [p.get("text", "") for p in msg.get("parts", []) if p.get("kind") == "text"]
                meta["error"] = " ".join(texts) or f"remote task ended in state '{state}'"
    except (httpx.ConnectError, httpx.ConnectTimeout) as e:
        meta["status"], meta["error"] = "unavailable", f"cannot reach remote reviewer at {base}: {e}"
    except httpx.TimeoutException as e:
        meta["status"], meta["error"] = "timeout", f"HTTP timeout talking to remote reviewer: {e}"
    except (A2AError, httpx.HTTPError, KeyError) as e:
        meta["status"], meta["error"] = "failed", f"{type(e).__name__}: {e}"
    meta["latency_s"] = round(time.time() - started, 1)
    return {**meta, "review": review}

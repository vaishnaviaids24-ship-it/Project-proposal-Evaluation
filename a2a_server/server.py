"""Remote Technical Reviewer exposed as an A2A (Agent2Agent) service. Run as its own process:

    uvicorn a2a_server.server:app --port 9001

Implements: Agent Card (/.well-known/agent-card.json), JSON-RPC 2.0 methods message/send,
tasks/get, tasks/cancel. The review itself is produced by a CrewAI agent (app.reviewers).
"""
import asyncio
import os
import threading
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

PORT = int(os.getenv("A2A_PORT", "9001"))
API_KEY = os.getenv("A2A_API_KEY", "").strip()
PUBLIC_URL = os.getenv("A2A_PUBLIC_URL", f"http://localhost:{PORT}")

app = FastAPI(title="Technical Reviewer (A2A)")
TASKS: dict = {}
LOCK = threading.Lock()

AGENT_CARD = {
    "name": "Technical Reviewer Agent",
    "description": "Evaluates technical feasibility, stack suitability, timeline realism and infrastructure fit of student project proposals, citing supplied evidence.",
    "url": PUBLIC_URL,
    "version": "1.0.0",
    "protocolVersion": "0.2.5",
    "capabilities": {"streaming": False, "pushNotifications": False},
    "defaultInputModes": ["application/json", "text/plain"],
    "defaultOutputModes": ["application/json"],
    "skills": [{
        "id": "technical_review",
        "name": "Technical proposal review",
        "description": "Returns a structured technical verdict with criterion scores, risks, violations and citations.",
        "tags": ["review", "technical", "feasibility"],
    }],
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rpc_error(rpc_id, code, message):
    return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "error": {"code": code, "message": message}})


def _agent_message(text: str) -> dict:
    return {"kind": "message", "role": "agent", "messageId": str(uuid.uuid4()),
            "parts": [{"kind": "text", "text": text}]}


def _set(task_id: str, state: str, message=None, artifacts=None):
    with LOCK:
        t = TASKS[task_id]
        t["status"] = {"state": state, "timestamp": _now(), **({"message": message} if message else {})}
        if artifacts is not None:
            t["artifacts"] = artifacts


def _run_review(payload: dict) -> dict:
    from app.reviewers import run_review  # lazy: heavy imports only in the worker

    return run_review("technical", payload["proposal"], payload["topics"], payload.get("evidence", {}),
                      payload.get("prior"), payload.get("scale_max", 10))


def _execute(task_id: str, payload: dict):
    _set(task_id, "working")
    try:
        review = _run_review(payload)
        if TASKS[task_id]["status"]["state"] == "canceled":
            return
        _set(task_id, "completed", _agent_message(f"Technical review finished. Verdict: {review['verdict']}."),
             [{"artifactId": str(uuid.uuid4()), "name": "technical_review",
               "parts": [{"kind": "data", "data": review}]}])
    except Exception as e:  # noqa: BLE001
        if TASKS[task_id]["status"]["state"] != "canceled":
            _set(task_id, "failed", _agent_message(f"Technical review failed: {e}"))


def _snapshot(task_id: str) -> dict:
    with LOCK:
        t = TASKS[task_id]
        return {**t, "status": dict(t["status"])}


@app.get("/.well-known/agent-card.json")
@app.get("/.well-known/agent.json")
def agent_card():
    return AGENT_CARD


@app.get("/health")
def health():
    return {"status": "ok", "tasks": len(TASKS)}


@app.post("/")
async def rpc(request: Request):
    if API_KEY and request.headers.get("authorization", "") != f"Bearer {API_KEY}":
        return JSONResponse({"jsonrpc": "2.0", "id": None,
                             "error": {"code": -32600, "message": "unauthorized"}}, status_code=401)
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return _rpc_error(None, -32700, "Parse error")
    rpc_id = body.get("id") if isinstance(body, dict) else None
    if not isinstance(body, dict) or body.get("jsonrpc") != "2.0" or "method" not in body:
        return _rpc_error(rpc_id, -32600, "Invalid Request")
    method, params = body["method"], body.get("params") or {}

    if method == "message/send":
        msg = params.get("message") or {}
        data = next((p.get("data") for p in msg.get("parts", []) if p.get("kind") == "data"), None)
        if not isinstance(data, dict) or "proposal" not in data or "topics" not in data:
            return _rpc_error(rpc_id, -32602, "message needs a data part with 'proposal' and 'topics'")
        task_id = str(uuid.uuid4())
        with LOCK:
            TASKS[task_id] = {"kind": "task", "id": task_id,
                              "contextId": msg.get("contextId") or str(uuid.uuid4()),
                              "status": {"state": "submitted", "timestamp": _now()}, "artifacts": [],
                              "history": [msg]}
        worker = threading.Thread(target=_execute, args=(task_id, data), daemon=True)
        worker.start()
        if (params.get("configuration") or {}).get("blocking"):
            await asyncio.to_thread(worker.join)
        return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "result": _snapshot(task_id)})

    if method in ("tasks/get", "tasks/cancel"):
        task_id = params.get("id")
        if task_id not in TASKS:
            return _rpc_error(rpc_id, -32001, "Task not found")
        if method == "tasks/cancel":
            if TASKS[task_id]["status"]["state"] in ("submitted", "working"):
                _set(task_id, "canceled", _agent_message("Canceled by client."))
        return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "result": _snapshot(task_id)})

    return _rpc_error(rpc_id, -32601, f"Method not found: {method}")

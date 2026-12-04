# AI Project Proposal Evaluation Assistant

Evidence-based evaluation of student project proposals using **CrewAI** (3 agents), **LangGraph** (workflow + shared state + human-in-the-loop), **A2A** (remote Technical Reviewer service), **RAG** (ChromaDB), **FastAPI**, **n8n** automation and an optional **Streamlit** GUI.

```
student/n8n -> FastAPI -> LangGraph
  proposal_submission (deterministic hard-constraint checks)
  -> document_retrieval (RAG, per rubric criterion)
  -> proposal_analyst (CrewAI)
  -> technical_reviewer (CrewAI agent running in a SEPARATE A2A service, JSON-RPC over HTTP)
  -> budget_reviewer (CrewAI, sees analyst + technical findings)
  -> combine_reviews -> conflict_resolution -> evidence_validation
  -> human_escalation (only if evidence missing / conflicts / A2A failure ...)
  -> mentor_approval (graph pauses; a human decision resumes it)
```

Guarantees: nothing is ever auto-approved (`auto_approved: false`); mandatory-constraint violations (budget cap, duration cap, missing required sections, or cited violations) block approval unless a mentor gives an explicit `override_reason`; citations not matching a retrieved passage are stripped and escalated; missing evidence and document conflicts go to a human.

## Quick start (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp _env.example .env            # choose LLM_PROVIDER and set keys
# Local LLM (free): install Ollama, then
ollama pull llama3.1:8b

# 1) Remote technical reviewer (separate process, A2A)
uvicorn a2a_server.server:app --port 9001
# 2) Backend
uvicorn app.main:app --port 8000
# 3) Index the sample departmental documents
curl -X POST "localhost:8000/documents/ingest?reset=true"
# 4) Evaluate a sample proposal (blocks until it reaches mentor approval)
curl -X POST "localhost:8000/proposals?wait=true" -H "Content-Type: application/json" -d @samples/proposal_good.json
curl -X POST "localhost:8000/proposals?wait=true" -H "Content-Type: application/json" -d @samples/proposal_violating.json
# 5) Read the report, then record the mentor decision
curl localhost:8000/proposals/<ID>/report
curl -X POST localhost:8000/proposals/<ID>/approval -H "Content-Type: application/json" \
     -d '{"decision":"approved","mentor":"Dr. X","comments":"ok"}'
# Optional GUI
streamlit run ui/streamlit_app.py
```

Put your real documents (PDF/DOCX/TXT/MD) in `data/documents/` (or upload via `/documents/upload`) and re-ingest. Replace the sample files, which exist only to demonstrate the flow. Weights, thresholds and hard constraints (budget cap, max weeks, required sections) are in `config/rubric.json`.

### Switching LLM provider
`.env`: `LLM_PROVIDER=ollama|gemini|groq|openai`, optional `LLM_MODEL`, plus the matching `*_API_KEY`. Small local models may produce weaker JSON; use a 8B+ model or an API provider for best results.

### Docker
`docker compose up --build` starts Ollama, the A2A reviewer, backend, Streamlit UI and n8n (pull a model into the `ollama` container: `docker compose exec ollama ollama pull llama3.1:8b`).

## A2A details
`a2a_server/server.py` serves an Agent Card at `/.well-known/agent-card.json` and JSON-RPC 2.0 methods `message/send`, `tasks/get`, `tasks/cancel`. The client (`app/a2a_client.py`) checks the card, sends `message/send` with the proposal and evidence as a data part, polls `tasks/get`, and records `request_id`, `response_id`, `task_id`, `status`, latency and error in `a2a_response`. Unreachable service, timeout, auth failure and failed tasks are handled without crashing: the technical review stays empty, the proposal is escalated to a human, and (only if `A2A_FALLBACK_LOCAL=true`) a local reviewer runs and the report says so.

## n8n
Import `n8n/proposal_workflow.json`. Set env vars for n8n: `BACKEND_URL`, `API_KEY`, `N8N_PUBLIC_URL`, `DEFAULT_MENTOR_EMAIL`, and `N8N_BLOCK_ENV_ACCESS_IN_NODE=false`; attach an SMTP credential to both email nodes. POST the proposal JSON to `/webhook/proposal-submit` -> evaluation -> mentor email with Approve / Request changes / Reject links -> backend records the decision -> student email. Results are recorded in `data/results/<id>.json` and `data/results/evaluations.csv`; add a Google Sheets node in n8n if you want a sheet too. Note: some mail scanners pre-open links, so for production put a confirmation page in front of the decision links.

## Tests
`pytest -q` (no LLM needed): rubric, chunking/citations, constraint checks, citation validation, scoring/decision rules and the A2A server protocol.

## Known limits
- Workflow state for pending approvals is held in memory by LangGraph; after a restart the saved JSON result is used to rebuild it (handled in `service.apply_approval`).
- Scanned PDFs without a text layer need OCR first.
- LLM scores are advisory; a mentor always decides.

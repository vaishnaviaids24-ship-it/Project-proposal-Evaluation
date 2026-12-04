"""FastAPI backend.   Run: uvicorn app.main:app --port 8000"""
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from . import config, rag, service, store
from .report import to_markdown

app = FastAPI(title="Project Proposal Evaluation Assistant", version="1.0.0")


def auth(x_api_key: Optional[str] = Header(default=None)):
    if config.API_KEY and x_api_key != config.API_KEY:
        raise HTTPException(401, "invalid or missing X-API-Key")


class ProposalIn(BaseModel):
    title: str
    content: str = Field(description="Full proposal text")
    student_name: str
    student_email: Optional[str] = None
    student_id: Optional[str] = None
    department: Optional[str] = None
    mentor_email: Optional[str] = None
    budget_total: Optional[float] = None
    budget_breakdown: Optional[List[dict]] = None
    duration_weeks: Optional[int] = None
    tech_stack: List[str] = []


class ApprovalIn(BaseModel):
    decision: str = Field(description="approved | rejected | changes_requested")
    mentor: str = "mentor"
    comments: str = ""
    override_reason: str = ""


@app.get("/health")
def health():
    return {"status": "ok", "llm_provider": config.LLM_PROVIDER}


# ------------------------------------------------------------- documents (RAG)
@app.post("/documents/upload", dependencies=[Depends(auth)])
def upload_documents(files: List[UploadFile] = File(...)):
    done = {}
    for f in files:
        name = Path(f.filename).name
        if Path(name).suffix.lower() not in rag.SUPPORTED:
            raise HTTPException(400, f"unsupported type: {name}")
        dest = config.DOCS_DIR / name
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        done[name] = rag.ingest_file(dest)
    return {"ingested_chunks": done}


@app.post("/documents/ingest", dependencies=[Depends(auth)])
def ingest(reset: bool = False):
    return rag.ingest_directory(reset=reset)


@app.get("/documents", dependencies=[Depends(auth)])
def documents():
    return rag.list_documents()


@app.get("/documents/search", dependencies=[Depends(auth)])
def search(q: str, k: int = 4):
    return rag.retrieve(q, k)


# ------------------------------------------------------------- proposals
@app.post("/proposals", dependencies=[Depends(auth)])
def submit(p: ProposalIn, background: BackgroundTasks, wait: bool = False):
    """wait=true blocks until the evaluation reaches mentor approval (use from n8n); otherwise poll GET /proposals/{id}."""
    pid = service.register(p.model_dump())
    if wait:
        return service.run_evaluation(pid)
    background.add_task(service.run_evaluation, pid)
    return {"proposal_id": pid, "workflow_status": "queued"}


@app.post("/proposals/file", dependencies=[Depends(auth)])
def submit_file(background: BackgroundTasks, file: UploadFile = File(...), title: str = Form(...),
                student_name: str = Form(...), student_email: Optional[str] = Form(None),
                mentor_email: Optional[str] = Form(None), budget_total: Optional[float] = Form(None),
                duration_weeks: Optional[int] = Form(None), tech_stack: str = Form(""), wait: bool = Form(False)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in rag.SUPPORTED:
        raise HTTPException(400, "proposal must be PDF, DOCX, TXT or MD")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"proposal{suffix}"
        with path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        text = rag.extract_text(path)
    data = ProposalIn(title=title, content=text, student_name=student_name, student_email=student_email,
                      mentor_email=mentor_email, budget_total=budget_total, duration_weeks=duration_weeks,
                      tech_stack=[t.strip() for t in tech_stack.split(",") if t.strip()])
    pid = service.register(data.model_dump())
    if wait:
        return service.run_evaluation(pid)
    background.add_task(service.run_evaluation, pid)
    return {"proposal_id": pid, "workflow_status": "queued"}


@app.get("/proposals", dependencies=[Depends(auth)])
def list_proposals():
    return store.list_results()


@app.get("/proposals/{pid}", dependencies=[Depends(auth)])
def get_proposal(pid: str):
    r = store.load_result(pid)
    if r is None:
        raise HTTPException(404, "unknown proposal")
    return r


@app.get("/proposals/{pid}/report", dependencies=[Depends(auth)], response_class=PlainTextResponse)
def report(pid: str):
    r = store.load_result(pid)
    if r is None:
        raise HTTPException(404, "unknown proposal")
    return to_markdown(r)


@app.post("/proposals/{pid}/approval", dependencies=[Depends(auth)])
def approval(pid: str, body: ApprovalIn):
    try:
        return service.apply_approval(pid, body.decision, body.mentor, body.comments, body.override_reason)
    except KeyError:
        raise HTTPException(404, "unknown proposal")
    except PermissionError as e:
        raise HTTPException(403, str(e))
    except ValueError as e:
        raise HTTPException(409, str(e))

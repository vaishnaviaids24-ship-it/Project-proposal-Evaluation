"""Optional Streamlit GUI.   Run: streamlit run ui/streamlit_app.py"""
import os
import time

import httpx
import streamlit as st

BACKEND = os.getenv("BACKEND_URL", "http://localhost:8000")
HEADERS = {"X-API-Key": os.getenv("API_KEY", "")} if os.getenv("API_KEY") else {}

st.set_page_config(page_title="Proposal Evaluator", layout="wide")
st.title("AI Project Proposal Evaluation Assistant")


def api(method, path, **kw):
    r = httpx.request(method, BACKEND + path, headers=HEADERS, timeout=kw.pop("timeout", 60), **kw)
    if r.status_code >= 400:
        st.error(f"{r.status_code}: {r.text}")
        return None
    return r.json()


tab_sub, tab_docs, tab_review = st.tabs(["Submit proposal", "Reference documents", "Results & mentor approval"])

with tab_docs:
    st.write("Upload departmental guidelines, rubric, budget policy, resource lists (PDF, DOCX, TXT, MD).")
    files = st.file_uploader("Documents", accept_multiple_files=True, type=["pdf", "docx", "txt", "md"])
    if files and st.button("Ingest"):
        res = api("POST", "/documents/upload", files=[("files", (f.name, f.getvalue())) for f in files], timeout=300)
        st.json(res)
    if st.button("Re-index documents folder"):
        st.json(api("POST", "/documents/ingest", params={"reset": True}, timeout=300))
    st.json(api("GET", "/documents") or {})

with tab_sub:
    with st.form("proposal"):
        title = st.text_input("Title")
        name = st.text_input("Student name")
        email = st.text_input("Student email")
        mentor = st.text_input("Mentor email")
        c1, c2 = st.columns(2)
        budget = c1.number_input("Total budget (INR)", min_value=0.0, step=500.0)
        weeks = c2.number_input("Duration (weeks)", min_value=1, step=1, value=12)
        stack = st.text_input("Tech stack (comma separated)")
        content = st.text_area("Proposal text (problem, objectives, methodology, timeline, budget, deliverables)", height=300)
        go = st.form_submit_button("Submit for evaluation")
    if go:
        res = api("POST", "/proposals", json={
            "title": title, "student_name": name, "student_email": email or None, "mentor_email": mentor or None,
            "budget_total": budget, "duration_weeks": int(weeks), "content": content,
            "tech_stack": [t.strip() for t in stack.split(",") if t.strip()]})
        if res:
            st.session_state["pid"] = res["proposal_id"]
            st.success(f"Queued as {res['proposal_id']} - see the Results tab.")

with tab_review:
    items = api("GET", "/proposals") or []
    st.dataframe(items, use_container_width=True)
    pid = st.text_input("Proposal ID", st.session_state.get("pid", ""))
    if pid:
        if st.button("Refresh"):
            pass
        res = api("GET", f"/proposals/{pid}")
        if res:
            st.write(f"**Status:** {res.get('workflow_status')}  |  **Mentor decision:** {res.get('human_approval_status')}")
            rep = httpx.get(f"{BACKEND}/proposals/{pid}/report", headers=HEADERS, timeout=30)
            if rep.status_code == 200:
                st.markdown(rep.text)
            if res.get("workflow_status") in ("awaiting_mentor_approval", "escalated_awaiting_mentor"):
                st.subheader("Mentor decision")
                decision = st.selectbox("Decision", ["approved", "changes_requested", "rejected"])
                mentor_name = st.text_input("Mentor name")
                comments = st.text_area("Comments")
                override = st.text_input("Override reason (required to approve despite mandatory violations)")
                if st.button("Record decision"):
                    out = api("POST", f"/proposals/{pid}/approval", json={
                        "decision": decision, "mentor": mentor_name, "comments": comments, "override_reason": override})
                    if out:
                        st.success("Decision recorded.")

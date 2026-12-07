"""Streamlit front end. Talks to the FastAPI backend over HTTP."""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Agentic RAG Knowledge Assistant", page_icon="📄", layout="wide")
st.title("📄 Agentic RAG Knowledge Assistant")
st.caption("Upload PDFs, then ask questions. Answers come only from your documents, with sources.")


def api(method: str, path: str, **kwargs):
    try:
        resp = requests.request(method, f"{API_URL}{path}", timeout=120, **kwargs)
    except requests.ConnectionError:
        st.error(f"Cannot reach the API at {API_URL}. Is the backend running?")
        st.stop()
    if not resp.ok:
        is_json = resp.headers.get("content-type", "").startswith("application/json")
        detail = resp.json().get("detail", resp.text) if is_json else resp.text
        st.error(f"{resp.status_code}: {detail}")
        return None
    return resp.json()


with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True)
    if uploads and st.button("Ingest", type="primary"):
        for f in uploads:
            with st.spinner(f"Ingesting {f.name}..."):
                result = api("POST", "/documents", files={"file": (f.name, f.getvalue(), "application/pdf")})
            if result:
                st.success(f"{result['source']}: {result['pages']} pages, {result['chunks']} chunks")

    st.divider()
    docs = api("GET", "/documents") or []
    if not docs:
        st.info("No documents yet.")
    for d in docs:
        c1, c2 = st.columns([4, 1])
        c1.write(f"**{d['source']}**  \n{d['chunks']} chunks")
        if c2.button("🗑", key=f"del-{d['source']}", help="Delete"):
            api("DELETE", f"/documents/{d['source']}")
            st.rerun()

    st.divider()
    top_k = st.slider("Top-K chunks", 1, 10, 4)
    show_trace = st.toggle("Show agent trace", value=False)

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_details(msg: dict) -> None:
    if msg.get("sources"):
        with st.expander(f"Sources ({len(msg['sources'])})"):
            for s in msg["sources"]:
                st.markdown(f"**{s['source']}**, page {s['page']} (similarity {s['score']})")
                st.caption(s["snippet"])
    if show_trace and msg.get("trace"):
        with st.expander(f"Agent trace (route: {msg.get('route')})"):
            st.table(msg["trace"])


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_details(m)

if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            data = api("POST", "/query", json={"question": question, "top_k": top_k})
        if data:
            st.markdown(data["answer"])
            msg = {"role": "assistant", "content": data["answer"], **data}
            render_details(msg)
            st.session_state.messages.append(msg)

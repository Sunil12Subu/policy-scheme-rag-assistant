"""Streamlit chat UI. Talks to the FastAPI backend over HTTP.

Run: uv run streamlit run ui/app.py   (with the API running on port 8000)
"""

import os
from pathlib import Path

import httpx
import streamlit as st
from links import load_documents, page_link

API_URL = os.environ.get("API_URL", "http://localhost:8000")
DOCS = load_documents(Path(os.environ.get("MANIFEST", "data/manifest.yaml")))


def ask_api(question: str) -> dict:
    try:
        response = httpx.post(f"{API_URL}/ask", json={"question": question}, timeout=90)
    except httpx.HTTPError:
        return {"error": f"Cannot reach the answer service at {API_URL}. Is the API running?"}
    if response.status_code == 422:
        return {"error": "Please ask a question between 3 and 500 characters."}
    if response.status_code != 200:
        return {"error": response.json().get("detail", "Something went wrong. Please try again.")}
    return response.json()


def show_answer(data: dict) -> None:
    if "error" in data:
        st.error(data["error"])
        return

    if data["answer_found"]:
        st.markdown(data["answer"])
    else:
        st.info(data["answer"])

    for c in data["citations"]:
        doc = DOCS.get(c["doc_id"])
        title = doc["title"] if doc else c["doc_id"]
        link = page_link(doc, c["page"])
        where = f"[{title}, page {c['page']}]({link})" if link else title
        check = "verified" if c["verified"] else "**not found on this page**"
        st.markdown(f"> {c['quote']}\n\n{where} · quote {check}")

    with st.expander("Passages the answer was based on"):
        for s in data["sources"]:
            title = DOCS[s["doc_id"]]["title"] if s["doc_id"] in DOCS else s["doc_id"]
            st.markdown(f"**{title}, page {s['page']}**")
            st.caption(s["text"])

    seconds = data["seconds"].get("total", 0)
    st.caption(f"{seconds:.1f} s · {data['output_tokens']} output tokens · ${data['cost_usd']:.4f}")


st.set_page_config(page_title="TN Scheme Assistant")
st.title("Tamil Nadu Policy & Scheme Assistant")
st.caption(
    "Answers come only from the 2026-27 department policy notes listed in the sidebar, "
    "with the page they come from. Schemes change: check the official source before applying."
)

with st.sidebar:
    st.subheader("Documents")
    for doc in DOCS.values():
        st.markdown(f"- [{doc['title']}]({doc['url']})")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            show_answer(message["content"])

if question := st.chat_input("Ask about a Tamil Nadu scheme or policy"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Searching the policy notes..."):
        data = ask_api(question)
        show_answer(data)
    st.session_state.messages.append({"role": "assistant", "content": data})

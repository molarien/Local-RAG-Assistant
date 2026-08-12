import streamlit as st

import db
import provider
from config import DOCUMENTS_DIR
from ingest import ingest_documents
from llm import answer_query, summarize_document

st.set_page_config(page_title="Local RAG Assistant", page_icon="📚")
st.title("Local RAG Assistant")
st.caption(f"Runs fully offline via {provider.describe()} — no data leaves your machine.")

db.init_db()

with st.sidebar:
    st.header("Knowledge base")

    uploaded_files = st.file_uploader(
        "Upload .txt or .pdf documents", type=["txt", "pdf"], accept_multiple_files=True
    )
    if uploaded_files:
        DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
        for f in uploaded_files:
            (DOCUMENTS_DIR / f.name).write_bytes(f.getbuffer())
        st.success(f"Saved {len(uploaded_files)} file(s) to {DOCUMENTS_DIR.name}/")

    if st.button("Re-index documents", type="primary"):
        with st.spinner("Chunking and embedding documents..."):
            count = ingest_documents()
        st.success(f"Indexed {count} chunks.")

    st.metric("Chunks in database", db.count_chunks())

    sources = db.list_sources()
    if sources:
        st.divider()
        st.subheader("Summarize a document")
        st.caption("For 'what is this file about' style questions, pick the file and summarize it directly instead of asking in chat.")
        selected_source = st.selectbox("Document", sources)
        if st.button("Summarize"):
            with st.spinner(f"Summarizing {selected_source}..."):
                st.session_state.summary = summarize_document(selected_source)
                st.session_state.summary_source = selected_source

    if st.session_state.get("summary"):
        st.info(f"**{st.session_state.summary_source}**\n\n{st.session_state.summary}")

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.write(turn["content"])
        if turn.get("used_fallback"):
            st.caption("⚠️ Extractive fallback used — the model's generation didn't pass the quality check.")
        if turn.get("sources"):
            with st.expander("Sources"):
                for s in turn["sources"]:
                    st.write(f"- {s['source']} (score: {s['score']:.2f})")

question = st.chat_input("Ask a question about your documents...")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    if db.count_chunks() == 0:
        answer = "The knowledge base is empty. Upload documents and click 'Re-index documents' first."
        sources = []
        used_fallback = False
    else:
        try:
            with st.spinner("Thinking..."):
                result = answer_query(question)
                answer = result["answer"]
                sources = result["sources"]
                used_fallback = result.get("used_fallback", False)
        except Exception as e:
            answer = (
                f"Something went wrong talking to the model runtime "
                f"({provider.describe()}): {e}\n\n{provider.failure_hint()}"
            )
            sources = []
            used_fallback = False

    with st.chat_message("assistant"):
        st.write(answer)
        if used_fallback:
            st.caption("⚠️ Extractive fallback used — the model's generation didn't pass the quality check.")
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.write(f"- {s['source']} (score: {s['score']:.2f})")

    st.session_state.history.append(
        {"role": "assistant", "content": answer, "sources": sources, "used_fallback": used_fallback}
    )

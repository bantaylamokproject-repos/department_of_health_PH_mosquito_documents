import os, glob
import streamlit as st
from rag.ingest import ingest_pdfs
from rag.query import retrieve

st.set_page_config(page_title="DOH Policy RAG", layout="wide")

st.title("DOH Policy RAG Explorer")
st.caption("Chat with your DOH PDFs. Answers are grounded with citations (issuance + page).")

# Sidebar: ingestion + retrieval settings
with st.sidebar:
    st.header("Data")
    pdf_folder = st.text_input("PDF folder", value="data/pdfs")
    persist_dir = st.text_input("Vector DB folder", value="data/chroma")
    collection = st.text_input("Collection name", value="doh_policies")

    st.divider()
    st.header("Retrieval")
    k = st.slider("Top-K chunks", 3, 20, 8)
    strict = st.toggle("Strict grounded mode (say 'not found' if weak evidence)", value=True)

    st.divider()
    if st.button("Ingest PDFs from folder"):
        paths = sorted(glob.glob(os.path.join(pdf_folder, "*.pdf")))
        if not paths:
            st.error("No PDFs found in that folder.")
        else:
            out = ingest_pdfs(paths, persist_dir=persist_dir, collection_name=collection)
            st.success(f"Ingested {out.get('added',0)} chunks into '{collection}'")

# Main layout: Chat + Evidence
col_chat, col_ev = st.columns([1.15, 1])

if "messages" not in st.session_state:
    st.session_state.messages = []

with col_chat:
    st.subheader("Chat")
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    q = st.chat_input("Ask about the policies...")
    if q:
        st.session_state.messages.append({"role": "user", "content": q})

        hits = retrieve(
            q, persist_dir=persist_dir, collection_name=collection, k=k
        )

        # Simple grounded response (placeholder):
        # You will replace this with your LLM call (OpenAI/local) using hits as context.
        if strict and (not hits or hits[0]["distance"] > 0.45):
            answer = "Not found in the provided PDFs with enough evidence. Try rephrasing or increase Top-K."
        else:
            # naive summarization: show top evidence-derived bullet points
            top = hits[:3]
            cites = [f'{h["meta"]["issuance_number"]} (p. {h["meta"]["page"]})' for h in top]
            answer = "Top evidence suggests:\n\n" + "\n".join([f"- {h['text'][:250]}..." for h in top]) + \
                     "\n\n**Citations:** " + ", ".join(cites)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()

with col_ev:
    st.subheader("Retrieved Evidence")
    if st.session_state.messages:
        last_user = next((m for m in reversed(st.session_state.messages) if m["role"]=="user"), None)
        if last_user:
            hits = retrieve(
                last_user["content"], persist_dir=persist_dir, collection_name=collection, k=k
            )
            for h in hits:
                meta = h["meta"]
                title = f'{meta["issuance_number"]} — p. {meta["page"]} — {meta["source_file"]}'
                with st.expander(title):
                    st.write(h["text"])
                    st.json(meta)
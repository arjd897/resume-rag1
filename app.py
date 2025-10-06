# app.py
import streamlit as st
from rag_utils import pdf_to_text, build_vectorstore_from_documents, answer_query, clean_text
import os
from io import BytesIO
import json

st.set_page_config(page_title="Resume Analyzer & Q&A (RAG)", layout="wide")
st.title("📄 Resume Analyzer & Q&A (RAG)")

# session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "docs" not in st.session_state:
    st.session_state.docs = []

with st.sidebar:
    st.header("Upload")
    uploaded_resume = st.file_uploader("Upload resume (PDF)", type=["pdf"])
    uploaded_jd = st.file_uploader("Upload job description (txt or pdf)", type=["txt","pdf"])
    use_openai = st.checkbox("Use OpenAI for generation (recommended)", value=False)
    build_btn = st.button("Build/Update Index")

# process uploads
if uploaded_resume:
    bytes_data = uploaded_resume.read()
    fname = uploaded_resume.name
    with open(f"./temp_{fname}", "wb") as f:
        f.write(bytes_data)
    resume_text = pdf_to_text(f"./temp_{fname}")
    st.success("Resume uploaded and text extracted.")
    st.session_state.docs = [{"id":"resume", "text": resume_text, "meta": {"name": fname}}] + st.session_state.docs

if uploaded_jd:
    bytes_data = uploaded_jd.read()
    fname = uploaded_jd.name
    if fname.lower().endswith(".pdf"):
        with open(f"./temp_{fname}", "wb") as f:
            f.write(bytes_data)
        jd_text = pdf_to_text(f"./temp_{fname}")
    else:
        jd_text = bytes_data.decode("utf-8")
    st.success("Job description uploaded.")
    # Add JD as separate doc
    st.session_state.docs = [d for d in st.session_state.docs if d.get("id")!="jd"]  # dedupe
    st.session_state.docs.append({"id":"jd", "text": jd_text, "meta": {"name": fname}})

if build_btn:
    if not st.session_state.docs:
        st.error("Please upload at least one resume or job description first.")
    else:
        with st.spinner("Building vectorstore (this may take a minute)..."):
            st.session_state.vectorstore = build_vectorstore_from_documents(st.session_state.docs)
        st.success("Vectorstore built. You can now ask questions.")

st.markdown("---")
st.header("Ask a question")
query = st.text_input("Type your question (e.g., 'How well does this resume match the JD? What skills are missing?')")

if st.button("Get Answer"):
    if st.session_state.vectorstore is None:
        st.error("Please build the index first.")
    elif not query:
        st.error("Please type a question.")
    else:
        with st.spinner("Generating answer..."):
            result = answer_query(st.session_state.vectorstore, query, use_openai=use_openai)
            st.markdown("**Answer:**")
            st.write(result["answer"])

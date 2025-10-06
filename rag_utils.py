# rag_utils.py
import os
import re
from typing import List, Dict, Any, Tuple
import numpy as np
import faiss
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import openai
from dotenv import load_dotenv

load_dotenv()

# -------------------------
# OpenAI API key
# -------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

# -------------------------
# Load sentence transformer model
# -------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
embed_model = SentenceTransformer(EMBED_MODEL_NAME)

# -------------------------
# PDF -> text
# -------------------------
def pdf_to_text(path: str) -> str:
    reader = PdfReader(path)
    texts = []
    for page in reader.pages:
        texts.append(page.extract_text() or "")
    return "\n".join(texts)

# -------------------------
# Clean text
# -------------------------
def clean_text(text: str) -> str:
    text = text.replace("\r", " ")
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# -------------------------
# Split text into chunks
# -------------------------
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    tokens = text.split()
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunks.append(" ".join(tokens[start:end]))
        if end == len(tokens):
            break
        start = end - overlap
    return chunks

# -------------------------
# Create embeddings
# -------------------------
def embed_texts(texts: List[str]) -> np.ndarray:
    return embed_model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

# -------------------------
# Build FAISS index
# -------------------------
def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    faiss.normalize_L2(embeddings)  # normalize for cosine similarity
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)
    return index

# -------------------------
# Search FAISS index
# -------------------------
def search_index(index: faiss.IndexFlatIP, query_emb: np.ndarray, top_k: int = 5) -> List[Tuple[int, float]]:
    faiss.normalize_L2(query_emb)
    D, I = index.search(query_emb, top_k)
    return list(zip(I[0].tolist(), D[0].tolist()))

# -------------------------
# Build vectorstore from documents
# -------------------------
def build_vectorstore_from_documents(docs: List[Dict[str, Any]]):
    chunks_list = []
    metadata = []
    for i, d in enumerate(docs):
        text = clean_text(d["text"])
        chunks = chunk_text(text)
        for j, c in enumerate(chunks):
            chunks_list.append(c)
            metadata.append({"doc_id": d.get("id", i), "chunk_id": j, "source_meta": d.get("meta", {})})
    
    embeddings = embed_texts(chunks_list)
    index = build_faiss_index(embeddings)
    
    return {
        "index": index,
        "embeddings": embeddings,
        "chunks": chunks_list,
        "metadata": metadata
    }

# -------------------------
# Embed a user query
# -------------------------
def embed_query(q: str) -> np.ndarray:
    return embed_model.encode([q], convert_to_numpy=True)

# -------------------------
# Create a prompt for LLM
# -------------------------
def compose_prompt(query: str, retrieved_chunks: list, metadata: list) -> str:
    """
    Adds document type info in the context so LLM knows which chunk belongs to resume or JD.
    """
    labeled_chunks = []
    for chunk_text, meta in zip(retrieved_chunks, metadata):
        doc_type = meta.get("doc_id", "unknown")
        if doc_type == "resume":
            doc_type_label = "Resume"
        elif doc_type == "jd":
            doc_type_label = "Job Description"
        else:
            doc_type_label = "Unknown Document"
        labeled_chunks.append(f"[{doc_type_label} Chunk]: {chunk_text}")

    context = "\n\n".join(labeled_chunks)
    
    return f"""
You are an expert resume reviewer. Use ONLY the context below to answer the user's question.
If the answer is not in the context, say "I don't know based on the provided resume and job description."

Context:
{context}

User Question: {query}

Provide a concise, actionable answer. If relevant, give a score out of 100 and 2-3 suggestions to improve the resume.
"""

# -------------------------
# Generate answer using OpenAI
# -------------------------
def generate_with_openai(prompt: str, model: str = "gpt-3.5-turbo", max_tokens: int = 300) -> str:
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not set.")
    
    client = openai.OpenAI(api_key=OPENAI_API_KEY)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.2
    )
    return response.choices[0].message.content.strip()

# -------------------------
# Main function to answer user question
# -------------------------
'''def answer_query(vectorstore: Dict[str, Any], question: str, top_k: int = 10, use_openai: bool = True) -> Dict[str, Any]:
    """
    Answer user question using RAG. Retrieves top_k chunks (default 10) to ensure context.
    """
    idx = vectorstore["index"]
    q_emb = embed_query(question)
    hits = search_index(idx, q_emb, top_k=top_k)
    
    retrieved_chunks = []
    sources = []
    seen_texts = set()
    
    for idx_i, score in hits:
        if idx_i < 0:
            continue
        chunk_text = vectorstore["chunks"][idx_i]
        if chunk_text not in seen_texts:
            retrieved_chunks.append(chunk_text)
            sources.append(vectorstore["metadata"][idx_i])
            seen_texts.add(chunk_text)
    
    # Increase chunks limit to 10 for better context
    retrieved_chunks = retrieved_chunks[:10]
    sources = sources[:10]

    # Compose prompt from question + retrieved context
    prompt = compose_prompt(question, retrieved_chunks, sources)

    if use_openai:
        # Use OpenAI for generation
        answer = generate_with_openai(prompt)
    else:
        # Local fallback: Use FLAN-T5 (instruction-tuned model)
        from transformers import pipeline
        local_gen = pipeline("text2text-generation", model="google/flan-t5-large", device=-1)  # CPU
        output = local_gen(prompt, max_length=300, do_sample=False)
        answer = output[0]["generated_text"]
    
    return {"answer": answer, "retrieved": retrieved_chunks, "sources": sources}
'''
def answer_query(vectorstore: Dict[str, Any], question: str, use_openai: bool = True) -> Dict[str, Any]:
    """
    Simple fix: Retrieve ALL resume and JD chunks for comparison, ignoring FAISS similarity.
    """
    chunks = vectorstore["chunks"]
    metadata = vectorstore["metadata"]

    # Separate resume and JD chunks
    retrieved_chunks = []
    sources = []
    for c, m in zip(chunks, metadata):
        if m["doc_id"] in ["resume", "jd"]:
            retrieved_chunks.append(c)
            sources.append(m)

    # Compose prompt using all chunks
    prompt = compose_prompt(question, retrieved_chunks, sources)

    if use_openai:
        answer = generate_with_openai(prompt)
    else:
        from transformers import pipeline
        local_gen = pipeline("text2text-generation", model="google/flan-t5-large", device=-1)
        output = local_gen(prompt, max_length=300, do_sample=False)
        answer = output[0]["generated_text"]

    return {"answer": answer, "retrieved": retrieved_chunks, "sources": sources}


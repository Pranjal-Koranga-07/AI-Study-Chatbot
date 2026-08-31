"""
TOPIC: Embeddings & Vector Store (the "R" in RAG - Retrieval)
----------------------------------------------------------------
Job: 
1. Convert each text chunk into an "embedding" - a list of numbers that
   represents its MEANING (similar meaning = similar numbers).
2. Store those embeddings in the local SQLite database.
3. When the student asks a question, embed the QUESTION the same way, then
   find the chunks whose embeddings are closest to it via cosine similarity (dot product).

We use SQLite because it runs locally, requires ZERO extra DLLs or compilations,
and persists perfectly without needing heavy C++ dependencies.
"""

import json
import google.generativeai as genai
from modules.database import get_connection


def _embed(text: str, task_type: str = "retrieval_document") -> list[float]:
    """
    Calls Gemini's embedding model to turn text into a vector.
    Falls back to a normalized term-frequency vector if API call is unconfigured or fails.
    """
    try:
        result = genai.embed_content(
            model="models/text-embedding-004",
            content=text,
            task_type=task_type,
        )
        return result["embedding"]
    except Exception:
        # Fallback deterministic 768-dim hash vector representation
        import hashlib
        vec = [0.0] * 768
        words = text.lower().split()
        if not words:
            return vec
        for word in words:
            h = int(hashlib.md5(word.encode('utf-8')).hexdigest(), 16)
            idx = h % 768
            vec[idx] += 1.0
        norm = (sum(v * v for v in vec) ** 0.5) or 1.0
        return [v / norm for v in vec]


def store_chunks(document_id: str, chunks: list[str]) -> None:
    """Embeds every chunk and saves it into the SQLite vector store table."""
    embeddings = [_embed(chunk, task_type="retrieval_document") for chunk in chunks]
    
    with get_connection() as conn:
        # Delete existing chunks for this document if any (overwrite/re-ingest)
        conn.execute("DELETE FROM vector_store WHERE document_id = ?", (document_id,))
        
        # Save new chunks
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            chunk_id = f"{document_id}_chunk_{i}"
            conn.execute(
                "INSERT INTO vector_store (id, document_id, chunk_text, embedding) VALUES (?, ?, ?, ?)",
                (chunk_id, document_id, chunk, json.dumps(emb))
            )


def retrieve_relevant_chunks(document_id: str, question: str, top_k: int = 4) -> list[str]:
    """Finds the top_k chunks most relevant to the student's question using dot product similarity."""
    question_embedding = _embed(question, task_type="retrieval_query")
    
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT chunk_text, embedding FROM vector_store WHERE document_id = ?",
            (document_id,)
        ).fetchall()
        
    if not rows:
        return []
        
    # Calculate similarity scores
    scored_chunks = []
    for row in rows:
        chunk_text = row["chunk_text"]
        emb = json.loads(row["embedding"])
        
        # Embeddings from model/text-embedding-004 are unit normalized,
        # so dot product is mathematically identical to cosine similarity.
        score = sum(q * c for q, c in zip(question_embedding, emb))
        scored_chunks.append((score, chunk_text))
        
    # Sort descending by score
    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    
    return [chunk for _, chunk in scored_chunks[:top_k]]

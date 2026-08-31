"""
TOPIC: Text Chunking
---------------------
Job: break long text (a whole PDF or long topic explanation) into small,
overlapping pieces called "chunks".

Why chunk at all? Two reasons:
1. Embedding models and the LLM work best on small pieces of text, not
   entire documents.
2. When the student asks a question, we don't want to feed the WHOLE
   document to the AI every time (slow + hits free-tier limits). Instead
   we find just the 3-4 most relevant chunks and only send those.

We use a "sliding window": walk through the text CHUNK_SIZE characters at a
time, but overlap each chunk with the previous one by OVERLAP characters so
we don't accidentally cut a sentence/idea in half at a chunk boundary.
"""

CHUNK_SIZE = 1000   # characters per chunk (~150-200 words)
OVERLAP = 150        # characters shared between consecutive chunks


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        # move forward by (chunk_size - overlap) so the next chunk
        # re-includes the last `overlap` characters of this one
        start += chunk_size - overlap

    return chunks

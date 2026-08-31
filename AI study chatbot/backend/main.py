"""
TOPIC: Backend API (the "glue")
-----------------------------------
Job: expose HTTP endpoints the frontend calls. Each endpoint runs the
ingestion -> chunking -> embedding -> retrieval -> LLM pipeline for one
feature of the app.

Endpoints:
  POST /ingest        - upload a PDF or paste text -> stores + embeds it
  POST /summarize      - get a simple summary of a document
  POST /chat            - ask a question about a document (RAG)
  POST /quiz             - generate a quiz for a document
  POST /explain-answer  - explain why a quiz answer was wrong, log the attempt
"""

from dotenv import load_dotenv
import os
import uuid
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

import google.generativeai as genai
from modules import ingestion, chunking, vectorstore, llm, database

if os.getenv("GEMINI_API_KEY"):
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

app = FastAPI(title="AI Study Tutor")

# Allow the frontend (running on a different port/file) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

database.init_db()


@app.post("/ingest")
async def ingest(
    text: str = Form(default=None),
    file: UploadFile = File(default=None),
    youtube_url: str = Form(default=None),
    mode: str = Form(default="auto"),
):
    """Accepts a PDF, pasted text, a YouTube link, or a search topic, and processes it."""
    try:
        if file or mode == "pdf":
            if not file:
                raise HTTPException(400, "No file uploaded for PDF mode.")
            file_bytes = await file.read()
            raw_text = ingestion.extract_text_from_pdf(file_bytes)
            title = file.filename
            source_type = "pdf"
        elif youtube_url or mode == "youtube":
            url = youtube_url or text
            if not url:
                raise HTTPException(400, "Provide a YouTube URL.")
            raw_text, title = ingestion.extract_text_from_youtube(url)
            source_type = "youtube"
        elif mode == "topic":
            if not text:
                raise HTTPException(400, "Provide a topic to generate a study guide.")
            title = f"Topic: {text}"
            raw_text = llm.generate_study_guide(text)
            source_type = "topic"
        elif text or mode == "text":
            cleaned_text = ingestion.clean_pasted_text(text)
            if cleaned_text.startswith(("http://", "https://")) and ("youtube.com" in cleaned_text or "youtu.be" in cleaned_text):
                raw_text, title = ingestion.extract_text_from_youtube(cleaned_text)
                source_type = "youtube"
            else:
                raw_text = cleaned_text
                title = raw_text[:50]
                source_type = "text"
        else:
            raise HTTPException(400, "Invalid ingestion input.")

        document_id = str(uuid.uuid4())
        chunks = chunking.chunk_text(raw_text)
        vectorstore.store_chunks(document_id, chunks)
        database.save_document(document_id, title, source_type)

        return {"document_id": document_id, "title": title, "chunk_count": len(chunks)}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/history")
async def history():
    docs = database.get_all_documents()
    return {"documents": docs}


@app.post("/summarize")
async def summarize(document_id: str = Form(...)):
    # Grab a broad sample of the document's chunks to summarize from
    chunks = vectorstore.retrieve_relevant_chunks(document_id, "overview summary", top_k=8)
    if not chunks:
        raise HTTPException(404, "Document not found.")
    combined = "\n\n".join(chunks)
    summary = llm.summarize(combined)
    return {"summary": summary}


@app.post("/chat")
async def chat(document_id: str = Form(...), question: str = Form(...)):
    relevant_chunks = vectorstore.retrieve_relevant_chunks(document_id, question)
    if not relevant_chunks:
        raise HTTPException(404, "Document not found.")
    answer = llm.answer_question(question, relevant_chunks)
    return {"answer": answer}


@app.post("/quiz")
async def quiz(document_id: str = Form(...), num_questions: int = Form(default=5)):
    chunks = vectorstore.retrieve_relevant_chunks(document_id, "key concepts", top_k=8)
    if not chunks:
        raise HTTPException(404, "Document not found.")
    combined = "\n\n".join(chunks)
    questions = llm.generate_quiz(combined, num_questions)
    return {"questions": questions}


@app.post("/explain-answer")
async def explain_answer(
    document_id: str = Form(...),
    question: str = Form(...),
    chosen_option: str = Form(...),
    correct_option: str = Form(...),
):
    relevant_chunks = vectorstore.retrieve_relevant_chunks(document_id, question, top_k=2)
    content = "\n\n".join(relevant_chunks)
    explanation = llm.explain_wrong_answer(question, chosen_option, correct_option, content)
    database.log_quiz_attempt(document_id, question, chosen_option, correct_option)
    return {"explanation": explanation}


@app.get("/")
async def root():
    return {"status": "AI Study Tutor backend is running"}

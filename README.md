# AI Study Chatbot

An AI-powered study assistant that helps students learn more effectively. Upload PDFs, paste text, provide YouTube links, or enter any topic — the app ingests the content, builds a searchable knowledge base, and lets you chat, summarize, and quiz yourself using AI.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi)

---

## Features

| Feature | Description |
|---------|-------------|
| 📄 Multi-source ingestion | Upload PDFs, paste text, provide YouTube URLs, or generate study guides from a topic |
| 💬 RAG-powered chat | Ask questions about your documents — answers are grounded in the ingested content |
| 📝 Summarization | Get concise summaries of any uploaded document |
| 🧠 Quiz generation | Auto-generate multiple-choice quizzes to test your understanding |
| ❌ Answer explanations | When you get a quiz answer wrong, the AI explains why and provides the correct reasoning |
| 📚 Document history | Track all ingested documents with a persistent SQLite database |

---

## Project Structure

```
AI-Study-Chatbot/
├── backend/
│   ├── main.py              # FastAPI server with all endpoints
│   ├── modules/
│   │   ├── ingestion.py     # PDF, text, and YouTube extraction
│   │   ├── chunking.py      # Text chunking for RAG
│   │   ├── vectorstore.py   # Embedding storage and retrieval
│   │   ├── llm.py           # Gemini/Grok LLM integration
│   │   └── database.py      # SQLite document & quiz tracking
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   └── index.html           # Single-page web UI
└── .gitignore
```

---

## Getting Started

### 1. Configure API Key

Copy `.env.example` to `.env` in the `backend` folder and add your API key.

### 2. Set up the backend

```bash
cd backend
pip install -r requirements.txt

# Start the server
uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`.

### 3. Open the frontend

Open `frontend/index.html` in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/ingest` | Upload a PDF, paste text, provide a YouTube URL, or generate a study guide |
| `GET` | `/history` | List all ingested documents |
| `POST` | `/summarize` | Summarize an ingested document |
| `POST` | `/chat` | Ask a question about a document (RAG) |
| `POST` | `/quiz` | Generate a quiz for a document |
| `POST` | `/explain-answer` | Explain why a quiz answer was incorrect |

---

## Requirements

- Python 3.11+
- Modern web browser

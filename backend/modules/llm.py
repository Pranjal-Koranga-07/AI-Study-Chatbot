"""
TOPIC: LLM Integration (the "brain" of the tutor)
----------------------------------------------------
Job: send well-crafted prompts to Gemini's or Grok's chat model for each of
the app's four core features:
  1. summarize()      - explain the content simply
  2. answer_question() - RAG: answer using ONLY the retrieved relevant chunks
  3. generate_quiz()   - create multiple-choice questions from the content
  4. explain_answer()  - patiently explain why a wrong answer was wrong

Supports switching between Google Gemini and xAI Grok.
"""

import os
import json
import re
import requests
import google.generativeai as genai

AI_PROVIDER = os.getenv("AI_PROVIDER", "gemini").lower()
GROK_API_KEY = os.getenv("GROK_API_KEY")
def _model():
    return genai.GenerativeModel("gemini-1.5-flash-latest")


def _query_llm(prompt: str, json_mode: bool = False) -> str:
    """Queries the configured LLM provider (Grok or Gemini)."""
    ai_provider = os.getenv("AI_PROVIDER", "gemini").lower()
    grok_key = os.getenv("GROK_API_KEY")

    if ai_provider == "grok" and grok_key:
        headers = {
            "Authorization": f"Bearer {grok_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": "grok-2",
            "messages": [
                {"role": "user", "content": prompt}
            ]
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
            
        response = requests.post(
            "https://api.x.ai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=45
        )
        if response.status_code == 200:
            data = response.json()
            return data["choices"][0]["message"]["content"]
        else:
            try:
                err_data = response.json()
                err_msg = err_data.get("error", {}).get("message", response.text)
            except Exception:
                err_msg = response.text
            raise ValueError(f"Grok API Error (HTTP {response.status_code}): {err_msg}")
    else:
        # Fallback/Default: Google Gemini
        response = _model().generate_content(prompt)
        return response.text


def generate_study_guide(topic: str) -> str:
    prompt = f"""You are an expert tutor. Create a detailed, comprehensive, and well-structured study guide about the topic: "{topic}".
The study guide should act as a thorough textbook chapter. It should include:
- An overview/introduction.
- Primary sub-concepts and key definitions.
- Detailed explanations and examples of each concept.
- A final summary/wrap-up.

Ensure it is written in clear English and is about 1000 to 1500 words long, so that we have enough detailed material for the student to study, ask questions about, and take quizzes on. Avoid high-level hand-waving; provide substantive educational content.
"""
    return _query_llm(prompt)


def summarize(text: str) -> str:
    prompt = f"""You are a friendly tutor. Explain the following content in
simple terms a college student could understand quickly. Use short
paragraphs and bullet points where helpful. Do not skip important ideas,
but avoid jargon unless you define it.

CONTENT:
{text}
"""
    return _query_llm(prompt)


def answer_question(question: str, retrieved_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(retrieved_chunks)
    prompt = f"""You are a patient tutor. Answer the student's question using
ONLY the context below. If the context doesn't contain the answer, say so
honestly instead of guessing.

CONTEXT:
{context}

STUDENT QUESTION:
{question}
"""
    return _query_llm(prompt)


def generate_quiz(text: str, num_questions: int = 5) -> list[dict]:
    prompt = f"""Create {num_questions} multiple-choice questions to test
understanding of the content below. Return ONLY valid JSON (no markdown
fences, no extra text) in exactly this format:

[
  {{
    "question": "...",
    "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
    "correct_option": "A",
    "explanation": "why this is correct, in one sentence"
  }}
]

CONTENT:
{text}
"""
    raw = _query_llm(prompt, json_mode=True).strip()
    match = re.search(r"\[\s*\{.*\}\s*\]", raw, re.DOTALL)
    if match:
        raw = match.group(0)
    elif raw.startswith("```"):
        lines = [line for line in raw.splitlines() if not line.strip().startswith("```")]
        raw = "\n".join(lines).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse quiz response from model: {exc}\nRaw response: {raw[:200]}")


def explain_wrong_answer(question: str, chosen_option: str, correct_option: str, content: str) -> str:
    prompt = f"""A student answered a quiz question incorrectly. Explain
patiently and encouragingly why their answer was wrong and why the correct
answer is right. Keep it short (3-4 sentences), no scolding tone.

QUESTION: {question}
STUDENT'S ANSWER: {chosen_option}
CORRECT ANSWER: {correct_option}
RELEVANT CONTENT: {content}
"""
    return _query_llm(prompt)

"""
TOPIC: Content Ingestion
-------------------------
Job: take whatever the user gives us (a pasted topic/text, or an uploaded PDF)
and turn it into a single plain-text string. Everything downstream (chunking,
embeddings, LLM) only ever deals with plain text, so this is the "adapter" layer.

(YouTube link support can be added later the same way - a function that
returns plain text - without touching any other file.)
"""

import pdfplumber
import io
import re
import urllib.request
import json
from youtube_transcript_api import YouTubeTranscriptApi


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Takes raw PDF bytes (from an upload) and returns all text found in it."""
    text_parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    full_text = "\n".join(text_parts)

    if not full_text.strip():
        raise ValueError(
            "No extractable text found in this PDF. It may be a scanned "
            "image-only PDF, which needs OCR (not covered in this MVP)."
        )
    return full_text


def clean_pasted_text(raw_text: str) -> str:
    """Basic cleanup for user-pasted topic text (trims whitespace etc.)."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("No text provided.")
    return cleaned


def extract_video_id(url: str) -> str:
    """Extracts the 11-character YouTube video ID from a URL."""
    pattern = r'(?:https?:\/\/)?(?:www\.)?(?:youtube\.com\/(?:[^\/\n\s]+\/\S+\/|(?:v|e(?:mbed)?)\/|\S*?[?&]v=)|youtu\.be\/)([a-zA-Z0-9_-]{11})'
    match = re.search(pattern, url)
    if match:
        return match.group(1)
    raise ValueError("Invalid YouTube URL format.")


def get_youtube_title(video_id: str) -> str:
    """Fetches the video title via YouTube's oEmbed endpoint."""
    try:
        url = f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode())
            return data.get("title", f"YouTube Video ({video_id})")
    except Exception:
        return f"YouTube Video ({video_id})"


def extract_text_from_youtube(url: str) -> tuple[str, str]:
    """Retrieves the transcript from a YouTube video and its title."""
    video_id = extract_video_id(url)
    title = get_youtube_title(video_id)
    try:
        if hasattr(YouTubeTranscriptApi, 'get_transcript'):
            transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
        elif hasattr(YouTubeTranscriptApi, 'fetch'):
            api = YouTubeTranscriptApi()
            transcript_list = api.fetch(video_id)
        else:
            raise ValueError("Unsupported YouTubeTranscriptApi version.")
        
        text_parts = []
        for item in transcript_list:
            if isinstance(item, dict):
                text_parts.append(item.get('text', ''))
            elif hasattr(item, 'text'):
                text_parts.append(item.text)
            elif isinstance(item, (tuple, list)):
                text_parts.append(str(item[0]))
            else:
                text_parts.append(str(item))
                
        text = " ".join(text_parts).strip()
        if not text:
            raise ValueError("Transcript is empty.")
        return text, title
    except Exception as e:
        raise ValueError(f"Could not retrieve transcript for YouTube video ({video_id}): {str(e)}")

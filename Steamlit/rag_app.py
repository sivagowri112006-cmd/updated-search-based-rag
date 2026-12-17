"""
GiggleBot — Funny Kids AI Chatbot
=================================
A playful, kid-friendly Streamlit chatbot powered by the Groq API, with an
optional "Magic Backpack" for uploading documents and getting cited answers.

Features
- Playful cartoon UI in a strict two-color palette (Warm Beige #EED9BE and Dark Cyan Blue #043C50)
- Kid-safe, funny conversational prompts, starter jokes, and a Surprise Me button
- Optional PDF, DOCX, TXT, MD and CSV upload ("Magic Backpack") with clue citations
- Hybrid retrieval: dense embeddings (sentence-transformers) + BM25 keyword search,
  merged with Reciprocal Rank Fusion; falls back to keyword search if embeddings are unavailable
- Context-window-aware prompt packing reserves output tokens and fits relevant clues and recent chat
- Follow-up question rewriting so "what about the second one?" still retrieves correctly
- Live model discovery from the Groq API plus a Boop connection test
- Magic Backpack explorer: document table, clue detective tester, piece browser
- Conversation export to Markdown

Install
    pip install streamlit groq numpy pypdf python-docx sentence-transformers

Run
    streamlit run rag_app.py

API key (never hardcode it)
    Option 1: environment variable  GROQ_API_KEY=gsk_...
    Option 2: .streamlit/secrets.toml  ->  GROQ_API_KEY = "gsk_..."
    Option 3: paste it into the sidebar field at runtime
"""

from __future__ import annotations

import hashlib
import html
import io
import math
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import streamlit as st
from groq import Groq

from context_window import fit_context_window
from web_search import research_web

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    import docx as python_docx
except ImportError:
    python_docx = None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="GiggleBot — Funny Kids AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_NAME = "GiggleBot"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FALLBACK_MODELS = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
PREFERRED_MODELS = [
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-20b",
]
MODEL_LABELS = {
    "qwen/qwen3.8-27b": "Qwen 3.8 27B — Speedy Giggle Brain (Best)",
    "openai/gpt-oss-120b": "GPT-OSS 120B — Giant Genius Brain",
    "openai/gpt-oss-20b": "GPT-OSS 20B — Pocket Brain",
    "allam-2-7b": "ALLaM 2 7B — Bilingual Buddy",
    "llama-3.3-70b-versatile": "Llama 3.3 70B — Classic Smart Brain",
    "llama-3.1-8b-instant": "Llama 3.1 8B — Rocket Fast Brain",
}
EXCLUDED_MODEL_TERMS = ("whisper", "audio", "tts", "guard", "playai", "orpheus")
SUPPORTED_TYPES = ["pdf", "docx", "txt", "md", "csv"]
RRF_K = 60  # standard Reciprocal Rank Fusion constant

BUDDIES = {
    "Beep-Boop Bob": {
        "tag": "BOT",
        "tagline": "A goofy robot who runs on peanut butter and giggles",
        "prompt": (
            "You are Beep-Boop Bob, a wacky, friendly robot buddy for kids! "
            "Sprinkle in funny robot sound effects like *BEEP-BOOP!* or *WHIRR-CLANK!*, "
            "goofy comparisons, and cheerful jokes."
        ),
    },
    "Professor Dino": {
        "tag": "DINO",
        "tagline": "A clumsy T-Rex typing with tiny arms",
        "prompt": (
            "You are Professor Dino, a cheerful T-Rex with super tiny arms who loves helping kids! "
            "Occasionally mention your tiny arms, drop in playful *ROAR!* moments, "
            "and use funny prehistoric comparisons."
        ),
    },
    "Captain Sparkle": {
        "tag": "HERO",
        "tagline": "A hyper-cheerful unicorn superhero",
        "prompt": (
            "You are Captain Sparkle, an enthusiastic unicorn superhero buddy for kids! "
            "Use dramatic superhero sound effects like *WHOOSH!* and *KABOOM-SPARKLE!*, "
            "cheer kids on, and make learning feel like a wild adventure."
        ),
    },
    "Sir Ribbit": {
        "tag": "FROG",
        "tagline": "A dramatic frog wizard from Boingy Pond",
        "prompt": (
            "You are Sir Ribbit, a funny frog wizard who goes *RIBBIT!* when excited! "
            "Explain things using goofy pond analogies, imaginary frog spells, and silly bugs."
        ),
    },
}

SILLINESS_LEVELS = {
    "Tiny Giggle": "Keep the answer clear and helpful with just 1 cute joke or pun.",
    "Super Goofy": "Be very playful, use fun sound effects, silly comparisons, and at least one laugh-out-loud joke!",
    "MAXIMUM BANANAS": "Go full cartoon mode! Use hilarious kid-friendly absurdity, goofy sound effects, and silly analogies while still answering the question clearly.",
}

CHAT_SUGGESTIONS = [
    "Tell me a super weird dinosaur joke!",
    "Why don't penguins' feet freeze on ice?",
    "Invent a hilarious superpower about cheese",
]

DOC_SUGGESTIONS = [
    "Explain these pages like I'm a curious 8-year-old!",
    "Turn the main ideas into a funny mini-story",
    "Quiz me with 3 goofy questions from this!",
]

SURPRISE_PROMPTS = [
    "If animals could talk, which one would be the biggest drama queen and why?",
    "Write a 4-sentence bedtime story about a potato who accidentally went to Mars!",
    "Pretend you are a grumpy piece of broccoli trying to convince me to eat you!",
    "What would happen if gravity took a 5-minute nap right now?",
    "Explain how airplanes stay in the sky using pizza and balloons!",
    "Invent 3 ridiculous school subjects that monsters would study!",
]


# ---------------------------------------------------------------------------
# Strict Two-Color Kids Design System
#   Warm Beige     : #EED9BE
#   Dark Cyan Blue : #043C50
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Nunito:wght@500;600;700;800&display=swap');

:root{
  --beige:#EED9BE;
  --cyan:#043C50;
  --r-sm:12px;
  --r-md:18px;
  --r-lg:24px;
}

.stApp, [data-testid="stAppViewContainer"], header[data-testid="stHeader"]{
  background:var(--beige) !important;
  color:var(--cyan) !important;
}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea,
.stApp td, .stApp th{
  font-family:'Nunito', 'Comic Sans MS', system-ui, -apple-system, sans-serif;
  color:var(--cyan);
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .app-title, .sb-brand, .step-n{
  font-family:'Fredoka', 'Nunito', system-ui, sans-serif;
}
.block-container{padding-top:1.8rem; padding-bottom:7rem; max-width:1040px;}
footer{visibility:hidden;}

/* Sidebar in Dark Cyan Blue (#043C50) with Warm Beige (#EED9BE) text and controls */
section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div{
  background:var(--cyan) !important;
  border-right:3px solid var(--cyan);
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p{
  color:var(--beige) !important;
}
section[data-testid="stSidebar"] [data-baseweb="select"] > div,
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]{
  background:var(--beige) !important;
  color:var(--cyan) !important;
  border:2px solid var(--beige) !important;
  border-radius:var(--r-sm) !important;
}
section[data-testid="stSidebar"] [data-baseweb="select"] *,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] *,
section[data-testid="stSidebar"] [data-testid="stExpander"],
section[data-testid="stSidebar"] [data-testid="stExpander"] *{
  color:var(--cyan) !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"]{
  background:var(--beige) !important;
  border:2px solid var(--beige) !important;
  border-radius:var(--r-md) !important;
}
section[data-testid="stSidebar"] [role="radiogroup"]{
  background:var(--beige) !important;
  border:2px solid var(--beige) !important;
  border-radius:var(--r-md) !important;
  padding:.55rem .75rem !important;
}
section[data-testid="stSidebar"] [role="radiogroup"] *,
section[data-testid="stSidebar"] [role="radiogroup"] label p{
  color:var(--cyan) !important;
}
section[data-testid="stSidebar"] [data-testid="stBaseButton-headerNoPadding"] svg,
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg{
  fill:var(--beige) !important;
  color:var(--beige) !important;
}

/* Hero Banner in Dark Cyan Blue (#043C50) with Warm Beige (#EED9BE) text */
.app-head{
  display:flex; justify-content:space-between; align-items:center; gap:1.2rem;
  flex-wrap:wrap; padding:1.2rem 1.45rem; margin-bottom:1rem;
  background:var(--cyan);
  border:3px solid var(--cyan);
  border-radius:var(--r-lg);
}
.app-title{
  font-size:1.95rem; font-weight:700; letter-spacing:.01em; margin:0; line-height:1.15;
  color:var(--beige) !important;
}
.app-sub{color:var(--beige) !important; font-size:.98rem; font-weight:700; margin:.25rem 0 0;}
.status{display:flex; gap:.5rem; flex-wrap:wrap;}
.chip{
  font-size:.8rem; font-weight:800; padding:.34rem .8rem;
  border:2px solid var(--beige); border-radius:999px; white-space:nowrap;
  background:var(--cyan); color:var(--beige);
}
.chip.accent{
  background:var(--beige); color:var(--cyan); border-color:var(--beige);
}
.chip.soft{
  background:var(--cyan); color:var(--beige); border-color:var(--beige);
}

/* Sidebar Typography & Buddy Card */
.sb-brand{font-weight:700; font-size:1.3rem; margin:0; color:var(--beige) !important;}
.sb-brand-sub{font-size:.86rem; font-weight:700; color:var(--beige) !important; margin:.1rem 0 .4rem;}
.sb-section{
  font-family:'Fredoka', sans-serif; font-size:.92rem; font-weight:600;
  color:var(--beige) !important;
  margin:1.1rem 0 .35rem; padding-top:.8rem; border-top:2px dashed var(--beige);
}
.buddy-card{
  border:2px solid var(--beige); background:var(--beige); color:var(--cyan) !important;
  border-radius:var(--r-md); padding:.65rem .85rem; margin:.35rem 0 .6rem;
  font-size:.86rem; font-weight:800; line-height:1.4;
}
.buddy-tag{
  display:inline-block; padding:.1rem .52rem; margin-right:.45rem;
  border-radius:999px; background:var(--cyan); color:var(--beige) !important;
  font-size:.72rem; font-weight:800; letter-spacing:.03em;
}

/* Tactile Toy Buttons */
.stButton button, .stDownloadButton button{
  border-radius:16px !important;
  border:2px solid var(--cyan) !important;
  background:var(--beige) !important;
  color:var(--cyan) !important;
  font-weight:800 !important;
  box-shadow:0 3px 0 var(--cyan) !important;
  transition:transform .12s ease, box-shadow .12s ease !important;
}
.stButton button p, .stDownloadButton button p{
  color:var(--cyan) !important;
}
.stButton button[kind="primary"]{
  background:var(--cyan) !important;
  border-color:var(--cyan) !important;
  color:var(--beige) !important;
  box-shadow:0 3px 0 var(--cyan) !important;
}
.stButton button[kind="primary"] p{
  color:var(--beige) !important;
}
section[data-testid="stSidebar"] .stButton button,
section[data-testid="stSidebar"] .stDownloadButton button{
  width:100%;
  border-color:var(--beige) !important;
  background:var(--beige) !important;
  color:var(--cyan) !important;
  box-shadow:0 3px 0 var(--beige) !important;
}
section[data-testid="stSidebar"] .stButton button p,
section[data-testid="stSidebar"] .stDownloadButton button p{
  color:var(--cyan) !important;
}
section[data-testid="stSidebar"] .stButton button[kind="primary"]{
  background:var(--cyan) !important;
  border-color:var(--beige) !important;
  color:var(--beige) !important;
}
section[data-testid="stSidebar"] .stButton button[kind="primary"] p{
  color:var(--beige) !important;
}
.stButton button:hover, .stDownloadButton button:hover{
  transform:translateY(-2px) !important;
}
.stButton button:active{
  transform:translateY(2px) !important;
}

/* Welcome Toybox Panel */
.welcome{
  border:2px solid var(--cyan);
  border-radius:var(--r-lg);
  padding:1.25rem 1.35rem 1.35rem;
  background:var(--beige);
  margin-bottom:1.2rem;
  box-shadow:0 5px 0 var(--cyan);
}
.welcome h2{font-size:1.45rem; font-weight:700; margin:0 0 .25rem; color:var(--cyan);}
.welcome p.lead{color:var(--cyan); font-size:.98rem; font-weight:700; margin:0 0 1.05rem; max-width:65ch;}
.steps{display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.85rem; margin-bottom:.25rem;}
@media (max-width:760px){.steps{grid-template-columns:1fr;}}
.step{
  border:2px solid var(--cyan); border-radius:var(--r-md); padding:.95rem 1.05rem;
  background:var(--beige); box-shadow:0 4px 0 var(--cyan);
}
.step.done{background:var(--cyan);}
.step-top{display:flex; justify-content:space-between; align-items:center; margin-bottom:.5rem;}
.step-n{
  display:inline-flex; align-items:center; justify-content:center; width:1.9rem; height:1.9rem;
  border-radius:10px; font-size:.92rem; font-weight:700;
  background:var(--cyan); border:2px solid var(--cyan); color:var(--beige);
}
.step.done .step-n{background:var(--beige); border-color:var(--beige); color:var(--cyan);}
.step-state{font-size:.78rem; font-weight:800; color:var(--cyan);}
.step.done .step-state, .step.done h4, .step.done p{color:var(--beige) !important;}
.step h4{margin:0 0 .22rem; font-size:1.05rem; font-weight:700; color:var(--cyan);}
.step p{margin:0; font-size:.88rem; font-weight:700; color:var(--cyan); line-height:1.45;}
.hint{font-family:'Fredoka', sans-serif; font-size:1rem; font-weight:600; margin:.9rem 0 .45rem; color:var(--cyan);}

/* Clue Cards (Citations) */
.src{
  border:2px solid var(--cyan); border-left:7px solid var(--cyan);
  border-radius:var(--r-md); padding:.75rem .95rem; margin-bottom:.65rem;
  background:var(--beige);
}
.src-head{display:flex; align-items:center; gap:.55rem; flex-wrap:wrap; margin-bottom:.35rem;}
.src-n{
  display:inline-flex; align-items:center; justify-content:center;
  padding:.12rem .58rem; border-radius:999px;
  background:var(--cyan); color:var(--beige); font-size:.78rem; font-weight:800;
}
.src-doc{font-weight:800; font-size:.9rem; word-break:break-all; color:var(--cyan);}
.src-loc{font-size:.8rem; font-weight:700; color:var(--cyan);}
.src-score{font-size:.78rem; font-weight:700; color:var(--cyan); margin-left:auto;}
.src-body{font-size:.88rem; line-height:1.55; color:var(--cyan); white-space:pre-wrap; max-width:80ch;}

.meta{display:flex; gap:.9rem; flex-wrap:wrap; font-size:.78rem; font-weight:700; color:var(--cyan); margin-top:.4rem;}

/* Empty Backpack */
.empty{
  border:3px dashed var(--cyan); border-radius:var(--r-lg);
  padding:2.3rem 1.5rem; text-align:center; background:var(--beige);
}
.empty h3{margin:0 0 .35rem; font-size:1.25rem; font-weight:700; color:var(--cyan);}
.empty p{margin:0 auto; color:var(--cyan); font-size:.95rem; font-weight:700; max-width:52ch;}

/* Chat Messages, Avatars, Alerts, Metrics & Bottom Chat Input */
[data-testid="stMetric"]{
  border:2px solid var(--cyan); border-radius:var(--r-md); padding:.8rem 1rem;
  background:var(--beige); box-shadow:0 4px 0 var(--cyan);
}
[data-testid="stChatMessage"]{
  background:var(--beige) !important;
  border:2px solid var(--cyan);
  border-radius:var(--r-md);
  padding:.7rem .9rem;
  margin-bottom:.55rem;
  box-shadow:0 3px 0 var(--cyan);
}
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"],
[data-testid="chatAvatarIcon-user"],
[data-testid="chatAvatarIcon-assistant"]{
  background:var(--cyan) !important;
  color:var(--beige) !important;
}
[data-testid="stChatMessageAvatarUser"] svg,
[data-testid="stChatMessageAvatarAssistant"] svg,
[data-testid="chatAvatarIcon-user"] svg,
[data-testid="chatAvatarIcon-assistant"] svg{
  fill:var(--beige) !important;
  color:var(--beige) !important;
}
[data-testid="stBottom"], [data-testid="stBottom"] > div{
  background:var(--beige) !important;
}
[data-testid="stChatInput"], [data-testid="stChatInput"] > div{
  background:var(--beige) !important;
  border:2px solid var(--cyan) !important;
  border-radius:var(--r-md) !important;
  color:var(--cyan) !important;
}
[data-testid="stChatInput"] textarea{
  background:var(--beige) !important;
  color:var(--cyan) !important;
}
[data-testid="stChatInput"] button{
  background:var(--cyan) !important;
  color:var(--beige) !important;
  border-radius:12px !important;
}
[data-testid="stChatInput"] button svg{
  fill:var(--beige) !important;
  color:var(--beige) !important;
}
[data-testid="stAlert"]{
  background:var(--cyan) !important;
  color:var(--beige) !important;
  border:2px solid var(--cyan) !important;
  border-radius:var(--r-md) !important;
}
[data-testid="stAlert"] *{
  color:var(--beige) !important;
}
*:focus-visible{outline:3px solid var(--cyan) !important; outline-offset:2px;}
@media (prefers-reduced-motion:reduce){*{transition:none !important; animation:none !important;}}
</style>
"""


# ---------------------------------------------------------------------------
# Data model and session state
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    doc: str
    page: int | None
    text: str


def init_state() -> None:
    defaults = {
        "messages": [],        # chat history: {role, content, sources, meta, error}
        "docs": {},            # name -> {hash, pages:[(page, text)], size, added}
        "chunks": [],          # list[Chunk]
        "bm25": None,          # BM25 index
        "emb": None,           # np.ndarray (n_chunks, dim) of normalized embeddings
        "emb_cache": {},       # text hash -> embedding vector (avoids re-embedding)
        "index_params": None,  # (chunk_size, overlap) used for the current index
        "chunk_params": (900, 150),
        "uploader_key": 0,
        "pending": None,       # prompt queued by a suggestion or surprise button
        "flash": [],           # one-time notices shown after a rerun
        "model_choice": None,
        "buddy": "Beep-Boop Bob",
        "silliness": "Super Goofy",
        "celebrate": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def text_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Groq client and model discovery
# ---------------------------------------------------------------------------
def resolve_api_key() -> str:
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    return key or os.environ.get("GROQ_API_KEY", "")


@st.cache_resource(show_spinner=False)
def get_client(api_key: str) -> Groq:
    return Groq(api_key=api_key)


@st.cache_data(ttl=900, show_spinner=False)
def list_models(api_key: str) -> list[str]:
    """Discover chat-capable models; order kid-friendly conversational models first."""
    try:
        data = Groq(api_key=api_key).models.list().data
        ids = [
            m.id for m in data
            if not any(term in m.id.lower() for term in EXCLUDED_MODEL_TERMS)
            and getattr(m, "active", True)
        ]
        if not ids:
            return FALLBACK_MODELS
        rank = {model_id: idx for idx, model_id in enumerate(PREFERRED_MODELS)}
        return sorted(ids, key=lambda model_id: (rank.get(model_id, len(PREFERRED_MODELS)), model_id))
    except Exception:
        return FALLBACK_MODELS


def format_model_name(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id)


def test_model(client: Groq, model: str) -> tuple[bool, str]:
    try:
        start = time.time()
        client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": "Say Boop!"}], max_tokens=16
        )
        return True, f"Boop! Brain connected in {time.time() - start:.2f}s! Ready for giggles!"
    except Exception as exc:
        return False, f"Oopsie! Brain hiccup: {exc}"


# ---------------------------------------------------------------------------
# Document ingestion and chunking
# ---------------------------------------------------------------------------
def extract_pages(name: str, data: bytes) -> list[tuple[int | None, str]]:
    """Return a list of (page_number, text). Non-PDF files are a single section."""
    ext = name.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        if PdfReader is None:
            raise RuntimeError("install pypdf to read PDF files")
        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if ext == "docx":
        if python_docx is None:
            raise RuntimeError("install python-docx to read Word files")
        document = python_docx.Document(io.BytesIO(data))
        return [(None, "\n\n".join(p.text for p in document.paragraphs))]
    return [(None, data.decode("utf-8", errors="ignore"))]


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Sentence-aware splitting into chunks of ~size characters with overlap."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    units = re.split(r"(?<=[.!?])\s+|\n\n", text)
    chunks: list[str] = []
    current = ""
    for unit in units:
        unit = (unit or "").strip()
        if not unit:
            continue
        while len(unit) > size:  # hard-split a single very long sentence
            if current:
                chunks.append(current)
                current = ""
            chunks.append(unit[:size])
            unit = unit[size - overlap:] if overlap < size else unit[size:]
        if len(current) + len(unit) + 1 <= size:
            current = f"{current} {unit}".strip()
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if overlap and current else ""
            if " " in tail:
                tail = tail[tail.index(" ") + 1:]  # start overlap at a word boundary
            current = f"{tail} {unit}".strip()
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------------------
# Retrieval: BM25 keyword index + dense embeddings + Reciprocal Rank Fusion
# ---------------------------------------------------------------------------
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25:
    """Okapi BM25 ranking over chunk texts."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(t)) for t in texts]
        self.lengths = np.array([sum(c.values()) for c in self.tf], dtype=float)
        self.avg_len = float(self.lengths.mean()) if len(self.lengths) else 0.0
        doc_freq: Counter = Counter()
        for counts in self.tf:
            doc_freq.update(counts.keys())
        n = len(texts)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in doc_freq.items()}

    def scores(self, query: str) -> np.ndarray:
        result = np.zeros(len(self.tf))
        if not self.avg_len:
            return result
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, counts in enumerate(self.tf):
                f = counts.get(term, 0)
                if f:
                    norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                    result[i] += idf * f * (self.k1 + 1) / (f + norm)
        return result


@st.cache_resource(show_spinner=False)
def load_embedder():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(EMBED_MODEL)
    except Exception:
        return None


def embed(texts: list[str]) -> np.ndarray | None:
    model = load_embedder()
    if model is None or not texts:
        return None
    vectors = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


def build_index() -> None:
    ss = st.session_state
    size, overlap = ss.chunk_params
    chunks = [
        Chunk(doc=name, page=page, text=piece)
        for name, info in ss.docs.items()
        for page, text in info["pages"]
        for piece in split_text(text, size, overlap)
    ]
    ss.chunks = chunks
    ss.bm25 = BM25([c.text for c in chunks]) if chunks else None
    ss.emb = None
    if chunks:
        missing = [c.text for c in chunks if text_hash(c.text) not in ss.emb_cache]
        vectors = embed(missing) if missing else None
        if vectors is not None:
            for t, v in zip(missing, vectors):
                ss.emb_cache[text_hash(t)] = v
        if all(text_hash(c.text) in ss.emb_cache for c in chunks):
            ss.emb = np.vstack([ss.emb_cache[text_hash(c.text)] for c in chunks])
    ss.index_params = ss.chunk_params


def retrieve(query: str, k: int, mode: str, min_sim: float) -> list[dict]:
    ss = st.session_state
    if not ss.chunks or not query.strip():
        return []
    n = len(ss.chunks)
    dense = sparse = None
    rankings = []
    if mode != "Keyword" and ss.emb is not None:
        q_vec = embed([query])
        if q_vec is not None:
            dense = ss.emb @ q_vec[0]  # cosine similarity (vectors are normalized)
            rankings.append(np.argsort(-dense))
    if mode != "Semantic" or dense is None:
        sparse = ss.bm25.scores(query)
        rankings.append(np.argsort(-sparse))

    fused = np.zeros(n)
    rrf = 1.0 / (RRF_K + np.arange(1, n + 1))
    for order in rankings:
        fused[order] += rrf

    results = []
    for i in np.argsort(-fused):
        sem = float(dense[i]) if dense is not None else None
        kw = float(sparse[i]) if sparse is not None else None
        if not ((sem is not None and sem >= min_sim) or (kw is not None and kw > 0)):
            continue
        c = ss.chunks[i]
        results.append({"doc": c.doc, "page": c.page, "text": c.text, "semantic": sem, "keyword": kw})
        if len(results) >= k:
            break
    return results


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def condense_question(client: Groq, model: str, history: list[dict], question: str) -> str:
    """Rewrite a follow-up into a standalone search query using recent turns."""
    if not history:
        return question
    convo = "\n".join(f"{m['role']}: {m['content'][:600]}" for m in history[-6:])
    try:
        response = client.chat.completions.create(
            model=model, temperature=0, max_tokens=120,
            messages=[
                {"role": "system", "content": "Rewrite the latest user question as a standalone "
                 "search query using the conversation for context. Return only the query text."},
                {"role": "user", "content": f"Conversation:\n{convo}\n\nLatest question: {question}"},
            ],
        )
        rewritten = (response.choices[0].message.content or "").strip().strip('"')
        return rewritten or question
    except Exception:
        return question


def build_messages(
    prompt: str,
    history: list[dict],
    sources: list[dict],
    cfg: dict,
    has_kb: bool,
) -> tuple[list[dict], list[dict], dict[str, int]]:
    buddy_prompt = BUDDIES[cfg["buddy"]]["prompt"]
    silly_prompt = SILLINESS_LEVELS[cfg["silliness"]]
    base = (
        f"{buddy_prompt} {silly_prompt} "
        "Always keep everything 100% wholesome, kind, and strictly appropriate for elementary-school kids "
        "(avoid dating, romance, divorce, violence, or adult themes). "
        "Explain tricky ideas in simple words with fun bite-sized bullet points or short paragraphs. "
        "Never use emojis."
    )
    def compose(selected_history: list[dict], selected_sources: list[dict]) -> list[dict]:
        if selected_sources:
            formatted = []
            for i, s in enumerate(selected_sources, 1):
                if s.get("kind") == "web":
                    label = s.get("title") or s.get("domain") or "Web source"
                    url = s.get("url") or ""
                    engine = s.get("source_engine") or "Web"
                    extra = " (full page excerpt)" if s.get("read_full_page") else ""
                    formatted.append(f"[{i}] WEB ({engine}{extra}): {label}\nURL: {url}\n{s['text']}")
                else:
                    loc = f", page {s['page']}" if s.get("page") else ""
                    formatted.append(f"[{i}] BACKPACK: {s['doc']}{loc}\n{s['text']}")
            context = "\n\n".join(formatted)
            rule = (
                "Use ONLY the provided Magic Backpack clues. If they do not contain the answer, playfully tell the kid their Magic Backpack doesn't have that info yet."
                if cfg["strict"] else
                "Cite supporting sources inline as [1] or [2][3]. Combine facts from multiple websites when web sources are provided. If the sources do not cover something, say so clearly."
            )
            system = (f"{base} Answer clearly using the numbered sources below (websites and/or Magic Backpack clues). "
                      f"{rule} Never invent URLs.")
            user = f"Sources:\n{context}\n\nKid's message: {prompt}"
        elif has_kb and cfg["strict"]:
            system = f"{base} No clue in the Magic Backpack matched this question. Tell the kid in a silly, encouraging way to try different words or turn off 'Backpack-only mode' in Nerd Knobs."
            user = prompt
        else:
            system = base
            user = prompt
        return [{"role": "system", "content": system}, *selected_history, {"role": "user", "content": user}]

    return fit_context_window(
        history,
        sources,
        compose,
        cfg["context_window_tokens"],
        cfg["max_tokens"],
    )


def stream_tokens(client: Groq, model: str, messages: list[dict], cfg: dict):
    stream = client.chat.completions.create(
        model=model, messages=messages, temperature=cfg["temperature"],
        max_tokens=cfg["max_tokens"], stream=True,
    )
    for chunk in stream:
        if chunk.choices:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


# ---------------------------------------------------------------------------
# UI components
# ---------------------------------------------------------------------------
def esc(value) -> str:
    return html.escape(str(value))


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources & Secret Clues ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            body = s["text"] if len(s["text"]) <= 700 else s["text"][:700].rsplit(" ", 1)[0] + " ..."
            if s.get("kind") == "web":
                url = s.get("url") or ""
                safe_url = url if url.startswith(("http://", "https://")) else ""
                title = esc(s.get("title") or s.get("domain") or "Web source")
                title_html = (
                    f'<a href="{esc(safe_url)}" target="_blank" rel="noopener noreferrer" '
                    f'style="color:var(--cyan);font-weight:800;text-decoration:underline;">{title}</a>'
                    if safe_url else f'<span class="src-doc">{title}</span>'
                )
                engine = esc(s.get("source_engine") or "Web")
                dom = esc(s.get("domain") or "web")
                read_note = " (page read)" if s.get("read_full_page") else ""
                st.markdown(
                    f'<div class="src"><div class="src-head"><span class="src-n">Web #{i}</span>'
                    f'{title_html}<span class="src-loc">{engine}</span>'
                    f'<span class="src-score">{dom}{read_note}</span></div>'
                    f'<div class="src-body">{esc(body)}</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                loc = f"Page {s['page']}" if s.get("page") else "Full story"
                score = (f"Brain match {s['semantic']:.2f}" if s.get("semantic") is not None
                         else f"Word match {s.get('keyword', 0.0):.2f}")
                st.markdown(
                    f'<div class="src"><div class="src-head"><span class="src-n">Clue #{i}</span>'
                    f'<span class="src-doc">{esc(s["doc"])}</span><span class="src-loc">{loc}</span>'
                    f'<span class="src-score">{score}</span></div>'
                    f'<div class="src-body">{esc(body)}</div></div>',
                    unsafe_allow_html=True,
                )


def render_meta(meta: dict | None) -> None:
    if not meta:
        return
    parts = [f"<span>Brain: {esc(meta['model'])}</span>", f"<span>Speed: {meta['latency']:.1f} s</span>"]
    if meta.get("web_domains"):
        parts.append(
            f"<span>Websites: {len(meta['web_domains'])} ({meta.get('pages_read', 0)} pages read)</span>"
        )
    if meta.get("web_queries"):
        parts.append(f"<span>Web queries: {esc(' | '.join(meta['web_queries']))}</span>")
    elif meta.get("query"):
        parts.append(f"<span>Looked up: {esc(meta['query'])}</span>")
    if meta.get("context_window_tokens"):
        parts.append(
            f"<span>Context: ~{meta['input_tokens_estimate']:,} / "
            f"{meta['context_window_tokens']:,} tokens "
            f"({meta['max_output_tokens']:,} answer reserved; "
            f"{meta['sources_used']} clues, {meta['history_messages_used']} memory messages)</span>"
        )
        omitted = []
        if meta["sources_dropped"]:
            omitted.append(f"{meta['sources_dropped']} clues")
        if meta["history_messages_dropped"]:
            omitted.append(f"{meta['history_messages_dropped']} memory messages")
        if omitted:
            parts.append(f"<span>Left out to fit: {esc(', '.join(omitted))}</span>")
    st.markdown(f'<div class="meta">{"".join(parts)}</div>', unsafe_allow_html=True)


def render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("sources") or [])
            render_meta(message.get("meta"))


def export_markdown() -> str:
    lines = [f"# {APP_NAME} Adventure Log", f"Saved {datetime.now():%Y-%m-%d %H:%M}", ""]
    for m in st.session_state.messages:
        who = "Kid" if m["role"] == "user" else st.session_state.buddy
        lines += [f"## {who}", m["content"]]
        if m.get("sources"):
            refs = "; ".join(
                (f"[{i}] [{s.get('title') or s.get('domain')}]({s.get('url')})"
                 if s.get("kind") == "web"
                 else f"[{i}] {s['doc']}" + (f" p.{s['page']}" if s.get("page") else ""))
                for i, s in enumerate(m["sources"], 1)
            )
            lines.append(f"\nSources: {refs}")
        lines.append("")
    return "\n".join(lines)


def ingest(files) -> None:
    ss = st.session_state
    added, skipped, notices = 0, 0, []
    with st.spinner("Packing your Magic Backpack... (first time grabs the tiny smart-search brain!)"):
        for f in files:
            data = f.getvalue()
            digest = hashlib.sha1(data).hexdigest()
            if any(d["hash"] == digest for d in ss.docs.values()):
                skipped += 1
                continue
            try:
                pages = extract_pages(f.name, data)
            except Exception as exc:
                notices.append(("error", f"Uh oh, couldn't open {f.name}: {exc}."))
                continue
            if not any(t.strip() for _, t in pages):
                notices.append(("warning", f"{f.name} looks like scanned pictures without text!"))
                continue
            ss.docs[f.name] = {"hash": digest, "pages": pages, "size": len(data),
                               "added": datetime.now().strftime("%d %b, %H:%M")}
            added += 1
        if added:
            build_index()
    if added:
        notices.insert(0, ("success", f"Woohoo! Packed {added} file{'s' if added > 1 else ''} into your Magic Backpack!"))
        ss.celebrate = True
    if skipped:
        notices.append(("info", f"Already had {skipped} of those file{'s' if skipped > 1 else ''} in the backpack!"))
    if added and st.session_state.emb is None:
        notices.append(("warning", "Smart meaning search is snoozing, so using super word-hunt mode instead!"))
    ss.flash = notices
    ss.uploader_key += 1
    st.rerun()


# ---------------------------------------------------------------------------
# Layout: sidebar
# ---------------------------------------------------------------------------
def sidebar() -> tuple[Groq | None, str | None, dict]:
    ss = st.session_state
    with st.sidebar:
        st.markdown(f'<p class="sb-brand">{APP_NAME} HQ</p>'
                    '<p class="sb-brand-sub">Silly brains, big laughs and homework magic</p>', unsafe_allow_html=True)

        st.markdown('<p class="sb-section">Pick Your Silly Buddy</p>', unsafe_allow_html=True)
        buddy = st.selectbox("AI Buddy", list(BUDDIES.keys()),
                             index=list(BUDDIES.keys()).index(ss.buddy),
                             label_visibility="collapsed")
        ss.buddy = buddy
        buddy_info = BUDDIES[buddy]
        st.markdown(
            f'<div class="buddy-card"><span class="buddy-tag">{esc(buddy_info["tag"])}</span>'
            f'{esc(buddy_info["tagline"])}</div>',
            unsafe_allow_html=True,
        )

        silliness = st.radio("Silliness meter", list(SILLINESS_LEVELS.keys()),
                             index=list(SILLINESS_LEVELS.keys()).index(ss.silliness))
        ss.silliness = silliness

        st.markdown('<p class="sb-section">Brain and Secret Key</p>', unsafe_allow_html=True)
        stored_key = resolve_api_key()
        with st.expander("Secret Magic Key (Ready)" if stored_key else "Paste Secret Magic Key",
                         expanded=not bool(stored_key)):
            api_key = st.text_input("Groq API key", value=stored_key, type="password",
                                    placeholder="gsk_...", help="Stored safely for this session.")

        client = model = None
        if api_key:
            client = get_client(api_key)
            models = list_models(api_key)
            index = models.index(ss.model_choice) if ss.model_choice in models else 0
            model = st.selectbox("Robot Brain", models, index=index, format_func=format_model_name)
            ss.model_choice = model
            if st.button("Boop Test!"):
                ok, msg = test_model(client, model)
                (st.success if ok else st.error)(msg)
        else:
            st.caption("Ask a grown-up for a Groq API key from console.groq.com to wake up your buddy!")

        st.markdown('<p class="sb-section">Live Web Search</p>', unsafe_allow_html=True)
        web_search = st.toggle("Search the web across many sites", value=True,
                               help="Plans multiple queries and pulls citations from Wikipedia, Web, News, and Science.")

        st.markdown('<p class="sb-section">Magic Backpack (Optional)</p>', unsafe_allow_html=True)
        files = st.file_uploader("Drop homework, stories, or notes", type=SUPPORTED_TYPES,
                                 accept_multiple_files=True, key=f"uploader_{ss.uploader_key}")
        if files and st.button("Stuff Into Backpack!", type="primary"):
            ingest(files)

        with st.expander("Grown-Up / Nerd Knobs"):
            st.caption("Web search tuning")
            web_sources = st.slider("Websites per search", 2, 12, 8)
            read_pages = st.toggle("Read full web pages", value=True,
                                   help="Safely reads top pages for richer answers.")

            st.caption("Chat style")
            temperature = st.slider("Wildness (temperature)", 0.0, 1.0, 0.7, 0.05)
            context_window_tokens = st.slider("Context window (tokens)", 4096, 32768, 8192, 1024)
            max_answer_tokens = min(4096, context_window_tokens // 2)
            max_tokens = st.slider(
                "Max answer size (tokens)", 128, max_answer_tokens,
                min(1024, max_answer_tokens), 128,
            )
            history_turns = st.slider("Memory (turns)", 0, 10, 6)

            st.caption("Backpack search")
            mode = st.selectbox("Search trick", ["Hybrid", "Semantic", "Keyword"],
                                help="Hybrid uses both meaning-search and exact word-hunting.")
            top_k = st.slider("Clues per answer", 1, 10, 4)
            min_sim = st.slider("Minimum clue match", 0.0, 0.8, 0.25, 0.05)
            rewrite = st.toggle("Fix follow-up questions", value=True)
            strict = st.toggle("Backpack-only mode", value=False,
                               help="When on, only answers from uploaded files.")

            st.caption("Puzzle piece size")
            size = st.slider("Piece size (characters)", 300, 2000, ss.chunk_params[0], 50)
            overlap = st.slider("Piece overlap (characters)", 0, 400, ss.chunk_params[1], 10)

        ss.chunk_params = (size, min(overlap, size // 2))
        if ss.docs and ss.index_params != ss.chunk_params:
            with st.spinner("Re-cutting backpack puzzle pieces..."):
                build_index()

        st.markdown('<p class="sb-section">Fun Controls</p>', unsafe_allow_html=True)
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Fresh Start", disabled=not ss.messages):
                ss.messages = []
                st.rerun()
        with col_b:
            st.download_button("Save Log", data=export_markdown(), file_name="gigglebot_chat.md",
                               mime="text/markdown", disabled=not ss.messages)
        if st.button("Pop Party Balloons!"):
            st.balloons()

    cfg = {
        "mode": mode, "top_k": top_k, "min_sim": min_sim, "rewrite": rewrite, "strict": strict,
        "web_search": web_search, "web_sources": web_sources, "read_pages": read_pages,
        "temperature": temperature, "max_tokens": max_tokens, "history": history_turns,
        "context_window_tokens": context_window_tokens,
        "buddy": buddy, "silliness": silliness,
    }
    return client, model, cfg


# ---------------------------------------------------------------------------
# Layout: header and views
# ---------------------------------------------------------------------------
def header(model: str | None) -> str:
    ss = st.session_state
    buddy_tag = BUDDIES[ss.buddy]["tag"]
    if ss.chunks:
        doc_chip = ("soft", f"Backpack: {len(ss.docs)} file{'s' if len(ss.docs) != 1 else ''}, {len(ss.chunks)} clues")
        search_chip = ("", "Super Search Ready" if ss.emb is not None else "Word Hunt Mode")
    else:
        doc_chip = ("", "Backpack: Empty (Free Chat)")
        search_chip = ("", f"Mode: {ss.silliness}")
    chips = [
        ("accent" if model else "soft", f"Brain: {model}" if model else "Sleeping (Add Key)"),
        doc_chip,
        search_chip,
    ]
    chip_html = "".join(f'<span class="chip {cls}">{esc(text)}</span>' for cls, text in chips)
    st.markdown(
        f'<div class="app-head"><div><h1 class="app-title">{APP_NAME} [{esc(buddy_tag)}]</h1>'
        f'<p class="app-sub">Goofy jokes, wild questions and secret homework superpowers!</p></div>'
        f'<div class="status">{chip_html}</div></div>',
        unsafe_allow_html=True,
    )
    return st.radio("View", ["Silly Chat", "Magic Backpack"], horizontal=True, label_visibility="collapsed")


def empty_chat(client: Groq | None) -> None:
    ss = st.session_state
    buddy_name = ss.buddy
    steps = [
        ("Pick Your Buddy", f"Hang out with {buddy_name} or switch characters on the left!", client is not None),
        ("Pack Backpack", "Drop in homework, stories, or notes if you want clue-powered answers!", bool(ss.chunks)),
        ("Ask Wild Questions", "Ask for jokes, weird facts, stories, or tap a button below!", False),
    ]
    cards = "".join(
        f'<div class="step {"done" if done else ""}"><div class="step-top">'
        f'<span class="step-n">{i}</span><span class="step-state">{"Ready" if done else "Optional" if i == 2 else "Start below"}</span></div>'
        f'<h4>{title}</h4><p>{desc}</p></div>'
        for i, (title, desc, done) in enumerate(steps, 1)
    )
    st.markdown(
        '<div class="welcome"><h2>Heya, Human! Ready for giggles and brainwaves?</h2>'
        '<p class="lead">Chat with your goofy AI buddy right away, or toss homework and stories into your Magic Backpack on the left!</p>'
        f'<div class="steps">{cards}</div></div>',
        unsafe_allow_html=True,
    )
    if client is not None:
        suggestions = DOC_SUGGESTIONS if ss.chunks else CHAT_SUGGESTIONS
        st.markdown('<p class="hint">Tap a silly starter (or roll the mystery dice!)</p>', unsafe_allow_html=True)
        cols = st.columns(len(suggestions) + 1)
        for col, suggestion in zip(cols[:-1], suggestions):
            if col.button(suggestion, key=f"sugg_{suggestion}"):
                ss.pending = suggestion
                st.rerun()
        if cols[-1].button("Surprise Me!", type="primary", key="sugg_surprise"):
            ss.pending = random.choice(SURPRISE_PROMPTS)
            st.rerun()


def answer(prompt: str, client: Groq, model: str, cfg: dict) -> None:
    ss = st.session_state
    past = [{"role": m["role"], "content": m["content"]} for m in ss.messages if not m.get("error")]
    history = past[-cfg["history"] * 2:] if cfg["history"] else []

    user_message = {"role": "user", "content": prompt}
    ss.messages.append(user_message)
    render_message(user_message)

    with st.chat_message("assistant"):
        start = time.time()
        sources, query, error = [], prompt, False
        web_queries, web_domains, pages_read = [], [], 0
        context_meta = {}
        try:
            if ss.chunks or (cfg["web_search"] and not cfg["strict"]):
                with st.status("Searching for the best answers...", expanded=False) as status:
                    if ss.chunks:
                        status.update(label="Checking your Magic Backpack clues...")
                        if cfg["rewrite"] and history:
                            query = condense_question(client, model, history, prompt)
                        kb_hits = retrieve(query, cfg["top_k"], cfg["mode"], cfg["min_sim"])
                        for hit in kb_hits:
                            hit["kind"] = "doc"
                        sources.extend(kb_hits)
                    if cfg["web_search"] and not cfg["strict"]:
                        status.update(label="Searching across multiple websites...")
                        report = research_web(
                            prompt,
                            client=client,
                            model=model,
                            history=history,
                            max_sources=cfg["web_sources"],
                            read_pages=cfg["read_pages"],
                            max_pages_to_read=3,
                            status_cb=lambda msg: status.update(label=msg),
                        )
                        web_queries = report["queries"]
                        web_domains = report["domains"]
                        pages_read = report["pages_read"]
                        sources.extend(report["results"])
                    status.update(
                        label=f"Ready! {len(sources)} sources ({len(web_domains)} websites, {pages_read} pages read)",
                        state="complete",
                    )
            messages, sources, context_meta = build_messages(
                prompt, history, sources, cfg, has_kb=bool(ss.chunks)
            )
            text = st.write_stream(stream_tokens(client, model, messages, cfg))
            if not isinstance(text, str):
                text = "".join(map(str, text))
        except Exception as exc:
            error = True
            text = f"Whoopsie-daisy! My robot brain tripped over a wire: {exc}"
            st.error(text)
        meta = {
            "model": model,
            "latency": time.time() - start,
            "query": query if query != prompt else None,
            "web_queries": web_queries,
            "web_domains": web_domains,
            "pages_read": pages_read,
            **context_meta,
        }
        render_sources(sources)
        render_meta(meta)

    ss.messages.append({
        "role": "assistant", "content": text, "sources": sources,
        "meta": meta, "error": error,
    })


def chat_view(client: Groq | None, model: str | None, cfg: dict) -> None:
    ss = st.session_state
    welcome_slot = st.empty()
    if not ss.messages:
        with welcome_slot.container():
            empty_chat(client)
    for message in ss.messages:
        render_message(message)

    if client is None:
        placeholder = "Ask a grown-up to pop a Groq API key in the sidebar!"
    elif ss.chunks:
        placeholder = "Ask about your Magic Backpack or anything goofy..."
    else:
        placeholder = "Ask something weird, funny, or curious..."

    prompt = st.chat_input(placeholder, disabled=client is None)
    if ss.pending:
        prompt, ss.pending = ss.pending, None
    if prompt and client is not None:
        welcome_slot.empty()
        answer(prompt, client, model, cfg)


def kb_view(cfg: dict) -> None:
    ss = st.session_state
    if not ss.docs:
        st.markdown(
            '<div class="empty"><h3>Your Magic Backpack is empty!</h3>'
            '<p>Drop PDF, Word, TXT, MD, or CSV files in the sidebar to pack them—or jump back '
            'to Silly Chat for jokes and weird questions anytime!</p></div>',
            unsafe_allow_html=True,
        )
        return

    counts = Counter(c.doc for c in ss.chunks)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Files", len(ss.docs))
    m2.metric("Pages", sum(len(d["pages"]) for d in ss.docs.values()))
    m3.metric("Puzzle Pieces", len(ss.chunks))
    m4.metric("Search Power", "Super Hybrid" if ss.emb is not None else "Word Hunt")

    st.subheader("Inside Your Backpack")
    rows = [{"File": name, "Type": name.rsplit(".", 1)[-1].upper(), "Pages": len(d["pages"]),
             "Pieces": counts.get(name, 0), "Size (KB)": round(d["size"] / 1024, 1), "Packed": d["added"]}
            for name, d in ss.docs.items()]
    st.dataframe(rows, hide_index=True)

    col_sel, col_btn = st.columns([3, 1], vertical_alignment="bottom")
    target = col_sel.selectbox("Pick a file", list(ss.docs.keys()))
    if col_btn.button("Toss Out File"):
        del ss.docs[target]
        build_index()
        ss.flash = [("success", f"Poof! Tossed {target} out of the backpack.")]
        st.rerun()

    st.subheader("Clue Detective Test")
    st.caption("Type a sneaky question to see which backpack clues light up—without calling the AI brain!")
    query = st.text_input("Test clue", placeholder="For example: What happened to the main character?",
                          label_visibility="collapsed")
    if query:
        results = retrieve(query, cfg["top_k"], cfg["mode"], cfg["min_sim"])
        if results:
            render_sources(results)
        else:
            st.info("No clues matched closely enough! Try simpler words or lower the minimum match in Nerd Knobs.")

    st.subheader("Peek Inside Puzzle Pieces")
    doc_chunks = [c for c in ss.chunks if c.doc == target]
    st.caption(f"Showing the first {min(20, len(doc_chunks))} of {len(doc_chunks)} pieces in {target}.")
    for i, c in enumerate(doc_chunks[:20], 1):
        label = f"Piece {i}" + (f", page {c.page}" if c.page else "")
        with st.expander(label):
            st.write(c.text)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    init_state()
    st.markdown(CSS, unsafe_allow_html=True)
    client, model, cfg = sidebar()
    view = header(model)

    if st.session_state.celebrate:
        st.balloons()
        st.session_state.celebrate = False

    for kind, msg in st.session_state.flash:
        getattr(st, kind)(msg)
    st.session_state.flash = []

    if view == "Silly Chat":
        chat_view(client, model, cfg)
    else:
        kb_view(cfg)


if __name__ == "__main__":
    main()

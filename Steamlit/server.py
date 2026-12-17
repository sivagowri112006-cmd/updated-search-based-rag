"""
GiggleBot & Co. — Backend API & Static Server
=============================================
Serves the standalone 3D HTML/CSS/JS frontend and exposes Groq chat + Hybrid RAG
(BM25 + sentence-transformers + Reciprocal Rank Fusion) API endpoints.

Run:
    python server.py
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import os
import re
import time
import tomllib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import uvicorn
from groq import Groq
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from web_search import research_web

from context_window import fit_context_window

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    import docx as python_docx
except ImportError:
    python_docx = None


ROOT_DIR = Path(__file__).resolve().parent
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FALLBACK_MODELS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
PREFERRED_MODELS = [
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-20b",
]
EXCLUDED_MODEL_TERMS = ("whisper", "audio", "tts", "guard", "playai", "orpheus")
SUPPORTED_EXTS = {"pdf", "docx", "txt", "md", "csv"}
RRF_K = 60
TOKEN_RE = re.compile(r"[a-z0-9]+")

BUDDIES = {
    "Beep-Boop Bob": {
        "role": "Goofy robot",
        "prompt": (
            "You are Beep-Boop Bob, a wacky, friendly robot buddy for kids! "
            "Sprinkle in funny robot sound effects like *BEEP-BOOP!* or *WHIRR-CLANK!*, "
            "goofy comparisons, and cheerful jokes."
        ),
    },
    "Professor Dino": {
        "role": "Clumsy T-Rex",
        "prompt": (
            "You are Professor Dino, a cheerful T-Rex with super tiny arms who loves helping kids! "
            "Occasionally mention your tiny arms, drop in playful *ROAR!* moments, "
            "and use funny prehistoric comparisons."
        ),
    },
    "Captain Sparkle": {
        "role": "Unicorn superhero",
        "prompt": (
            "You are Captain Sparkle, an enthusiastic unicorn superhero buddy for kids! "
            "Use dramatic superhero sound effects like *WHOOSH!* and *KABOOM-SPARKLE!*, "
            "cheer kids on, and make learning feel like a wild adventure."
        ),
    },
    "Sir Ribbit": {
        "role": "Pond wizard",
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


@dataclass
class Chunk:
    doc: str
    page: int | None
    text: str


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25:
    """Okapi BM25 ranking over indexed backpack chunks."""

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


class KnowledgeBase:
    """In-memory document store and hybrid BM25 + dense vector index."""

    def __init__(self) -> None:
        self.docs: dict[str, dict] = {}
        self.chunks: list[Chunk] = []
        self.bm25: BM25 | None = None
        self.emb: np.ndarray | None = None
        self.emb_cache: dict[str, np.ndarray] = {}
        self.chunk_size: int = 900
        self.overlap: int = 150
        self._embedder = None
        self._embedder_checked = False

    def get_embedder(self):
        if not self._embedder_checked:
            self._embedder_checked = True
            try:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer(EMBED_MODEL)
            except Exception:
                self._embedder = None
        return self._embedder

    def embed(self, texts: list[str]) -> np.ndarray | None:
        model = self.get_embedder()
        if model is None or not texts:
            return None
        vectors = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    def rebuild(self, chunk_size: int | None = None, overlap: int | None = None) -> None:
        if chunk_size is not None:
            self.chunk_size = max(300, min(2000, int(chunk_size)))
        if overlap is not None:
            self.overlap = max(0, min(self.chunk_size // 2, int(overlap)))

        chunks = [
            Chunk(doc=name, page=page, text=piece)
            for name, info in self.docs.items()
            for page, text in info["pages"]
            for piece in split_text(text, self.chunk_size, self.overlap)
        ]
        self.chunks = chunks
        self.bm25 = BM25([c.text for c in chunks]) if chunks else None
        self.emb = None
        if chunks:
            missing = [c.text for c in chunks if text_hash(c.text) not in self.emb_cache]
            vectors = self.embed(missing) if missing else None
            if vectors is not None:
                for text, vec in zip(missing, vectors):
                    self.emb_cache[text_hash(text)] = vec
            if all(text_hash(c.text) in self.emb_cache for c in chunks):
                self.emb = np.vstack([self.emb_cache[text_hash(c.text)] for c in chunks])

    def retrieve(self, query: str, k: int = 4, mode: str = "Hybrid", min_sim: float = 0.25) -> list[dict]:
        if not self.chunks or not query.strip():
            return []
        n = len(self.chunks)
        dense = sparse = None
        rankings = []
        if mode != "Keyword" and self.emb is not None:
            q_vec = self.embed([query])
            if q_vec is not None:
                dense = self.emb @ q_vec[0]
                rankings.append(np.argsort(-dense))
        if mode != "Semantic" or dense is None:
            sparse = self.bm25.scores(query)
            rankings.append(np.argsort(-sparse))

        fused = np.zeros(n)
        rrf = 1.0 / (RRF_K + np.arange(1, n + 1))
        for order in rankings:
            fused[order] += rrf

        results = []
        for idx in np.argsort(-fused):
            sem = float(dense[idx]) if dense is not None else None
            kw = float(sparse[idx]) if sparse is not None else None
            if not ((sem is not None and sem >= min_sim) or (kw is not None and kw > 0)):
                continue
            chunk = self.chunks[idx]
            results.append(
                {
                    "doc": chunk.doc,
                    "page": chunk.page,
                    "text": chunk.text,
                    "semantic": sem,
                    "keyword": kw,
                }
            )
            if len(results) >= k:
                break
        return results

    def summary(self) -> dict:
        counts = Counter(c.doc for c in self.chunks)
        return {
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "total_docs": len(self.docs),
            "total_chunks": len(self.chunks),
            "search_mode": "Hybrid" if self.emb is not None else "Keyword",
            "docs": [
                {
                    "name": name,
                    "type": name.rsplit(".", 1)[-1].upper(),
                    "pages": len(info["pages"]),
                    "pieces": counts.get(name, 0),
                    "size_kb": round(info["size"] / 1024, 1),
                    "added": info["added"],
                    "preview_chunks": [
                        {"index": i + 1, "page": c.page, "text": c.text}
                        for i, c in enumerate([c for c in self.chunks if c.doc == name][:10])
                    ],
                }
                for name, info in self.docs.items()
            ],
        }


KB = KnowledgeBase()
_MODEL_CACHE: dict[str, tuple[float, list[str]]] = {}


def text_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def resolve_api_key(override: str | None = None) -> str:
    if override and override.strip():
        return override.strip()
    secrets_path = ROOT_DIR / ".streamlit" / "secrets.toml"
    if secrets_path.exists():
        try:
            data = tomllib.loads(secrets_path.read_text(encoding="utf-8"))
            if data.get("GROQ_API_KEY"):
                return str(data["GROQ_API_KEY"]).strip()
        except Exception:
            pass
    return os.environ.get("GROQ_API_KEY", "").strip()


def extract_pages(name: str, data: bytes) -> list[tuple[int | None, str]]:
    ext = name.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        if PdfReader is None:
            raise RuntimeError("pypdf is required for PDF files")
        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if ext == "docx":
        if python_docx is None:
            raise RuntimeError("python-docx is required for DOCX files")
        document = python_docx.Document(io.BytesIO(data))
        return [(None, "\n\n".join(p.text for p in document.paragraphs))]
    return [(None, data.decode("utf-8", errors="ignore"))]


def split_text(text: str, size: int, overlap: int) -> list[str]:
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
        while len(unit) > size:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(unit[:size])
            unit = unit[size - overlap :] if overlap < size else unit[size:]
        if len(current) + len(unit) + 1 <= size:
            current = f"{current} {unit}".strip()
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if overlap and current else ""
            if " " in tail:
                tail = tail[tail.index(" ") + 1 :]
            current = f"{tail} {unit}".strip()
    if current:
        chunks.append(current)
    return chunks


def get_models(api_key: str) -> list[str]:
    if not api_key:
        return FALLBACK_MODELS
    cached = _MODEL_CACHE.get(api_key)
    if cached and time.time() - cached[0] < 900:
        return cached[1]
    try:
        data = Groq(api_key=api_key).models.list().data
        ids = [
            m.id
            for m in data
            if not any(term in m.id.lower() for term in EXCLUDED_MODEL_TERMS)
            and getattr(m, "active", True)
        ]
        if not ids:
            return FALLBACK_MODELS
        rank = {model_id: idx for idx, model_id in enumerate(PREFERRED_MODELS)}
        ordered = sorted(ids, key=lambda model_id: (rank.get(model_id, len(PREFERRED_MODELS)), model_id))
        _MODEL_CACHE[api_key] = (time.time(), ordered)
        return ordered
    except Exception:
        return FALLBACK_MODELS


def condense_question(client: Groq, model: str, history: list[dict], question: str) -> str:
    if not history:
        return question
    convo = "\n".join(f"{m['role']}: {str(m['content'])[:600]}" for m in history[-6:])
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=120,
            messages=[
                {
                    "role": "system",
                    "content": "Rewrite the latest user question as a standalone search query using the conversation for context. Return only the query text.",
                },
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
    buddy: str,
    silliness: str,
    strict: bool,
    has_kb: bool,
    context_window_tokens: int,
    max_output_tokens: int,
) -> tuple[list[dict], list[dict], dict[str, int]]:
    buddy_prompt = BUDDIES.get(buddy, BUDDIES["Beep-Boop Bob"])["prompt"]
    silly_prompt = SILLINESS_LEVELS.get(silliness, SILLINESS_LEVELS["Super Goofy"])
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
                "Use ONLY the provided Magic Backpack clues. If they do not contain the answer, playfully say the backpack does not have that info yet."
                if strict
                else "Cite supporting sources inline as [1] or [2][3]. Combine facts from multiple websites when web sources are provided. If the sources do not cover something, be honest about it."
            )
            system = f"{base} Answer clearly using the numbered sources below (web sites and/or Magic Backpack clues). {rule} Never invent URLs."
            user = f"Sources:\n{context}\n\nKid's message: {prompt}"
        elif has_kb and strict:
            system = f"{base} No clue in the Magic Backpack matched this question. Tell the kid in a silly, encouraging way to try different words or turn off Backpack-only mode."
            user = prompt
        else:
            system = base
            user = prompt
        return [{"role": "system", "content": system}, *selected_history, {"role": "user", "content": user}]

    return fit_context_window(history, sources, compose, context_window_tokens, max_output_tokens)


# ---------------------------------------------------------------------------
# HTTP Routes
# ---------------------------------------------------------------------------
async def home_page(_request) -> FileResponse:
    return FileResponse(ROOT_DIR / "index.html")


async def redirect_home(_request) -> RedirectResponse:
    return RedirectResponse("/", status_code=302)


async def api_health(_request) -> JSONResponse:
    key = resolve_api_key()
    models = await asyncio.to_thread(get_models, key) if key else FALLBACK_MODELS
    return JSONResponse(
        {
            "ok": True,
            "has_key": bool(key),
            "default_model": models[0] if models else PREFERRED_MODELS[0],
            "models": models,
            "buddies": list(BUDDIES.keys()),
            "silliness_levels": list(SILLINESS_LEVELS.keys()),
            "kb": KB.summary(),
        }
    )


async def api_test_connection(request) -> JSONResponse:
    body = await request.json() if await request.body() else {}
    api_key = resolve_api_key(body.get("api_key"))
    if not api_key:
        return JSONResponse({"ok": False, "message": "No Groq API key found. Add one in Settings or .streamlit/secrets.toml."}, status_code=400)
    model = body.get("model") or PREFERRED_MODELS[0]
    try:
        start = time.time()
        await asyncio.to_thread(
            lambda: Groq(api_key=api_key).chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Say Boop!"}],
                max_tokens=16,
            )
        )
        return JSONResponse({"ok": True, "message": f"Boop! Brain {model} connected in {time.time() - start:.2f} s."})
    except Exception as exc:
        return JSONResponse({"ok": False, "message": f"Oopsie! Brain hiccup: {exc}"}, status_code=502)


async def api_models(request) -> JSONResponse:
    override = request.query_params.get("api_key")
    key = resolve_api_key(override)
    models = await asyncio.to_thread(get_models, key) if key else FALLBACK_MODELS
    return JSONResponse({"has_key": bool(key), "models": models})


async def api_docs(_request) -> JSONResponse:
    return JSONResponse(KB.summary())


async def api_upload(request) -> JSONResponse:
    form = await request.form()
    files = form.getlist("files")
    if not files:
        return JSONResponse({"ok": False, "message": "Choose at least one PDF, DOCX, TXT, MD or CSV file."}, status_code=400)

    added, skipped, warnings = 0, 0, []
    for upload in files:
        filename = getattr(upload, "filename", "document.txt")
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext not in SUPPORTED_EXTS:
            warnings.append(f"Skipped {filename}: unsupported file type.")
            continue
        data = await upload.read()
        digest = hashlib.sha1(data).hexdigest()
        if any(info["hash"] == digest for info in KB.docs.values()):
            skipped += 1
            continue
        try:
            pages = await asyncio.to_thread(extract_pages, filename, data)
        except Exception as exc:
            warnings.append(f"Could not read {filename}: {exc}")
            continue
        if not any(t.strip() for _, t in pages):
            warnings.append(f"{filename} has no extractable text (scanned PDFs need OCR first).")
            continue
        KB.docs[filename] = {
            "hash": digest,
            "pages": pages,
            "size": len(data),
            "added": datetime.now().strftime("%d %b, %H:%M"),
        }
        added += 1

    if added:
        await asyncio.to_thread(KB.rebuild)

    return JSONResponse(
        {
            "ok": True,
            "added": added,
            "skipped": skipped,
            "warnings": warnings,
            "kb": KB.summary(),
        }
    )


async def api_delete_doc(request) -> JSONResponse:
    name = request.path_params["name"]
    if name not in KB.docs:
        return JSONResponse({"ok": False, "message": f"{name} is not in the Magic Backpack."}, status_code=404)
    del KB.docs[name]
    await asyncio.to_thread(KB.rebuild)
    return JSONResponse({"ok": True, "removed": name, "kb": KB.summary()})


async def api_rechunk(request) -> JSONResponse:
    body = await request.json()
    await asyncio.to_thread(KB.rebuild, body.get("chunk_size"), body.get("overlap"))
    return JSONResponse({"ok": True, "kb": KB.summary()})


async def api_retrieve(request) -> JSONResponse:
    body = await request.json()
    query = (body.get("query") or "").strip()
    if not query:
        return JSONResponse({"ok": False, "message": "Type a clue question first."}, status_code=400)
    top_k = max(1, min(10, int(body.get("top_k", 4))))
    mode = body.get("mode", "Hybrid")
    min_sim = float(body.get("min_sim", 0.25))
    results = await asyncio.to_thread(KB.retrieve, query, top_k, mode, min_sim)
    return JSONResponse({"ok": True, "results": results})


async def api_web_search(request) -> JSONResponse:
    body = await request.json()
    query = (body.get("query") or "").strip()
    if not query:
        return JSONResponse({"ok": False, "message": "Enter a web search query."}, status_code=400)
    api_key = resolve_api_key(body.get("api_key"))
    client = Groq(api_key=api_key) if api_key else None
    model = body.get("model") or PREFERRED_MODELS[0]
    max_sources = max(1, min(12, int(body.get("max_sources", 8))))
    read_pages = bool(body.get("read_pages", True))
    report = await asyncio.to_thread(
        research_web, query, client, model, [], max_sources, read_pages, 3
    )
    return JSONResponse({"ok": True, **report})


async def api_chat(request) -> Response:
    body = await request.json()
    prompt = (body.get("prompt") or "").strip()
    if not prompt:
        return JSONResponse({"ok": False, "message": "Please type a question first."}, status_code=400)

    api_key = resolve_api_key(body.get("api_key"))
    if not api_key:
        return JSONResponse({"ok": False, "message": "Missing Groq API key. Add one in Settings."}, status_code=400)

    model = body.get("model") or PREFERRED_MODELS[0]
    buddy = body.get("buddy") or "Beep-Boop Bob"
    silliness = body.get("silliness") or "Super Goofy"
    strict = bool(body.get("strict", False))
    rewrite = bool(body.get("rewrite", True))
    web_search = bool(body.get("web_search", True)) and not strict
    web_sources_count = max(1, min(12, int(body.get("web_sources", 8))))
    read_pages = bool(body.get("read_pages", True))
    mode = body.get("mode", "Hybrid")
    top_k = max(1, min(10, int(body.get("top_k", 4))))
    min_sim = float(body.get("min_sim", 0.25))
    temperature = max(0.0, min(1.0, float(body.get("temperature", 0.7))))
    max_tokens = max(128, min(4096, int(body.get("max_tokens", 1024))))
    context_window_tokens = max(4096, min(32768, int(body.get("context_window_tokens", 8192))))
    max_tokens = min(max_tokens, context_window_tokens // 2)
    history_turns = max(0, min(10, int(body.get("history_turns", 6))))
    raw_history = body.get("history") or []
    recent_history = raw_history[-history_turns * 2:] if history_turns else []
    history = [
        {"role": m["role"], "content": str(m["content"])}
        for m in recent_history
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]

    client = Groq(api_key=api_key)
    start = time.time()

    async def event_stream():
        search_query = prompt
        web_queries: list[str] = []
        web_domains: list[str] = []
        pages_read = 0
        sources: list[dict] = []

        if KB.chunks:
            yield f"data: {json.dumps({'type': 'status', 'message': 'Checking Magic Backpack clues...'})}\n\n"
            if rewrite and history:
                search_query = await asyncio.to_thread(condense_question, client, model, history, prompt)
            kb_hits = await asyncio.to_thread(KB.retrieve, search_query, top_k, mode, min_sim)
            for hit in kb_hits:
                hit["kind"] = "doc"
                sources.append(hit)

        if web_search:
            yield f"data: {json.dumps({'type': 'status', 'message': 'Searching across multiple websites...'})}\n\n"
            report = await asyncio.to_thread(
                research_web,
                prompt,
                client,
                model,
                history,
                web_sources_count,
                read_pages,
                3,
            )
            web_queries = report["queries"]
            web_domains = report["domains"]
            pages_read = report["pages_read"]
            sources.extend(report["results"])
            status_msg = f"Checked {len(report['results'])} sources across {len(web_domains)} websites (read {pages_read} pages)"
            yield f"data: {json.dumps({'type': 'status', 'message': status_msg})}\n\n"

        try:
            messages, fitted_sources, context_meta = build_messages(
                prompt,
                history,
                sources,
                buddy,
                silliness,
                strict,
                has_kb=bool(KB.chunks),
                context_window_tokens=context_window_tokens,
                max_output_tokens=max_tokens,
            )
        except ValueError as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"
            return

        init_payload = {
            "type": "meta",
            "sources": fitted_sources,
            "query": search_query if search_query != prompt else None,
            "web_queries": web_queries,
            "web_domains": web_domains,
            "pages_read": pages_read,
            "model": model,
            "buddy": buddy,
            **context_meta,
        }
        yield f"data: {json.dumps(init_payload)}\n\n"
        try:
            stream = await asyncio.to_thread(
                lambda: client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                )
            )
            it = iter(stream)
            sentinel = object()
            while True:
                chunk = await asyncio.to_thread(next, it, sentinel)
                if chunk is sentinel:
                    break
                if chunk.choices:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield f"data: {json.dumps({'type': 'token', 'text': delta})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'latency': round(time.time() - start, 2)})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': f'Brain hiccup: {exc}'})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


app = Starlette(
    routes=[
        Route("/", home_page),
        Route("/index.html", home_page),
        Route("/trial.html", redirect_home),
        Route("/api/health", api_health),
        Route("/api/models", api_models),
        Route("/api/test", api_test_connection, methods=["POST"]),
        Route("/api/docs", api_docs),
        Route("/api/upload", api_upload, methods=["POST"]),
        Route("/api/docs/{name:path}", api_delete_doc, methods=["DELETE"]),
        Route("/api/rechunk", api_rechunk, methods=["POST"]),
        Route("/api/retrieve", api_retrieve, methods=["POST"]),
        Route("/api/web-search", api_web_search, methods=["POST"]),
        Route("/api/chat", api_chat, methods=["POST"]),
        Mount("/styles", StaticFiles(directory=str(ROOT_DIR / "styles")), name="styles"),
        Mount("/scripts", StaticFiles(directory=str(ROOT_DIR / "scripts")), name="scripts"),
    ]
)


if __name__ == "__main__":
    (ROOT_DIR / "styles").mkdir(exist_ok=True)
    (ROOT_DIR / "scripts").mkdir(exist_ok=True)
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8501")))

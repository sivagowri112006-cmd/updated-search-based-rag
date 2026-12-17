"""
Multi-Website Web Search & Research Engine
==========================================
Shared module used by both server.py (3D web app) and rag_app.py (Streamlit).

Pipeline (ChatGPT-style web search):
1. Query planning: asks Groq to expand a question (+ chat history) into 2-3 diverse queries.
2. Multi-source fan-out: searches Wikipedia, DuckDuckGo Instant Answer, ddgs web,
   ddgs news, OpenAlex (science/academic), and Hacker News in parallel.
3. Deduplication & diversity: prioritizes direct https:// links across unique domains.
4. Safe page reading: fetches clean readable excerpts from top reachable pages
   (public HTTP/HTTPS only, SSRF-guarded, size-capped, skips gated/CAPTCHA pages).
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from groq import Groq

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None


USER_AGENT = "GiggleBotResearch/1.0 (Educational Assistant)"
MAX_PAGE_BYTES = 250_000
BLOCK_MARKERS = (
    "verify you are human",
    "checking your browser",
    "enable javascript and cookies",
    "attention required",
    "cf-browser-verification",
    "captcha",
)


def _domain(url: str) -> str:
    try:
        host = (urlparse(url).netloc or "").lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def _clean_text(text: str, limit: int = 1200) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return f"{cut} ..."


def is_safe_public_url(url: str) -> bool:
    """Allow only public http/https URLs (guards against SSRF to private/local hosts)."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        if parsed.hostname.lower() in ("localhost", "127.0.0.1", "::1"):
            return False
        infos = socket.getaddrinfo(parsed.hostname, None)
        for info in infos:
            ip_str = info[4][0]
            ip = ipaddress.ip_address(ip_str)
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            ):
                return False
        return True
    except Exception:
        return False


def _reconstruct_openalex_abstract(inv_index: dict | None) -> str:
    if not isinstance(inv_index, dict) or not inv_index:
        return ""
    words: dict[int, str] = {}
    for token, positions in inv_index.items():
        if isinstance(positions, list):
            for pos in positions:
                if isinstance(pos, int) and pos < 160:
                    words[pos] = token
    return _clean_text(" ".join(words[i] for i in sorted(words)), 600)


def plan_search_queries(
    client: Groq | None,
    model: str | None,
    history: list[dict],
    question: str,
    max_queries: int = 3,
) -> list[str]:
    """Expand a user question into 2-3 focused search queries using Groq."""
    cleaned = (question or "").strip()
    if not cleaned:
        return []
    if client is None or not model:
        return [cleaned]

    convo = "\n".join(
        f"{m['role']}: {str(m['content'])[:400]}" for m in (history or [])[-4:]
    )
    user_content = (
        f"Recent conversation:\n{convo}\n\nUser question: {cleaned}"
        if convo
        else f"User question: {cleaned}"
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=160,
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You create web search queries for a research chatbot. "
                        f"Return ONLY a JSON array of 1 to {max_queries} short, distinct search "
                        f"queries that cover different angles of the user's question. "
                        f"No extra text, no markdown fences."
                    ),
                },
                {"role": "user", "content": user_content},
            ],
        )
        raw = (resp.choices[0].message.content or "").strip()
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            arr = json.loads(match.group(0))
            queries = [str(q).strip() for q in arr if str(q).strip()]
            if queries:
                seen = set()
                unique = []
                for q in queries:
                    low = q.lower()
                    if low not in seen:
                        seen.add(low)
                        unique.append(q)
                return unique[:max_queries]
    except Exception:
        pass
    return [cleaned]


def _search_ddgs_web(query: str, max_results: int = 6) -> list[dict]:
    if DDGS is None:
        return []
    out = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                title = (r.get("title") or "").strip()
                href = (r.get("href") or "").strip()
                body = _clean_text(r.get("body") or "", 450)
                if not title or not body:
                    continue
                is_direct = href.startswith(("http://", "https://"))
                full_url = href if is_direct else (f"https://search.brave.com{href}" if href.startswith("/") else "")
                out.append(
                    {
                        "kind": "web",
                        "source_engine": "Web",
                        "title": title,
                        "url": full_url,
                        "domain": _domain(full_url) if is_direct else "web snippet",
                        "text": body,
                        "direct": is_direct,
                    }
                )
    except Exception:
        pass
    return out


def _search_ddgs_news(query: str, max_results: int = 4) -> list[dict]:
    if DDGS is None:
        return []
    out = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.news(query, max_results=max_results):
                title = (r.get("title") or "").strip()
                url = (r.get("url") or "").strip()
                body = _clean_text(r.get("body") or "", 450)
                if title and url.startswith(("http://", "https://")):
                    date = (r.get("date") or "")[:10]
                    src = r.get("source") or _domain(url)
                    snippet = f"[{date}] {body}" if date else body
                    out.append(
                        {
                            "kind": "web",
                            "source_engine": "News",
                            "title": title,
                            "url": url,
                            "domain": src if src else _domain(url),
                            "text": snippet or title,
                            "direct": True,
                        }
                    )
    except Exception:
        pass
    return out


def _search_wikipedia(query: str, max_results: int = 3) -> list[dict]:
    out = []
    try:
        search = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": max_results,
            },
            headers={"User-Agent": USER_AGENT},
            timeout=5,
        ).json()
        titles = [item["title"] for item in search.get("query", {}).get("search", []) if item.get("title")]
        if not titles:
            return []
        extracts = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "prop": "extracts|info",
                "exintro": 1,
                "explaintext": 1,
                "exchars": 900,
                "inprop": "url",
                "titles": "|".join(titles),
                "format": "json",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=5,
        ).json()
        for page in extracts.get("query", {}).get("pages", {}).values():
            title = page.get("title") or ""
            url = page.get("fullurl") or ""
            text = _clean_text(page.get("extract") or "", 900)
            if title and url and text:
                out.append(
                    {
                        "kind": "web",
                        "source_engine": "Wikipedia",
                        "title": f"{title} — Wikipedia",
                        "url": url,
                        "domain": "en.wikipedia.org",
                        "text": text,
                        "direct": True,
                    }
                )
    except Exception:
        pass
    return out


def _search_ddg_instant(query: str) -> list[dict]:
    out = []
    try:
        data = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_redirect": 1, "no_html": 1},
            headers={"User-Agent": USER_AGENT},
            timeout=5,
        ).json()
        abstract = _clean_text(data.get("AbstractText") or "", 700)
        url = (data.get("AbstractURL") or "").strip()
        heading = (data.get("Heading") or query).strip()
        if abstract and url.startswith(("http://", "https://")):
            out.append(
                {
                    "kind": "web",
                    "source_engine": "Instant Answer",
                    "title": heading,
                    "url": url,
                    "domain": _domain(url),
                    "text": abstract,
                    "direct": True,
                }
            )
    except Exception:
        pass
    return out


def _search_openalex(query: str, max_results: int = 3) -> list[dict]:
    out = []
    try:
        data = requests.get(
            "https://api.openalex.org/works",
            params={"search": query, "per-page": max_results},
            headers={"User-Agent": USER_AGENT},
            timeout=5,
        ).json()
        for work in data.get("results", []):
            title = (work.get("title") or "").strip()
            doi = work.get("doi") or ""
            loc = work.get("primary_location") or {}
            url = doi or loc.get("landing_page_url") or work.get("id") or ""
            abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
            year = work.get("publication_year") or ""
            if title and url.startswith(("http://", "https://")):
                summary = f"({year}) {abstract}" if (year and abstract) else (abstract or f"Published research paper ({year}).")
                out.append(
                    {
                        "kind": "web",
                        "source_engine": "OpenAlex",
                        "title": title,
                        "url": url,
                        "domain": _domain(url),
                        "text": summary,
                        "direct": True,
                    }
                )
    except Exception:
        pass
    return out


def _search_hn(query: str, max_results: int = 3) -> list[dict]:
    out = []
    try:
        data = requests.get(
            "https://hn.algolia.com/api/v1/search",
            params={"query": query, "hitsPerPage": max_results},
            headers={"User-Agent": USER_AGENT},
            timeout=5,
        ).json()
        for hit in data.get("hits", []):
            title = (hit.get("title") or "").strip()
            url = (hit.get("url") or "").strip()
            if title and url.startswith(("http://", "https://")):
                points = hit.get("points") or 0
                comments = hit.get("num_comments") or 0
                out.append(
                    {
                        "kind": "web",
                        "source_engine": "Tech Links",
                        "title": title,
                        "url": url,
                        "domain": _domain(url),
                        "text": f"Community discussion linked resource ({points} points, {comments} comments).",
                        "direct": True,
                    }
                )
    except Exception:
        pass
    return out


def fetch_page_excerpt(url: str, max_chars: int = 1100) -> str:
    """Safely fetch and extract readable paragraph text from a public web page."""
    if not url or not is_safe_public_url(url):
        return ""
    current = url
    try:
        for _ in range(3):
            if not is_safe_public_url(current):
                return ""
            resp = requests.get(
                current,
                headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
                timeout=5,
                allow_redirects=False,
                stream=True,
            )
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("Location")
                resp.close()
                if not loc:
                    return ""
                current = urljoin(current, loc)
                continue
            if resp.status_code != 200:
                resp.close()
                return ""
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" not in ctype and "application/xhtml" not in ctype:
                resp.close()
                return ""
            chunks = []
            total = 0
            for part in resp.iter_content(chunk_size=16384):
                chunks.append(part)
                total += len(part)
                if total >= MAX_PAGE_BYTES:
                    break
            resp.close()
            html_bytes = b"".join(chunks)
            break
        else:
            return ""

        raw_html = html_bytes.decode("utf-8", errors="ignore")
        low = raw_html[:5000].lower()
        if any(marker in low for marker in BLOCK_MARKERS):
            return ""

        soup = BeautifulSoup(raw_html, "lxml")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript", "form", "svg"]):
            tag.decompose()
        main = soup.find("article") or soup.find("main") or soup.body or soup
        paragraphs = [
            re.sub(r"\s+", " ", p.get_text(" ", strip=True))
            for p in main.find_all("p")
        ]
        good = [p for p in paragraphs if len(p) >= 50]
        if not good:
            return ""
        return _clean_text(" ".join(good[:8]), max_chars)
    except Exception:
        return ""


def _wants_news_or_tech(query: str) -> tuple[bool, bool]:
    low = query.lower()
    news_terms = ("latest", "news", "today", "2026", "2025", "current", "recent", "update", "price", "score", "release")
    tech_terms = ("python", "javascript", "code", "api", "programming", "software", "ai", "model", "linux", "react", "streamlit")
    return any(t in low for t in news_terms), any(t in low for t in tech_terms)


def research_web(
    question: str,
    client: Groq | None = None,
    model: str | None = None,
    history: list[dict] | None = None,
    max_sources: int = 8,
    read_pages: bool = True,
    max_pages_to_read: int = 3,
    status_cb: Callable[[str], None] | None = None,
) -> dict:
    """
    Search multiple websites in parallel across multiple planned queries,
    deduplicate across domains, and optionally read full page excerpts.
    """
    if status_cb:
        status_cb("Planning search queries across multiple angles...")
    queries = plan_search_queries(client, model, history or [], question, max_queries=3)
    primary = queries[0] if queries else question
    want_news, want_tech = _wants_news_or_tech(question)

    if status_cb:
        status_cb(f"Searching websites with {len(queries)} queries...")

    tasks = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        for q in queries:
            tasks.append(pool.submit(_search_ddgs_web, q, 5))
        tasks.append(pool.submit(_search_wikipedia, primary, 3))
        tasks.append(pool.submit(_search_ddg_instant, primary))
        tasks.append(pool.submit(_search_openalex, primary, 2))
        if want_news or len(queries) >= 2:
            tasks.append(pool.submit(_search_ddgs_news, primary, 4))
        if want_tech:
            tasks.append(pool.submit(_search_hn, primary, 3))

        raw_results: list[dict] = []
        for fut in as_completed(tasks):
            try:
                raw_results.extend(fut.result())
            except Exception:
                pass

    # Prioritize direct https:// URLs and diverse domains so answers synthesize many websites
    raw_results.sort(
        key=lambda r: (
            0 if r.get("direct") else 1,
            {"Wikipedia": 0, "Instant Answer": 1, "News": 2, "Web": 3, "OpenAlex": 4, "Tech Links": 5}.get(
                r.get("source_engine", "Web"), 6
            ),
        )
    )

    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    domain_counts: dict[str, int] = {}
    selected: list[dict] = []

    for r in raw_results:
        url = r.get("url") or ""
        title_key = (r.get("title") or "").lower().strip()
        dom = r.get("domain") or "other"
        if title_key in seen_titles or (url and url in seen_urls):
            continue
        # Keep source diversity across websites (at most 2 results per domain)
        if r.get("direct") and domain_counts.get(dom, 0) >= 2:
            continue
        seen_titles.add(title_key)
        if url:
            seen_urls.add(url)
        domain_counts[dom] = domain_counts.get(dom, 0) + 1
        selected.append(r)
        if len(selected) >= max_sources:
            break

    pages_read = 0
    if read_pages and selected:
        readable = [
            r for r in selected
            if r.get("direct") and r.get("source_engine") not in ("Wikipedia", "Instant Answer")
        ][:max_pages_to_read]
        if readable and status_cb:
            status_cb(f"Reading top {len(readable)} websites for deeper answers...")
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {pool.submit(fetch_page_excerpt, r["url"], 1100): r for r in readable}
            for fut in as_completed(futs):
                excerpt = fut.result()
                target = futs[fut]
                if excerpt and len(excerpt) > len(target.get("text") or ""):
                    target["text"] = excerpt
                    target["read_full_page"] = True
                    pages_read += 1

    unique_domains = sorted({r.get("domain") for r in selected if r.get("domain") and r["domain"] != "web snippet"})
    return {
        "queries": queries,
        "results": selected,
        "domains": unique_domains,
        "pages_read": pages_read,
        "total_candidates": len(raw_results),
    }

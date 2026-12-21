"""Bounded web reads and SQLite full-text search over explicitly indexed files."""
from __future__ import annotations

import ipaddress
import re
import copy
import datetime
import socket
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit

import requests


# ── tunables ──────────────────────────────────────────────────────────
SEARCH_BUDGET_SECONDS = 12.0    # one overall budget per web search, across every provider fallback
NEWS_BUDGET_SECONDS = 12.0      # same for one news lookup, including its single retry
PROVIDER_TIMEOUT_SECONDS = 6.0  # most one provider may use; always capped by what is left of the budget
SEARCH_CACHE_SECONDS = 300.0
NEWS_CACHE_SECONDS = 120.0
CACHE_ENTRIES = 64
MAX_RESULTS = 5
MAX_NEWS = 8
ENOUGH_RESULTS = 3              # stop falling back once this many usable results are in hand
USER_AGENT = "UltronDesktop/1.0"
# `kind` says what sort of evidence an item is. The news value keeps its older
# wording, which existing callers match on; `evidence` is the short exact label.
SNIPPET_KIND, PAGE_KIND = "snippet", "page"
NEWS_KIND = "headline only; open or search for the original article before detailed analysis"
TRACKING = {"fbclid", "gclid", "dclid", "gbraid", "wbraid", "msclkid", "yclid", "igshid", "mc_cid", "mc_eid",
            "ref_src", "srsltid", "_ga", "_gl"}
STOPWORDS = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is", "are", "was", "what", "who",
             "when", "how", "with", "by", "at", "from", "about", "me", "my", "please"}


def _now():
    return time.monotonic()


def _url_parts(url):
    parts = urlsplit(str(url))
    if parts.scheme not in ("https", "http") or not parts.hostname or parts.username or parts.password:
        raise ValueError("Use a public HTTP(S) URL without credentials.")
    if parts.port not in (None, 80, 443):
        raise ValueError("Only standard web ports are supported.")
    return parts


def public_url(url):
    parts = _url_parts(url)
    addresses = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
    if not addresses or any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
        raise ValueError("Private/local network addresses are not web-reading targets.")
    return str(url)


def _usable_source(url):
    """public_url's rules for a search-result link, without a DNS lookup per result.

    Results are only cited, not fetched; read_web still resolves and re-checks a
    link with public_url before it connects.
    """
    try:
        url = str(url or "").strip()
        if not url or re.search(r"\s", url):
            return False
        host = _url_parts(url).hostname.lower().rstrip(".")
        try:
            return ipaddress.ip_address(host).is_global
        except ValueError:
            pass
        return ("." in host and host != "localhost"
                and not host.endswith((".local", ".localhost", ".internal", ".lan", ".home", ".test", ".invalid")))
    except (ValueError, TypeError, AttributeError):
        return False


def _url_key(url):
    """Identity of a link for de-duplication: scheme, www., trailing slash and tracking parameters ignored."""
    parts = urlsplit(str(url).strip())
    host = (parts.hostname or "").lower().rstrip(".")
    host = host[4:] if host.startswith("www.") else host
    query = sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                   if not k.lower().startswith("utm_") and k.lower() not in TRACKING)
    return host + (parts.path.rstrip("/") or "") + ("?" + urlencode(query) if query else "")


def _words(text):
    return re.findall(r"[^\W_]+", str(text).casefold(), re.UNICODE)


def _dedupe(rows):
    """Drop rows that repeat an earlier link or carry a near-identical title."""
    kept, links, titles = [], set(), []
    for row in rows:
        link, title = _url_key(row["source"]), set(_words(row["title"]))
        if link in links:
            continue
        # Very short titles ("Home", "Python") are too generic to identify a page.
        title = title if len(title) >= 3 else None
        if title and any(len(title & seen) / len(title | seen) >= 0.9 for seen in titles):
            continue
        links.add(link)
        if title:
            titles.append(title)
        kept.append(row)
    return kept


def _rank(query, rows):
    """Most query terms in title+snippet first; the sort is stable, so provider order breaks ties."""
    terms = {w for w in _words(query) if len(w) > 1 and w not in STOPWORDS}
    if not terms:
        return list(rows)
    return sorted(rows, key=lambda r: -len(terms & set(_words(r["title"] + " " + r.get("text", "")))))


def _why(error):
    """A few words on why a provider failed; never a traceback or a long server message."""
    name = type(error).__name__.lower()
    if isinstance(error, requests.HTTPError):
        status = getattr(getattr(error, "response", None), "status_code", None)
        return f"blocked (HTTP {status})" if status in (401, 403, 429) else f"HTTP {status or 'error'}"
    if isinstance(error, (requests.Timeout, TimeoutError)) or "timeout" in name:
        return "timeout"
    if isinstance(error, requests.ConnectionError):
        return "connection failed"
    if "ratelimit" in name:
        return "blocked (rate-limited)"
    if isinstance(error, ImportError):
        return "not installed"
    if isinstance(error, (ET.ParseError, requests.exceptions.JSONDecodeError)):
        return "malformed response"
    message = (str(error).strip().splitlines() or [""])[0]
    if "no results" in message.lower():
        return "no results"
    if re.search(r"rate.?limit|captcha|forbidden|blocked|\b(?:403|429)\b", message, re.I):
        return "blocked"
    return (type(error).__name__ + (": " + message[:80] if message else ""))[:110]


def _transient(error):
    if isinstance(error, requests.HTTPError):
        status = getattr(getattr(error, "response", None), "status_code", 0) or 0
        return status == 429 or status >= 500
    return isinstance(error, (requests.Timeout, requests.ConnectionError, TimeoutError))


def _bounded(work, seconds):
    """Run one provider call, giving up after `seconds` even if its library ignores its own timeout."""
    box = {}

    def run():
        try:
            box["value"] = work()
        except Exception as e:
            box["error"] = e

    worker = threading.Thread(target=run, daemon=True, name="ultron-search")
    worker.start()
    worker.join(max(0.05, seconds))
    if worker.is_alive():
        raise TimeoutError("provider exceeded its time budget")
    if "error" in box:
        raise box["error"]
    return box.get("value")


class _Cache:
    """Small thread-safe TTL cache. Stores and returns copies; failures are never stored."""

    def __init__(self):
        self.lock, self.rows = threading.Lock(), {}

    def get(self, key):
        with self.lock:
            hit = self.rows.get(key)
            if hit is None:
                return None
            if hit[0] <= _now():
                del self.rows[key]
                return None
            return copy.deepcopy(hit[1])

    def put(self, key, value, seconds):
        with self.lock:
            now = _now()
            self.rows.pop(key, None)
            for stale in [k for k, v in self.rows.items() if v[0] <= now]:
                del self.rows[stale]
            while len(self.rows) >= CACHE_ENTRIES:
                del self.rows[next(iter(self.rows))]   # oldest insertion
            self.rows[key] = (now + seconds, copy.deepcopy(value))

    def clear(self):
        with self.lock:
            self.rows.clear()


_cache = _Cache()


def clear_cache():
    _cache.clear()


def _query_key(kind, query):
    return kind, " ".join(query.casefold().split())


class PageText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hidden = 0
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "head", "svg"):
            self.hidden += 1
        if not self.hidden and tag in ("p", "div", "br", "li", "h1", "h2", "h3", "tr"):
            self.text.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "head", "svg"):
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data):
        if not self.hidden:
            self.text.append(data)


def read_web(url):
    import ultron_policy
    ultron_policy.require_network("web")
    with requests.Session() as session:
        session.trust_env = False
        for _ in range(5):
            url = public_url(url)
            with session.get(url, timeout=(5, 12), allow_redirects=False, stream=True,
                             headers={"User-Agent": USER_AGENT}) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    url = urljoin(url, response.headers.get("Location", ""))
                    continue
                response.raise_for_status()
                kind = response.headers.get("Content-Type", "").lower()
                if not any(k in kind for k in ("text/", "application/json", "application/xhtml")):
                    raise ValueError("This URL is not a readable text page. Index a local PDF through Documents instead.")
                content = bytearray()
                for block in response.iter_content(32768):
                    content.extend(block)
                    if len(content) > 2_000_000:
                        raise ValueError("Page exceeds the 2 MB reading limit.")
                text = content.decode(response.encoding or "utf-8", errors="replace")
                if "html" in kind:
                    parser = PageText()
                    parser.feed(text)
                    text = " ".join(parser.text)
                text = re.sub(r"[ \t]+", " ", text)
                text = re.sub(r"\n\s*\n+", "\n", text).strip()
                if not text:
                    raise ValueError("No readable text found. The page may require JavaScript or login.")
                return {"source": url, "text": text[:12000], "truncated": len(text) > 12000,
                        "kind": PAGE_KIND, "evidence": PAGE_KIND}
        raise ValueError("Too many redirects.")


def _you(query, timeout):
    response = requests.get("https://api.you.com/v1/agents/search", params={"query": query, "count": MAX_RESULTS},
                            timeout=(min(4.0, timeout), timeout),
                            headers={"Accept": "application/json", "User-Agent": USER_AGENT})
    response.raise_for_status()
    web = response.json().get("results", {}).get("web", [])
    return [{"title": r.get("title", ""), "source": r.get("url", ""),
             "text": " ".join(r.get("snippets") or [r.get("description") or ""])} for r in web[:MAX_RESULTS]]


def _ddgs(backend):
    def search(query, timeout):
        from ddgs import DDGS
        found = DDGS(timeout=max(1, int(timeout))).text(query, max_results=MAX_RESULTS, backend=backend)
        return [{"title": r.get("title", ""), "source": r.get("href", ""), "text": r.get("body", "")} for r in found or []]
    return search


# Tried in this order, each at most once per search. Free engines block or rate-limit at times.
WEB_PROVIDERS = [("you.com", _you), ("duckduckgo", _ddgs("duckduckgo")), ("brave", _ddgs("brave")), ("yahoo", _ddgs("yahoo"))]


def _clean(rows, provider):
    """Keep only rows with a title and a public http(s) link; shape them for callers."""
    out = []
    for r in rows if isinstance(rows, (list, tuple)) else []:
        if not isinstance(r, dict):
            continue
        title = " ".join(str(r.get("title") or "").split())
        source = str(r.get("source") or "").strip()
        if title and _usable_source(source):
            out.append({"title": title[:250], "source": source, "text": " ".join(str(r.get("text") or "").split())[:1200],
                        "kind": SNIPPET_KIND, "evidence": SNIPPET_KIND, "provider": provider})
    return out


def search_web(query):
    import ultron_policy
    ultron_policy.require_network("web")
    query = str(query).strip()
    if not 1 <= len(query) <= 500:
        raise ValueError("Search queries need 1–500 characters.")
    key = _query_key("web", query)
    cached = _cache.get(key)
    if cached is not None:
        return cached
    deadline = _now() + SEARCH_BUDGET_SECONDS
    rows, tried, broken = [], [], False
    for name, provider in WEB_PROVIDERS:
        remaining = deadline - _now()
        if remaining < 1:
            tried.append(f"{name}: skipped, time budget used")
            continue
        allowed = min(PROVIDER_TIMEOUT_SECONDS, remaining)
        try:
            found = _clean(_bounded(lambda: provider(query, allowed), allowed), name)
        except Exception as e:
            why = _why(e)
            broken = broken or why != "no results"
            tried.append(f"{name}: {why}")
            continue
        if not found:
            tried.append(f"{name}: no results")
            continue
        rows = _dedupe(rows + found)
        if len(rows) >= ENOUGH_RESULTS:
            break
    if not rows:
        lead = "Web search failed" if broken else "Web search returned nothing"
        raise ValueError(f"{lead} for {query[:80]!r} within {SEARCH_BUDGET_SECONDS:g} s. Providers tried: "
                         + "; ".join(tried) + ". Nothing was verified; try again later or give a public page URL to read.")
    rows = _rank(query, rows)[:MAX_RESULTS]
    _cache.put(key, rows, SEARCH_CACHE_SECONDS)
    return rows


def _news_feed(feed_query, deadline):
    remaining = deadline - _now()
    if remaining < 1:
        raise TimeoutError("time budget used")
    with requests.get("https://news.google.com/rss/search", params={"q": feed_query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
                      timeout=(min(5.0, remaining), min(8.0, remaining)), stream=True,
                      headers={"User-Agent": USER_AGENT}) as response:
        response.raise_for_status()
        content = bytearray()
        for chunk in response.iter_content(16384):
            content.extend(chunk)
            if len(content) > 500_000:
                raise ValueError("News feed exceeds the reading limit.")
            if _now() > deadline:
                raise TimeoutError("time budget used")
    if re.search(rb"<!(?:DOCTYPE|ENTITY)", content, re.I):   # a feed has no business declaring entities
        raise ET.ParseError("unexpected document type")
    return ET.fromstring(bytes(content))


def _news_date(value):
    """(ISO date, age in whole days) for an RSS date, or ("", None) when it cannot be read."""
    value = str(value or "").strip()
    if not value:
        return "", None
    try:
        when = parsedate_to_datetime(value)
    except (ValueError, TypeError, IndexError):
        try:
            when = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return "", None
    if when.tzinfo is None:
        when = when.replace(tzinfo=datetime.timezone.utc)
    age = datetime.datetime.now(datetime.timezone.utc) - when
    return when.isoformat(), max(0, age.days)


def _news_rows(feed):
    rows = []
    for item in feed.findall("./channel/item"):
        title = " ".join((item.findtext("title") or "").split())
        link = (item.findtext("link") or "").strip()
        if not title or not _usable_source(link):
            continue
        published, age = _news_date(item.findtext("pubDate"))
        source = item.find("source")
        row = {"title": title[:400], "source": link, "published": published,
               "publisher": " ".join((source.text or "").split())[:120] if source is not None else "",
               "kind": NEWS_KIND, "evidence": "headline", "provider": "google-news"}
        if age is not None:
            row["age_days"] = age
        rows.append(row)
    return _dedupe(rows)[:MAX_NEWS]


def search_news(query):
    """Dated news discovery; headlines are not evidence of a full article's contents."""
    import ultron_policy
    ultron_policy.require_network("web")
    query = str(query).strip()
    if not 1 <= len(query) <= 500:
        raise ValueError("News queries need 1–500 characters.")
    key = _query_key("news", query)
    cached = _cache.get(key)
    if cached is not None:
        return cached
    # Default to the last day; an explicit feed time filter can request a wider period.
    explicit = re.search(r"\b(?:when|after|before):", query, re.I)
    feed_query = query if explicit else query + " when:1d"
    deadline = _now() + NEWS_BUDGET_SECONDS
    rows, tried, broken = [], [], False
    for attempt in range(2):   # one request, plus at most one retry
        label = "google-news" + (" (retry)" if attempt else "")
        try:
            rows = _news_rows(_news_feed(feed_query, deadline))
        except Exception as e:
            broken = True
            tried.append(f"{label}: {_why(e)}")
            if _transient(e) and deadline - _now() >= 1:
                continue
            break
        if rows:
            break
        tried.append(f"{label}: no results" + ("" if explicit else f" for {feed_query.rsplit(' ', 1)[-1]}"))
        if explicit:
            break
        feed_query = query + " when:7d"   # nothing in the last day: look once at the last week
    if not rows:
        lead = "News search failed" if broken else "News search returned nothing"
        raise ValueError(f"{lead} for {query[:80]!r}. Providers tried: " + "; ".join(tried)
                         + ". No recent news matched or could be verified; try a topic or place name, or try again later.")
    _cache.put(key, rows, NEWS_CACHE_SECONDS)
    return rows


class DocumentIndex:
    extensions = {".txt", ".md", ".rst", ".pdf", ".docx", ".xlsx", ".py", ".js", ".ts", ".tsx", ".csv"}
    excluded = {".git", ".venv", "venv", "node_modules", "__pycache__", "tmp", "data", "logs", "models", ".next", "out", "ultron_ui"}

    def __init__(self, personal):
        self.personal = personal
        with personal.connect() as db:
            db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS knowledge USING fts5(source UNINDEXED, section UNINDEXED, content)")

    def sources(self):
        with self.personal.connect() as db:
            return [dict(r) for r in db.execute("SELECT source,count(*) AS chunks FROM knowledge GROUP BY source ORDER BY source")]

    def remove(self, source):
        with self.personal.connect() as db:
            db.execute("DELETE FROM knowledge WHERE source=?", (str(source),))

    def index(self, path, cancel=None):
        selected = Path(str(path).strip().strip('"')).expanduser()
        if selected.is_symlink() or selected.is_junction():
            raise ValueError("Select a regular file or directory.")
        selected = selected.resolve(strict=True)
        files = []
        skipped = 0
        if selected.is_file():
            candidates = [selected]
        else:
            # Walk without following links; prune generated/dependency directories.
            import os
            candidates = []
            for root, dirs, names in os.walk(selected, followlinks=False):
                dirs[:] = sorted(d for d in dirs if d not in self.excluded and not Path(root, d).is_symlink() and not Path(root, d).is_junction() and not d.startswith("."))
                for name in sorted(names):
                    item = Path(root, name)
                    if item.suffix.lower() in self.extensions and not name.startswith(".") and not item.is_symlink():
                        candidates.append(item)
                        if len(candidates) > 200:
                            break
                if len(candidates) > 200:
                    break
        if selected.is_file() and selected.suffix.lower() not in self.extensions:
            raise ValueError("Supported files: text, Markdown, PDF, DOCX, XLSX, CSV, and Python/JS/TS source.")
        errors = []
        for file in candidates[:200]:
            if cancel is not None and cancel.is_set():
                break
            try:
                if file.stat().st_size > 5_000_000:
                    skipped += 1
                    continue
                if file.suffix.lower() in (".docx", ".xlsx"):
                    with zipfile.ZipFile(file) as archive:
                        if sum(info.file_size for info in archive.infolist()) > 30_000_000:
                            raise ValueError("Office document exceeds the 30 MB expanded limit")
                if file.suffix.lower() == ".pdf":
                    from pypdf import PdfReader
                    reader = PdfReader(file)
                    if reader.is_encrypted:
                        raise ValueError("Encrypted PDF")
                    sections = [(f"page {i + 1}", (page.extract_text() or "")[:20000]) for i, page in enumerate(reader.pages[:100])]
                elif file.suffix.lower() == ".docx":
                    with zipfile.ZipFile(file) as archive:
                        document = ET.fromstring(archive.read("word/document.xml"))
                    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
                    text = "\n".join("".join(p.itertext()) for p in document.findall(".//w:p", ns))[:300000]
                    sections = [("document text", text)]
                elif file.suffix.lower() == ".xlsx":
                    from openpyxl import load_workbook
                    workbook = load_workbook(file, read_only=True, data_only=True, keep_links=False)
                    sections, extracted = [], 0
                    try:
                        for sheet in workbook.worksheets[:20]:
                            batch = []
                            for i, cells in enumerate(sheet.iter_rows(max_row=min(sheet.max_row or 500, 500), max_col=min(sheet.max_column or 40, 40)), 1):
                                line = " | ".join(f"{cell.coordinate}: {str(cell.value)[:500]}" for cell in cells if cell.value is not None)
                                extracted += len(line)
                                if extracted > 300000:
                                    raise ValueError("Spreadsheet exceeds the 300,000-character extraction limit; export the relevant sheets to smaller files")
                                batch.append(line)
                                if i % 25 == 0:
                                    sections.append((f"sheet {sheet.title}, rows {i - 24}-{i} (cached values)", "\n".join(batch)))
                                    batch = []
                            if batch:
                                sections.append((f"sheet {sheet.title}, final rows (cached values)", "\n".join(batch)))
                    finally:
                        workbook.close()
                else:
                    sections = [("text", file.read_text(encoding="utf-8", errors="replace")[:300000])]
                rows = [(str(file), f"{section}, chunk {offset // 1400 + 1}", text[offset:offset + 1600])
                        for section, text in sections for offset in range(0, len(text), 1400) if text[offset:offset + 1600].strip()]
                if not rows:
                    raise ValueError("No extractable text (scanned PDFs need OCR)")
                with self.personal.connect() as db:
                    db.execute("DELETE FROM knowledge WHERE source=?", (str(file),))
                    db.executemany("INSERT INTO knowledge(source,section,content) VALUES (?,?,?)", rows)
                files.append(str(file))
            except Exception as e:
                errors.append(f"{file.name}: {e}")
        return {"indexed": len(files), "skipped": skipped, "limit_reached": len(candidates) > 200,
                "cancelled": bool(cancel is not None and cancel.is_set()), "errors": errors[:15]}

    def search(self, query):
        words = re.findall(r"[^\W_]+", str(query), re.UNICODE)[:16]
        if not words:
            return []
        match = " OR ".join('"' + word + '"' for word in words)
        with self.personal.connect() as db:
            return [dict(r) for r in db.execute(
                "SELECT source,section,content AS text FROM knowledge WHERE knowledge MATCH ? ORDER BY bm25(knowledge) LIMIT 5", (match,))]

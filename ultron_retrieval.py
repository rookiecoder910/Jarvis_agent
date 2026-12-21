"""Bounded web reads and SQLite full-text search over explicitly indexed files."""
from __future__ import annotations

import ipaddress
import re
import socket
import time
import xml.etree.ElementTree as ET
import zipfile
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests


def public_url(url):
    parts = urlsplit(str(url))
    if parts.scheme not in ("https", "http") or not parts.hostname or parts.username or parts.password:
        raise ValueError("Use a public HTTP(S) URL without credentials.")
    if parts.port not in (None, 80, 443):
        raise ValueError("Only standard web ports are supported.")
    addresses = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
    if not addresses or any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
        raise ValueError("Private/local network addresses are not web-reading targets.")
    return str(url)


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
    with requests.Session() as session:
        session.trust_env = False
        for _ in range(5):
            url = public_url(url)
            with session.get(url, timeout=(5, 12), allow_redirects=False, stream=True,
                             headers={"User-Agent": "UltronDesktop/1.0"}) as response:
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
                return {"source": url, "text": text[:12000], "truncated": len(text) > 12000}
        raise ValueError("Too many redirects.")


def search_web(query):
    query = str(query).strip()
    if not 1 <= len(query) <= 500:
        raise ValueError("Search queries need 1–500 characters.")
    try:
        response = requests.get("https://api.you.com/v1/agents/search",
                                params={"query": query, "count": 5}, timeout=(5, 15),
                                headers={"Accept": "application/json", "User-Agent": "UltronDesktop/1.0"})
        response.raise_for_status()
        web = response.json().get("results", {}).get("web", [])
        if web:
            return [{"title": str(r.get("title", ""))[:250], "source": r.get("url", ""),
                     "text": " ".join(r.get("snippets") or [r.get("description", "")])[:1200],
                     "kind": "search snippet"} for r in web[:5]]
    except (requests.RequestException, ValueError, TypeError, AttributeError):
        pass
    from ddgs import DDGS
    rows, failure = None, None
    for backend in ("duckduckgo,brave", "google", "auto"):   # free providers block or rate-limit at times
        try:
            found = DDGS(timeout=10).text(query, max_results=5, backend=backend)
            # Some engines return relative redirect links, which are useless as sources.
            rows = [r for r in found if str(r.get("href", "")).lower().startswith(("http://", "https://"))]
            if rows:
                break
        except Exception as e:
            failure = e
            time.sleep(0.5)
    if not rows:
        e = failure
        raise RuntimeError("Web search is unavailable or rate-limited. Try later, or give a public page URL to read directly.") from e
    return [{"title": str(r.get("title", ""))[:250], "source": r.get("href", ""),
             "text": str(r.get("body", ""))[:1200], "kind": "search snippet"} for r in rows]


def search_news(query):
    """Dated news discovery; headlines are not evidence of a full article's contents."""
    query = str(query).strip()
    if not 1 <= len(query) <= 500:
        raise ValueError("News queries need 1–500 characters.")
    # Default to the last day; an explicit feed time filter can request a wider period.
    feed_query = query if re.search(r"\b(?:when|after|before):", query, re.I) else query + " when:1d"
    with requests.get("https://news.google.com/rss/search", params={"q": feed_query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
                      timeout=(5, 15), stream=True) as response:
        response.raise_for_status()
        content = bytearray()
        for chunk in response.iter_content(16384):
            content.extend(chunk)
            if len(content) > 500_000:
                raise ValueError("News feed exceeds the reading limit.")
    rows = []
    for item in ET.fromstring(content).findall("./channel/item")[:8]:
        date = item.findtext("pubDate", "")
        try:
            date = parsedate_to_datetime(date).isoformat()
        except (ValueError, TypeError):
            pass
        source = item.find("source")
        rows.append({"title": item.findtext("title", "")[:400], "source": item.findtext("link", ""),
                     "published": date, "publisher": source.text if source is not None else "",
                     "kind": "news headline only; open or search for the original article before detailed analysis"})
    if not rows:
        raise ValueError("No recent news matched. Try a topic or place name.")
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

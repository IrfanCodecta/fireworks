"""Turn a company's website and documents into clean, bounded source chunks.

Pure functions only (no network): the job runner fetches pages through the
platform's guarded /api/proxy and hands the bytes here. Stdlib only, because
the app runs on the platform interpreter without its own dependencies.
"""
from __future__ import annotations

import hashlib
import io
import re
import zipfile
from html.parser import HTMLParser
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

CHUNK_TARGET_CHARS = 1800      # about 500 tokens: enough context for 3-4 grounded questions
CHUNK_MAX_CHARS = 2600
CHUNK_MIN_CHARS = 160
MAX_CHUNKS_PER_SOURCE = 12     # one huge page (a results table) must not dominate the data
MIN_PROSE_SCORE = 0.6
MAX_SOURCE_CHARS = 400_000
SKIP_EXTENSIONS = {
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".css", ".js", ".json", ".xml",
    ".zip", ".gz", ".mp3", ".mp4", ".mov", ".webm", ".woff", ".woff2", ".ttf", ".csv", ".xlsx", ".docx", ".pptx",
}
USER_AGENT = "MobiusFireworksLab"

# ---------------------------------------------------------------- HTML -> text

_SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "template", "iframe", "button", "select"}
_BLOCK_TAGS = {"p", "div", "section", "article", "main", "li", "ul", "ol", "br", "tr", "table", "blockquote",
               "pre", "dd", "dt", "figcaption", "summary", "details", "aside", "h1", "h2", "h3", "h4", "h5", "h6"}
_VOID_TAGS = {"br", "img", "hr", "meta", "link", "input", "source", "wbr", "area", "base", "col", "embed", "track"}


class _PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.links: list[str] = []
        self.parts: list[str] = []
        self.main_parts: list[str] = []
        self._skip = 0
        self._main = 0
        self._in_title = False
        self._stack: list[str] = []

    def _emit(self, text: str) -> None:
        self.parts.append(text)
        if self._main:
            self.main_parts.append(text)

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)
        if tag in _VOID_TAGS:
            if tag == "br" and not self._skip:
                self._emit("\n")
            return
        self._stack.append(tag)
        if tag in _SKIP_TAGS:
            self._skip += 1
        if tag in ("main", "article"):
            self._main += 1
        if tag == "title":
            self._in_title = True
        if not self._skip and tag in _BLOCK_TAGS:
            self._emit("\n\n" + ("#" * int(tag[1]) + " " if tag[0] == "h" and tag[1:].isdigit() else "- " if tag == "li" else ""))
        elif not self._skip and tag in ("td", "th"):
            self._emit(" | ")

    def handle_endtag(self, tag):
        if tag in _VOID_TAGS or tag not in self._stack:
            return
        while self._stack:  # tolerate unclosed inner tags
            top = self._stack.pop()
            if top in _SKIP_TAGS:
                self._skip -= 1
            if top in ("main", "article"):
                self._main -= 1
            if top == "title":
                self._in_title = False
            if top == tag:
                break
        if not self._skip and tag in _BLOCK_TAGS:
            self._emit("\n\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
            return
        if not self._skip:
            self._emit(data)


def _tidy(text: str) -> str:
    lines = [re.sub(r"[ \t ]+", " ", line).strip() for line in text.splitlines()]
    out, blank = [], False
    for line in lines:
        if not line or line in ("-", "|", "- |"):
            blank = bool(out)
            continue
        if blank:
            out.append("")
        out.append(line)
        blank = False
    return "\n".join(out).strip()


def html_to_text(html: str) -> dict:
    """{title, text, links}: readable text of the page's main content (the
    <main>/<article> region when the page has one), without navigation,
    footers, scripts and forms; headings kept as markdown '#' lines."""
    parser = _PageParser()
    parser.feed(html[:MAX_SOURCE_CHARS * 3])
    parser.close()
    main = _tidy("".join(parser.main_parts))
    text = main if len(main) >= 200 else _tidy("".join(parser.parts))
    return {"title": re.sub(r"\s+", " ", parser.title).strip(), "text": text[:MAX_SOURCE_CHARS], "links": parser.links}


def docx_to_text(data: bytes) -> str:
    """Paragraph text of a .docx (stdlib zip + XML; no python-docx)."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            xml = archive.read("word/document.xml").decode("utf-8", "replace")
    except (zipfile.BadZipFile, KeyError):
        raise ValueError("not a readable .docx file") from None
    paragraphs = []
    for para in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        runs = re.findall(r"<w:t(?: [^>]*)?>(.*?)</w:t>", para, flags=re.S)
        line = "".join(runs)
        line = line.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&apos;", "'")
        if line.strip():
            paragraphs.append(line.strip())
    return "\n\n".join(paragraphs)[:MAX_SOURCE_CHARS]


def document_to_text(name: str, data: bytes) -> str:
    """Text of an uploaded document by file extension. PDFs are refused with a
    reason: the platform interpreter has no PDF library (paste the text instead)."""
    lower = (name or "").lower()
    if lower.endswith(".docx"):
        return docx_to_text(data)
    if lower.endswith(".pdf"):
        raise ValueError("PDF files can't be read here yet; copy the text and paste it instead")
    text = data.decode("utf-8", "replace")
    if lower.endswith((".html", ".htm")):
        return html_to_text(text)["text"]
    if lower.endswith((".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", "")) or "." not in lower:
        return _tidy(text)[:MAX_SOURCE_CHARS]
    raise ValueError("use .txt, .md, .html or .docx files")


# ---------------------------------------------------------------- crawling helpers

def normalize_url(url: str) -> str | None:
    """Canonical http(s) URL without fragment, default port or trailing index; None if unusable."""
    url, _ = urldefrag((url or "").strip())
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    host = parts.hostname.lower()
    if parts.port and parts.port not in (80, 443):
        host = f"{host}:{parts.port}"
    path = re.sub(r"/index\.html?$", "/", parts.path or "/")
    query = "&".join(q for q in parts.query.split("&") if q and not q.lower().startswith(("utm_", "fbclid", "gclid")))
    return urlunsplit(("https" if parts.scheme == "https" else "http", host, path, query, ""))


def same_site(url: str, root: str) -> bool:
    strip = lambda h: (h or "").lower().removeprefix("www.")  # noqa: E731
    return strip(urlsplit(url).hostname) == strip(urlsplit(root).hostname)


def crawlable_links(page_url: str, hrefs: list[str], root: str) -> list[str]:
    """Same-site page links in document order, deduplicated, without files and mailto/tel."""
    out, seen = [], set()
    for href in hrefs:
        if href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        url = normalize_url(urljoin(page_url, href))
        if not url or url in seen or not same_site(url, root):
            continue
        path = urlsplit(url).path.lower()
        if any(path.endswith(ext) for ext in SKIP_EXTENSIONS):
            continue
        seen.add(url)
        out.append(url)
    return out


def robots_allows(robots_txt: str | None, url: str) -> bool:
    """robots.txt check for our user agent; a missing or unreadable file allows."""
    if not robots_txt:
        return True
    parser = RobotFileParser()
    parser.parse(robots_txt.splitlines())
    return parser.can_fetch(USER_AGENT, url)


# ---------------------------------------------------------------- boilerplate and chunking

def strip_boilerplate(pages: list[dict]) -> list[dict]:
    """Remove lines that repeat on at least half of the pages (menus, cookie
    banners, footers the HTML structure didn't mark). Needs 3+ pages to judge."""
    if len(pages) < 3:
        return pages
    counts: dict[str, int] = {}
    for page in pages:
        for line in set(page["text"].splitlines()):
            if line.strip():
                counts[line] = counts.get(line, 0) + 1
    common = {line for line, n in counts.items() if n >= max(3, len(pages) / 2) and len(line) < 300}
    return [{**p, "text": _tidy("\n".join(l for l in p["text"].splitlines() if l not in common))} for p in pages]


def _split_long(paragraph: str, limit: int) -> list[str]:
    if len(paragraph) <= limit:
        return [paragraph]
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    out, current = [], ""
    for sentence in sentences:
        while len(sentence) > limit:  # one enormous "sentence" (a table row dump)
            out.append(sentence[:limit])
            sentence = sentence[limit:]
        if current and len(current) + len(sentence) + 1 > limit:
            out.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        out.append(current)
    return out


def chunk_text(text: str, source: str, title: str = "") -> list[dict]:
    """Paragraph-packed chunks of about CHUNK_TARGET_CHARS, never over
    CHUNK_MAX_CHARS. Each chunk opens with the heading trail in force where
    the chunk STARTS (e.g. "## Co-founders / ### Rishub Jain"), so a chunk
    read alone still says whose bio or which section it is; using the latest
    heading instead once attributed one person's bio to the next person.
    Ids are content hashes, so re-ingesting the same page yields the same ids."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]
    chunks: list[dict] = []
    current: list[str] = []
    trail: dict[int, str] = {}     # heading level -> heading line
    context = ""
    size = 0

    def flush():
        nonlocal current, size
        body = "\n\n".join(current).strip()
        if len(body) >= CHUNK_MIN_CHARS or (body and not chunks and len(paragraphs) <= 2):
            prefix = f"[{title}] " if title and not body.startswith(title) else ""
            lead = f"{context}\n\n" if context and not body.startswith(context) else ""
            full = (prefix + lead + body).strip()[:CHUNK_MAX_CHARS]
            chunk_id = hashlib.sha1(f"{source}\n{full}".encode("utf-8")).hexdigest()[:12]
            chunks.append({"id": chunk_id, "source": source, "title": title, "text": full})
        current, size = [], 0

    for para in paragraphs:
        heading = re.match(r"(#{1,6}) ", para)
        if heading:
            if size >= CHUNK_TARGET_CHARS / 2:
                flush()
            level = len(heading.group(1))
            trail = {k: v for k, v in trail.items() if k < level}
            trail[level] = para[:200]
            if current:
                current.append(para)
                size += len(para) + 2
            continue
        for piece in _split_long(para, CHUNK_TARGET_CHARS):
            if size and size + len(piece) > CHUNK_TARGET_CHARS:
                flush()
            if not current:
                context = "\n".join(trail[k] for k in sorted(trail))
            current.append(piece)
            size += len(piece) + 2
    if current:
        flush()
    readable = [c for c in chunks if prose_score(c["text"]) >= MIN_PROSE_SCORE]
    return spread(readable, MAX_CHUNKS_PER_SOURCE)


def prose_score(text: str) -> float:
    """Share of tokens that are real words. Number tables, CI dumps and code
    score low; a teacher can't write good questions from them."""
    tokens = re.findall(r"\S+", text)
    if not tokens:
        return 0.0
    words = sum(1 for t in tokens if re.fullmatch(r"[^\W\d_]{2,}[.,;:!?)\"'’]*", t.lstrip("(\"'‘“")))
    return words / len(tokens)


def spread(items: list, limit: int) -> list:
    """At most `limit` items, evenly spaced through the list (keeps order), so a
    long page contributes its beginning, middle and end."""
    if len(items) <= limit:
        return items
    step = len(items) / limit
    return [items[int(i * step)] for i in range(limit)]


# ---------------------------------------------------------------- personal data

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE = re.compile(r"(?<![\w.])\+?\d[\d ().-]{7,}\d(?!\w)(?!\.\d)")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b")
ROLE_MAILBOXES = {"hello", "info", "contact", "support", "help", "press", "media", "careers", "jobs", "hr", "admin",
                  "office", "team", "enquiries", "inquiries", "partnerships", "donate", "giving", "privacy", "security", "sales",
                  "data", "research", "grants", "events", "volunteer", "volunteers", "membership", "billing", "legal"}


def _luhn(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def scrub_pii(text: str, keep: set[str] | frozenset = frozenset()) -> tuple[str, list[str]]:
    """Replace personal emails, phone numbers, card numbers, SSNs and IBANs
    with [email] / [phone] / [card] / [id] / [iban]. Values in `keep` (the
    job's own public contact details; "@domain" entries keep every address on
    the organisation's own domain) and role mailboxes like hello@ or support@
    stay. Returns (text, kinds found)."""
    found: list[str] = []
    keep_lower = {k.lower() for k in keep}
    keep_domains = {k[1:] for k in keep_lower if k.startswith("@")}

    def email(m):
        value = m.group(0)
        local, _, domain = value.lower().partition("@")
        if value.lower() in keep_lower or local in ROLE_MAILBOXES or domain in keep_domains:
            return value
        found.append("email")
        return "[email]"

    def card(m):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn(digits):
            found.append("card")
            return "[card]"
        return m.group(0)

    def phone(m):
        value = m.group(0)
        digits = re.sub(r"\D", "", value)
        if value in keep or digits in {re.sub(r"\D", "", k) for k in keep if any(c.isdigit() for c in k)}:
            return value
        if len(digits) < 9 or len(digits) > 15 or re.fullmatch(r"(19|20)\d\d[-–](19|20)?\d\d", value.strip()):
            return value  # years, ranges, short numbers
        if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", value.strip()):
            return value  # amounts like 1,250,000
        found.append("phone")
        return "[phone]"

    def simple(label):
        def sub(m):
            found.append(label.strip("[]"))
            return label
        return sub

    text = _EMAIL.sub(email, text)
    text = _SSN.sub(simple("[id]"), text)
    text = _IBAN.sub(simple("[iban]"), text)
    text = _CARD.sub(card, text)
    text = _PHONE.sub(phone, text)
    return text, found

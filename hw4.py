"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================

from collections import Counter

from bs4 import BeautifulSoup
from rank_bm25 import BM25Okapi


# ----------------------------------------------------------------------------- text helpers

def _squash(text: Any) -> str:
    """Whitespace-normalised text, case preserved."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip()


_LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co", "company"}


def _key(name: Any) -> str:
    """Company name without case, punctuation or legal suffix (same idea as company_key)."""
    text = unicodedata.normalize("NFKC", str(name)).casefold().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in _LEGAL_SUFFIXES]
    return " ".join(words)

_STOPWORDS = set("""
a an the and or but if then than that this these those of in on at to from by for with without into over
under about as is are was were be been being do does did doing done have has had having it its they them
their we our you your he she his her who whom whose which what when where why how much many more most less
least such can could should would may might will shall not no nor so very just also only own same other
another each any all both few several per cent percent via vs versus please tell give show list state
reported report reports reporting said says say according year years fiscal fy quarter q1 q2 q3 q4 full
fourth first second third half end beginning december january february march april may june july august
september october november million millions billion billions thousand thousands usd dollar dollars
company companies group inc corp corporation ltd limited plc llc co
hold holds holding held generat generate generated announc announce announced earn earnings earned
segment segments asia pacific europe middle east africa americas month months set sets
""".split())

_SYNONYMS = {
    "revenues": "revenue", "sales": "revenue", "turnover": "revenue", "topline": "revenue",
    "headcount": "employee", "staff": "employee", "people": "employee", "personnel": "employee",
    "hq": "headquarter", "headquartered": "headquarter", "headquarters": "headquarter",
    "borrowings": "borrowing", "debt": "borrowing", "debts": "borrowing",
    "auditor": "audit", "auditors": "audit", "audited": "audit", "auditing": "audit",
    "buyback": "repurchase", "buybacks": "repurchase", "programme": "program",
    "outlook": "guidance", "guided": "guide", "guides": "guide",
    "forecast": "estimate", "forecasts": "estimate", "estimates": "estimate", "estimated": "estimate",
    "generate": "generat", "generated": "generat", "generating": "generat",
    "announce": "announc", "announced": "announc", "announces": "announc",
    "spend": "spent", "spending": "spent",
    "held": "hold", "holds": "hold", "holding": "hold",
    "cities": "city", "city": "headquarter", "based": "headquarter", "located": "headquarter",
    "workforce": "employee", "employees": "employee",
}

_EXPANSIONS = {
    "cfo": ["chief", "financial", "officer"],
    "ceo": ["chief", "executive", "officer"],
    "coo": ["chief", "operating", "officer"],
    "cto": ["chief", "technology", "officer"],
    "eps": ["dilut", "earn", "share"],
    "capex": ["purchas", "properti", "plant", "equip"],
    "rd": ["research", "develop"],
    "office": ["headquarter"],
}

_TOKEN_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?%?")


def _stem(word: str) -> str:
    """Very light stemmer: synonyms plus plural / -ing / -ed, enough for the financial vocabulary."""
    w = _SYNONYMS.get(word, word)
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    return w


def _tokenize(text: Any) -> list[str]:
    s = unicodedata.normalize("NFKC", str(text)).casefold().replace(",", "")
    # A few finance abbreviations and multi-word metrics, normalised on both the query and the
    # document side so that "R&D" meets "Research and development" and "capex" meets the cash-flow row.
    s = re.sub(r"\br\s*&\s*d\b", "research development", s)
    s = re.sub(r"\bcapex\b|\bcapital\s+expenditures?\b", "purchases property plant equipment", s)
    s = re.sub(r"\bbottom\s+line\b", "net income", s)
    s = re.sub(r"\btop\s+line\b", "revenue", s)
    return [_stem(tok) for tok in _TOKEN_RE.findall(s) if tok not in _STOPWORDS]


# ----------------------------------------------------------------------------- corpus registries

_CORPUS_COMPANIES: list[str] = []          # canonical names as printed in the documents
_CORPUS_COMPANY_KEYS: set[str] = set()
_CORPUS_BROKERS: set[str] = set()
_CORPUS_AUDITORS: set[str] = set()


def _register_company(name: str) -> None:
    name = _squash(name)
    key = _key(name)
    if key and key not in _CORPUS_COMPANY_KEYS:
        _CORPUS_COMPANY_KEYS.add(key)
        _CORPUS_COMPANIES.append(name)


def _register_broker(name: str) -> None:
    name = _squash(name)
    if name:
        _CORPUS_BROKERS.add(name.casefold())


def _register_auditor(name: str) -> None:
    name = _squash(name)
    if name:
        _CORPUS_AUDITORS.add(name.casefold())


# ----------------------------------------------------------------------------- Task 1.1: tables

def _table_grid(table) -> tuple[list[list[Any]], int, int]:
    """Expand a <table> into a rectangular grid that honours rowspan and colspan."""
    rows = table.find_all("tr")
    occupied: dict[tuple[int, int], dict] = {}
    starts: dict[int, list[dict]] = {}
    for r, tr in enumerate(rows):
        cells = tr.find_all(["td", "th"], recursive=False)
        c = 0
        for cell in cells:
            while (r, c) in occupied:
                c += 1
            info = {
                "text": _squash(cell.get_text(" ", strip=True)),
                "th": cell.name == "th",
                "rs": max(1, int(cell.get("rowspan", 1) or 1)),
                "cs": max(1, int(cell.get("colspan", 1) or 1)),
                "r": r,
                "c": c,
            }
            for rr in range(r, r + info["rs"]):
                for cc in range(c, c + info["cs"]):
                    occupied[(rr, cc)] = info
            starts.setdefault(r, []).append(info)
            c += info["cs"]
    n_rows = max((r for r, _ in occupied), default=-1) + 1
    n_cols = max((c for _, c in occupied), default=-1) + 1
    grid = [[None] * n_cols for _ in range(n_rows)]
    for (r, c), info in occupied.items():
        grid[r][c] = info
    return grid, n_rows, n_cols


def _header_row_indices(table, grid: list[list[Any]]) -> list[int]:
    thead = table.find("thead")
    if thead is not None:
        wanted = set(id(tr) for tr in thead.find_all("tr"))
        return [r for r, tr in enumerate(table.find_all("tr")) if id(tr) in wanted]
    # No <thead>: the first row is a header if it only has <th> cells.
    for r, row in enumerate(grid):
        cells = list({id(x): x for x in row if x is not None}.values())
        if cells and all(x["th"] for x in cells) and not (len(cells) == 1 and cells[0]["cs"] >= len(row)):
            return [r]
        if cells:
            return []
    return []


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    if not isinstance(table_html, str) or "<table" not in table_html.lower():
        return ""
    soup = BeautifulSoup(table_html, "lxml")
    table = soup.find("table")
    if table is None:
        return ""
    grid, n_rows, n_cols = _table_grid(table)
    if n_rows == 0 or n_cols == 0:
        return ""

    header_rows = set(_header_row_indices(table, grid))
    header_names: list[str] = []
    for c in range(n_cols):
        parts: list[str] = []
        for r in sorted(header_rows):
            cell = grid[r][c]
            if cell is not None and cell["text"] and cell["text"] not in parts:
                parts.append(cell["text"])
        header_names.append(" ".join(parts))

    caption = ""
    cap = table.find("caption")
    if cap is not None:
        caption = _squash(cap.get_text(" ", strip=True))

    lines: list[str] = []
    if caption:
        lines.append(caption)

    for r in range(n_rows):
        if r in header_rows:
            continue
        row_cells = list({id(x): x for x in grid[r] if x is not None}.values())
        if not row_cells:
            continue
        # A single full-width cell is a section label ("Assets", "Current liabilities").
        first = row_cells[0]
        if len(row_cells) == 1 and first["cs"] >= n_cols:
            lines.append("Section: " + first["text"])
            continue
        label_cell = min(row_cells, key=lambda x: x["c"])
        label = label_cell["text"]
        values = [x for x in row_cells if x is not label_cell and x["c"] > label_cell["c"]]
        if not label and not values:
            continue
        parts = []
        for cell in values:
            header = " ".join(
                header_names[c] for c in range(cell["c"], min(n_cols, cell["c"] + cell["cs"]))
                if header_names[c]
            )
            if not cell["text"]:
                continue
            if header:
                parts.append(f"{header}: {cell['text']}")
            else:
                parts.append(cell["text"])
        line = label + (" | " + " | ".join(parts) if parts else "")
        line = _squash(line)
        if not line:
            continue
        if len(line) <= MAX_LINE_CHARS:
            lines.append(line)
        else:
            # Very wide rows: one line per value, each still carries the row label and its column.
            for part in parts:
                sub = _squash(f"{label} | {part}")
                lines.append(sub[:MAX_LINE_CHARS])
    return "\n".join(lines)


# ----------------------------------------------------------------------------- Task 1.2: chunks

def _document_metadata(soup, file_name: str) -> dict:
    title = _squash(soup.title.get_text(" ", strip=True)) if soup.title else ""
    h1 = _squash(soup.h1.get_text(" ", strip=True)) if soup.h1 else ""
    h2 = [_squash(h.get_text(" ", strip=True)) for h in soup.find_all("h2")]
    blob = " ".join([title, h1] + h2)

    broker = soup.find("div", class_="broker")
    broker_name = ""
    if broker is not None:
        broker_name = _squash(broker.get_text(" ", strip=True)).split("|")[0].strip()
    if broker is not None or re.search(r"\bequity research\b|\bresults review\b", blob, re.I):
        doc_type = "research_report"
    elif re.search(r"earnings (?:conference )?call|conference call", blob, re.I):
        doc_type = "earnings_call"
    else:
        doc_type = "annual_report"

    name = re.sub(r"\([^)]*\)", " ", h1 or title)
    name = _squash(name.split("|")[0])
    name = re.sub(r"[,\s]+$", "", name)
    if not name:
        name = _squash(title.split("|")[0]) or file_name

    year = None
    if doc_type == "annual_report":
        subtitle = soup.find(class_="subtitle")
        text = " ".join([title, h1, _squash(subtitle.get_text(" ", strip=True)) if subtitle else ""])
        m = re.search(r"Annual Report\s+(20\d{2})", text, re.I)
        if not m:
            m = re.search(r"fiscal year ended 31 December\s+(20\d{2})", text, re.I)
        if not m:
            m = re.search(r"(20\d{2})", text)
        year = int(m.group(1)) if m else None
    elif doc_type == "earnings_call":
        m = re.search(r"Full Year\s+(20\d{2})", blob, re.I) or re.search(r"Q4\s+(?:and\s+Full Year\s+)?(20\d{2})", blob, re.I)
        if not m:
            m = re.search(r"(20\d{2})", blob)
        year = int(m.group(1)) if m else None
    else:
        m = re.search(r"FY\s*(20\d{2})", blob, re.I)
        if not m:
            m = re.search(r"(20\d{2})", blob)
        year = int(m.group(1)) if m else None

    if year is None:
        year = 2025
    return {"source": file_name, "company": name, "fiscal_year": int(year), "doc_type": doc_type,
            "broker": broker_name}


def _iter_blocks(soup):
    """Yield ('heading'|'text'|'table', element) in document order, once per element."""
    body = soup.body or soup

    def inside_table(el) -> bool:
        return el.find_parent("table") is not None

    for el in body.find_all(True):
        if el.find_parent(["nav", "script", "style", "head"]) is not None:
            continue
        if el.name == "table":
            yield "table", el
        elif el.name in ("h1", "h2", "h3"):
            yield "heading", el
        elif el.name in ("p", "li") and not inside_table(el):
            yield "text", el
        elif el.name == "div" and "broker" in (el.get("class") or []):
            yield "text", el


def _split_long_text(text: str, limit: int) -> list[str]:
    """Split text into pieces of at most `limit` characters without losing any words."""
    if len(text) <= limit:
        return [text]
    pieces: list[str] = []
    rest = text
    while len(rest) > limit:
        window = rest[:limit]
        cut = max(window.rfind(". "), window.rfind("; "), window.rfind(", "), window.rfind(" "))
        if cut < limit // 2:
            cut = limit
        pieces.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        pieces.append(rest)
    return pieces


def _make_chunk(text: str, meta: dict, section: str, block: str, content_type: str) -> Document | None:
    text = text.strip()
    if not text:
        return None
    if len(text) > MAX_CHUNK_CHARS:
        text = text[:MAX_CHUNK_CHARS]
    md = dict(meta)
    md["section"] = section
    md["block"] = block
    md["content_type"] = content_type
    return Document(page_content=text, metadata=md)


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    soup = BeautifulSoup(html, "lxml")
    meta = _document_metadata(soup, file_name)
    _register_company(meta["company"])

    if meta.get("broker"):
        _register_broker(meta["broker"])
    full_text = soup.get_text(" ", strip=True)
    for m in re.finditer(r"\b([A-Z][A-Za-z&.'\-]*(?:\s+[A-Z][A-Za-z&.'\-]*){0,3})\s+(?:LLP|LLC)\b", full_text):
        _register_auditor(m.group(1))

    def header(section: str) -> str:
        kind = meta["doc_type"].replace("_", " ").title()
        line = f"{meta['company']} | {kind} FY{meta['fiscal_year']}"
        if meta.get("broker"):
            # The broker is the author of a research report; naming it in every header lets the
            # generator verify "which broker" questions without a separate broker-line chunk.
            line += f" | Broker: {meta['broker']}"
        line += f" | {file_name}"
        if section:
            line += f" | {section}"
        return line

    chunks: list[Document] = []
    section = ""
    subsection = ""
    pending: list[str] = []
    pending_len = 0
    pending_section = ""
    block_no = 0

    def flush() -> None:
        nonlocal pending, pending_len, pending_section
        if not pending:
            return
        body = "\n".join(pending)
        head = header(pending_section)
        budget = MAX_CHUNK_CHARS - len(head) - 1
        for piece in _split_long_text(body, max(400, budget)):
            chunks.append(_make_chunk(head + "\n" + piece, meta, pending_section,
                                      f"{file_name}#{block_no}", "text"))
        pending = []
        pending_len = 0
        pending_section = ""

    for kind, el in _iter_blocks(soup):
        if kind == "heading":
            text = _squash(el.get_text(" ", strip=True))
            if not text:
                continue
            flush()
            block_no += 1
            name = el.name
            if name == "h1":
                section, subsection = text, ""
            elif name == "h2":
                section, subsection = text, ""
            else:
                subsection = text
            if not section:
                section = text
            continue

        current = section
        if subsection and subsection != section:
            current = f"{section} > {subsection}"

        if kind == "text":
            text = _squash(el.get_text(" ", strip=True))
            if not text:
                continue
            head = header(current)
            budget = max(400, MAX_CHUNK_CHARS - len(head) - 1)
            if pending and pending_len + len(text) + 1 > budget:
                flush()
                block_no += 1
            if not pending:
                pending_section = current
            for piece in _split_long_text(text, budget):
                if pending and pending_len + len(piece) + 1 > budget:
                    flush()
                    block_no += 1
                pending.append(piece)
                pending_len += len(piece) + 1
            continue

        if kind == "table":
            flush()
            block_no += 1
            table_text = table_to_text(str(el))
            if not table_text:
                continue
            head = header(current)
            if len(head) + 1 + len(table_text) <= MAX_CHUNK_CHARS:
                chunks.append(_make_chunk(head + "\n" + table_text, meta, current,
                                          f"{file_name}#{block_no}", "table"))
                continue
            lines = table_text.splitlines()
            caption = lines[0] if lines and not lines[0].startswith("Section: ") else ""
            body_lines = lines[1:] if caption else lines
            group: list[str] = [caption] if caption else []
            group_len = len(head) + 1 + len(caption)
            for line in body_lines:
                if group and group_len + len(line) + 1 > MAX_CHUNK_CHARS:
                    chunks.append(_make_chunk(head + "\n" + "\n".join(group), meta, current,
                                              f"{file_name}#{block_no}", "table"))
                    group = [caption] if caption else []
                    group_len = len(head) + 1 + len(caption)
                group.append(line)
                group_len += len(line) + 1
            if group and (len(group) > 1 or not caption):
                chunks.append(_make_chunk(head + "\n" + "\n".join(group), meta, current,
                                          f"{file_name}#{block_no}", "table"))
            continue

    flush()
    return [c for c in chunks if c is not None]


# ----------------------------------------------------------------------------- Task 2.2: parse

_GENERIC_SPANS = {
    "asia pacific", "asia-pacific", "europe", "middle east", "africa", "americas", "north america",
    "south america", "europe, middle east and africa", "united states", "united kingdom", "hong kong",
    "new york", "fourth quarter", "full year", "fiscal year", "equity research", "chief financial officer",
    "chief executive officer", "chief operating officer", "general counsel", "chief technology officer",
    "board of directors", "audit committee", "remuneration committee", "nomination committee",
    "independent non-executive director", "chair of the board", "chair of the audit committee",
    "investment rating", "target price", "share price", "earnings call", "research report",
    "annual report", "financial statements", "management discussion and analysis", "letter to shareholders",
    "business overview", "risk factors", "corporate governance", "balance sheet", "income statement",
    "cash flow statement", "fiscal year end", "results review", "investment summary", "key takeaways",
}
_BAD_SPAN_WORDS = {
    "officer", "director", "counsel", "board", "committee", "quarter", "month", "year", "fiscal",
    "company", "companies", "report", "reports", "statement", "statements", "call", "review", "rating",
    "price", "target", "share", "shares", "revenue", "income", "profit", "assets", "cash", "equity",
    "employees", "employee", "city", "audit", "auditor", "research", "capital", "securities", "llp",
    "inc", "corp", "ltd", "plc", "llc", "group", "holdings",
    "president", "chairman", "chairwoman", "treasurer", "controller", "secretary", "partner",
    "managing", "head", "lead", "senior", "vice", "vp", "cfo", "ceo", "coo", "cto",
    "latin", "america", "americas", "north", "south", "central", "eastern", "western", "eurozone", "emea", "apac",
    "asia", "asian", "pacific", "europe", "european", "middle", "east", "africa", "african",
    "china", "japan", "india", "germany", "france", "kingdom", "states", "canada", "mexico", "brazil",
    "australia", "singapore", "kong", "york", "london", "tokyo", "paris", "berlin",
}
_MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december"}
_QUESTION_WORDS = {"what", "which", "who", "whom", "whose", "when", "where", "why", "how", "in", "on",
                   "at", "for", "to", "of", "the", "a", "an", "is", "are", "was", "were", "did", "does",
                   "do", "its", "their", "this", "that", "these", "those", "and", "or", "from", "with"}


def _name_spans(text: str) -> list[tuple[int, int, str]]:
    """Capitalised name-like spans, e.g. "Northgate Robotic Systems" or "Halcyon Air Cargo"."""
    tokens = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[A-Za-z][A-Za-z&.'\-]*", text)]
    spans = []
    i = 0
    while i < len(tokens):
        start, end, tok = tokens[i]
        if not (tok[:1].isupper() or tok.isupper()):
            i += 1
            continue
        j = i
        words = [tok]
        last_end = end
        while j + 1 < len(tokens) and not re.search(r"(?:'s|s')$", words[-1], re.I):
            nstart, nend, ntok = tokens[j + 1]
            between = text[last_end:nstart]
            if between.strip() != "":
                break
            if ntok[:1].isupper() or ntok.lower() in {"of", "and", "&", "de", "von", "the"}:
                if ntok.lower() in {"the", "of", "and", "&"} and j + 2 < len(tokens):
                    nxt = tokens[j + 2][2]
                    if not nxt[:1].isupper():
                        break
                words.append(ntok)
                last_end = nend
                j += 1
            else:
                break
        if 1 <= len(words) <= 5:
            spans.append((start, last_end, text[start:last_end]))
        i = j + 1
    return spans


def _is_blocked_span(span: str) -> bool:
    low = span.casefold().strip(" .,'")
    low = re.sub(r"'s$", "", low)
    if not low:
        return True
    if any(ch.isdigit() for ch in low):
        return True
    if low in _GENERIC_SPANS:
        return True
    words = [w for w in re.split(r"[^a-z&]+", low) if w]
    if not words:
        return True
    if words[0] in _QUESTION_WORDS:
        return True
    if any(w in _MONTHS for w in words):
        return True
    if any(w in _BAD_SPAN_WORDS for w in words):
        return True
    if low in _CORPUS_BROKERS or low in _CORPUS_AUDITORS:
        return True
    for broker in _CORPUS_BROKERS:
        if low == broker or (len(words) > 1 and broker.split()[0] == words[0] and low.endswith("research")):
            return True
    return False


def _extract_companies(question: str) -> list[str]:
    text = question.replace("\u2019", "'").replace("\u2018", "'")
    hits: list[tuple[int, str]] = []

    # 1. Names that are in the corpus (the overwhelming majority of questions).
    suffix = r"(?:\s*,?\s*(?:Inc|Corp|Corporation|Ltd|Limited|PLC|LLC|Co)\.?)?"
    for name in _CORPUS_COMPANIES:
        words = _key(name).split()
        if not words:
            continue
        pattern = r"(?<![A-Za-z])" + r"[\s,]+".join(re.escape(w) for w in words) + suffix + r"(?:'s|s')?"
        for m in re.finditer(pattern, text, re.I):
            hits.append((m.start(), name))

    # 2. Name-like spans that are not in the corpus (e.g. "Halcyon Air Cargo").
    for start, end, span in _name_spans(text):
        span = re.sub(r"'s$", "", span).strip(" ,.;")
        if _is_blocked_span(span):
            continue
        key = _key(span)
        if not key:
            continue
        if any(key == _key(name) or (key in _key(name)) for _, name in hits):
            continue
        # A single capitalised word is only a company if it looks like one from the corpus.
        if len(span.split()) == 1:
            firsts = {n.split()[0].casefold() for n in _CORPUS_COMPANIES}
            if span.casefold() not in firsts:
                continue
        hits.append((start, span))

    hits.sort()
    out: list[str] = []
    seen: set[str] = set()
    for _, name in hits:
        key = _key(name)
        if key and key not in seen:
            seen.add(key)
            out.append(name)
    return out


def _extract_year(question: str) -> int | None:
    text = question.replace("\u2019", "'")
    m = re.search(r"\bFY\s*'?(\d{2})\b", text, re.I)
    if m:
        return 2000 + int(m.group(1))
    m = re.search(r"\bFY\s*(20\d{2})\b", text, re.I)
    if m:
        return int(m.group(1))
    years = re.findall(r"\b(19\d{2}|20\d{2})\b", text)
    if years:
        return int(years[0])
    return None


def _extract_doc_type(question: str) -> str:
    text = question.casefold()
    if re.search(r"earnings call|conference call|quarterly call|on the call|transcript|"
                 r"\bq[1-4]\b|fourth[- ]quarter|third[- ]quarter|second[- ]quarter|first[- ]quarter", text):
        return "earnings_call"
    if re.search(r"research report|results review|target price|price target|investment rating|\brating\b|"
                 r"\bforecast|\bestimate|broker|analyst|coverage|initiat|\b(?:buy|hold|reduce)\s+rating\b", text):
        return "research_report"
    return "annual_report"


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    if not isinstance(question, str):
        question = str(question or "")
    return {
        "companies": _extract_companies(question),
        "fiscal_year": _extract_year(question),
        "doc_type": _extract_doc_type(question),
    }


# ----------------------------------------------------------------------------- Task 2: index

def _chunk_units(chunk: Document) -> list[dict]:
    """Small retrieval units inside one chunk (a table row, a paragraph or a sentence)."""
    kind = (chunk.metadata or {}).get("content_type", "text")
    lines = [_squash(x) for x in chunk.page_content.splitlines()]
    lines = [x for x in lines if x]
    units: list[dict] = []
    for line in lines[1:] if kind == "table" else lines:
        if not line:
            continue
        label = line.split("|")[0].strip() if kind == "table" else ""
        if kind == "table" and len(line) < 4:
            continue
        if kind != "table" and len(line) > 600:
            for piece in _split_long_text(line, 400):
                units.append({"text": piece, "label": "", "kind": kind})
        else:
            units.append({"text": line, "label": label, "kind": kind})
    return units


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    chunks = [c for c in chunks if isinstance(c, Document) and c.page_content]
    units: list[dict] = []
    for i, chunk in enumerate(chunks):
        for unit in _chunk_units(chunk):
            unit["chunk"] = i
            unit["tokens"] = _tokenize(unit["text"])
            if unit["tokens"]:
                units.append(unit)

    tokenized = [u["tokens"] for u in units]
    bm25 = BM25Okapi(tokenized) if tokenized else None

    companies: dict[str, list[int]] = {}
    for i, chunk in enumerate(chunks):
        companies.setdefault(_key((chunk.metadata or {}).get("company", "")), []).append(i)

    years_by_type: dict[str, set[int]] = {}
    for chunk in chunks:
        md = chunk.metadata or {}
        y = md.get("fiscal_year")
        if isinstance(y, int):
            years_by_type.setdefault(md.get("doc_type", "annual_report"), set()).add(y)

    return {
        "chunks": chunks,
        "units": units,
        "bm25": bm25,
        "companies": companies,
        "years_by_type": years_by_type,
        "company_keys": set(companies),
    }


def _year_supported(doc_type: str, doc_year: int, question_year: int) -> bool:
    if doc_type == "annual_report":
        return question_year in (doc_year, doc_year - 1)
    if doc_type == "earnings_call":
        return question_year in (doc_year, doc_year + 1)
    if doc_type == "research_report":
        return question_year in (doc_year - 1, doc_year, doc_year + 1, doc_year + 2)
    return True


def _is_year_covered(index: dict, doc_type: str, year: int) -> bool:
    for doc_year in index.get("years_by_type", {}).get(doc_type, set()):
        if _year_supported(doc_type, doc_year, year):
            return True
    return False


_ANSWER_STOP = set("""
what which who whom whose when where why how much many large larger largest small smaller more most less
least high higher highest low lower lowest total net gross operating income revenue revenues profit
loss cash equivalents equivalent asset assets liability liabilities equity borrowing borrowings debt
employee employees headcount people staff share shares price target rating investment forecast forecasts
estimate estimates estimated result results review call earnings conference transcript management guided
guide guidance announce announced programme program repurchase buyback company companies report reports
reported reporting statement statements financial finance chief executive officer director board audit
auditor audited firm city headquartered headquarters value values amount amounts figure figures number
numbers usd million millions billion percent cent point points basis year years fiscal fy quarter
fourth first second third full end december january february march april may june july august september
october november at on in for to from with by and or of the a an is are was were did does do has have had
its their this that these those it they them we our you your he she his her also about over under during
compared comparison versus vs as than then there here
segment segments hold holds holding held generat generate generated announc announce announced earn
earnings earned asia pacific europe middle east africa americas month months set sets financial growth
market markets business businesses service services product products offering offerings approximately
roughly respectively increase increased decrease decreased grow grew grown rise rose fall fell change
changed rate rates percentage pct period during average cfo ceo coo cto eps capex rd office serv incur
record post stand represent compris includ consist make made pay paid receiv own operat sell sold produc
manufactur work employ
""".split())


def _content_terms(question: str, companies: list[str]) -> list[str]:
    """Rare, content-bearing words of a question: what a retrieved passage must actually mention."""
    text = question
    names = list(companies) + sorted(_CORPUS_BROKERS) + sorted(_CORPUS_AUDITORS)
    for name in names:
        words = name.split()
        if not words:
            continue
        text = re.sub(r"(?<![A-Za-z])" + r"\s+".join(re.escape(w) for w in words) + r"(?:'s|s')?",
                      " ", text, flags=re.I)
    terms = []
    for tok in _tokenize(text):
        if tok in _ANSWER_STOP or tok.isdigit() or len(tok) < 3:
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?%?", tok):
            continue
        if tok not in terms:
            terms.append(tok)
    return terms


def _label_score(label: str, q_tokens: set[str]) -> float:
    label_tokens = set(_tokenize(label))
    if not label_tokens:
        return 0.0
    return len(label_tokens & q_tokens) / len(label_tokens)


def _select(ranked: list[int], score: dict, k: int, max_per_doc: int, max_per_block: int,
            chunks: list[Document]) -> list[int]:
    out: list[int] = []
    per_doc: Counter = Counter()
    per_block: Counter = Counter()
    for i in ranked:
        if len(out) >= k:
            break
        if score.get(i, 0) <= 0:
            continue
        md = chunks[i].metadata or {}
        doc = md.get("source", "")
        block = md.get("block", doc)
        if per_doc[doc] >= max_per_doc or per_block[block] >= max_per_block:
            continue
        out.append(i)
        per_doc[doc] += 1
        per_block[block] += 1
    return out


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    if not isinstance(index, dict) or not index.get("chunks") or index.get("bm25") is None:
        return []

    chunks: list[Document] = index["chunks"]
    q = parse_query(question)
    companies = q.get("companies") or []
    year = q.get("fiscal_year")
    doc_type = q.get("doc_type") or "annual_report"

    known = [c for c in companies if _key(c) in index["company_keys"]]
    # Task 3: a company that is not in the library can never be answered.
    if companies and not known:
        return []
    # Task 3: a year that no document of this kind covers (e.g. FY2021 or FY2022) is unanswerable.
    if year is not None and not _is_year_covered(index, doc_type, year):
        return []

    wanted = {_key(c) for c in (known or companies)}
    if not wanted:
        wanted = set(index["company_keys"])

    def allowed(i: int) -> bool:
        md = chunks[i].metadata or {}
        if _key(md.get("company", "")) not in wanted:
            return False
        if md.get("doc_type") != doc_type:
            return False
        if year is not None:
            doc_year = md.get("fiscal_year")
            if isinstance(doc_year, int) and not _year_supported(doc_type, doc_year, year):
                return False
        return True

    pool = [i for i in range(len(chunks)) if allowed(i)]
    # A person, an auditor, a rating or "which company" is asked as of a date: the report of that
    # very year names the person in office then, while the next year's report may already name a
    # successor. Prefer the exact-year report when one exists.
    if year is not None and doc_type == "annual_report" and re.search(
            r"^\s*who\b|\baudit firm\b|\brating\b|\bin which city\b|\bwhich company\b|\bwhich of\b",
            question, re.I):
        exact = [i for i in pool if (chunks[i].metadata or {}).get("fiscal_year") == year]
        if exact:
            pool = exact
    if not pool:
        # Never return [] for a question in the library: relax the year first, then the type.
        pool = [i for i in range(len(chunks)) if _key((chunks[i].metadata or {}).get("company", "")) in wanted]
    if not pool:
        pool = list(range(len(chunks)))

    noise = set()
    for name in list(companies) + sorted(_CORPUS_BROKERS):
        noise.update(_tokenize(name))
    q_tokens = [t for t in _tokenize(question) if t not in noise and len(t) > 1]
    expanded = list(q_tokens)
    for token in q_tokens:
        expanded.extend(_EXPANSIONS.get(token, []))
    q_tokens = expanded
    q_set = set(q_tokens)
    if not q_tokens:
        return []

    raw = index["bm25"].get_scores(q_tokens)
    numeric_question = bool(re.search(
        r"how much|how many|what was|what were|what is|which company|target price|in usd|in percent|how large",
        question, re.I))

    chunk_score: dict[int, float] = {}
    for uid, unit in enumerate(index["units"]):
        cidx = unit["chunk"]
        if cidx not in pool:
            continue
        s = float(raw[uid])
        if s <= 0:
            continue
        # A row label that the question repeats almost verbatim is a very strong signal.
        label = unit.get("label", "")
        if label:
            s += 3.0 * _label_score(label, q_set)
        md = chunks[cidx].metadata or {}
        if year is not None and md.get("fiscal_year") == year:
            s += 0.6
        if md.get("content_type") == "table" and numeric_question:
            s *= 1.08
        if s > chunk_score.get(cidx, 0.0):
            chunk_score[cidx] = s

    if not chunk_score:
        # No lexical overlap at all: fall back to the documents closest in year, still non-empty.
        fallback = sorted(pool, key=lambda i: abs((chunks[i].metadata or {}).get("fiscal_year", 0) - (year or 2025)))
        return [chunks[i] for i in fallback[:MAX_RETRIEVED]]

    ranked = sorted(chunk_score, key=lambda i: chunk_score[i], reverse=True)
    selected: list[int] = []

    if len(known) >= 2:
        per = max(1, min(2, MAX_RETRIEVED // len(known)))
        for company in known:
            key = _key(company)
            sub = [i for i in ranked if _key((chunks[i].metadata or {}).get("company", "")) == key]
            selected.extend(_select(sub, chunk_score, per, max_per_doc=2, max_per_block=1, chunks=chunks))
        selected = list(dict.fromkeys(selected))

    if len(selected) < MAX_RETRIEVED:
        rest = [i for i in ranked if i not in selected]
        selected.extend(_select(rest, chunk_score, MAX_RETRIEVED - len(selected),
                                max_per_doc=MAX_RETRIEVED if len(known) < 2 else 2,
                                max_per_block=2 if len(known) < 2 else 1,
                                chunks=chunks))
    selected = list(dict.fromkeys(selected))[:MAX_RETRIEVED]

    if not selected:
        return []

    result = [chunks[i] for i in selected]
    # Task 3: for an undisclosed figure (lobbying expenses, churn rate, ...) no passage mentions
    # the distinctive word of the question, so the library cannot answer it.
    required = _content_terms(question, companies)
    if required:
        seen = set()
        for chunk in result:
            seen.update(_tokenize(chunk.page_content))
        if any(term not in seen for term in required):
            return []
    return result



# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()

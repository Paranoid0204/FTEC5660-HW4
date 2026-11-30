"""A deterministic extractive reader used only to evaluate the pipeline locally.

It stands in for the fixed DeepSeek generator when no API key is available: it reads the same
retrieved chunks and returns one number, one name or NOT_FOUND. It is not part of hw4.py and is
never imported by it.
"""
from __future__ import annotations

import re

import hw4


def _num(value: str) -> float | None:
    value = value.replace(",", "").replace("USD", "").strip()
    neg = value.startswith("(") and value.endswith(")")
    value = value.strip("()").rstrip("%")
    try:
        number = float(value)
    except ValueError:
        return None
    return -number if neg else number


def _year_of(header: str) -> int | None:
    m = re.search(r"(20\d{2})", header)
    return int(m.group(1)) if m else None


def _rows(chunk):
    for line in chunk.page_content.splitlines():
        if "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        label, values = parts[0], {}
        for p in parts[1:]:
            if ":" not in p:
                continue
            header, value = p.split(":", 1)
            year = _year_of(header)
            if year is not None:
                values[year] = value.strip()
        if values:
            yield label, values


def _metric(question: str) -> str:
    q = question.casefold()
    for phrase in ("cash and cash equivalents", "net accounts receivable", "accounts receivable",
                   "total assets", "total equity", "inventories", "long-term borrowing",
                   "short-term borrowing", "net income", "operating income", "gross profit",
                   "net cash from operating activities", "total employees", "employees"):
        if phrase in q:
            return phrase
    if "share repurchase" in q:
        return "share repurchase"
    if "revenue growth" in q:
        return "revenue growth"
    if "target price" in q:
        return "target price"
    if "rating" in q:
        return "rating"
    if "audit" in q:
        return "auditor"
    if "city" in q or "headquarter" in q:
        return "city"
    if "revenue" in q:
        return "revenue"
    return ""


def _segments(question: str) -> list[str]:
    """Capitalised non-company words that may be a segment or region row label."""
    out = []
    for span in re.findall(r"[A-Z][A-Za-z&.\-]*(?:\s+(?:of|and|&|,)?\s*[A-Z][A-Za-z&.\-]*)*", question):
        low = span.casefold()
        if low in {"what", "which", "who", "how", "in", "on", "at", "the"}:
            continue
        out.append(span.strip())
    return out


def _value_for(question, chunks, companies, year, metric):
    """All (value, source, doc_year, company, label) rows for a metric in the retrieved tables."""
    candidates = []
    q_low = question.casefold()
    for chunk in chunks:
        md = chunk.metadata
        for label, values in _rows(chunk):
            low = label.casefold()
            if metric == "total employees" or metric == "employees":
                ok = "total employees" in low
            elif metric in ("cash and cash equivalents", "total assets", "total equity", "inventories",
                            "net income", "operating income", "gross profit",
                            "net cash from operating activities"):
                ok = metric in low
            elif metric == "accounts receivable" or metric == "net accounts receivable":
                ok = "accounts receivable" in low
            elif metric in ("long-term borrowing", "short-term borrowing"):
                ok = metric in low
            elif metric == "revenue":
                ok = low in ("revenue", "total revenue") or (len(low) > 3 and low in q_low)
            else:
                ok = bool(metric) and metric in low
            if not ok:
                continue
            if year is not None and year not in values:
                continue
            value = values.get(year) if year is not None else next(iter(values.values()))
            number = _num(value)
            if number is None:
                continue
            candidates.append((number, md.get("source"), md.get("fiscal_year"), md.get("company"), label))
    if not candidates:
        return []
    if metric == "revenue":
        named = [c for c in candidates if c[4].casefold() not in ("revenue", "total revenue")
                 and len(c[4]) > 3 and c[4].casefold() in q_low]
        if named:
            candidates = named
    if year is not None:
        exact = [c for c in candidates if c[2] == year]
        if exact:
            candidates = exact
    return candidates


def answer(question: str, chunks) -> str:
    if not chunks:
        return "NOT_FOUND"
    q = question.casefold()
    parsed = hw4.parse_query(question)
    companies = parsed.get("companies") or []
    year = parsed.get("fiscal_year")
    metric = _metric(question)
    context = "\n".join(c.page_content for c in chunks)
    low_context = context.casefold()

    if "which company" in q and len(companies) >= 2:
        if metric in ("revenue growth", "rating", "target price", "auditor", "city"):
            return "NOT_FOUND"
        rows = _value_for(question, chunks, companies, year, metric)
        if not rows:
            return "NOT_FOUND"
        by_company = {}
        for number, source, doc_year, company, label in rows:
            key = hw4.company_key(company)
            if key not in by_company or (doc_year == year):
                by_company[key] = (number, company)
        if len(by_company) < 2:
            return "NOT_FOUND"
        winner = max(by_company.values(), key=lambda x: x[0])
        return str(winner[1]).split(" Ltd")[0].split(" Inc")[0].split(" Corp")[0].split(" plc")[0].strip()

    if metric == "rating":
        m = re.search(r"rating:\s*(BUY|HOLD|REDUCE)", context, re.I)
        return m.group(1).upper() if m else "NOT_FOUND"
    if metric == "target price":
        m = re.search(r"target price[:\s]+USD\s*([\d,.]+)", context, re.I)
        return m.group(1).replace(",", "") if m else "NOT_FOUND"
    if metric == "share repurchase":
        m = re.search(r"share repurchase programme of up to USD\s*([\d,.]+)\s*million", context, re.I)
        return m.group(1).replace(",", "") if m else "NOT_FOUND"
    if metric == "revenue growth":
        for m in re.finditer(r"fiscal (20\d{2})[^.]*?revenue growth of approximately ([\d.]+)%", context, re.I):
            if year is None or int(m.group(1)) == year:
                return m.group(2)
        return "NOT_FOUND"
    if metric == "auditor":
        m = re.search(r"([A-Z][A-Za-z&.'\- ]*LLP)\s+audited", context)
        return m.group(1).strip() if m else "NOT_FOUND"
    if metric == "city":
        m = re.search(r"headquarters:\s*([A-Za-z .\-]+)", context, re.I)
        return m.group(1).strip() if m else "NOT_FOUND"

    # people: executive table rows "Name | Title: Chief Financial Officer | In role since: ..."
    if "who" in q:
        role = "chief financial officer" if "financial" in q else (
            "chief executive officer" if "executive" in q else "")
        if role:
            best = None
            for chunk in chunks:
                md = chunk.metadata
                for line in chunk.page_content.splitlines():
                    if "|" not in line or role not in line.casefold():
                        continue
                    name = line.split("|")[0].strip()
                    if not name or " " not in name:
                        continue
                    score = 2 if (year is not None and md.get("fiscal_year") == year) else 1
                    if best is None or score > best[0]:
                        best = (score, name)
            if best:
                return best[1]
        return "NOT_FOUND"

    rows = _value_for(question, chunks, companies, year, metric)
    if not rows:
        return "NOT_FOUND"
    rows.sort(key=lambda x: (0 if x[2] == year else 1))
    return f"{rows[0][0]:g}"

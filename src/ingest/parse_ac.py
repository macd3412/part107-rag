"""Parse the AC 107-2A advisory-circular PDF into heading-prefixed chunks."""

import json
import re

from pypdf import PdfReader

from src import config

PDF_PATH = config.RAW_DIR / "ac_107_2a.pdf"
AC_URL = "https://www.faa.gov/regulations_policies/advisory_circulars/index.cfm/go/document.information/documentID/1038977"
CROSS_REF_RE = re.compile(r"(?:§+\s*\d+\.\d+[a-z0-9()]*|part\s+\d+)", re.IGNORECASE)
HEADER_RE = re.compile(
    r"\b\d{1,2}/\d{1,2}/\d{2,4}\s+AC\s+107-2A\s+(?:\d+-\d+|Appendix\s+[A-Z]-\d+|[ivx]+)\b",
    re.IGNORECASE,
)
CHAPTER_RE = re.compile(r"^(CHAPTER\s+\d+\.?\s+[A-Z0-9 ,/&\-–—()]+)$")
SECTION_RE = re.compile(r"^(\d+\.\d+(?:\.\d+)?)\s+([A-Z][^.\n]{3,85}\.)(?:\s|$)")

MAX_CHARS = 1500
OVERLAP = 200


def clean_page_text(raw: str) -> str:
    """Collapse runs of whitespace in extracted PDF text to single spaces."""
    return re.sub(r"\s+", " ", raw).strip()


def extract_page_with_headings(
    raw: str, chapter: str, section: str
) -> tuple[str, str, str]:
    """Strip running PDF headers and update active Chapter/Section headings."""
    cleaned_lines: list[str] = []
    for line in raw.splitlines():
        line = HEADER_RE.sub("", line).strip()
        if not line:
            continue
        chap_m = CHAPTER_RE.match(line)
        if chap_m:
            chapter = chap_m.group(1).strip()
            section = ""
        else:
            sec_m = SECTION_RE.match(line)
            if sec_m:
                section = f"{sec_m.group(1)} {sec_m.group(2)}".strip()
        cleaned_lines.append(line)
    return clean_page_text(" ".join(cleaned_lines)), chapter, section


def split_with_overlap(text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP) -> list[str]:
    """Split ``text`` into windows of ``max_chars`` that overlap by ``overlap``."""
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = start + max_chars
        parts.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return parts


def main() -> None:
    reader = PdfReader(PDF_PATH)
    ac_chunks: list[dict] = []
    chapter = ""
    section = ""

    for page_num, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        if len(raw.strip()) < 120 or raw.count(".....") >= 3:
            continue

        text, chapter, section = extract_page_with_headings(raw, chapter, section)
        if len(text) < 120:
            continue

        trail = " > ".join(p for p in (chapter, section) if p)
        if trail:
            breadcrumb = f"[FAA AC 107-2A | {trail} | Page {page_num}]"
        else:
            breadcrumb = f"[FAA AC 107-2A — Small UAS Advisory Circular | Page {page_num}]"

        for idx, part in enumerate(split_with_overlap(text), start=1):
            full_text = f"{breadcrumb}\n{part}"
            refs = sorted(set(CROSS_REF_RE.findall(part)))
            ac_chunks.append({
                "chunk_id": f"ac107_2a_p{page_num}_{idx}",
                "source_type": "advisory_circular",
                "citation": f"FAA AC 107-2A, p. {page_num}",
                "part": "AC 107-2A",
                "subpart": chapter or "Advisory Circular",
                "section_number": f"p.{page_num}",
                "section_title": section or f"AC 107-2A Page {page_num}",
                "cross_references": refs,
                "url": AC_URL,
                "text": full_text,
            })

    existing = [
        json.loads(line)
        for line in config.CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cfr_only = [c for c in existing if c.get("source_type") != "advisory_circular"]
    combined = cfr_only + ac_chunks

    with config.CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for chunk in combined:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Added {len(ac_chunks)} AC 107-2A chunks (total in chunks.jsonl: {len(combined)})")


if __name__ == "__main__":
    main()

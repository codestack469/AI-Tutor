"""Sentence-aware chunking with overlap. Keeps page + section metadata."""

import re

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
HEAD = re.compile(r"^(\d{1,2}\.\d(?:\.\d)?)\s+([A-Za-z].{2,80})$")


def _words(s: str) -> int:
    return len(s.split())


def chunk_pages(pages: list[dict], target_words: int = 140, overlap_words: int = 30) -> list[dict]:
    chunks: list[dict] = []
    section = "Introduction"
    buf: list[tuple[str, int]] = []
    has_new = False

    def flush() -> None:
        nonlocal buf, has_new
        if not buf or not has_new:
            return
        text = " ".join(s for s, _ in buf).strip()
        if _words(text) >= 15:
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "text": text,
                    "pages": sorted({pg for _, pg in buf}),
                    "section": section,
                }
            )
        # overlap: carry the tail sentences forward
        tail: list[tuple[str, int]] = []
        n = 0
        for item in reversed(buf):
            n += _words(item[0])
            tail.insert(0, item)
            if n >= overlap_words:
                break
        buf = tail
        has_new = False

    for p in pages:
        # join hard-wrapped lines into paragraphs, but keep headings on their own
        lines = p["text"].split("\n")
        para: list[str] = []
        units: list[str | tuple[str, str]] = []
        for ln in lines:
            if HEAD.match(ln):
                if para:
                    units.append(" ".join(para))
                    para = []
                units.append(("H", ln))
            else:
                para.append(ln)
        if para:
            units.append(" ".join(para))

        for u in units:
            if isinstance(u, tuple):
                flush()
                buf = []
                has_new = False
                section = u[1]
                continue
            for s in SENT.split(u):
                s = s.strip()
                if not s:
                    continue
                # very long 'sentences' (bullet lists, formulas) -> hard split by words
                if _words(s) > target_words:
                    w = s.split()
                    parts = [
                        " ".join(w[i : i + target_words]) for i in range(0, len(w), target_words)
                    ]
                else:
                    parts = [s]
                for part in parts:
                    buf.append((part, p["page"]))
                    has_new = True
                    if _words(" ".join(x for x, _ in buf)) >= target_words:
                        flush()

    flush()
    return chunks

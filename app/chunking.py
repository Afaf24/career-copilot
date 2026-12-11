import re

MIN_CHARS = 80


def fixed_chunks(text, size, overlap):
    """Strategy A: fixed-size character windows with overlap."""
    chunks = []
    step = max(size - overlap, 1)
    for start in range(0, len(text), step):
        piece = text[start:start + size].strip()
        if len(piece) >= MIN_CHARS:
            chunks.append(piece)
        if start + size >= len(text):
            break
    return chunks


SPLITTERS = [
    lambda t: re.split(r"\n\s*\n", t),
    lambda t: t.split("\n"),
    lambda t: re.split(r"(?<=[.!?])\s+", t),
    lambda t: t.split(" "),
]


def _pieces(text, max_chars, level=0):
    if len(text) <= max_chars:
        return [text]
    if level >= len(SPLITTERS):
        return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]
    out = []
    for part in SPLITTERS[level](text):
        part = part.strip()
        if not part:
            continue
        if len(part) > max_chars:
            out.extend(_pieces(part, max_chars, level + 1))
        else:
            out.append(part)
    return out


def recursive_chunks(text, size, overlap):
    """Strategy B: split on paragraphs, then lines, then sentences, then words;
    merge the pieces back up to the size limit, with a word-aligned overlap."""
    chunks = []
    current = ""
    for piece in _pieces(text, size):
        if current and len(current) + 1 + len(piece) > size:
            chunks.append(current)
            current = piece
        else:
            current = (current + " " + piece) if current else piece
    if current:
        chunks.append(current)

    result = []
    for i, chunk in enumerate(chunks):
        if i > 0 and overlap > 0:
            tail = chunks[i - 1][-overlap:]
            if " " in tail:
                tail = tail.split(" ", 1)[1]
            chunk = tail + " " + chunk
        if len(chunk) >= MIN_CHARS:
            result.append(chunk)
    return result


def build_chunks(docs, strategy, size, overlap):
    func = fixed_chunks if strategy == "fixed" else recursive_chunks
    out = []
    for doc in docs:
        for page in doc["pages"]:
            for n, text in enumerate(func(page["text"], size, overlap)):
                out.append({
                    "text": text,
                    "source": doc["source"],
                    "title": doc["title"],
                    "page": page["page"],
                    "chunk_in_page": n,
                    "strategy": strategy,
                })
    for i, chunk in enumerate(out):
        chunk["id"] = i
    return out

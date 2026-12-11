import re

from pypdf import PdfReader

from app.config import DOCS_DIR, WEF_MAX_PAGES


def clean_text(text):
    text = text.replace("\r", "\n")
    text = re.sub(r"-\n(?=[a-z])", "", text)
    lines = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            lines.append("")
            continue
        if re.match(r"^https?://\S+$", s):
            continue
        if re.match(r"^\d+/\d+$", s):
            continue
        if re.match(r"^\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}", s):
            continue
        lines.append(s)
    text = "\n".join(lines)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_documents():
    docs = []
    for pdf in sorted(DOCS_DIR.glob("*.pdf")):
        reader = PdfReader(str(pdf))
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if len(text) >= 200:
                pages.append({"page": number, "text": text})
        if pdf.name.lower().startswith("wef") and len(pages) > WEF_MAX_PAGES:
            pages.sort(
                key=lambda p: p["text"].lower().count("skill") / (len(p["text"]) / 1000.0),
                reverse=True,
            )
            pages = sorted(pages[:WEF_MAX_PAGES], key=lambda p: p["page"])
        title = pdf.stem.split(" _ ")[0].replace("_", " ").strip()
        docs.append({"source": pdf.name, "title": title, "pages": pages})
    return docs

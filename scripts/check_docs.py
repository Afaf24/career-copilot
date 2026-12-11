from pathlib import Path
from pypdf import PdfReader

docs = Path("data/docs")
total_pages = 0
total_chars = 0

for pdf in sorted(docs.glob("*.pdf")):
    reader = PdfReader(str(pdf))
    pages = len(reader.pages)
    chars = sum(len(p.extract_text() or "") for p in reader.pages)
    total_pages += pages
    total_chars += chars
    print(f"{pages:>4} pages | {chars:>8} chars | {pdf.name}")

print("-" * 60)
print(f"TOTAL: {total_pages} pages, {total_chars} chars")

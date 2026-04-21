from dataclasses import dataclass
from typing import List, Dict
from pypdf import PdfReader

@dataclass
class PageText:
    text: str
    page: int

def extract_pdf_text(path: str) -> List[PageText]:
    reader = PdfReader(path)
    pages: List[PageText] = []
    for i, p in enumerate(reader.pages):
        t = p.extract_text() or ""
        t = t.replace("\x00", " ").strip()
        pages.append(PageText(text=t, page=i+1))  # 1-index pages
    return pages

def is_scanned(pages: List[PageText]) -> bool:
    # heuristic: if most pages are empty / very short
    non_empty = sum(1 for pg in pages if len(pg.text) > 50)
    return non_empty < max(1, len(pages)//4)
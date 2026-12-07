from typing import Optional
import os


def load_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_pdf(path: str) -> str:
    try:
        from pypdf import PdfReader
        reader = PdfReader(path)
        text = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text.append(t)
        return "\n".join(text)
    except Exception as e:
        raise RuntimeError(f"Could not read PDF: {e}") from e


def load_docx(path: str) -> str:
    try:
        from docx import Document
        doc = Document(path)
        return "\n".join([p.text for p in doc.paragraphs if p.text])
    except Exception as e:
        raise RuntimeError(f"Could not read DOCX: {e}") from e


def load_document(path: str) -> str:
    """Load document. Raises on failure so callers can handle cleanly."""
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return load_pdf(path)
    elif ext in [".docx", ".doc"]:
        return load_docx(path)
    else:
        return load_text_file(path)

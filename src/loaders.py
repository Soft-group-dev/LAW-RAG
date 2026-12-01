"""loaders.py

Specialized Legal Document Loader & Parser for `kons.pdf`
(O'zbekiston Respublikasi Konstitutsiyasi — Muqaddima, 6 Bo'lim, 27 Bob, 155 Modda).
Also supports general PDF, TXT, and Markdown files in `data/`.
"""

import re
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass, field
from pypdf import PdfReader


@dataclass
class Document:
    page_content: str
    metadata: dict = field(default_factory=dict)


def _normalize_uzbek_apostrophes(text: str) -> str:
    """Standardize Uzbek apostrophes for consistent display and search while keeping original readability."""
    # Replace multiple spaces with single space on each line
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def extract_clean_pdf_pages(pdf_path: Path) -> List[tuple[int, str]]:
    """Extract text page-by-page from PDF while removing pypdf mid-word justification spaces."""
    reader = PdfReader(str(pdf_path))
    pages_out: List[tuple[int, str]] = []

    for page_idx, page in enumerate(reader.pages, 1):
        out: List[str] = []
        prev_y: Optional[float] = None

        def vis(t, cm, tm, fd, fs):
            nonlocal prev_y
            if not t:
                return
            if t == "\n":
                out.append("\n")
                return
            y = round(float(tm[5]), 1)
            if prev_y is not None and abs(y - prev_y) < 2.0 and out and out[-1] != "\n":
                prev = out[-1]
                # Remove artificial space injected inside a justified word on the same line
                if (
                    not prev.endswith(" ")
                    and t.startswith(" ")
                    and len(t) > 1
                    and (t[1].islower() or t[1] in "‘’'-")
                ):
                    t = t[1:]
                # Also remove space before hyphen inside compound words like "qadr -qimmati" -> "qadr-qimmati"
                elif prev.endswith(" ") and t.startswith("-") and len(t) > 1 and t[1].islower():
                    out[-1] = prev[:-1]
            prev_y = y
            out.append(t)

        page.extract_text(visitor_text=vis)
        raw_page_text = "".join(out)
        # Clean hyphen spaces like "qadr -qimmati" or "biron -bir" (keep em-dash " — ")
        raw_page_text = re.sub(r"([A-Za-z‘’']+)\s+-\s*([a-z‘’']+)", r"\1-\2", raw_page_text)
        pages_out.append((page_idx, raw_page_text))

    return pages_out


def parse_constitution_pdf(pdf_path: Path) -> List[Document]:
    """Parse O'zbekiston Respublikasi Konstitutsiyasi (kons.pdf) into Muqaddima + 155 Modda documents."""
    pages = extract_clean_pdf_pages(pdf_path)

    # Combine pages with page markers so we can track exact page numbers for every line
    annotated_lines: List[tuple[int, str]] = []
    for page_num, page_text in pages:
        for line in page_text.splitlines():
            clean_line = re.sub(r"[ \t]+", " ", line).strip()
            if clean_line:
                annotated_lines.append((page_num, clean_line))

    bolim_re = re.compile(
        r"^(BIRINCHI|IKKINCHI|UCHINCHI|TO[‘’']RTINCHI|BESHINCHI|OLTINCHI)\s+BO[‘’']LIM\.?\s*(.*)$",
        re.IGNORECASE,
    )
    bob_re = re.compile(r"^([IVXLCDM]+)\s+bob\.?\s*(.*)$", re.IGNORECASE)
    modda_re = re.compile(r"^(\d+)\s*-\s*modda\.?\s*(.*)$", re.IGNORECASE)

    docs: List[Document] = []
    current_bolim = "KIRISH"
    current_bob = "Muqaddima"
    current_modda = "Muqaddima"
    current_modda_num = 0
    current_page = 1
    current_lines: List[str] = []
    pending_bolim_title = False
    pending_bob_title = False

    def flush_current():
        if not current_lines:
            return
        body = " ".join(current_lines).strip()
        if not body:
            return
        header = (
            f"O‘zbekiston Respublikasi Konstitutsiyasi | {current_bolim} | {current_bob} | {current_modda}\n"
            f"{body}"
        )
        docs.append(
            Document(
                page_content=header,
                metadata={
                    "source": pdf_path.name,
                    "page": current_page,
                    "bolim": current_bolim,
                    "bob": current_bob,
                    "modda": current_modda,
                    "modda_num": current_modda_num,
                    "chunk": current_modda_num,
                    "raw_body": body,
                },
            )
        )

    for page_num, line in annotated_lines:
        # Skip standalone page numbers if any
        if line.isdigit() and int(line) <= 50:
            continue

        m_bolim = bolim_re.match(line)
        if m_bolim:
            flush_current()
            current_lines = []
            bolim_prefix = f"{m_bolim.group(1).upper()} BO‘LIM"
            rest = m_bolim.group(2).strip()
            if rest:
                current_bolim = f"{bolim_prefix}. {rest}"
                pending_bolim_title = False
            else:
                current_bolim = bolim_prefix
                pending_bolim_title = True
            current_bob = "Bo‘lim normalari"
            continue

        if pending_bolim_title and not bob_re.match(line) and not modda_re.match(line):
            current_bolim = f"{current_bolim}. {line}"
            pending_bolim_title = False
            continue

        m_bob = bob_re.match(line)
        if m_bob:
            flush_current()
            current_lines = []
            bob_prefix = f"{m_bob.group(1).upper()} bob"
            rest = m_bob.group(2).strip()
            if rest:
                current_bob = f"{bob_prefix}. {rest}"
                pending_bob_title = False
            else:
                current_bob = bob_prefix
                pending_bob_title = True
            continue

        if pending_bob_title and not modda_re.match(line):
            current_bob = f"{current_bob}. {line}"
            pending_bob_title = False
            continue

        m_modda = modda_re.match(line)
        if m_modda:
            flush_current()
            current_modda_num = int(m_modda.group(1))
            current_modda = f"{current_modda_num}-modda"
            current_page = page_num
            current_lines = []
            rest = m_modda.group(2).strip()
            if rest:
                current_lines.append(rest)
            continue

        current_lines.append(line)

    flush_current()
    return docs


def load_documents_from_folder(folder_path: str) -> List[Document]:
    """Load all documents from `data/`, prioritizing structured legal parsing for `kons.pdf`."""
    folder = Path(folder_path)
    docs: List[Document] = []

    for file_path in sorted(folder.rglob("*.*")):
        if any(part.startswith(".") for part in file_path.parts):
            continue
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            if file_path.name.lower() == "kons.pdf":
                docs.extend(parse_constitution_pdf(file_path))
            else:
                pages = extract_clean_pdf_pages(file_path)
                for page_num, text in pages:
                    if text.strip():
                        docs.append(
                            Document(
                                page_content=text.strip(),
                                metadata={
                                    "source": file_path.name,
                                    "page": page_num,
                                    "modda": f"Sahifa {page_num}",
                                    "modda_num": page_num,
                                    "chunk": page_num,
                                },
                            )
                        )
        elif ext in {".txt", ".md"}:
            text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": file_path.name, "page": 1, "chunk": 1},
                    )
                )
    return docs

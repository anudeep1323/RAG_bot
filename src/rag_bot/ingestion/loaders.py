"""
Document loaders — one class per file type.

Each loader:
  1. Takes a file path
  2. Extracts content with the right tool
  3. Returns a list of ExtractedElement with content type labels

The DocumentIngester (engine.py) routes files to the right loader.
"""

import csv
from pathlib import Path
from typing import Optional

import fitz
import pymupdf  # PyMuPDF
import pandas as pd
from PIL import Image

from rag_bot.config import IngestionConfig
from rag_bot.ingestion.vision import VisionDescriber
from rag_bot.logger import get_logger
from rag_bot.types import ContentType, ExtractedElement

logger = get_logger(__name__)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _table_to_markdown(table_data: list[list]) -> str | None:
    """Convert a 2D list to a markdown table string."""
    if not table_data or len(table_data) < 2:
        return None

    cleaned = [
        [str(cell).strip() if cell else "" for cell in row]
        for row in table_data
    ]
    header = cleaned[0]
    sep = ["-" * max(len(h), 3) for h in header]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in cleaned[1:]:
        while len(row) < len(header):
            row.append("")
        lines.append("| " + " | ".join(row[: len(header)]) + " |")
    return "\n".join(lines)


def _base_meta(file_path: str, file_type: str) -> dict:
    """Standard metadata every element gets."""
    return {
        "source": file_path,
        "filename": Path(file_path).name,
        "file_type": file_type,
    }


# ═══════════════════════════════════════════════════════════════════════════
# PDF LOADER
# ═══════════════════════════════════════════════════════════════════════════

class PDFLoader:
    """
    Extracts typed elements from PDFs.

    Per-page analysis: detects text, tables, images, and scanned content.
    Each element type gets its own ExtractedElement with the right ContentType
    so the chunking engine knows how to handle it.
    """

    def __init__(self, config: IngestionConfig, vision: VisionDescriber):
        self.config = config
        self.vision = vision

    def load(self, file_path: str) -> list[ExtractedElement]:
        elements = []
        doc = pymupdf.open(file_path)
        total = len(doc)
        meta = _base_meta(file_path, "pdf")

        logger.info(f"PDF: {meta['filename']} ({total} pages)")

        for page_num in range(total):
            page = doc[page_num]
            page_meta = {**meta, "page_number": page_num + 1, "total_pages": total}
            elements.extend(self._extract_page(page, page_meta))

        doc.close()
        logger.info(f"PDF: {len(elements)} elements from {meta['filename']}")
        return elements

    def _extract_page(self, page, meta: dict) -> list[ExtractedElement]:
        results = []

        # ── Tables ──────────────────────────────────────────────────
        for i, table in enumerate(page.find_tables()):
            md = _table_to_markdown(table.extract())
            if md:
                results.append(ExtractedElement(
                    content=md,
                    content_type=ContentType.TABLE,
                    metadata={**meta, "content_type": "table", "table_index": i + 1},
                ))

        # ── Images → GPT-4o vision ─────────────────────────────────
        text = page.get_text("text").strip()
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            try:
                base_img = page.parent.extract_image(xref)
                if base_img and len(base_img["image"]) > self.config.min_image_bytes:
                    desc = self.vision.describe(base_img["image"], context=text[:200])
                    if desc:
                        results.append(ExtractedElement(
                            content=f"[Figure, page {meta['page_number']}]: {desc}",
                            content_type=ContentType.IMAGE_DESCRIPTION,
                            metadata={**meta, "content_type": "image_description"},
                        ))
            except Exception as e:
                logger.debug(f"Image extraction failed (xref {xref}): {e}")

        # ── Text ────────────────────────────────────────────────────
        if len(text) < self.config.ocr_min_text_length:
            # Likely scanned — try OCR
            if self.config.ocr_enabled:
                ocr_text = self._ocr_page(page)
                if ocr_text:
                    results.append(ExtractedElement(
                        content=ocr_text,
                        content_type=ContentType.SCANNED_TEXT,
                        metadata={**meta, "content_type": "scanned_text"},
                    ))
        elif text:
            has_headings = self._detect_headings(page)
            ctype = ContentType.STRUCTURED_TEXT if has_headings else ContentType.TEXT
            results.append(ExtractedElement(
                content=text,
                content_type=ctype,
                metadata={**meta, "content_type": ctype.value, "has_headings": has_headings},
            ))

        return results

    def _detect_headings(self, page) -> bool:
        """Check if page has heading-sized text (font significantly larger than body)."""
        sizes = []
        for block in page.get_text("dict").get("blocks", []):
            if block.get("type") == 0:
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        if span.get("text", "").strip():
                            sizes.append(span["size"])

        if len(sizes) < 5:
            return False

        sorted_s = sorted(sizes)
        median = sorted_s[len(sorted_s) // 2]
        return sorted_s[-1] > median * self.config.heading_size_ratio

    def _ocr_page(self, page) -> str | None:
        try:
            import pytesseract
            mat = pymupdf.Matrix(2, 2)  # 144 DPI
            pix = page.get_pixmap(matrix=mat)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text = pytesseract.image_to_string(img).strip()
            return text or None
        except Exception as e:
            logger.warning(f"OCR failed: {e}")
            return None


# ═══════════════════════════════════════════════════════════════════════════
# DOCX LOADER
# ═══════════════════════════════════════════════════════════════════════════

class DocxLoader:
    """Extracts text (with heading hierarchy as markdown) + tables from DOCX."""

    def load(self, file_path: str) -> list[ExtractedElement]:
        from docx import Document as DocxDocument

        elements = []
        doc = DocxDocument(file_path)
        meta = _base_meta(file_path, "docx")
        md_parts = []

        for element in doc.element.body:
            # ── Paragraphs ──────────────────────────────────────────
            if element.tag.endswith("}p"):
                para = next((p for p in doc.paragraphs if p._element is element), None)
                if not para or not para.text.strip():
                    continue

                if para.style and para.style.name.startswith("Heading"):
                    try:
                        level = int(para.style.name.split()[-1])
                    except ValueError:
                        level = 1
                    md_parts.append(f"\n{'#' * level} {para.text.strip()}\n")
                else:
                    md_parts.append(para.text.strip())

            # ── Tables ──────────────────────────────────────────────
            elif element.tag.endswith("}tbl"):
                for table in doc.tables:
                    if table._element is element:
                        rows = [[c.text.strip() for c in r.cells] for r in table.rows]
                        md = _table_to_markdown(rows)
                        if md:
                            elements.append(ExtractedElement(
                                content=md,
                                content_type=ContentType.TABLE,
                                metadata={**meta, "content_type": "table"},
                            ))
                        break

        # Combine text into one structured element
        full_text = "\n\n".join(md_parts).strip()
        if full_text:
            has_headings = any(l.startswith("#") for l in full_text.split("\n") if l.strip())
            ctype = ContentType.STRUCTURED_TEXT if has_headings else ContentType.TEXT
            elements.insert(0, ExtractedElement(
                content=full_text,
                content_type=ctype,
                metadata={**meta, "content_type": ctype.value, "has_headings": has_headings},
            ))

        logger.info(f"DOCX: {len(elements)} elements from {meta['filename']}")
        return elements


# ═══════════════════════════════════════════════════════════════════════════
# PPTX LOADER
# ═══════════════════════════════════════════════════════════════════════════

class PPTXLoader:
    """One element per slide: title + body + speaker notes + image descriptions."""

    def __init__(self, config: IngestionConfig, vision: VisionDescriber):
        self.config = config
        self.vision = vision

    def load(self, file_path: str) -> list[ExtractedElement]:
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE

        elements = []
        prs = Presentation(file_path)
        total = len(prs.slides)
        meta = _base_meta(file_path, "pptx")

        for num, slide in enumerate(prs.slides, 1):
            parts = []

            # Title
            if slide.shapes.title:
                parts.append(f"# {slide.shapes.title.text.strip()}")

            # Body text
            for shape in slide.shapes:
                if shape.has_text_frame and shape != slide.shapes.title:
                    t = shape.text_frame.text.strip()
                    if t:
                        parts.append(t)

            # Speaker notes
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    parts.append(f"[Speaker notes]: {notes}")

            # Images → vision
            for shape in slide.shapes:
                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    try:
                        blob = shape.image.blob
                        if len(blob) > self.config.min_image_bytes:
                            desc = self.vision.describe(blob, " ".join(parts[:2]))
                            if desc:
                                parts.append(f"[Visual content]: {desc}")
                    except Exception as e:
                        logger.debug(f"Slide {num} image failed: {e}")

            content = "\n\n".join(parts).strip()
            if content:
                title = slide.shapes.title.text.strip() if slide.shapes.title else ""
                elements.append(ExtractedElement(
                    content=content,
                    content_type=ContentType.SLIDE,
                    metadata={
                        **meta,
                        "content_type": "slide",
                        "slide_number": num,
                        "total_slides": total,
                        "slide_title": title,
                    },
                ))

        logger.info(f"PPTX: {len(elements)} slides from {meta['filename']}")
        return elements


# ═══════════════════════════════════════════════════════════════════════════
# TABULAR LOADER (CSV, TSV, XLSX)
# ═══════════════════════════════════════════════════════════════════════════

class TabularLoader:
    """Loads tabular data → markdown tables + summary document."""

    def __init__(self, config: IngestionConfig):
        self.config = config

    def load(self, file_path: str) -> list[ExtractedElement]:
        elements = []
        ext = Path(file_path).suffix.lower()
        meta = _base_meta(file_path, ext.lstrip("."))

        # Read into DataFrame
        if ext in (".csv", ".tsv"):
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                sample = f.read(4096)
            try:
                delim = csv.Sniffer().sniff(sample).delimiter
            except csv.Error:
                delim = "," if ext == ".csv" else "\t"
            df = pd.read_csv(file_path, delimiter=delim)
        else:
            df = pd.read_excel(file_path, engine="openpyxl")

        if df.empty:
            return []

        logger.info(f"Tabular: {meta['filename']} ({len(df)} rows × {len(df.columns)} cols)")

        # Summary doc
        elements.append(ExtractedElement(
            content=self._summarize(df, file_path),
            content_type=ContentType.TABLE,
            metadata={**meta, "content_type": "table_summary", "total_rows": len(df)},
        ))

        # Row-group chunks
        max_whole = self.config.table_max_rows_whole
        chunk_sz = self.config.table_rows_per_chunk
        overlap = self.config.table_overlap_rows

        if len(df) <= max_whole:
            elements.append(ExtractedElement(
                content=df.to_markdown(index=False),
                content_type=ContentType.TABLE,
                metadata={**meta, "content_type": "table", "row_range": f"1-{len(df)}"},
            ))
        else:
            start = 0
            while start < len(df):
                end = min(start + chunk_sz, len(df))
                elements.append(ExtractedElement(
                    content=df.iloc[start:end].to_markdown(index=False),
                    content_type=ContentType.TABLE,
                    metadata={**meta, "content_type": "table", "row_range": f"{start+1}-{end}"},
                ))
                start = end if end >= len(df) else end - overlap

        return elements

    def _summarize(self, df: pd.DataFrame, path: str) -> str:
        parts = [f"Dataset: {Path(path).name}", f"Rows: {len(df)}, Columns: {len(df.columns)}", "", "Columns:"]
        for col in df.columns:
            non_null = df[col].notna().sum()
            parts.append(f"  - {col} ({df[col].dtype}): {non_null}/{len(df)} non-null")
            if df[col].dtype in ("int64", "float64"):
                parts.append(f"    Range: {df[col].min()} to {df[col].max()}, Mean: {df[col].mean():.2f}")
            elif df[col].dtype == "object" and df[col].nunique() <= 10:
                vals = ", ".join(str(v) for v in df[col].unique()[:10])
                parts.append(f"    Values: {vals}")
        return "\n".join(parts)


# ═══════════════════════════════════════════════════════════════════════════
# TEXT / MARKDOWN LOADER
# ═══════════════════════════════════════════════════════════════════════════

class TextLoader:
    def load(self, file_path: str) -> list[ExtractedElement]:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
        except UnicodeDecodeError:
            with open(file_path, "r", encoding="latin-1") as f:
                content = f.read()

        if not content.strip():
            return []

        has_headings = any(l.startswith("#") for l in content.split("\n") if l.strip())
        ctype = ContentType.STRUCTURED_TEXT if has_headings else ContentType.TEXT

        return [ExtractedElement(
            content=content.strip(),
            content_type=ctype,
            metadata={**_base_meta(file_path, Path(file_path).suffix.lstrip(".")),
                      "content_type": ctype.value, "has_headings": has_headings},
        )]


# ═══════════════════════════════════════════════════════════════════════════
# IMAGE LOADER
# ═══════════════════════════════════════════════════════════════════════════

class ImageLoader:
    SUPPORTED = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}

    def __init__(self, config: IngestionConfig, vision: VisionDescriber):
        self.config = config
        self.vision = vision

    def load(self, file_path: str) -> list[ExtractedElement]:
        meta = _base_meta(file_path, "image")

        # Try GPT-4o vision first
        desc = self.vision.describe_file(file_path)
        if desc:
            return [ExtractedElement(
                content=f"[Image: {Path(file_path).name}]: {desc}",
                content_type=ContentType.IMAGE_DESCRIPTION,
                metadata={**meta, "content_type": "image_description"},
            )]

        # OCR fallback
        if self.config.ocr_enabled:
            try:
                import pytesseract
                text = pytesseract.image_to_string(Image.open(file_path)).strip()
                if text:
                    return [ExtractedElement(
                        content=text,
                        content_type=ContentType.SCANNED_TEXT,
                        metadata={**meta, "content_type": "scanned_text"},
                    )]
            except Exception as e:
                logger.warning(f"OCR failed for {file_path}: {e}")

        return []


# ═══════════════════════════════════════════════════════════════════════════
# CODE LOADER
# ═══════════════════════════════════════════════════════════════════════════

class CodeLoader:
    EXTENSIONS = {
        ".py": "python", ".js": "javascript", ".ts": "typescript",
        ".java": "java", ".go": "go", ".rb": "ruby", ".rs": "rust",
        ".c": "c", ".cpp": "cpp", ".h": "c", ".hpp": "cpp",
        ".html": "html", ".css": "css", ".sql": "sql",
        ".sh": "shell", ".bash": "shell",
        ".yaml": "yaml", ".yml": "yaml",
        ".json": "json", ".xml": "xml", ".r": "r",
    }

    def load(self, file_path: str) -> list[ExtractedElement]:
        ext = Path(file_path).suffix.lower()
        lang = self.EXTENSIONS.get(ext, "unknown")

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        if not content.strip():
            return []

        return [ExtractedElement(
            content=content,
            content_type=ContentType.CODE,
            metadata={**_base_meta(file_path, "code"), "language": lang, "content_type": "code"},
        )]

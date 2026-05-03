"""
Document Ingestion Engine — the unified entry point.

Routes any file to the right loader based on extension.
This is the only class external code needs to interact with.

Usage:
    from rag_bot.ingestion import DocumentIngester
    ingester = DocumentIngester()
    elements = ingester.ingest("report.pdf")
    elements = ingester.ingest_directory("./documents/")
"""

import os
from pathlib import Path

from rag_bot.config import IngestionConfig, get_config
from rag_bot.ingestion.loaders import (
    CodeLoader,
    DocxLoader,
    ImageLoader,
    PDFLoader,
    PPTXLoader,
    TabularLoader,
    TextLoader,
)
from rag_bot.ingestion.vision import VisionDescriber
from rag_bot.logger import get_logger
from rag_bot.types import ExtractedElement

logger = get_logger(__name__)


class DocumentIngester:
    """
    Unified document ingestion engine.

    Drop any supported file in → get typed ExtractedElements out.
    Each element is labeled with a ContentType that tells Element 2
    which chunking strategy to use.
    """

    def __init__(self, config: IngestionConfig | None = None):
        self.config = config or get_config().ingestion
        self.vision = VisionDescriber(self.config)

        # Initialize loaders
        self._pdf = PDFLoader(self.config, self.vision)
        self._docx = DocxLoader()
        self._pptx = PPTXLoader(self.config, self.vision)
        self._tabular = TabularLoader(self.config)
        self._text = TextLoader()
        self._image = ImageLoader(self.config, self.vision)
        self._code = CodeLoader()

        # Extension → loader routing table
        self._routes: dict[str, object] = {}
        self._register(".pdf", self._pdf)
        self._register(".docx", self._docx)
        self._register(".pptx", self._pptx)
        for ext in (".csv", ".tsv", ".xlsx"):
            self._register(ext, self._tabular)
        for ext in (".txt", ".md", ".log"):
            self._register(ext, self._text)
        for ext in ImageLoader.SUPPORTED:
            self._register(ext, self._image)
        for ext in CodeLoader.EXTENSIONS:
            self._register(ext, self._code)

    def _register(self, ext: str, loader: object) -> None:
        self._routes[ext] = loader

    # ── Public API ───────────────────────────────────────────────────────

    def ingest(self, file_path: str) -> list[ExtractedElement]:
        """Ingest a single file. Auto-detects type, extracts typed elements."""
        file_path = str(file_path)

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = Path(file_path).suffix.lower()
        loader = self._routes.get(ext)

        if loader is None:
            raise ValueError(
                f"Unsupported file type: '{ext}'. "
                f"Supported: {sorted(self._routes.keys())}"
            )

        logger.info(f"Ingesting: {Path(file_path).name} ({ext})")
        elements = loader.load(file_path)

        # Ensure every element has a filename
        for elem in elements:
            elem.metadata.setdefault("filename", Path(file_path).name)

        return elements

    def ingest_directory(
        self, dir_path: str, recursive: bool = True
    ) -> list[ExtractedElement]:
        """Ingest all supported files in a directory."""
        all_elements = []
        supported = set(self._routes.keys())

        if recursive:
            files = [
                os.path.join(root, f)
                for root, _, names in os.walk(dir_path)
                for f in names
            ]
        else:
            files = [
                os.path.join(dir_path, f)
                for f in os.listdir(dir_path)
                if os.path.isfile(os.path.join(dir_path, f))
            ]

        targets = sorted(f for f in files if Path(f).suffix.lower() in supported)
        logger.info(f"Found {len(targets)} supported files in {dir_path}")

        for fp in targets:
            try:
                all_elements.extend(self.ingest(fp))
            except Exception as e:
                logger.error(f"Skipping {fp}: {e}")

        logger.info(f"Total elements extracted: {len(all_elements)}")
        return all_elements

    @property
    def supported_extensions(self) -> list[str]:
        return sorted(self._routes.keys())

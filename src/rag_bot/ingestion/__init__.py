"""
Element 1: Document Ingestion + Content Detection.

Public API:
    from rag_bot.ingestion import DocumentIngester
    ingester = DocumentIngester()
    elements = ingester.ingest("report.pdf")
"""

from rag_bot.ingestion.engine import DocumentIngester
from rag_bot.ingestion.vision import VisionDescriber

__all__ = ["DocumentIngester", "VisionDescriber"]

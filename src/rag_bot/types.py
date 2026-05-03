"""
Shared types used across all elements.

These are the data structures that flow between modules. Every element
speaks the same language through these types.
"""

from dataclasses import dataclass, field
from enum import Enum


class ContentType(str, Enum):
    """
    Labels what kind of content an extracted element contains.

    Element 1 (ingestion) assigns these labels.
    Element 2 (chunking) uses them to route to the right strategy.
    """

    TEXT = "text"                         # prose without headings
    STRUCTURED_TEXT = "structured_text"   # prose with headings/sections
    TABLE = "table"                       # tabular data (markdown format)
    IMAGE_DESCRIPTION = "image_description"  # GPT-4o vision output
    SLIDE = "slide"                       # presentation slide
    CODE = "code"                         # source code
    SCANNED_TEXT = "scanned_text"         # OCR output


@dataclass
class ExtractedElement:
    """
    A single piece of extracted content from a document.

    This is the output of Element 1 and the input to Element 2.
    NOT a final chunk — a raw building block that the chunking engine
    will split, enrich, and convert into LlamaIndex nodes.

    Attributes:
        content:      The extracted text (prose, markdown table, image description, etc.)
        content_type: What kind of content this is (drives chunking strategy selection)
        metadata:     Source info — filename, page number, section heading, etc.
    """

    content: str
    content_type: ContentType
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        preview = self.content[:80] + "..." if len(self.content) > 80 else self.content
        src = self.metadata.get("filename", "?")
        return f"ExtractedElement({self.content_type.value} from {src}: '{preview}')"

    def __len__(self) -> int:
        return len(self.content)

#!/usr/bin/env python3
"""
CLI for document ingestion.

Usage:
    python scripts/ingest.py path/to/file.pdf
    python scripts/ingest.py path/to/folder/
    python scripts/ingest.py path/to/folder/ --no-ocr --no-vision

Outputs a summary of extracted elements with content type labels.
"""

import argparse
import json
import sys
from pathlib import Path

# Add src/ to path so we can import rag_bot
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rag_bot.config import IngestionConfig, get_config
from rag_bot.ingestion import DocumentIngester
from rag_bot.logger import setup_logging


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG pipeline.")
    parser.add_argument("path", help="File or directory to ingest")
    parser.add_argument("--no-ocr", action="store_true", help="Disable OCR for scanned pages")
    parser.add_argument("--no-vision", action="store_true", help="Skip GPT-4o image descriptions")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show debug logging")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    setup_logging("DEBUG" if args.verbose else "INFO")

    # Build config with CLI overrides
    config = IngestionConfig(
        ocr_enabled=not args.no_ocr,
        # If vision disabled, set min bytes impossibly high so nothing triggers
        min_image_bytes=999_999_999 if args.no_vision else 5000,
    )

    ingester = DocumentIngester(config=config)
    target = args.path

    # Ingest
    if Path(target).is_dir():
        elements = ingester.ingest_directory(target)
    elif Path(target).is_file():
        elements = ingester.ingest(target)
    else:
        print(f"Error: '{target}' not found.", file=sys.stderr)
        sys.exit(1)

    # ── JSON output ──────────────────────────────────────────────────────
    if args.json:
        output = [
            {
                "content_type": e.content_type.value,
                "content_length": len(e.content),
                "content_preview": e.content[:200],
                "metadata": e.metadata,
            }
            for e in elements
        ]
        print(json.dumps(output, indent=2))
        return

    # ── Human-readable output ────────────────────────────────────────────
    print(f"\n{'═' * 60}")
    print(f"  Extracted {len(elements)} elements")
    print(f"{'═' * 60}")

    # Summary by content type
    by_type: dict[str, int] = {}
    for e in elements:
        by_type[e.content_type.value] = by_type.get(e.content_type.value, 0) + 1

    print("\n  Content types:")
    for t, count in sorted(by_type.items()):
        print(f"    {t:<25} {count}")

    # Per-element detail
    for i, elem in enumerate(elements, 1):
        print(f"\n  ── Element {i} [{elem.content_type.value}] ──")
        print(f"  Source:  {elem.metadata.get('filename', '?')}")
        if "page_number" in elem.metadata:
            print(f"  Page:    {elem.metadata['page_number']}/{elem.metadata.get('total_pages', '?')}")
        if "slide_number" in elem.metadata:
            print(f"  Slide:   {elem.metadata['slide_number']}/{elem.metadata.get('total_slides', '?')}")
        if "row_range" in elem.metadata:
            print(f"  Rows:    {elem.metadata['row_range']}")
        print(f"  Length:  {len(elem.content)} chars")
        print(f"  Preview: {elem.content[:150]}...")

    print(f"\n{'═' * 60}")
    print(f"  Ready for Element 2 (chunking)")
    print(f"{'═' * 60}\n")


if __name__ == "__main__":
    main()

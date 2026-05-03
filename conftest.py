"""Pytest configuration — ensures src/ is on the import path."""

import sys
from pathlib import Path

# Add src/ to sys.path so `import rag_bot` works in tests
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

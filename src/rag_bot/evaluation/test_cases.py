"""
Generic test case library — reusable across any document.

Test cases are generated dynamically by asking GPT-4o to create
questions from the document's actual content. This means they're
always relevant to whatever document you're evaluating.

Five categories covering the full range of query types:
    factual       — specific facts, numbers, names
    summarization — broad overview questions
    comparison    — comparing two things in the document
    numerical     — questions requiring exact numbers
    conceptual    — "how does X work" / "why does Y happen"
"""

from __future__ import annotations

import json
import logging
from typing import List

from openai import OpenAI

from rag_bot.config import get_config
from rag_bot.evaluation.types import TestCase
from rag_bot.logger import get_logger

logger = get_logger(__name__)

# Number of test cases to generate per category
CASES_PER_CATEGORY = 2

GENERATION_PROMPT = """You are creating evaluation test cases for a RAG system.
Given the document content below, generate {n} questions for the category: {category}

Category definitions:
- factual: specific facts, names, dates, locations mentioned in the document
- summarization: broad questions requiring synthesis across multiple sections
- comparison: questions comparing two concepts, methods, or results in the document
- numerical: questions where the answer is a specific number or measurement
- conceptual: questions about how something works or why something happens

Rules:
- Questions must be answerable from the document content provided
- Questions should be specific enough that there's a clear correct answer
- Do NOT include the answers

Respond with JSON only:
{{"questions": ["question 1", "question 2", ...]}}

Document content:
{content}"""


def generate_test_cases(
    document_sample: str,
    categories: List[str] = None,
    client: OpenAI = None,
) -> List[TestCase]:
    """
    Generate generic test cases from document content using GPT-4o.

    Args:
        document_sample: sample text from the document (first ~3000 chars)
        categories: which categories to generate for (default: all 5)
        client: OpenAI client (uses get_config() if not provided)

    Returns:
        list of TestCase objects ready for evaluation
    """
    if categories is None:
        categories = ["factual", "summarization", "comparison", "numerical", "conceptual"]

    if client is None:
        client = OpenAI(api_key=get_config().openai_api_key)

    all_cases = []

    for category in categories:
        try:
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{
                    "role": "user",
                    "content": GENERATION_PROMPT.format(
                        n=CASES_PER_CATEGORY,
                        category=category,
                        content=document_sample[:3000],
                    )
                }],
                temperature=0.7,
                max_tokens=500,
            )
            raw = response.choices[0].message.content.strip()
            # Strip markdown code fences if present
            raw = raw.replace("```json", "").replace("```", "").strip()
            data = json.loads(raw)
            questions = data.get("questions", [])[:CASES_PER_CATEGORY]

            for q in questions:
                all_cases.append(TestCase(
                    question=q,
                    category=category,
                ))
            logger.info(f"Generated {len(questions)} {category} test cases")

        except Exception as e:
            logger.warning(f"Failed to generate {category} test cases: {e}")

    logger.info(f"Total test cases generated: {len(all_cases)}")
    return all_cases


# ── Hardcoded fallback test cases ─────────────────────────────────────────────
# Used when GPT-4o generation fails or for quick smoke tests.
# These are truly generic — work on any technical document.

FALLBACK_TEST_CASES = [
    TestCase(
        question="What is the main topic or purpose of this document?",
        category="summarization",
    ),
    TestCase(
        question="Who are the authors or contributors mentioned in the document?",
        category="factual",
    ),
    TestCase(
        question="What methodology or approach is described in the document?",
        category="conceptual",
    ),
    TestCase(
        question="What are the key findings or conclusions of this document?",
        category="summarization",
    ),
    TestCase(
        question="Are there any numerical results or measurements reported?",
        category="numerical",
    ),
]
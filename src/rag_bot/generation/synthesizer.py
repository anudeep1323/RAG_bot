"""
Response synthesis strategies for Element 5.

Three modes, auto-selected based on context length and query type:

compact        — all chunks in one prompt, single GPT-4o call.
                 Best for: short answers, small context (<3000 tokens)
                 Cost: 1 API call

refine         — answer built iteratively, one chunk at a time.
                 Each step refines the previous answer with new context.
                 Best for: specific factual questions on large documents
                 Cost: N API calls (one per chunk)

tree_summarize — chunks summarized in parallel batches, then merged.
                 Best for: broad summarization queries ("summarize this doc")
                 Cost: ceil(N/batch) + 1 API calls
"""

from __future__ import annotations

import logging
from typing import List, Tuple

from openai import OpenAI

from rag_bot.config import GenerationConfig
from rag_bot.generation.citations import estimate_tokens, estimate_cost
from rag_bot.logger import get_logger

logger = get_logger(__name__)

# Token threshold below which compact mode is always used
COMPACT_TOKEN_THRESHOLD = 3000
# Chunks per batch for tree_summarize
TREE_BATCH_SIZE = 3


def select_synthesis_mode(
    context_block: str,
    query: str,
    num_chunks: int,
) -> str:
    """
    Auto-select synthesis mode based on context length and query type.

    Rules:
    1. Context < 3000 tokens → compact (always safe, cheapest)
    2. Query is broad/summarization → tree_summarize
    3. Otherwise → refine
    """
    total_tokens = estimate_tokens(context_block)

    if total_tokens < COMPACT_TOKEN_THRESHOLD:
        logger.debug(f"Synthesis mode: compact ({total_tokens} tokens < threshold)")
        return "compact"

    broad_keywords = [
        "summarize", "overview", "what is this", "what does this document",
        "explain", "describe", "what are the main", "what are all"
    ]
    if any(kw in query.lower() for kw in broad_keywords):
        logger.debug("Synthesis mode: tree_summarize (broad query detected)")
        return "tree_summarize"

    logger.debug(f"Synthesis mode: refine ({total_tokens} tokens, specific query)")
    return "refine"


class SynthesisEngine:
    """
    Runs the selected synthesis strategy and returns (answer_text, tokens_used).
    """

    def __init__(self, config: GenerationConfig, client: OpenAI) -> None:
        self.config = config
        self.client = client

    def synthesize(
        self,
        query: str,
        context_block: str,
        mode: str,
        chunk_texts: List[str],
        history: List[dict] = None,
    ) -> Tuple[str, int]:
        """
        Run the appropriate synthesis strategy.

        Args:
            query: current user query
            context_block: numbered retrieved context
            mode: compact / refine / tree_summarize
            chunk_texts: list of raw chunk texts
            history: previous conversation turns as list of {role, content} dicts

        Returns:
            answer: generated answer text with [N] citation markers
            tokens_used: total tokens across all API calls
        """
        history = history or []
        if mode == "compact":
            return self._compact(query, context_block, history)
        elif mode == "refine":
            return self._refine(query, chunk_texts, history)
        elif mode == "tree_summarize":
            return self._tree_summarize(query, chunk_texts, history)
        else:
            logger.warning(f"Unknown synthesis mode '{mode}', falling back to compact")
            return self._compact(query, context_block, history)

    # ── Compact ───────────────────────────────────────────────────────────────

    def _compact(self, query: str, context_block: str, history: List[dict] = None) -> Tuple[str, int]:
        """Single GPT-4o call with all context + conversation history."""
        prompt = self._build_compact_prompt(query, context_block)
        messages = [{"role": "system", "content": self.config.system_prompt}]
        # Inject history between system prompt and current query
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        answer = response.choices[0].message.content.strip()
        tokens = response.usage.total_tokens
        logger.info(f"Compact synthesis: {tokens} tokens, {len(history)} history turns")
        return answer, tokens

    # ── Refine ────────────────────────────────────────────────────────────────

    def _refine(self, query: str, chunk_texts: List[str], history: List[dict] = None) -> Tuple[str, int]:
        """Iterative refinement with history context."""
        history = history or []
        total_tokens = 0

        initial_prompt = (
            f"Answer this question using ONLY the context below.\n"
            f"Use [1] to cite this source.\n\n"
            f"Question: {query}\n\n"
            f"Context [1]:\n{chunk_texts[0]}"
        )
        messages = [{"role": "system", "content": self.config.system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": initial_prompt})

        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        current_answer = response.choices[0].message.content.strip()
        total_tokens += response.usage.total_tokens

        for i, chunk_text in enumerate(chunk_texts[1:], 2):
            refine_prompt = (
                f"You have an existing answer to the question below.\n"
                f"Refine it using the new context if it adds useful information.\n"
                f"If the new context adds nothing, return the existing answer unchanged.\n"
                f"Use [{i}] to cite the new source if you use it.\n\n"
                f"Question: {query}\n\n"
                f"Existing answer:\n{current_answer}\n\n"
                f"New context [{i}]:\n{chunk_text}"
            )
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": self.config.system_prompt},
                    {"role": "user", "content": refine_prompt},
                ],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            current_answer = response.choices[0].message.content.strip()
            total_tokens += response.usage.total_tokens

        logger.info(f"Refine synthesis: {len(chunk_texts)} chunks, {total_tokens} tokens")
        return current_answer, total_tokens

    def _tree_summarize(self, query: str, chunk_texts: List[str], history: List[dict] = None) -> Tuple[str, int]:
        """Tree summarize with history context on final merge."""
        history = history or []
        total_tokens = 0
        batch_summaries = []

        for i in range(0, len(chunk_texts), TREE_BATCH_SIZE):
            batch = chunk_texts[i:i + TREE_BATCH_SIZE]
            start_idx = i + 1
            numbered = "\n\n".join(
                f"[{start_idx + j}]:\n{text}"
                for j, text in enumerate(batch)
            )
            batch_prompt = (
                f"Summarize the key information relevant to this question from the context below.\n"
                f"Cite sources using their [N] numbers.\n\n"
                f"Question: {query}\n\n"
                f"Context:\n{numbered}"
            )
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": self.config.system_prompt},
                    {"role": "user", "content": batch_prompt},
                ],
                temperature=self.config.temperature,
                max_tokens=800,
            )
            batch_summaries.append(response.choices[0].message.content.strip())
            total_tokens += response.usage.total_tokens

        merged = "\n\n".join(batch_summaries)
        merge_prompt = (
            f"Combine these partial summaries into a single coherent answer.\n"
            f"Preserve all citation markers [N].\n"
            f"Remove any redundancy.\n\n"
            f"Question: {query}\n\n"
            f"Partial summaries:\n{merged}"
        )
        # Include history on the final merge step
        messages = [{"role": "system", "content": self.config.system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": merge_prompt})

        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        final_answer = response.choices[0].message.content.strip()
        total_tokens += response.usage.total_tokens

        logger.info(f"Tree summarize: {len(chunk_texts)} chunks, {len(batch_summaries)} batches, {total_tokens} tokens")
        return final_answer, total_tokens

    # ── Prompt builder ────────────────────────────────────────────────────────

    def _build_compact_prompt(self, query: str, context_block: str) -> str:
        return (
            f"Answer the question using ONLY the numbered context below.\n"
            f"Cite sources inline using [N] markers (e.g. 'the corona is hot [1]').\n"
            f"If a source has low confidence, hedge your language accordingly.\n"
            f"If the context doesn't contain enough information, say so clearly.\n\n"
            f"Question: {query}\n\n"
            f"Context:\n{context_block}"
        )
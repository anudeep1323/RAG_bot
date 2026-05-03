"""
Conversation memory manager.

Handles:
1. Storing conversation turns (user + assistant)
2. Trimming history to fit within context window budget
3. Formatting history for GPT-4o messages array

Context window strategy:
    GPT-4o limit:          128,000 tokens
    Reserved for system:     1,000 tokens
    Reserved for context:   10,000 tokens  (retrieved chunks)
    Reserved for answer:     2,000 tokens
    Available for history:  ~15,000 tokens (~6-8 turns typically)

Trimming: oldest turns dropped first, retrieved context always preserved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict

# Token budget for conversation history
# Keeps retrieved chunks and answer space protected
HISTORY_TOKEN_BUDGET = 15_000

# Max turns to keep regardless of token count (hard cap)
MAX_TURNS = 10


@dataclass
class Turn:
    """A single conversation turn."""
    role: str       # "user" or "assistant"
    content: str

    @property
    def tokens(self) -> int:
        """Rough token estimate — 1 token ≈ 4 chars."""
        return len(self.content) // 4


class ConversationMemory:
    """
    Manages conversation history with automatic context window trimming.

    Usage:
        memory = ConversationMemory()
        memory.add("user", "What causes coronal heating?")
        memory.add("assistant", "Coronal heating is caused by...")

        # Get formatted messages for GPT-4o
        messages = memory.to_messages()
    """

    def __init__(self, max_turns: int = MAX_TURNS, token_budget: int = HISTORY_TOKEN_BUDGET) -> None:
        self.max_turns = max_turns
        self.token_budget = token_budget
        self._turns: List[Turn] = []

    def add(self, role: str, content: str) -> None:
        """Add a turn to memory."""
        self._turns.append(Turn(role=role, content=content))
        self._trim()

    def to_messages(self) -> List[Dict[str, str]]:
        """
        Format memory as OpenAI messages array.
        Returns list of {role, content} dicts ready for GPT-4o.
        """
        return [{"role": t.role, "content": t.content} for t in self._turns]

    def to_context_string(self) -> str:
        """
        Format memory as a readable string for injection into prompts.
        Used when we want to include history inline rather than as messages.
        """
        if not self._turns:
            return ""
        lines = ["Previous conversation:"]
        for t in self._turns:
            prefix = "User" if t.role == "user" else "Assistant"
            # Truncate very long turns in the context string
            content = t.content[:500] + "..." if len(t.content) > 500 else t.content
            lines.append(f"{prefix}: {content}")
        return "\n".join(lines)

    def clear(self) -> None:
        """Clear all memory."""
        self._turns.clear()

    @property
    def turn_count(self) -> int:
        return len(self._turns)

    @property
    def total_tokens(self) -> int:
        return sum(t.tokens for t in self._turns)

    @property
    def is_empty(self) -> bool:
        return len(self._turns) == 0

    def _trim(self) -> None:
        """
        Trim history to fit within budget.
        Always removes oldest turns first (FIFO).
        Never removes the most recent user turn.
        """
        # Hard cap on turns
        while len(self._turns) > self.max_turns:
            self._turns.pop(0)

        # Token budget trim — drop oldest pairs first
        while self.total_tokens > self.token_budget and len(self._turns) > 2:
            # Drop oldest turn
            self._turns.pop(0)

    def summary_stats(self) -> dict:
        return {
            "turns": self.turn_count,
            "tokens": self.total_tokens,
            "budget_used": f"{self.total_tokens}/{self.token_budget}",
        }
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional
from .grammar import Grammar, END_MARKER


class Conflict:
    """Represents a parsing conflict detected during table construction."""

    def __init__(self, conflict_type: str, location: str, description: str):
        self.conflict_type = conflict_type
        self.location = location
        self.description = description

    def __str__(self) -> str:
        return f"[{self.conflict_type}] at {self.location}: {self.description}"


class ParserBase(ABC):
    """
    Abstract base class for all parsing techniques.

    Subclasses must implement:
      - build_tables()  -> builds action_table, goto_table and detects conflicts
      - parser_type      -> string identifier (e.g., 'LL(1)', 'LR(0)')
    """

    def __init__(self, grammar: Grammar):
        self.grammar = grammar
        self.action_table: dict[tuple[int, str], str] = {}
        self.goto_table: dict[tuple[int, str], int] = {}
        self.conflicts: list[Conflict] = []
        self._built = False

    @property
    @abstractmethod
    def parser_type(self) -> str:
        ...

    @abstractmethod
    def build_tables(self) -> None:
        ...

    def get_action(self, state: int, terminal: str) -> Optional[str]:
        return self.action_table.get((state, terminal))

    def get_goto(self, state: int, non_terminal: str) -> Optional[int]:
        return self.goto_table.get((state, non_terminal))

    def get_states(self) -> list[str]:
        return []

    def get_state_count(self) -> int:
        return 0

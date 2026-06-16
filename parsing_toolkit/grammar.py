from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


EPSILON_SYMBOLS = {'ε', 'e', '#', 'epsilon', 'EPSILON'}
END_MARKER = '$'


@dataclass(frozen=True)
class Production:
    lhs: str
    rhs: tuple[str, ...]

    def __str__(self) -> str:
        rhs_str = ' '.join(self.rhs) if self.rhs else 'ε'
        return f"{self.lhs} → {rhs_str}"

    def __len__(self) -> int:
        return len(self.rhs)


class Grammar:
    def __init__(self):
        self.productions: list[Production] = []
        self.terminals: set[str] = set()
        self.non_terminals: set[str] = set()
        self.start_symbol: str = ''
        self.epsilon: str = 'ε'

    def load_from_text(self, text: str) -> None:
        lines = text.strip().split('\n')
        raw_productions: list[tuple[str, str]] = []

        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            if '->' in line:
                arrow = '->'
            elif '→' in line:
                arrow = '→'
            else:
                continue

            lhs_part, rhs_part = line.split(arrow, 1)
            lhs = lhs_part.strip()
            alternatives = rhs_part.split('|')

            for alt in alternatives:
                alt = alt.strip()
                raw_productions.append((lhs, alt))

        self.productions = []
        for lhs, rhs_str in raw_productions:
            if rhs_str in EPSILON_SYMBOLS:
                rhs: tuple[str, ...] = ()
            else:
                rhs = tuple(rhs_str.split())
            self.productions.append(Production(lhs, rhs))

        if self.productions:
            self.start_symbol = self.productions[0].lhs

        self._identify_symbols()

    def _identify_symbols(self) -> None:
        self.non_terminals = set()
        for prod in self.productions:
            self.non_terminals.add(prod.lhs)

        all_rhs_symbols: set[str] = set()
        for prod in self.productions:
            for symbol in prod.rhs:
                all_rhs_symbols.add(symbol)

        self.terminals = all_rhs_symbols - self.non_terminals - EPSILON_SYMBOLS

    def get_augmented_grammar(self) -> Grammar:
        aug = Grammar()
        aug.productions = list(self.productions)
        start_prime = f"{self.start_symbol}'"
        aug.productions.insert(0, Production(start_prime, (self.start_symbol,)))
        aug.start_symbol = start_prime
        aug.terminals = set(self.terminals)
        aug.non_terminals = set(self.non_terminals)
        aug.non_terminals.add(start_prime)
        aug.epsilon = self.epsilon
        return aug

    def is_terminal(self, symbol: str) -> bool:
        return symbol in self.terminals

    def is_non_terminal(self, symbol: str) -> bool:
        return symbol in self.non_terminals

    def is_epsilon_prod(self, prod: Production) -> bool:
        return len(prod.rhs) == 0

    def get_productions_for(self, lhs: str) -> list[Production]:
        return [p for p in self.productions if p.lhs == lhs]

    def get_all_symbols(self) -> set[str]:
        return self.terminals | self.non_terminals

    def to_lines(self) -> list[str]:
        lines = [
            f"Start Symbol: {self.start_symbol}",
            f"Terminals: {', '.join(sorted(self.terminals))}",
            f"Non-Terminals: {', '.join(sorted(self.non_terminals))}",
            "Productions:",
        ]
        for i, prod in enumerate(self.productions):
            lines.append(f"  {i}: {prod}")
        return lines

    def __str__(self) -> str:
        return '\n'.join(self.to_lines())

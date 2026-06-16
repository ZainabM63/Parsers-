from __future__ import annotations
from collections import defaultdict
from typing import Any, Optional
from .grammar import Grammar, EPSILON_SYMBOLS, END_MARKER
from .first_follow import compute_first, compute_follow, first_of_string
from .parser_base import ParserBase, Conflict


class LL1Parser(ParserBase):
    """
    LL(1) Predictive Parser.

    Constructs the LL(1) parsing table using FIRST and FOLLOW sets.
    Detects:
      - First/First conflicts: two productions for the same NT have overlapping FIRST
      - First/Follow conflicts: a nullable production's FIRST overlaps with FOLLOW
    """

    def __init__(self, grammar: Grammar):
        super().__init__(grammar)
        # LL(1) uses (non_terminal, terminal) as keys instead of (state, terminal)
        # Override type for LL(1) compatibility
        self.action_table: dict[tuple[str, str], str] = {}
        self.parsing_table: dict[tuple[str, str], int] = {}

    @property
    def parser_type(self) -> str:
        return 'LL(1)'

    def build_tables(self) -> None:
        self.first_sets = compute_first(self.grammar)
        self.follow_sets = compute_follow(self.grammar, self.first_sets)

        all_terminals = sorted(self.grammar.terminals) + [END_MARKER]
        self.parsing_table = {}
        self.conflicts = []

        for idx, prod in enumerate(self.grammar.productions):
            lhs = prod.lhs
            rhs_first = first_of_string(prod.rhs, self.first_sets, self.grammar.epsilon)

            for t in rhs_first - {self.grammar.epsilon}:
                if (lhs, t) in self.parsing_table:
                    other_idx = self.parsing_table[(lhs, t)]
                    self.conflicts.append(Conflict(
                        'First/First',
                        f"M[{lhs}, {t}]",
                        f"Production {idx} ({prod}) conflicts with production {other_idx} "
                        f"({self.grammar.productions[other_idx]})"
                    ))
                else:
                    self.parsing_table[(lhs, t)] = idx

            if self.grammar.epsilon in rhs_first:
                for t in self.follow_sets.get(lhs, set()):
                    if (lhs, t) in self.parsing_table:
                        other_idx = self.parsing_table[(lhs, t)]
                        self.conflicts.append(Conflict(
                            'First/Follow',
                            f"M[{lhs}, {t}]",
                            f"Production {idx} ({prod}) conflicts with production {other_idx} "
                            f"({self.grammar.productions[other_idx]})"
                        ))
                    else:
                        self.parsing_table[(lhs, t)] = idx

        self._num_productions = len(self.grammar.productions)
        for (nt, t), prod_idx in self.parsing_table.items():
            self.action_table[(nt, t)] = f"r{prod_idx}"

        self._built = True

    def validate(self, tokens: list[str]) -> tuple[bool, list[str]]:
        if not self._built:
            self.build_tables()

        trace = []
        stack = [END_MARKER, self.grammar.start_symbol]
        ip = 0
        accepted = False
        step = 0

        trace.append(f"{'Step':<6} {'Stack':<30} {'Input':<20} {'Action':<30}")
        trace.append("-" * 86)

        while True:
            stack_str = ' '.join(stack)
            remaining_input = ' '.join(tokens[ip:]) if ip < len(tokens) else ''
            step += 1

            if not stack:
                if ip >= len(tokens):
                    accepted = True
                    trace.append(f"{step:<6} {'':<30} {'':<20} {'ACCEPTED':<30}")
                else:
                    trace.append(f"{step:<6} {stack_str:<30} {remaining_input:<20} {'ERROR: Stack empty':<30}")
                break

            top = stack.pop(0)
            current_input = tokens[ip] if ip < len(tokens) else END_MARKER

            if top == current_input:
                action_str = f"Match {current_input}"
                ip += 1
                trace.append(f"{step:<6} {stack_str:<30} {remaining_input:<20} {action_str:<30}")
            elif top in self.grammar.non_terminals:
                action_lookup = self.action_table.get((top, current_input))
                if action_lookup is None:
                    err = f"ERROR: No entry for M[{top}, {current_input}]"
                    trace.append(f"{step:<6} {stack_str:<30} {remaining_input:<20} {err:<30}")
                    break

                prod_idx = int(action_lookup[1:])
                prod = self.grammar.productions[prod_idx]
                action_str = f"Output: {prod}"
                trace.append(f"{step:<6} {stack_str:<30} {remaining_input:<20} {action_str:<30}")

                if not self.grammar.is_epsilon_prod(prod):
                    for sym in reversed(prod.rhs):
                        stack.insert(0, sym)
            elif top == END_MARKER and current_input == END_MARKER:
                accepted = True
                trace.append(f"{step:<6} {stack_str:<30} {remaining_input:<20} {'ACCEPTED':<30}")
                break
            else:
                err = f"ERROR: Unexpected symbol '{top}'"
                trace.append(f"{step:<6} {stack_str:<30} {remaining_input:<20} {err:<30}")
                break

        return accepted, trace

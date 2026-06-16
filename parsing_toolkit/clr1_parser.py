from __future__ import annotations
from typing import Optional
from .grammar import Grammar, Production, END_MARKER
from .first_follow import compute_first
from .lr_items import build_lr1_collection, LR1Item
from .parser_base import ParserBase, Conflict


class CLR1Parser(ParserBase):
    """
    CLR(1) / Canonical LR(1) Parser.

    Constructs the full LR(1) collection of states with lookahead
    propagation. Uses the lookahead to decide reduce actions, giving
    the most precise conflict detection of all LR variants.
    """

    def __init__(self, grammar: Grammar):
        super().__init__(grammar)
        self._states: list[set[LR1Item]] = []
        self._goto_map: dict[tuple[int, str], int] = {}

    @property
    def parser_type(self) -> str:
        return 'CLR(1)'

    def _build_collection(self) -> None:
        first_sets = compute_first(self.grammar)
        self._states, self._goto_map = build_lr1_collection(self.grammar, first_sets)

    def _find_production_index(self, prod: Production) -> int:
        for i, p in enumerate(self.grammar.productions):
            if p == prod:
                return i
        return -1

    def build_tables(self) -> None:
        self._build_collection()

        all_terminals = sorted(self.grammar.terminals) + [END_MARKER]
        all_non_terminals = sorted(self.grammar.non_terminals - {self.grammar.start_symbol})

        self.action_table = {}
        self.goto_table = {}
        self.conflicts = []
        num_states = len(self._states)

        for state_id in range(num_states):
            state = self._states[state_id]

            action_map: dict[str, list[str]] = {}

            for item in state:
                if item.is_reduce_item:
                    prod_idx = self._find_production_index(item.production)
                    if prod_idx == 0:
                        # [S' -> S·, $] -> accept
                        if END_MARKER not in action_map:
                            action_map[END_MARKER] = []
                        action_map[END_MARKER].append('acc')
                    else:
                        # CLR(1): reduce only on the specific lookahead
                        t = item.lookahead
                        if t not in action_map:
                            action_map[t] = []
                        action_map[t].append(f"r{prod_idx}")
                else:
                    sym = item.symbol_after_dot
                    if sym is not None and sym in self.grammar.terminals:
                        next_state = self._goto_map.get((state_id, sym))
                        if next_state is not None:
                            if sym not in action_map:
                                action_map[sym] = []
                            action_map[sym].append(f"s{next_state}")

                    if sym is not None and sym in self.grammar.non_terminals:
                        next_state = self._goto_map.get((state_id, sym))
                        if next_state is not None:
                            self.goto_table[(state_id, sym)] = next_state

            for t, actions in action_map.items():
                if len(actions) > 1:
                    unique = list(set(actions))
                    if len(unique) > 1:
                        shifts = [a for a in unique if a.startswith('s')]
                        reduces = [a for a in unique if a.startswith('r')]
                        if shifts and reduces:
                            self.conflicts.append(Conflict(
                                'Shift/Reduce',
                                f"State {state_id}, lookahead '{t}'",
                                f"Shift to {[s[1:] for s in shifts]} vs "
                                f"Reduce {[r[1:] for r in reduces]}"
                            ))
                        if len(reduces) > 1:
                            self.conflicts.append(Conflict(
                                'Reduce/Reduce',
                                f"State {state_id}, lookahead '{t}'",
                                f"Reduce productions {[r[1:] for r in reduces]} conflict"
                            ))

                self.action_table[(state_id, t)] = actions[0]

        self._built = True

    def get_states_display(self) -> list[str]:
        lines = []
        for i, state in enumerate(self._states):
            lines.append(f"State {i}:")
            for item in sorted(state, key=lambda x: (x.production.lhs, x.dot, x.lookahead)):
                lines.append(f"    {item}")
            lines.append("")
        return lines

    def get_state_count(self) -> int:
        return len(self._states)

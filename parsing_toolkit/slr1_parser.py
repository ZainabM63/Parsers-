from __future__ import annotations
from .grammar import Grammar, END_MARKER
from .first_follow import compute_first, compute_follow
from .lr0_parser import LR0Parser
from .parser_base import Conflict


class SLR1Parser(LR0Parser):
    """
    SLR(1) Parser (Simple LR).

    Uses the LR(0) automaton but consults FOLLOW sets to decide
    reduce actions. A reduction A → α is placed in ACTION[state, t]
    only if t ∈ FOLLOW(A). This resolves many LR(0) Shift/Reduce
    and Reduce/Reduce conflicts.
    """

    def __init__(self, grammar: Grammar):
        super().__init__(grammar)
        self._follow_sets: dict[str, set[str]] = {}

    @property
    def parser_type(self) -> str:
        return 'SLR(1)'

    def build_tables(self) -> None:
        # Build LR(0) collection (reuse from parent)
        self._build_collection()

        # Compute FIRST and FOLLOW for SLR(1) reduce decisions
        self._first_sets = compute_first(self.grammar)
        self._follow_sets = compute_follow(self.grammar, self._first_sets)

        all_terminals = sorted(self.grammar.terminals) + [END_MARKER]
        all_non_terminals = sorted(self.grammar.non_terminals - {self.grammar.start_symbol})

        self.action_table = {}
        self.goto_table = {}
        self.conflicts = []
        num_states = len(self._states)

        for state_id in range(num_states):
            state = self._states[state_id]

            # Action map to track conflicts before resolution
            action_map: dict[str, list[str]] = {}

            for item in state:
                if item.is_reduce_item:
                    # Reduce item: A → α·
                    prod_idx = self._find_production_index(item.production)
                    if prod_idx == 0:
                        # S' → S· : accept on $
                        if END_MARKER not in action_map:
                            action_map[END_MARKER] = []
                        action_map[END_MARKER].append('acc')
                    else:
                        # SLR(1): reduce only on terminals in FOLLOW(A)
                        lhs = item.production.lhs
                        follow_set = self._follow_sets.get(lhs, set())
                        for t in follow_set:
                            if t not in action_map:
                                action_map[t] = []
                            action_map[t].append(f"r{prod_idx}")
                else:
                    # Shift item: A → α·aβ
                    sym = item.symbol_after_dot
                    if sym is not None and sym in self.grammar.terminals:
                        next_state = self._goto_map.get((state_id, sym))
                        if next_state is not None:
                            if sym not in action_map:
                                action_map[sym] = []
                            action_map[sym].append(f"s{next_state}")

                    # Goto entries for non-terminals
                    if sym is not None and sym in self.grammar.non_terminals:
                        next_state = self._goto_map.get((state_id, sym))
                        if next_state is not None:
                            self.goto_table[(state_id, sym)] = next_state

            # Resolve actions and detect remaining conflicts
            for t, actions in action_map.items():
                if len(actions) > 1:
                    unique = list(set(actions))
                    if len(unique) > 1:
                        shifts = [a for a in unique if a.startswith('s')]
                        reduces = [a for a in unique if a.startswith('r')]
                        if shifts and reduces:
                            self.conflicts.append(Conflict(
                                'Shift/Reduce',
                                f"State {state_id}, symbol '{t}'",
                                f"Shift to {[s[1:] for s in shifts]} conflicts with "
                                f"Reduce {[r[1:] for r in reduces]}"
                            ))
                        if len(reduces) > 1:
                            self.conflicts.append(Conflict(
                                'Reduce/Reduce',
                                f"State {state_id}, symbol '{t}'",
                                f"Reduce productions {[r[1:] for r in reduces]} conflict"
                            ))

                self.action_table[(state_id, t)] = actions[0]

        self._built = True

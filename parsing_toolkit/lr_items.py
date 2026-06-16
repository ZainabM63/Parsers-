from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from .grammar import Grammar, Production, EPSILON_SYMBOLS, END_MARKER
from .first_follow import first_of_string


# ---------------------------------------------------------------------------
# LR(0) Items
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LR0Item:
    """
    An LR(0) item: A → α·β
      - production: the production A → αβ
      - dot: position of the dot (0 means · at start, len(rhs) means · at end)
    """
    production: Production
    dot: int

    def __post_init__(self) -> None:
        assert 0 <= self.dot <= len(self.production.rhs), \
            f"Invalid dot position {self.dot} for production of length {len(self.production.rhs)}"

    @property
    def is_reduce_item(self) -> bool:
        """Dot at the end → this is a reduce item."""
        return self.dot == len(self.production.rhs)

    @property
    def symbol_after_dot(self) -> Optional[str]:
        """Symbol immediately after the dot, or None if dot is at end."""
        if self.dot < len(self.production.rhs):
            return self.production.rhs[self.dot]
        return None

    def advanced(self) -> LR0Item:
        """Return a new item with the dot moved one position right."""
        assert not self.is_reduce_item, "Cannot advance a reduce item"
        return LR0Item(self.production, self.dot + 1)

    def __str__(self) -> str:
        rhs_list = list(self.production.rhs)
        rhs_list.insert(self.dot, '·')
        rhs_str = ' '.join(rhs_list) if rhs_list else '·'
        return f"{self.production.lhs} → {rhs_str}"


# ---------------------------------------------------------------------------
# LR(1) Items
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LR1Item:
    """
    An LR(1) item: [A → α·β, a]
      - production: the production A → αβ
      - dot: position of the dot
      - lookahead: a single terminal (or END_MARKER '$')
    """
    production: Production
    dot: int
    lookahead: str

    def __post_init__(self) -> None:
        assert 0 <= self.dot <= len(self.production.rhs)

    @property
    def is_reduce_item(self) -> bool:
        return self.dot == len(self.production.rhs)

    @property
    def symbol_after_dot(self) -> Optional[str]:
        if self.dot < len(self.production.rhs):
            return self.production.rhs[self.dot]
        return None

    def advanced(self) -> LR1Item:
        assert not self.is_reduce_item, "Cannot advance a reduce item"
        return LR1Item(self.production, self.dot + 1, self.lookahead)

    @property
    def core(self) -> LR0Item:
        """The LR(0) core (ignoring lookahead)."""
        return LR0Item(self.production, self.dot)

    def __str__(self) -> str:
        rhs_list = list(self.production.rhs)
        rhs_list.insert(self.dot, '·')
        rhs_str = ' '.join(rhs_list) if rhs_list else '·'
        return f"[{self.production.lhs} → {rhs_str}, {self.lookahead}]"


# ---------------------------------------------------------------------------
# LR(0) Closure and Goto
# ---------------------------------------------------------------------------

def lr0_closure(items: set[LR0Item], grammar: Grammar) -> set[LR0Item]:
    """
    LR(0) CLOSURE(I):
      1. Add all items in I to CLOSURE(I)
      2. Repeat until no new items:
         If [A → α·Bβ] is in CLOSURE(I) and B → γ is a production,
         then add [B → ·γ] to CLOSURE(I).
    """
    closure = set(items)
    queue = list(closure)

    while queue:
        item = queue.pop()
        symbol = item.symbol_after_dot
        if symbol is not None and symbol in grammar.non_terminals:
            for prod in grammar.get_productions_for(symbol):
                new_item = LR0Item(prod, 0)
                if new_item not in closure:
                    closure.add(new_item)
                    queue.append(new_item)

    return closure


def lr0_goto(items: set[LR0Item], symbol: str, grammar: Grammar) -> set[LR0Item]:
    """
    LR(0) GOTO(I, X):
      Return CLOSURE({ [A → αX·β] | [A → α·Xβ] ∈ I })
    """
    moved = set()
    for item in items:
        if item.symbol_after_dot == symbol:
            moved.add(item.advanced())

    return lr0_closure(moved, grammar)


# ---------------------------------------------------------------------------
# LR(1) Closure and Goto
# ---------------------------------------------------------------------------

def lr1_closure(
    items: set[LR1Item],
    grammar: Grammar,
    first_sets: dict[str, set[str]],
) -> set[LR1Item]:
    """
    LR(1) CLOSURE(I):
      1. Add all items in I to CLOSURE(I)
      2. Repeat until no new items:
         If [A → α·Bβ, a] is in CLOSURE(I) and B → γ is a production,
         then for each b ∈ FIRST(βa), add [B → ·γ, b].
    """
    closure = set(items)
    queue = list(closure)

    while queue:
        item = queue.pop()
        symbol = item.symbol_after_dot
        if symbol is not None and symbol in grammar.non_terminals:
            # β = symbols after B (the non-terminal after the dot)
            beta = item.production.rhs[item.dot + 1:]
            # Compute FIRST(βa) where a is the lookahead
            beta_plus_a = beta + (item.lookahead,)
            lookaheads = first_of_string(beta_plus_a, first_sets, grammar.epsilon)
            lookaheads.discard(grammar.epsilon)
            if not lookaheads:
                lookaheads.add(item.lookahead)

            for prod in grammar.get_productions_for(symbol):
                for la in lookaheads:
                    new_item = LR1Item(prod, 0, la)
                    if new_item not in closure:
                        closure.add(new_item)
                        queue.append(new_item)

    return closure


def lr1_goto(
    items: set[LR1Item],
    symbol: str,
    grammar: Grammar,
    first_sets: dict[str, set[str]],
) -> set[LR1Item]:
    """
    LR(1) GOTO(I, X):
      Return CLOSURE({ [A → αX·β, a] | [A → α·Xβ, a] ∈ I })
    """
    moved = set()
    for item in items:
        if item.symbol_after_dot == symbol:
            moved.add(item.advanced())

    return lr1_closure(moved, grammar, first_sets)


# ---------------------------------------------------------------------------
# Item set key helpers (for hashing/frozenset)
# ---------------------------------------------------------------------------

def _lr0_state_key(items: set[LR0Item]) -> frozenset[LR0Item]:
    return frozenset(items)


def _lr1_state_key(items: set[LR1Item]) -> frozenset[LR1Item]:
    return frozenset(items)


# ---------------------------------------------------------------------------
# Build LR(0) Collection
# ---------------------------------------------------------------------------

def build_lr0_collection(
    grammar: Grammar,
) -> tuple[list[set[LR0Item]], dict[tuple[int, str], int]]:
    """
    Build the LR(0) collection of states (canonical collection).

    Returns:
      - states: list of LR(0) item sets (each state is a set of LR0Items)
      - goto_map: dict mapping (state_id, symbol) -> next_state_id
    """
    # Start with CLOSURE({ [S' → ·S] })
    start_prod = grammar.productions[0]
    start_item = LR0Item(start_prod, 0)
    start_state = lr0_closure({start_item}, grammar)

    states: list[set[LR0Item]] = [start_state]
    state_keys: dict[frozenset[LR0Item], int] = {
        _lr0_state_key(start_state): 0
    }
    goto_map: dict[tuple[int, str], int] = {}

    i = 0
    while i < len(states):
        state = states[i]

        # Collect all distinct symbols that appear after a dot in this state
        symbols: set[str] = set()
        for item in state:
            sym = item.symbol_after_dot
            if sym is not None:
                symbols.add(sym)

        for sym in sorted(symbols):
            new_state = lr0_goto(state, sym, grammar)
            if not new_state:
                continue

            key = _lr0_state_key(new_state)
            if key not in state_keys:
                state_keys[key] = len(states)
                states.append(new_state)

            goto_map[(i, sym)] = state_keys[key]

        i += 1

    return states, goto_map


# ---------------------------------------------------------------------------
# Build LR(1) Collection
# ---------------------------------------------------------------------------

def build_lr1_collection(
    grammar: Grammar,
    first_sets: dict[str, set[str]],
) -> tuple[list[set[LR1Item]], dict[tuple[int, str], int]]:
    """
    Build the LR(1) collection of states with full lookahead propagation.

    Returns:
      - states: list of LR(1) item sets
      - goto_map: dict mapping (state_id, symbol) -> next_state_id
    """
    start_prod = grammar.productions[0]
    start_item = LR1Item(start_prod, 0, END_MARKER)
    start_state = lr1_closure({start_item}, grammar, first_sets)

    states: list[set[LR1Item]] = [start_state]
    state_keys: dict[frozenset[LR1Item], int] = {
        _lr1_state_key(start_state): 0
    }
    goto_map: dict[tuple[int, str], int] = {}

    i = 0
    while i < len(states):
        state = states[i]

        symbols: set[str] = set()
        for item in state:
            sym = item.symbol_after_dot
            if sym is not None:
                symbols.add(sym)

        for sym in sorted(symbols):
            new_state = lr1_goto(state, sym, grammar, first_sets)
            if not new_state:
                continue

            key = _lr1_state_key(new_state)
            if key not in state_keys:
                state_keys[key] = len(states)
                states.append(new_state)

            goto_map[(i, sym)] = state_keys[key]

        i += 1

    return states, goto_map


# ---------------------------------------------------------------------------
# LALR(1): Merge LR(1) states by core (LR(0) kernel)
# ---------------------------------------------------------------------------

def lr0_collection_to_lalr(
    lr1_states: list[set[LR1Item]],
    lr1_goto_map: dict[tuple[int, str], int],
) -> tuple[list[set[LR1Item]], dict[tuple[int, str], int]]:
    """
    Merge LR(1) states that share the same LR(0) core.

    Returns the merged collection and updated goto map.
    """
    # Group states by core (frozenset of LR0Items)
    core_to_states: dict[frozenset[LR0Item], list[int]] = {}
    for sid, state in enumerate(lr1_states):
        core = frozenset(item.core for item in state)
        core_to_states.setdefault(core, []).append(sid)

    # Build merged states: union all lookaheads for items with the same core
    merged_states: list[set[LR1Item]] = []
    merged_keys: dict[frozenset[LR0Item], int] = {}

    for core, state_ids in core_to_states.items():
        # Merge: for each LR(0) core item, collect all unique lookaheads
        lookahead_map: dict[tuple[str, tuple[str, ...], int], set[str]] = {}
        for sid in state_ids:
            for item in lr1_states[sid]:
                key = (item.production.lhs, item.production.rhs, item.dot)
                if key not in lookahead_map:
                    lookahead_map[key] = set()
                lookahead_map[key].add(item.lookahead)

        merged_state: set[LR1Item] = set()
        for (lhs, rhs, dot), las in lookahead_map.items():
            for la in las:
                merged_state.add(
                    LR1Item(Production(lhs, rhs), dot, la)
                )

        merged_states.append(merged_state)
        merged_keys[core] = len(merged_states) - 1

    # Remap goto_map: old state id -> new state id, maintaining symbol transitions
    old_to_new: dict[int, int] = {}
    for core, state_ids in core_to_states.items():
        new_id = merged_keys[core]
        for old_id in state_ids:
            old_to_new[old_id] = new_id

    merged_goto: dict[tuple[int, str], int] = {}
    for (old_src, sym), old_dst in lr1_goto_map.items():
        new_src = old_to_new[old_src]
        new_dst = old_to_new[old_dst]
        merged_goto[(new_src, sym)] = new_dst

    return merged_states, merged_goto

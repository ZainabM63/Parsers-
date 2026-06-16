from __future__ import annotations
from .grammar import Grammar, Production, EPSILON_SYMBOLS, END_MARKER


def first_of_string(
    symbols: tuple[str, ...],
    first_sets: dict[str, set[str]],
    epsilon: str = 'ε',
) -> set[str]:
    """
    Compute FIRST set for a string of symbols (rhs of a production).

    FIRST(X1 X2 ... Xn):
      1. Add FIRST(X1) - {ε} to result.
      2. If ε ∈ FIRST(X1), add FIRST(X2) - {ε}.
      3. If ε ∈ FIRST(X1) and FIRST(X2), add FIRST(X3) - {ε}.
      4. Continue. If ε ∈ all Xi, add ε to result.
    """
    result: set[str] = set()
    all_nullable = True

    for symbol in symbols:
        # Terminals have FIRST = {themselves}
        if symbol in EPSILON_SYMBOLS:
            continue
        sym_first = first_sets.get(symbol, {symbol})
        result.update(sym_first - {epsilon})
        if epsilon not in sym_first:
            all_nullable = False
            break

    if all_nullable:
        result.add(epsilon)

    return result


def compute_first(grammar: Grammar) -> dict[str, set[str]]:
    epsilon = grammar.epsilon
    first: dict[str, set[str]] = {}

    # Initialize: terminals map to themselves, non-terminals to empty sets
    all_symbols = grammar.terminals | grammar.non_terminals
    for sym in all_symbols:
        first[sym] = set()
    for t in grammar.terminals:
        first[t].add(t)
    # Also ensure $ has FIRST = {$}
    first[END_MARKER] = {END_MARKER}

    # Iterative fixed-point computation
    changed = True
    while changed:
        changed = False
        for prod in grammar.productions:
            lhs = prod.lhs
            # For A -> X1 X2 ... Xk, add FIRST(X1...Xk) - {ε} to FIRST(A)
            # and if ε in FIRST(X1...Xk), add ε to FIRST(A)
            rhs_first = first_of_string(prod.rhs, first, epsilon)
            for sym in rhs_first:
                if sym not in first[lhs]:
                    first[lhs].add(sym)
                    changed = True

    return first


def compute_follow(
    grammar: Grammar,
    first_sets: dict[str, set[str]],
) -> dict[str, set[str]]:
    epsilon = grammar.epsilon
    follow: dict[str, set[str]] = {}

    # Initialize empty follow sets for all non-terminals + $ for start
    for nt in grammar.non_terminals:
        follow[nt] = set()
    follow[grammar.start_symbol].add(END_MARKER)

    # Also handle augmented start symbol if present (contains ')
    for nt in list(grammar.non_terminals):
        if nt.endswith("'") and nt not in follow:
            follow[nt] = {END_MARKER}

    # Iterative fixed-point computation
    changed = True
    while changed:
        changed = False
        for prod in grammar.productions:
            lhs = prod.lhs
            rhs = prod.rhs
            # Traverse RHS symbols right-to-left conceptually
            # For each position i in the RHS:
            #   Let B = rhs[i]
            #   If B is a non-terminal:
            #     Let β = rhs[i+1:]
            #     Add (FIRST(β) - {ε}) to FOLLOW(B)
            #     If ε ∈ FIRST(β), add FOLLOW(lhs) to FOLLOW(B)
            for i, symbol in enumerate(rhs):
                if symbol not in grammar.non_terminals:
                    continue  # only process non-terminals

                # β = symbols after B
                beta = rhs[i + 1:]
                beta_first = first_of_string(beta, first_sets, epsilon)

                # Add FIRST(β) - {ε} to FOLLOW(B)
                for sym in beta_first - {epsilon}:
                    if sym not in follow[symbol]:
                        follow[symbol].add(sym)
                        changed = True

                # If ε ∈ FIRST(β), add FOLLOW(lhs) to FOLLOW(B)
                if epsilon in beta_first:
                    for sym in follow[lhs]:
                        if sym not in follow[symbol]:
                            follow[symbol].add(sym)
                            changed = True

    return follow


def print_sets(
    grammar: Grammar,
    first_sets: dict[str, set[str]],
    follow_sets: dict[str, set[str]],
) -> list[str]:
    lines = []
    lines.append("=" * 60)
    lines.append("FIRST SETS")
    lines.append("=" * 60)
    for nt in sorted(grammar.non_terminals):
        f = first_sets.get(nt, set())
        lines.append(f"  FIRST({nt}) = {{ {', '.join(sorted(f))} }}")

    lines.append("")
    lines.append("=" * 60)
    lines.append("FOLLOW SETS")
    lines.append("=" * 60)
    for nt in sorted(grammar.non_terminals):
        f = follow_sets.get(nt, set())
        lines.append(f"  FOLLOW({nt}) = {{ {', '.join(sorted(f))} }}")
    lines.append("")
    return lines

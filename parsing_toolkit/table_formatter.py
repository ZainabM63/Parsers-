from __future__ import annotations
from typing import Any, Optional
from tabulate import tabulate
from .grammar import Grammar, END_MARKER


def format_grammar(grammar: Grammar) -> list[str]:
    return grammar.to_lines()


def format_first_follow(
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
    return lines


def format_ll1_table(
    grammar: Grammar,
    parsing_table: dict[tuple[str, str], int],
) -> str:
    non_terminals = sorted(grammar.non_terminals)
    terminals = sorted(grammar.terminals) + [END_MARKER]

    headers = ['NT \\ Terminal'] + terminals
    rows = []
    for nt in non_terminals:
        row = [nt]
        for t in terminals:
            prod_idx = parsing_table.get((nt, t))
            if prod_idx is not None:
                prod = grammar.productions[prod_idx]
                row.append(str(prod))
            else:
                row.append('')
        rows.append(row)

    return tabulate(rows, headers=headers, tablefmt='grid')


def format_lr_table(
    grammar: Grammar,
    action_table: dict[tuple, str],
    goto_table: dict[tuple, int],
    num_states: int,
) -> str:
    terminals = sorted(grammar.terminals) + [END_MARKER]
    non_terminals = sorted(grammar.non_terminals - {grammar.start_symbol})

    # ACTION table
    action_headers = ['State'] + [f"ACTION/{t}" for t in terminals]
    action_rows = []
    for s in range(num_states):
        row = [str(s)]
        for t in terminals:
            a = action_table.get((s, t), '')
            row.append(a)
        action_rows.append(row)

    action_str = tabulate(action_rows, headers=action_headers, tablefmt='grid')

    # GOTO table
    if non_terminals:
        goto_headers = ['State'] + [f"GOTO/{nt}" for nt in non_terminals]
        goto_rows = []
        for s in range(num_states):
            row = [str(s)]
            for nt in non_terminals:
                g = goto_table.get((s, nt), '')
                row.append(str(g) if g != '' else '')
            goto_rows.append(row)

        goto_str = tabulate(goto_rows, headers=goto_headers, tablefmt='grid')
        return f"ACTION TABLE:\n{action_str}\n\nGOTO TABLE:\n{goto_str}"
    else:
        return f"ACTION TABLE:\n{action_str}"


def format_trace(trace_lines: list[str], accepted: bool) -> list[str]:
    return trace_lines


def format_conflicts(conflicts: list) -> list[str]:
    if not conflicts:
        return ["No conflicts detected."]
    lines = [f"{'Type':<20} {'Location':<25} {'Description':<50}"]
    lines.append("-" * 95)
    for c in conflicts:
        lines.append(f"{c.conflict_type:<20} {c.location:<25} {c.description:<50}")
    return lines


def format_lr_states(states_display: list[str]) -> list[str]:
    return states_display

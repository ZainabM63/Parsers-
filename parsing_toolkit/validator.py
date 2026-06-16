from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Optional, Union
from .grammar import Grammar, END_MARKER


@dataclass
class ParseStep:
    step: int
    stack: str
    remaining_input: str
    action: str


class ParsingTrace:
    """Container for a parsing validation trace."""

    def __init__(self):
        self.steps: list[ParseStep] = []
        self.accepted: bool = False

    def to_lines(self) -> list[str]:
        lines = [
            f"{'Step':<6} {'Stack':<35} {'Input':<25} {'Action':<30}",
            "=" * 100,
        ]
        for s in self.steps:
            lines.append(
                f"{s.step:<6} {s.stack:<35} {s.remaining_input:<25} {s.action:<30}"
            )
        lines.append("=" * 100)
        if self.accepted:
            lines.append(f"{'>>> ACCEPTED':<100}")
        else:
            lines.append(f"{'>>> REJECTED':<100}")
        return lines


def tokenize_input(input_str: str) -> list[str]:
    """
    Tokenize an input string for parsing.
    - If the string contains spaces, split by spaces.
    - Otherwise, split character by character.
    """
    stripped = input_str.strip()
    if not stripped:
        return []

    if ' ' in stripped:
        return stripped.split()
    else:
        return list(stripped)


def simulate_parsing(
    grammar: Grammar,
    action_table: dict,
    goto_table: dict,
    parser_type: str,
    tokens: list[str],
) -> ParsingTrace:
    """
    Generic LR stack-based parsing simulation.

    Args:
        grammar: The Grammar object.
        action_table: dict mapping (state, terminal) -> action string.
                      Action format: 'sN' (shift), 'rN' (reduce by prod N), 'acc'.
        goto_table: dict mapping (state, non_terminal) -> next state.
        parser_type: Name of the parser for display.
        tokens: List of input tokens (without $).

    Returns:
        ParsingTrace with step-by-step details.
    """
    trace = ParsingTrace()
    input_buffer = tokens + [END_MARKER]
    stack: list[Any] = [0]
    ip = 0
    step_num = 0

    while True:
        step_num += 1
        state = stack[-1]
        current_token = input_buffer[ip] if ip < len(input_buffer) else END_MARKER

        stack_str = ' '.join(str(s) for s in stack)
        remaining_input = ' '.join(input_buffer[ip:])

        action = action_table.get((state, current_token))
        if action is None:
            trace.steps.append(ParseStep(
                step=step_num,
                stack=stack_str,
                remaining_input=remaining_input,
                action=f"ERROR: No action for state {state} on '{current_token}'"
            ))
            trace.accepted = False
            break

        if action == 'acc':
            trace.steps.append(ParseStep(
                step=step_num,
                stack=stack_str,
                remaining_input=remaining_input,
                action="Accept"
            ))
            trace.accepted = True
            break

        if action.startswith('s'):
            # Shift: consume input token, push it and new state
            next_state = int(action[1:])
            trace.steps.append(ParseStep(
                step=step_num,
                stack=stack_str,
                remaining_input=remaining_input,
                action=f"Shift to state {next_state}"
            ))
            stack.append(current_token)
            stack.append(next_state)
            ip += 1

        elif action.startswith('r'):
            # Reduce by production N
            prod_idx = int(action[1:])
            prod = grammar.productions[prod_idx]
            rhs_len = len(prod.rhs)

            trace.steps.append(ParseStep(
                step=step_num,
                stack=stack_str,
                remaining_input=remaining_input,
                action=f"Reduce by {prod_idx}: {prod}"
            ))

            if rhs_len > 0:
                stack = stack[:-2 * rhs_len]

            top_state = stack[-1]
            goto_state = goto_table.get((top_state, prod.lhs))
            if goto_state is None:
                trace.steps.append(ParseStep(
                    step=step_num,
                    stack=' '.join(str(s) for s in stack),
                    remaining_input=remaining_input,
                    action=f"ERROR: No goto entry for state {top_state} on '{prod.lhs}'"
                ))
                trace.accepted = False
                break

            stack.append(prod.lhs)
            stack.append(goto_state)

        else:
            trace.steps.append(ParseStep(
                step=step_num,
                stack=stack_str,
                remaining_input=remaining_input,
                action=f"ERROR: Unknown action '{action}'"
            ))
            trace.accepted = False
            break

    return trace

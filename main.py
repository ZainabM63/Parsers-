"""
Parsing Technique Analysis Toolkit — FastAPI Web Application.

Run with:
    python main.py
    # or
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations
import os
import json
from typing import Optional
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from parsing_toolkit.grammar import Grammar, EPSILON_SYMBOLS, END_MARKER
from parsing_toolkit.first_follow import compute_first, compute_follow, print_sets
from parsing_toolkit.ll1_parser import LL1Parser
from parsing_toolkit.lr0_parser import LR0Parser
from parsing_toolkit.slr1_parser import SLR1Parser
from parsing_toolkit.clr1_parser import CLR1Parser
from parsing_toolkit.lalr1_parser import LALR1Parser
from parsing_toolkit.validator import simulate_parsing, tokenize_input, ParsingTrace
from parsing_toolkit import table_formatter as fmt


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Parsing Technique Analysis Toolkit",
    description="Implementation and Analysis of LL(1), LR(0), SLR(1), CLR(1), and LALR(1) Parsers",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static frontend
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


# ---------------------------------------------------------------------------
# Session State (in-memory, single-user educational tool)
# ---------------------------------------------------------------------------

class SessionState:
    def __init__(self):
        self.grammar: Optional[Grammar] = None
        self.augmented_grammar: Optional[Grammar] = None
        self.first_sets: Optional[dict[str, set[str]]] = None
        self.follow_sets: Optional[dict[str, set[str]]] = None
        self.selected_parser_type: Optional[str] = None
        self.parser: Optional = None

    def load_grammar(self, text: str) -> str:
        self.grammar = Grammar()
        self.grammar.load_from_text(text)
        self.augmented_grammar = self.grammar.get_augmented_grammar()
        self.first_sets = compute_first(self.grammar)
        self.follow_sets = compute_follow(self.grammar, self.first_sets)
        self.selected_parser_type = None
        self.parser = None
        return f"Grammar loaded: {len(self.grammar.productions)} productions, " \
               f"{len(self.grammar.terminals)} terminals, " \
               f"{len(self.grammar.non_terminals)} non-terminals"

    def build_parser(self, parser_type: str) -> str:
        if self.grammar is None:
            raise HTTPException(400, "No grammar loaded")

        parser_type = parser_type.upper()
        builders = {
            'LL(1)': lambda: LL1Parser(self.grammar),
            'LR(0)': lambda: LR0Parser(self.augmented_grammar),
            'SLR(1)': lambda: SLR1Parser(self.augmented_grammar),
            'CLR(1)': lambda: CLR1Parser(self.augmented_grammar),
            'LALR(1)': lambda: LALR1Parser(self.augmented_grammar),
        }

        builder = builders.get(parser_type)
        if builder is None:
            raise HTTPException(400, f"Unknown parser type: {parser_type}. "
                                     f"Valid: LL(1), LR(0), SLR(1), CLR(1), LALR(1)")

        self.parser = builder()
        self.parser.build_tables()
        self.selected_parser_type = parser_type

        n_conflicts = len(self.parser.conflicts)
        if hasattr(self.parser, 'get_state_count'):
            n_states = self.parser.get_state_count()
            return f"{parser_type} built: {n_states} states, {n_conflicts} conflict(s)"
        return f"{parser_type} built: {n_conflicts} conflict(s)"


session = SessionState()


# ---------------------------------------------------------------------------
# API Models
# ---------------------------------------------------------------------------

class GrammarInput(BaseModel):
    text: str


class ParserSelect(BaseModel):
    parser_type: str


class ValidateInput(BaseModel):
    input_string: str
    parser_type: Optional[str] = None  # uses selected parser if None


class CompareInput(BaseModel):
    input_string: Optional[str] = None


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    return HTMLResponse(open(os.path.join(static_dir, "index.html"), encoding="utf-8").read())


@app.post("/api/grammar/load")
async def api_load_grammar(data: GrammarInput):
    msg = session.load_grammar(data.text)
    return {"message": msg}


@app.get("/api/grammar")
async def api_get_grammar():
    if session.grammar is None:
        raise HTTPException(400, "No grammar loaded")
    return {
        "lines": session.grammar.to_lines(),
        "productions": [str(p) for p in session.grammar.productions],
        "terminals": sorted(session.grammar.terminals),
        "non_terminals": sorted(session.grammar.non_terminals),
        "start_symbol": session.grammar.start_symbol,
    }


@app.get("/api/grammar/first-follow")
async def api_get_first_follow():
    if session.grammar is None or session.first_sets is None:
        raise HTTPException(400, "No grammar loaded. Load a grammar first.")

    first_data = {}
    for nt in sorted(session.grammar.non_terminals):
        first_data[nt] = sorted(session.first_sets.get(nt, set()))

    follow_data = {}
    for nt in sorted(session.grammar.non_terminals):
        follow_data[nt] = sorted(session.follow_sets.get(nt, set()))

    lines = print_sets(session.grammar, session.first_sets, session.follow_sets)
    return {"lines": lines, "first": first_data, "follow": follow_data}


@app.post("/api/parser/build")
async def api_build_parser(data: ParserSelect):
    msg = session.build_parser(data.parser_type)
    return {"message": msg, "parser_type": session.selected_parser_type}


@app.get("/api/parser/table")
async def api_get_table():
    if session.parser is None:
        raise HTTPException(400, "No parser built. Select and build a parser first.")

    ptype = session.selected_parser_type
    grammar = session.augmented_grammar if ptype != 'LL(1)' else session.grammar

    if ptype == 'LL(1)':
        table_str = fmt.format_ll1_table(grammar, session.parser.parsing_table)
    else:
        num_states = session.parser.get_state_count()
        table_str = fmt.format_lr_table(
            grammar,
            session.parser.action_table,
            session.parser.goto_table,
            num_states,
        )

    return {"table": table_str, "parser_type": ptype}


@app.get("/api/parser/states")
async def api_get_states():
    if session.parser is None:
        raise HTTPException(400, "No parser built.")

    if hasattr(session.parser, 'get_states_display'):
        lines = session.parser.get_states_display()
    else:
        lines = ["State display not available for this parser type."]

    return {"lines": lines, "parser_type": session.selected_parser_type}


@app.get("/api/parser/conflicts")
async def api_get_conflicts():
    if session.parser is None:
        raise HTTPException(400, "No parser built.")

    lines = fmt.format_conflicts(session.parser.conflicts)
    return {"lines": lines, "conflict_count": len(session.parser.conflicts)}


@app.post("/api/parser/validate")
async def api_validate(data: ValidateInput):
    if session.grammar is None:
        raise HTTPException(400, "No grammar loaded")

    ptype = data.parser_type or session.selected_parser_type
    if ptype is None:
        raise HTTPException(400, "No parser type selected. Build a parser first or specify one.")

    # Build parser if not already built for this type
    if session.selected_parser_type != ptype or session.parser is None:
        session.build_parser(ptype)

    tokens = tokenize_input(data.input_string)
    parser = session.parser

    if ptype == 'LL(1)':
        accepted, trace_lines = parser.validate(tokens)
    else:
        trace = simulate_parsing(
            session.augmented_grammar if ptype != 'LL(1)' else session.grammar,
            parser.action_table,
            parser.goto_table,
            ptype,
            tokens,
        )
        accepted = trace.accepted
        trace_lines = trace.to_lines()

    return {
        "accepted": accepted,
        "tokens": tokens,
        "trace_lines": trace_lines,
        "parser_type": ptype,
    }


@app.post("/api/parser/compare")
async def api_compare(data: CompareInput):
    if session.grammar is None:
        raise HTTPException(400, "No grammar loaded")

    results = []
    parser_types = ['LL(1)', 'LR(0)', 'SLR(1)', 'CLR(1)', 'LALR(1)']

    for ptype in parser_types:
        try:
            # Build parser
            session.build_parser(ptype)
            parser = session.parser
            n_states = parser.get_state_count() if hasattr(parser, 'get_state_count') else None
            n_conflicts = len(parser.conflicts)
            conflict_types = list(set(c.conflict_type for c in parser.conflicts))

            entry = {
                'parser_type': ptype,
                'states': n_states,
                'conflicts': n_conflicts,
                'conflict_types': conflict_types,
            }

            # Optionally validate input string
            if data.input_string:
                tokens = tokenize_input(data.input_string)
                if ptype == 'LL(1)':
                    accepted, _ = parser.validate(tokens)
                else:
                    trace = simulate_parsing(
                        session.augmented_grammar,
                        parser.action_table,
                        parser.goto_table,
                        ptype,
                        tokens,
                    )
                    accepted = trace.accepted
                entry['accepted'] = accepted

            results.append(entry)
        except Exception as e:
            results.append({
                'parser_type': ptype,
                'states': None,
                'conflicts': -1,
                'conflict_types': [],
                'error': str(e),
            })

    return {'results': results}


@app.post("/api/save")
async def api_save(data: dict):
    """Save analysis results to a text file on the server."""
    content = data.get("content", "")
    filename = data.get("filename", "parsing_analysis_output.txt")

    # Ensure .txt extension
    if not filename.endswith(".txt"):
        filename += ".txt"

    filepath = os.path.join(os.path.dirname(__file__), filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    return {"message": f"Saved to {filename}", "filepath": filepath}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

DEMO_GRAMMAR = """E -> E + T | T
T -> T * F | F
F -> ( E ) | id"""


if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("  Parsing Technique Analysis Toolkit")
    print("  Open http://127.0.0.1:8000 in your browser")
    print("=" * 60)

    # Auto-load demo grammar on startup
    try:
        session.load_grammar(DEMO_GRAMMAR)
        print(f"  Demo grammar loaded: {len(session.grammar.productions)} productions")
    except Exception as e:
        print(f"  Warning: Could not load demo grammar: {e}")

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")

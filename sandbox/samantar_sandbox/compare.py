"""Tolerance-aware comparison of program output.

Parallel reductions add floating-point numbers in a different order, so a
correct parallel program can print slightly different digits. Text must
match exactly, integers must match exactly, and floating-point numbers must
agree within a relative and an absolute tolerance.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

NUMBER = re.compile(
    r"[-+]?(?:(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|inf(?:inity)?|nan)",
    re.IGNORECASE,
)

DEFAULT_RTOL = 1e-6
DEFAULT_ATOL = 1e-9


@dataclass
class Token:
    text: str
    is_number: bool


@dataclass
class Comparison:
    matches: bool
    numbers_compared: int = 0
    max_abs_diff: float = 0.0
    max_rel_diff: float = 0.0
    mismatches: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "matches": self.matches,
            "numbers_compared": self.numbers_compared,
            "max_abs_diff": self.max_abs_diff,
            "max_rel_diff": self.max_rel_diff,
            "mismatches": self.mismatches[:5],
        }


def tokenize(text: str) -> list[Token]:
    """Split text into number tokens and the text between them."""
    tokens: list[Token] = []
    pos = 0
    for m in NUMBER.finditer(text):
        # a number glued to letters (like "x86" or "v2") is part of a word
        start, end = m.span()
        before = text[start - 1] if start > 0 else " "
        after = text[end] if end < len(text) else " "
        if before.isalpha() or before == "_" or after.isalpha() or after == "_":
            continue
        if start > pos:
            tokens.append(Token(text[pos:start], False))
        tokens.append(Token(m.group(0), True))
        pos = end
    if pos < len(text):
        tokens.append(Token(text[pos:], False))
    return tokens


def _is_integer(s: str) -> bool:
    return re.fullmatch(r"[-+]?\d+", s) is not None


def _normalise(s: str) -> str:
    return " ".join(s.split())


def compare_outputs(expected: str, actual: str, rtol: float = DEFAULT_RTOL,
                    atol: float = DEFAULT_ATOL) -> Comparison:
    exp_tokens = tokenize(expected)
    act_tokens = tokenize(actual)
    result = Comparison(matches=True)

    if len(exp_tokens) != len(act_tokens):
        result.matches = False
        result.mismatches.append({
            "kind": "structure",
            "detail": f"expected {len(exp_tokens)} output pieces, got {len(act_tokens)}",
        })
        return result

    for idx, (e, a) in enumerate(zip(exp_tokens, act_tokens)):
        if e.is_number != a.is_number:
            result.matches = False
            result.mismatches.append({"kind": "structure", "expected": e.text, "actual": a.text})
            continue
        if not e.is_number:
            if _normalise(e.text) != _normalise(a.text):
                result.matches = False
                result.mismatches.append({"kind": "text", "expected": e.text.strip(), "actual": a.text.strip()})
            continue

        result.numbers_compared += 1
        if _is_integer(e.text) and _is_integer(a.text):
            if int(e.text) != int(a.text):
                result.matches = False
                diff = abs(int(e.text) - int(a.text))
                result.max_abs_diff = max(result.max_abs_diff, float(diff))
                result.mismatches.append({"kind": "integer", "expected": e.text, "actual": a.text})
            continue

        x, y = float(e.text), float(a.text)
        if math.isnan(x) or math.isnan(y):
            if not (math.isnan(x) and math.isnan(y)):
                result.matches = False
                result.mismatches.append({"kind": "float", "expected": e.text, "actual": a.text})
            continue
        if math.isinf(x) or math.isinf(y):
            if x != y:
                result.matches = False
                result.mismatches.append({"kind": "float", "expected": e.text, "actual": a.text})
            continue
        abs_diff = abs(x - y)
        scale = max(abs(x), abs(y))
        rel_diff = abs_diff / scale if scale > 0 else 0.0
        result.max_abs_diff = max(result.max_abs_diff, abs_diff)
        result.max_rel_diff = max(result.max_rel_diff, rel_diff)
        if abs_diff > atol + rtol * scale:
            result.matches = False
            result.mismatches.append({
                "kind": "float", "expected": e.text, "actual": a.text,
                "rel_diff": rel_diff,
            })
    return result

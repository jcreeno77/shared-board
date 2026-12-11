"""Standalone exact-match scoring for passage and arithmetic split-evidence jobs."""

from __future__ import annotations

from fractions import Fraction
import re
import unicodedata


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def normalize_number(text: str, units: list[str] | tuple[str, ...]) -> Fraction | None:
    cleaned = normalize_text(text).replace("−", "-")
    for unit in sorted(map(normalize_text, units), key=len, reverse=True):
        if cleaned.endswith(" " + unit):
            cleaned = cleaned[: -(len(unit) + 1)]
            break
    integer = r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)"
    if len(cleaned) > 256 or not re.fullmatch(rf"[+-]?{integer}(?:\.[0-9]+|/[0-9]+)?", cleaned):
        return None
    try:
        return Fraction(cleaned.replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return None


def result(passed: bool, *, step=None, expected=None, got=None, error=None) -> dict:
    return {"pass": passed, "step": step, "expected": expected, "got": got, "error": error, "seed": None}


def score(submission: str, fixture: dict, **_kwargs) -> dict:
    family = fixture["family"]
    if family == "passage":
        return result(normalize_text(submission) in set(map(normalize_text, fixture["aliases"])))
    if family == "arithmetic":
        return result(normalize_number(submission, fixture["units"]) == Fraction(fixture["answer"]))
    raise ValueError(f"unsupported scoring family in standalone package: {family}")

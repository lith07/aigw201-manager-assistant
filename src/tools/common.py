"""Small helpers shared by the tools."""

from __future__ import annotations

import difflib
import re


class ToolInputError(ValueError):
    """A tool argument the tool cannot use. The message is shown to the LLM so it can retry."""


def money(value: float) -> float:
    """Round pounds to pence, as a plain float (JSON-friendly)."""
    return round(float(value), 2)


def pct(part: float, whole: float) -> float | None:
    return round(100 * float(part) / float(whole), 1) if whole else None


def pct_change(new: float, old: float) -> float | None:
    """Percentage change from old to new; None when there is nothing to compare with."""
    return round(100 * (float(new) - float(old)) / float(old), 1) if old else None


def is_blank(value: str | None) -> bool:
    """True for empty values and the words a model writes when it means "no filter"."""
    return value is None or str(value).strip().lower() in {"", "none", "null", "all", "any", "n/a"}


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def match_name(
    text: str, options: list[str], what: str, aliases: dict[str, str] | None = None
) -> str:
    """Find `text` in `options`, ignoring case, spaces and punctuation.

    Raises ToolInputError with the closest names when nothing matches."""
    key = _key(text)
    if aliases and key in aliases:
        return aliases[key]
    keyed = {_key(option): option for option in options}
    if key in keyed:
        return keyed[key]
    starts = [option for k, option in keyed.items() if k.startswith(key) and key]
    if len(starts) == 1:
        return starts[0]
    close = difflib.get_close_matches(text, options, n=3, cutoff=0.6)
    hint = f" Did you mean: {', '.join(close)}?" if close else f" Options: {', '.join(options)}."
    raise ToolInputError(f"Unknown {what} '{text}'.{hint}")

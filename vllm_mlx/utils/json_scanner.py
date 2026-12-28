# SPDX-License-Identifier: Apache-2.0
"""Scan JSON fragments in model output without splitting quoted strings."""

import json
from collections.abc import Iterator
from typing import Any


def scan_balanced_json(text: str, start: int) -> str | None:
    """
    Walk forward from ``start`` (which must point at ``{`` or ``[``) and
    return the substring that represents the first balanced JSON value,
    respecting strings and escapes. Returns ``None`` if the opening bracket
    is never closed (truncated output).
    """
    if start < 0 or start >= len(text):
        return None
    opener = text[start]
    if opener not in "{[":
        return None
    closer = "}" if opener == "{" else "]"
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def iter_json_objects(text: str) -> Iterator[dict[str, Any]]:
    """Yield complete outer objects, never nested arguments of a truncated call."""
    pos = 0
    while (start := text.find("{", pos)) != -1:
        fragment = scan_balanced_json(text, start)
        if fragment is None:
            break
        pos = start + len(fragment)
        try:
            yield json.loads(fragment)
        except json.JSONDecodeError:
            continue

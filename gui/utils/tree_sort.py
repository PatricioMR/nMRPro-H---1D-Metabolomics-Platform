# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)

"""Sorting a Treeview on the heading the analyst clicks.

The cells hold text as shown, so the key reads it back: numbers as numbers
(a sign or a % around them), "4/5" by its fraction, confidence dots by how
many, anything else as text. A blank cell ("", "—") has nothing to rank and
stays last whichever way the column runs.
"""
from __future__ import annotations

import re

_BLANK = ('', '—', '-', 'nan', 'NaN')
_FRACTION = re.compile(r'^\s*(\d+)\s*/\s*(\d+)\s*$')
_DOT = '●'


def cell_key(text, *, absolute=False):
    """``(0, value…)`` for a number, a fraction or dots, ``(1, text)`` for
    text, None for a blank cell."""
    t = str(text).strip()
    if t in _BLANK:
        return None
    if _DOT in t:
        return (0, float(t.count(_DOT)))
    m = _FRACTION.match(t)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return (0, a / b if b else float(a), float(a))
    try:
        v = float(t.replace('%', '').replace('+', '').replace('−', '-'))
    except ValueError:
        return (1, t.lower())
    return (0, abs(v) if absolute else v)


def sort_tree(tree, col, descending, *, pinned=(), absolute=False):
    """Reorder the rows of ``tree`` on ``col`` (``'#0'`` is the tree
    column); the ``pinned`` rows keep the top, blanks go last."""
    kids = list(tree.get_children(''))
    top = [k for k in kids if k in pinned]

    def cell(k):
        return tree.item(k, 'text') if col == '#0' else tree.set(k, col)
    keyed = [(cell_key(cell(k), absolute=absolute), k) for k in kids if k not in pinned]
    full = sorted((x for x in keyed if x[0] is not None), key=lambda x: x[0],
                  reverse=descending)
    order = top + [k for _v, k in full] + [k for v, k in keyed if v is None]
    for i, k in enumerate(order):
        tree.move(k, '', i)


def next_order(current, col, *, text=False):
    """The ``(col, descending)`` a click on ``col`` asks for: a new column
    starts with the largest first (A to Z for ``text``), the same column
    again reverses."""
    if current and current[0] == col:
        return (col, not current[1])
    return (col, not text)


def mark_headings(tree, titles, order):
    """Write the headings with ▼ / ▲ on the sorted column."""
    for col, title in titles.items():
        arrow = ''
        if order and order[0] == col:
            arrow = ' ▼' if order[1] else ' ▲'
        tree.heading(col, text=title + arrow)

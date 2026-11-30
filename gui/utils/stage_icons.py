# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)

"""The small pictures beside the stage names in the toolbar.

Drawn here rather than typed as emoji: an emoji in a button's text is drawn
by the system's colour-emoji font, whose baseline and size are not the text
font's, so on Windows the picture sat above the words and on other systems
it differed again. As an image beside the text (``compound='left'``), Tk
centres the two on one line on every system.
"""
from __future__ import annotations

SIZE = 16
_SCALE = 4                       # drawn large, then reduced: smooth edges
_INK = (46, 134, 171, 255)       # the application's blue
_ACCENT = (162, 59, 114, 255)


def _canvas():
    from PIL import Image, ImageDraw
    img = Image.new('RGBA', (SIZE * _SCALE, SIZE * _SCALE), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img)


def _p(*xy):
    """Coordinates on the 16-px grid, scaled to the drawing."""
    return [v * _SCALE for v in xy]


def _visualization(d):
    pts = [(1, 14), (4, 13), (5, 4), (6, 13), (8, 12), (9, 8), (10, 12), (12, 13), (13, 2),
           (14, 13), (15, 14)]
    d.line([c for x, y in pts for c in _p(x, y)], fill=_INK, width=_SCALE + 2, joint='curve')


def _detection(d):
    d.ellipse(_p(1, 1, 11, 11), outline=_INK, width=2 * _SCALE)
    d.line(_p(9.5, 9.5, 15, 15), fill=_INK, width=3 * _SCALE)


def _annotation(d):
    d.polygon(_p(1, 7, 7, 1, 15, 1, 15, 9, 9, 15), outline=_INK, fill=None, width=2 * _SCALE)
    d.ellipse(_p(10.5, 3.5, 13, 6), fill=_ACCENT)


def _quantification(d):
    d.polygon(_p(6, 1, 10, 1, 10, 6, 15, 15, 1, 15, 6, 6), outline=_INK, width=2 * _SCALE)
    d.polygon(_p(3.6, 11, 12.4, 11, 13.8, 14, 2.2, 14), fill=_ACCENT)


def _statistics(d):
    for x0, top in ((1, 9), (6, 4), (11, 7)):
        d.rectangle(_p(x0, top, x0 + 4, 15), fill=_INK if x0 != 6 else _ACCENT)


_DRAW = {'visualization': _visualization, 'peak_detection': _detection,
         'annotation': _annotation, 'quantification': _quantification,
         'statistics': _statistics}


def stage_image(stage):
    """The stage's picture as a PIL image of SIZE px, None for a stage with
    none."""
    from PIL import Image
    draw = _DRAW.get(stage)
    if draw is None:
        return None
    img, d = _canvas()
    draw(d)
    return img.resize((SIZE, SIZE), Image.LANCZOS)


def stage_photo(stage):
    """The picture as a Tk image (keep a reference), None when it cannot be
    made -- the button then shows its name alone."""
    try:
        from PIL import ImageTk
        img = stage_image(stage)
        return ImageTk.PhotoImage(img) if img is not None else None
    except Exception:
        return None

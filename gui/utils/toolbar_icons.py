# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)

"""The small pictures beside the names of the stage buttons (top) and of the
shortcut buttons under the spectrum (bottom).

Drawn here rather than typed as emoji: an emoji in a button's text is drawn
by the system's colour-emoji font, whose baseline and size are not the text
font's, so on Windows the picture sat above the words and on other systems
it differed again. As an image beside the text (``compound='left'``), Tk
centres the two on one line on every system.

The shortcut buttons start disabled, and ttk shows a button's image unchanged
when it is disabled, so each picture also comes in grey (``disabled=True``).
"""
from __future__ import annotations

import math

SIZE = 16
_SCALE = 4                       # drawn large, then reduced: smooth edges
_INK = (46, 134, 171, 255)       # the application's blue
_ACCENT = (162, 59, 114, 255)
_GREY = (160, 160, 160)


def _canvas():
    from PIL import Image, ImageDraw
    img = Image.new('RGBA', (SIZE * _SCALE, SIZE * _SCALE), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img)


def _p(*xy):
    """Coordinates on the 16-px grid, scaled to the drawing."""
    return [v * _SCALE for v in xy]


def _curve(d, pts, fill, width):
    d.line([c for x, y in pts for c in _p(x, y)], fill=fill, width=width, joint='curve')


def _bell(centre, height, width, x0=1.0, x1=15.0, base=14.0, n=40):
    return [(x, base - height * math.exp(-((x - centre) / width) ** 2))
            for x in (x0 + (x1 - x0) * i / n for i in range(n + 1))]


# -- stages (top) -------------------------------------------------------------

def _visualization(d):
    _curve(d, [(1, 14), (4, 13), (5, 4), (6, 13), (8, 12), (9, 8), (10, 12), (12, 13), (13, 2),
               (14, 13), (15, 14)], _INK, _SCALE + 2)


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


# -- shortcuts under the spectrum (bottom) -------------------------------------

def _signal_list(d):
    d.rounded_rectangle(_p(1.5, 1, 14.5, 15), radius=2 * _SCALE, outline=_INK, width=int(1.5 * _SCALE))
    for y in (5, 8, 11):
        d.ellipse(_p(4, y - 0.9, 5.8, y + 0.9), fill=_ACCENT)
        d.line(_p(7.5, y, 12, y), fill=_INK, width=int(1.5 * _SCALE))


def _annotation_results(d):
    for y in (3.5, 8, 12.5):
        _curve(d, [(1.2, y), (2.8, y + 1.6), (5.6, y - 1.6)], _ACCENT, int(1.6 * _SCALE))
        d.line(_p(7.5, y, 15, y), fill=_INK, width=int(1.6 * _SCALE))


def _stocsy(d):
    """Correlation: the areas of two signals across the samples."""
    d.line(_p(1.5, 1, 1.5, 14.5, 15, 14.5), fill=_INK, width=int(1.5 * _SCALE), joint='curve')
    d.line(_p(4, 12.5, 14.5, 2), fill=_INK, width=_SCALE)
    for x, y in ((5, 10.2), (7.6, 9.4), (9.4, 6.2), (12.4, 4.8)):
        d.ellipse(_p(x - 1.4, y - 1.4, x + 1.4, y + 1.4), fill=_ACCENT)


def _deconvolution(d):
    _curve(d, _bell(6.2, 9, 2.4), _ACCENT, int(1.4 * _SCALE))
    _curve(d, _bell(9.8, 7, 2.4), _ACCENT, int(1.4 * _SCALE))
    env = [(x, 14 - (14 - y1) - (14 - y2)) for (x, y1), (_x, y2)
           in zip(_bell(6.2, 9, 2.4), _bell(9.8, 7, 2.4))]
    _curve(d, [(x, max(y, 1.5)) for x, y in env], _INK, _SCALE + 2)


_DRAW = {'visualization': _visualization, 'peak_detection': _detection,
         'annotation': _annotation, 'quantification': _quantification,
         'statistics': _statistics,
         'signal_list': _signal_list, 'annotation_results': _annotation_results,
         'stocsy': _stocsy, 'deconvolution': _deconvolution}

NAMES = tuple(_DRAW)


def icon_image(name, *, disabled=False):
    """The picture as a PIL image of SIZE px (grey when ``disabled``), None
    for a name with none."""
    from PIL import Image
    draw = _DRAW.get(name)
    if draw is None:
        return None
    img, d = _canvas()
    draw(d)
    img = img.resize((SIZE, SIZE), Image.LANCZOS)
    if disabled:
        alpha = img.getchannel('A').point(lambda a: a * 55 // 100)
        img = Image.new('RGBA', img.size, _GREY + (0,))
        img.putalpha(alpha)
    return img


def icon_photo(name, *, disabled=False):
    """The picture as a Tk image (keep a reference), None when it cannot be
    made -- the button then shows its name alone."""
    try:
        from PIL import ImageTk
        img = icon_image(name, disabled=disabled)
        return ImageTk.PhotoImage(img) if img is not None else None
    except Exception:
        return None

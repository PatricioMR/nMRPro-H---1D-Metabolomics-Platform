# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)

"""The small pictures beside the names of buttons, menu entries, labels and
panel titles, all drawn here.

Drawn rather than typed as emoji: an emoji in a widget's text is drawn by the
system's emoji font, whose baseline and size are not the text font's, so on
Windows the picture sat above the words and on other systems it differed
again. As an image beside the text (``compound='left'``), Tk centres the two
on one line on every system.

ttk shows a disabled widget's image unchanged, so ttk widgets get a grey
version for that state. Text marks of the data (check, cross, star, dots) stay
characters of the text font: they are not pictures and a table cell cannot
hold an image.

    ttk.Button(parent, text='Save', command=..., **icon(parent, 'save'))
    menu.add_command(label='Remove', command=...); menu_icon(menu, 'trash')
    status.config(text='Completed'); set_icon(status, 'ok')
    frame = icon_labelframe(parent, 'Parameters', 'settings', padding=5)
"""
from __future__ import annotations

import math

SIZE = 16
_SCALE = 4                       # drawn large, then reduced: smooth edges
_INK = (46, 134, 171, 255)       # the application's blue
_ACCENT = (162, 59, 114, 255)
_OK = (46, 139, 87, 255)
_WARN = (214, 140, 0, 255)
_STOP = (192, 57, 43, 255)
_PALE = (46, 134, 171, 110)
_GREY = (160, 160, 160)
_CLEAR = (0, 0, 0, 0)
_W = int(1.5 * _SCALE)           # the usual stroke


def _canvas():
    from PIL import Image, ImageDraw
    img = Image.new('RGBA', (SIZE * _SCALE, SIZE * _SCALE), _CLEAR)
    return img, ImageDraw.Draw(img)


def _p(*xy):
    """Coordinates on the 16-px grid, scaled to the drawing."""
    return [v * _SCALE for v in xy]


def _curve(d, pts, fill, width=_W + 2):
    d.line([c for x, y in pts for c in _p(x, y)], fill=fill, width=width, joint='curve')


def _bell(centre, height, width, x0=1.0, x1=15.0, base=14.0, n=40):
    return [(x, base - height * math.exp(-((x - centre) / width) ** 2))
            for x in (x0 + (x1 - x0) * i / n for i in range(n + 1))]


def _lorentz(centre, height, width, x0=1.0, x1=15.0, base=14.0, n=60):
    return [(x, base - height / (1 + ((x - centre) / width) ** 2))
            for x in (x0 + (x1 - x0) * i / n for i in range(n + 1))]


def _arrow_head(d, tip, direction, fill, size=3.2):
    """A filled triangular head at ``tip`` pointing along ``direction``."""
    (x, y), (dx, dy) = tip, direction
    n = math.hypot(dx, dy)
    dx, dy = dx / n, dy / n
    bx, by = x - dx * size, y - dy * size
    d.polygon(_p(x, y, bx - dy * size * 0.6, by + dx * size * 0.6,
                 bx + dy * size * 0.6, by - dx * size * 0.6), fill=fill)


# -- stages (top toolbar) ------------------------------------------------------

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


# -- shortcuts under the spectrum ----------------------------------------------

def _signal_list(d):
    d.rounded_rectangle(_p(1.5, 1, 14.5, 15), radius=2 * _SCALE, outline=_INK, width=_W)
    for y in (5, 8, 11):
        d.ellipse(_p(4, y - 0.9, 5.8, y + 0.9), fill=_ACCENT)
        d.line(_p(7.5, y, 12, y), fill=_INK, width=_W)


def _annotation_results(d):
    for y in (3.5, 8, 12.5):
        _curve(d, [(1.2, y), (2.8, y + 1.6), (5.6, y - 1.6)], _ACCENT, int(1.6 * _SCALE))
        d.line(_p(7.5, y, 15, y), fill=_INK, width=int(1.6 * _SCALE))


def _stocsy(d):
    """Correlation: the areas of two signals across the samples."""
    d.line(_p(1.5, 1, 1.5, 14.5, 15, 14.5), fill=_INK, width=_W, joint='curve')
    d.line(_p(4, 12.5, 14.5, 2), fill=_INK, width=_SCALE)
    for x, y in ((5, 10.2), (7.6, 9.4), (9.4, 6.2), (12.4, 4.8)):
        d.ellipse(_p(x - 1.4, y - 1.4, x + 1.4, y + 1.4), fill=_ACCENT)


def _deconvolution(d):
    _curve(d, _bell(6.2, 9, 2.4), _ACCENT, int(1.4 * _SCALE))
    _curve(d, _bell(9.8, 7, 2.4), _ACCENT, int(1.4 * _SCALE))
    env = [(x, 14 - (14 - y1) - (14 - y2)) for (x, y1), (_x, y2)
           in zip(_bell(6.2, 9, 2.4), _bell(9.8, 7, 2.4))]
    _curve(d, [(x, max(y, 1.5)) for x, y in env], _INK, _SCALE + 2)


# -- files ---------------------------------------------------------------------

def _open(d):
    d.polygon(_p(1, 3, 6, 3, 7.5, 5, 13, 5, 13, 7), outline=_INK, width=_W)
    d.line(_p(1, 3, 1, 14), fill=_INK, width=_W)
    d.polygon(_p(1, 14, 3.5, 7.5, 15.5, 7.5, 13, 14), fill=_ACCENT)


def _folder(d):
    d.polygon(_p(1, 3, 6, 3, 7.5, 5, 15, 5, 15, 14, 1, 14), outline=_INK, width=_W)
    d.rectangle(_p(1, 7, 15, 14), fill=_INK)


def _save(d):
    d.polygon(_p(1.5, 1.5, 12, 1.5, 14.5, 4, 14.5, 14.5, 1.5, 14.5), outline=_INK, width=_W)
    d.rectangle(_p(4.5, 1.5, 10.5, 5.5), fill=_INK)
    d.rectangle(_p(4, 9, 12, 14.5), fill=_ACCENT)


def _document(d):
    d.polygon(_p(3, 1, 10, 1, 13.5, 4.5, 13.5, 15, 3, 15), outline=_INK, width=_W)
    d.polygon(_p(10, 1, 10, 4.5, 13.5, 4.5), fill=_INK)
    for y in (7.5, 10, 12.5):
        d.line(_p(5.5, y, 11, y), fill=_ACCENT, width=_SCALE)


def _table(d):
    d.rectangle(_p(1.5, 2, 14.5, 14), outline=_INK, width=_W)
    d.rectangle(_p(1.5, 2, 14.5, 5.5), fill=_ACCENT)
    for y in (8.5, 11.2):
        d.line(_p(1.5, y, 14.5, y), fill=_INK, width=_SCALE)
    d.line(_p(6, 5.5, 6, 14), fill=_INK, width=_SCALE)


def _export(d):
    d.line(_p(1.5, 9, 1.5, 14.5, 14.5, 14.5, 14.5, 9), fill=_INK, width=_W, joint='curve')
    d.line(_p(8, 11, 8, 3), fill=_ACCENT, width=2 * _SCALE)
    _arrow_head(d, (8, 0.6), (0, -1), _ACCENT, 3.6)


def _download(d):
    d.line(_p(1.5, 9, 1.5, 14.5, 14.5, 14.5, 14.5, 9), fill=_INK, width=_W, joint='curve')
    d.line(_p(8, 1, 8, 8.5), fill=_ACCENT, width=2 * _SCALE)
    _arrow_head(d, (8, 12), (0, 1), _ACCENT, 3.6)


def _database(d):
    d.rectangle(_p(2, 3.5, 14, 12.5), fill=_INK)
    d.ellipse(_p(2, 10, 14, 15), fill=_INK)
    d.ellipse(_p(2, 1, 14, 6), fill=_ACCENT)
    d.arc(_p(2, 5.5, 14, 10.5), start=0, end=180, fill=(255, 255, 255, 230), width=_SCALE)


# -- actions -------------------------------------------------------------------

def _settings(d):
    c = 8
    for k in range(8):
        a = k * math.pi / 4
        d.line(_p(c + 3.5 * math.cos(a), c + 3.5 * math.sin(a),
                  c + 7 * math.cos(a), c + 7 * math.sin(a)), fill=_INK, width=int(2.6 * _SCALE))
    d.ellipse(_p(c - 5, c - 5, c + 5, c + 5), fill=_INK)
    d.ellipse(_p(c - 2.2, c - 2.2, c + 2.2, c + 2.2), fill=_CLEAR)
    d.ellipse(_p(c - 2.2, c - 2.2, c + 2.2, c + 2.2), outline=_ACCENT, width=_SCALE)


def _preview(d):
    d.chord(_p(0.5, 3, 15.5, 17), start=200, end=340, fill=None, outline=_INK, width=_W)
    d.chord(_p(0.5, -1, 15.5, 13), start=20, end=160, fill=None, outline=_INK, width=_W)
    d.ellipse(_p(5, 5, 11, 11), fill=_ACCENT)
    d.ellipse(_p(7, 7, 9, 9), fill=_CLEAR)


def _refresh(d):
    d.arc(_p(2, 2, 14, 14), start=60, end=330, fill=_INK, width=2 * _SCALE)
    t = math.radians(330)
    _arrow_head(d, (8 + 6 * math.cos(t) + 1.6, 8 + 6 * math.sin(t) + 2.4),
                (-math.sin(t), math.cos(t)), _ACCENT, 4.6)


def _undo(d):
    d.arc(_p(3, 4, 15, 15), start=270, end=90, fill=_INK, width=2 * _SCALE)
    d.line(_p(9, 4.1, 4.5, 4.1), fill=_INK, width=2 * _SCALE)
    d.line(_p(9, 14.9, 3, 14.9), fill=_INK, width=2 * _SCALE)
    _arrow_head(d, (0.6, 4.1), (-1, 0), _ACCENT, 4.0)


def _add(d):
    d.line(_p(8, 2, 8, 14), fill=_INK, width=3 * _SCALE)
    d.line(_p(2, 8, 14, 8), fill=_INK, width=3 * _SCALE)


def _close(d):
    d.line(_p(3, 3, 13, 13), fill=_STOP, width=3 * _SCALE)
    d.line(_p(13, 3, 3, 13), fill=_STOP, width=3 * _SCALE)


def _trash(d):
    d.line(_p(1.5, 3.5, 14.5, 3.5), fill=_INK, width=_W)
    d.rectangle(_p(6, 1, 10, 3.5), outline=_INK, width=_SCALE)
    d.polygon(_p(3, 5, 13, 5, 12, 15, 4, 15), outline=_INK, width=_W)
    for x in (6.2, 9.8):
        d.line(_p(x, 7.5, x, 12.5), fill=_ACCENT, width=_SCALE)


def _edit(d):
    d.polygon(_p(11, 1.5, 14.5, 5, 6, 13.5, 2.5, 10), fill=_INK)
    d.polygon(_p(2.5, 10, 6, 13.5, 1, 15), fill=_ACCENT)
    d.line(_p(9.5, 3, 13, 6.5), fill=(255, 255, 255, 230), width=_SCALE)


def _split(d):
    _curve(d, _lorentz(5, 10, 1.3), _INK, _SCALE + 2)
    _curve(d, _lorentz(11, 8, 1.3), _INK, _SCALE + 2)
    for y in (1, 5, 9, 13):
        d.line(_p(8, y, 8, y + 2.2), fill=_ACCENT, width=_W)


def _link(d):
    d.rounded_rectangle(_p(0.8, 5, 9.5, 11), radius=3 * _SCALE, outline=_INK, width=2 * _SCALE)
    d.rounded_rectangle(_p(6.5, 5, 15.2, 11), radius=3 * _SCALE, outline=_ACCENT, width=2 * _SCALE)


def _anchor(d):
    d.ellipse(_p(6, 0.8, 10, 4.8), outline=_INK, width=_W)
    d.line(_p(8, 4.8, 8, 14.5), fill=_INK, width=2 * _SCALE)
    d.line(_p(4.5, 7, 11.5, 7), fill=_INK, width=_W)
    d.arc(_p(2, 6, 14, 15), start=20, end=160, fill=_ACCENT, width=2 * _SCALE)


def _align(d):
    _curve(d, _lorentz(8, 6, 1.1, base=7), _INK, _SCALE + 2)
    _curve(d, _lorentz(8, 6, 1.1, base=15), _ACCENT, _SCALE + 2)
    d.line(_p(8, 0.5, 8, 15.5), fill=(90, 90, 90, 160), width=_SCALE)


def _baseline(d):
    pts = [(1, 13), (3, 12.6), (4, 4), (5, 12.2), (7, 11.6), (8.5, 6.5), (10, 11), (12, 10.5),
           (13, 3), (14, 10.2), (15, 10)]
    _curve(d, pts, _INK, _SCALE + 2)
    for x0 in (1, 4.6, 8.2, 11.8):
        x1 = x0 + 2.2
        y0, y1 = 13.8 - 0.25 * (x0 - 1), 13.8 - 0.25 * (x1 - 1)
        d.line(_p(x0, y0, x1, y1), fill=_ACCENT, width=_W)


def _baseline_correction(d):
    pts = [(1, 13.5), (3, 13.5), (4, 4), (5, 13.5), (7.5, 13.5), (8.5, 7), (9.5, 13.5), (12, 13.5),
           (13, 2), (14, 13.5), (15, 13.5)]
    _curve(d, pts, _INK, _SCALE + 2)
    d.line(_p(1, 15, 15, 15), fill=_ACCENT, width=_W)


def _chart_line(d):
    d.line(_p(1.5, 1, 1.5, 14.5, 15, 14.5), fill=_INK, width=_W, joint='curve')
    _curve(d, [(3.5, 12), (6.5, 8.5), (9, 10), (14, 3)], _ACCENT, 2 * _SCALE)


def _shim(d):
    _curve(d, _bell(8, 7, 3.6), _PALE, _W)
    _curve(d, _lorentz(8, 12.5, 0.8), _INK, _SCALE + 2)


def _integral(d):
    pts = _lorentz(8, 11, 1.6)
    d.polygon([c for x, y in [(4, 14)] + [(x, y) for x, y in pts if 4 <= x <= 12] + [(12, 14)]
               for c in _p(x, y)], fill=(162, 59, 114, 120))
    _curve(d, pts, _INK, _SCALE + 2)
    for x in (4, 12):
        d.line(_p(x, 6, x, 14), fill=_ACCENT, width=_SCALE)


def _noise(d):
    pts = [(1 + 0.7 * i, 11 + (1.4 if i % 2 else -1.4) * (0.6 + 0.4 * ((i * 7) % 3) / 2))
           for i in range(21)]
    _curve(d, pts, _INK, _SCALE + 1)
    d.line(_p(1, 3, 15, 3), fill=_ACCENT, width=_W)
    for x in (1, 15):
        d.line(_p(x, 1.2, x, 5.5), fill=_ACCENT, width=_W)


def _mouse(d):
    d.rounded_rectangle(_p(3.5, 1, 12.5, 15), radius=4.5 * _SCALE, outline=_INK, width=_W)
    d.line(_p(3.5, 6.5, 12.5, 6.5), fill=_INK, width=_SCALE)
    d.line(_p(8, 1, 8, 6.5), fill=_INK, width=_SCALE)
    d.rounded_rectangle(_p(7, 2.6, 9, 5.4), radius=1 * _SCALE, fill=_ACCENT)


# -- states --------------------------------------------------------------------

def _ok(d):
    d.ellipse(_p(1, 1, 15, 15), fill=_OK)
    d.line(_p(4.2, 8.2, 7, 11, 12, 5), fill=(255, 255, 255, 255), width=2 * _SCALE, joint='curve')


def _apply(d):
    d.line(_p(1.8, 8.6, 6, 12.8, 14.2, 3.4), fill=_OK, width=int(2.6 * _SCALE), joint='curve')


def _warning(d):
    d.polygon(_p(8, 1, 15.5, 14.5, 0.5, 14.5), fill=_WARN)
    d.line(_p(8, 5.5, 8, 10), fill=(255, 255, 255, 255), width=2 * _SCALE)
    d.ellipse(_p(7, 11.3, 9, 13.3), fill=(255, 255, 255, 255))


def _wait(d):
    d.line(_p(3, 1.5, 13, 1.5), fill=_INK, width=_W)
    d.line(_p(3, 14.5, 13, 14.5), fill=_INK, width=_W)
    d.polygon(_p(4, 1.5, 12, 1.5, 8, 8, 12, 14.5, 4, 14.5, 8, 8), outline=_INK, width=_SCALE)
    d.polygon(_p(5.5, 14.5, 10.5, 14.5, 8, 11), fill=_ACCENT)
    d.polygon(_p(6, 4, 10, 4, 8, 7), fill=_ACCENT)


_DRAW = {
    # stages
    'visualization': _visualization, 'peak_detection': _detection, 'annotation': _annotation,
    'quantification': _quantification, 'statistics': _statistics,
    # shortcuts under the spectrum
    'signal_list': _signal_list, 'annotation_results': _annotation_results,
    'stocsy': _stocsy, 'deconvolution': _deconvolution,
    # files
    'open': _open, 'folder': _folder, 'save': _save, 'document': _document, 'table': _table,
    'export': _export, 'download': _download, 'database': _database,
    # actions
    'settings': _settings, 'preview': _preview, 'refresh': _refresh, 'undo': _undo,
    'add': _add, 'close': _close, 'trash': _trash, 'edit': _edit, 'split': _split,
    'link': _link, 'anchor': _anchor, 'align': _align, 'baseline': _baseline,
    'baseline_correction': _baseline_correction, 'chart_line': _chart_line, 'shim': _shim,
    'integral': _integral, 'noise': _noise, 'mouse': _mouse,
    # states
    'ok': _ok, 'apply': _apply, 'warning': _warning, 'wait': _wait,
}

NAMES = tuple(_DRAW)


def icon_image(name, *, disabled=False):
    """The picture as a PIL image of SIZE px (grey when ``disabled``)."""
    from PIL import Image
    img, d = _canvas()
    _DRAW[name](d)
    img = img.resize((SIZE, SIZE), Image.LANCZOS)
    if disabled:
        alpha = img.getchannel('A').point(lambda a: a * 55 // 100)
        img = Image.new('RGBA', img.size, _GREY + (0,))
        img.putalpha(alpha)
    return img


def _photo(widget, name, disabled=False):
    """The Tk image, made once per application (kept on its root: an image
    belongs to one Tk interpreter and must stay referenced); None when it
    cannot be made -- the widget then shows its text alone."""
    try:
        root = widget._root()
        cache = root.__dict__.setdefault('_nmr_icons', {})
        if (name, disabled) not in cache:
            from PIL import ImageTk
            cache[(name, disabled)] = ImageTk.PhotoImage(icon_image(name, disabled=disabled),
                                                         master=root)
        return cache[(name, disabled)]
    except Exception:
        return None


def _spec(widget, name, ttk_widget):
    on = _photo(widget, name)
    if on is None:
        return ''
    if not ttk_widget:
        return on
    off = _photo(widget, name, disabled=True)
    return (on, 'disabled', off) if off is not None else on


def icon(parent, name, *, classic=False):
    """Keyword arguments that put the picture before a widget's text:
    ``ttk.Button(parent, text=..., **icon(parent, 'save'))``. ``classic``
    for a tk (not ttk) widget, which takes no grey picture."""
    return {'image': _spec(parent, name, not classic), 'compound': 'left'}


def set_icon(widget, name):
    """Change, or with None remove, the picture of an existing widget (a
    status label whose text changes)."""
    import tkinter.ttk as ttk
    if name is None:
        widget.configure(image='')
        return
    widget.configure(image=_spec(widget, name, isinstance(widget, ttk.Widget)), compound='left')


def menu_icon(menu, name, index='end'):
    """Put the picture before a menu entry (by default the last added)."""
    photo = _photo(menu, name)
    if photo is not None:
        menu.entryconfigure(index, image=photo, compound='left')


def icon_labelframe(parent, text, name, **kw):
    """A ttk.LabelFrame whose title has the picture before it. The title is
    a plain label dressed as the theme's frame title: the theme's own title
    style draws text only."""
    import tkinter.ttk as ttk
    title = ttk.Label(parent, text=text, **icon(parent, name))
    style = ttk.Style(parent)
    for option in ('foreground', 'font'):
        value = style.lookup('TLabelframe.Label', option)
        if value:
            title.configure(**{option: value})
    return ttk.LabelFrame(parent, labelwidget=title, **kw)

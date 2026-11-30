# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)
"""gui.utils.icons on a real Tk: buttons, labels, menus and panel titles."""
import pytest


def test_the_helpers_on_a_real_tk():
    tk = pytest.importorskip('tkinter')
    if not hasattr(tk, 'TclError'):
        pytest.skip('tkinter is stubbed in this session')
    from tkinter import ttk
    from gui.utils.icons import icon, icon_labelframe, menu_icon, set_icon
    try:
        root = tk.Tk()
    except tk.TclError as e:
        pytest.skip(f'no display: {e}')
    root.withdraw()
    try:
        b = ttk.Button(root, text='Save', **icon(root, 'save'))
        spec = b.cget('image')
        assert len(spec) == 3 and str(spec[1]) == 'disabled', 'colour and grey pictures'
        assert str(b.cget('compound')) == 'left'
        c = tk.Button(root, text='Add', **icon(root, 'add', classic=True))
        assert c.cget('image')
        lbl = ttk.Label(root, text='Completed')
        set_icon(lbl, 'ok')
        assert lbl.cget('image')
        set_icon(lbl, None)
        assert not lbl.cget('image')
        m = tk.Menu(root, tearoff=0)
        m.add_command(label='Open')
        menu_icon(m, 'open')
        assert m.entrycget(0, 'image') and m.entrycget(0, 'compound') == 'left'
        lf = icon_labelframe(root, 'Parameters', 'settings', padding=5)
        assert root.nametowidget(lf.cget('labelwidget')).cget('text') == 'Parameters'
        again = icon(root, 'save')['image']
        assert [str(x) for x in again] == [str(x) for x in spec], 'one picture per application'
    finally:
        root.destroy()

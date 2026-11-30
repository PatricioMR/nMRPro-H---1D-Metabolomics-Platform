# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)
"""The pictures of buttons, menus and panel titles are drawn, not emoji, and
a disabled ttk widget gets a grey one."""
import pathlib
import re

import numpy as np
import pytest

from gui.utils.icons import NAMES, SIZE, icon_image

GUI = pathlib.Path(__file__).resolve().parents[2] / 'gui'
# A colour emoji (or a pictograph Windows draws from its emoji font) at the
# start of a widget's or a menu entry's text.
_EMOJI_TEXT = re.compile(r'''\b(?:text|label)\s*=\s*\(?\s*f?['"]\s*'''
                         r'''[\U0001F300-\U0001FAFF☀-⛿✀-✒✔-✖'''
                         r'''✘-➿⬀-⯿⌀-⏿↩]''')
# Marks of the data that stay characters: they name what a table shows.
_KEPT_MARKS = '✓✗✕★✎☑☐'


@pytest.mark.parametrize('name', NAMES)
def test_every_picture_is_drawn_at_the_button_size(name):
    img = icon_image(name)
    assert img.size == (SIZE, SIZE) and img.mode == 'RGBA'
    assert img.getchannel('A').getbbox() is not None


@pytest.mark.parametrize('name', NAMES)
def test_the_disabled_picture_is_grey_and_fainter(name):
    on, off = np.asarray(icon_image(name)), np.asarray(icon_image(name, disabled=True))
    seen = off[off[..., 3] > 0]
    assert len(seen) and (seen[:, 0] == seen[:, 1]).all() and (seen[:, 1] == seen[:, 2]).all()
    assert off[..., 3].max() < on[..., 3].max()


def test_no_widget_or_menu_text_starts_with_an_emoji():
    found = []
    for p in GUI.rglob('*.py'):
        for i, line in enumerate(p.read_text(encoding='utf-8').splitlines(), 1):
            m = _EMOJI_TEXT.search(line)
            if m and line[m.end() - 1] not in _KEPT_MARKS:
                found.append(f'{p.relative_to(GUI)}:{i}: {line.strip()}')
    assert not found, 'use gui.utils.icons instead:\n' + '\n'.join(found)

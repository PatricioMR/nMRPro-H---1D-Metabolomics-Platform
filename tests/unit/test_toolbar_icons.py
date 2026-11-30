# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)
"""The pictures of the stage and shortcut buttons are drawn, not emoji, and
a disabled shortcut gets a grey one."""
import pytest

from gui.utils.toolbar_icons import NAMES, SIZE, icon_image

SHORTCUTS = ('signal_list', 'annotation_results', 'stocsy', 'deconvolution')


@pytest.mark.parametrize('name', NAMES)
def test_every_picture_is_drawn_at_the_button_size(name):
    img = icon_image(name)
    assert img.size == (SIZE, SIZE) and img.mode == 'RGBA'
    assert img.getchannel('A').getbbox() is not None


def test_the_shortcuts_under_the_spectrum_have_pictures():
    assert set(SHORTCUTS) <= set(NAMES)


@pytest.mark.parametrize('name', SHORTCUTS)
def test_the_disabled_picture_is_grey_and_fainter(name):
    on, off = icon_image(name), icon_image(name, disabled=True)
    seen = [px for px in off.getdata() if px[3]]
    assert seen and all(r == g == b for r, g, b, _a in seen)
    assert max(off.getchannel('A').getdata()) < max(on.getchannel('A').getdata())


def test_an_unknown_name_has_no_picture():
    assert icon_image('nope') is None

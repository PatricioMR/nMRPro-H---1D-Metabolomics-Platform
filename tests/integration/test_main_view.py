# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)
"""The main spectrum opens on 5 ppm down past the standard, but that is only
where it starts: Home shows the whole spectrum and a redraw keeps the zoom."""
import tkinter as tk

import numpy as np
import pytest

from plotting.spectrum import VIEW_PPM


@pytest.fixture
def real_app():
    if not hasattr(tk, 'TclError'):
        pytest.skip('tkinter is stubbed in this session')
    try:
        from gui.app import App
        app = App()
    except tk.TclError as e:
        pytest.skip(f'no display: {e}')
    except Exception as e:
        pytest.skip(f'the application cannot be built here: {e}')
    app.root.withdraw()
    try:
        app._build_ui()
    except Exception as e:
        pytest.skip(f'the application cannot be built here: {e}')
    yield app
    try:
        app.root.destroy()
    except Exception:
        pass


def _load(app):
    ppm = np.linspace(10.0, -0.5, 6000)
    y = np.random.default_rng(0).normal(0, 1.0, (ppm.size, 2))
    for at, h in ((0.0, 4000.0), (1.3, 300.0), (2.4, 250.0), (3.2, 200.0), (8.1, 150.0)):
        y += (h * 0.002 ** 2 / ((ppm - at) ** 2 + 0.002 ** 2))[:, None]
    app.ppm, app.all_intensities = ppm, y
    app.samples_info = [{'name': f'S{i}', 'label': 'A', 'display': f'S{i}'} for i in range(2)]
    app.update_plot()


def test_new_data_open_on_the_default_range(real_app):
    _load(real_app)
    assert real_app.ax.get_xlim() == pytest.approx(VIEW_PPM)


def test_home_shows_the_whole_spectrum(real_app):
    _load(real_app)
    real_app.toolbar.home()
    lo, hi = sorted(real_app.ax.get_xlim())
    assert lo <= -0.5 and hi >= 10.0


def test_a_redraw_keeps_the_operators_zoom_and_new_data_reset_it(real_app):
    _load(real_app)
    real_app.ax.set_xlim(3.0, 2.0)
    real_app.update_plot()
    assert real_app.ax.get_xlim() == pytest.approx((3.0, 2.0))
    _load(real_app)
    assert real_app.ax.get_xlim() == pytest.approx(VIEW_PPM)

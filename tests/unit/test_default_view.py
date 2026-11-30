# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)
"""The main spectrum opens on the standard up to the water, high enough for
most peaks rather than for the tallest."""
import numpy as np
import pytest

from plotting.spectrum import VIEW_HEADROOM, VIEW_PPM, default_view


def _lor(ppm, at, h, w=0.002):
    return h * w ** 2 / ((ppm - at) ** 2 + w ** 2)


def _study():
    rng = np.random.default_rng(0)
    ppm = np.linspace(10.0, -0.5, 40000)
    y = rng.normal(0, 1.0, ppm.size)
    y += _lor(ppm, 0.0, 5000.0)                       # the standard
    y += _lor(ppm, 4.75, 20000.0)                     # water
    for i, at in enumerate(np.linspace(0.8, 4.2, 20)):
        y += _lor(ppm, at, 100.0 + 10.0 * i)          # 100 ... 290
    return ppm, np.column_stack([y, 0.9 * y])


def test_x_runs_from_the_water_down_past_the_standard_high_to_low():
    ppm, y = _study()
    xlim, _ = default_view(ppm, y, excluded=[(4.5, 5.0)])
    assert xlim == (VIEW_PPM[0], VIEW_PPM[1]) and xlim[0] > xlim[1]


def test_y_is_set_by_most_peaks_not_by_the_standard_or_the_water():
    ppm, y = _study()
    _, (bottom, top) = default_view(ppm, y, excluded=[(4.5, 5.0)])
    heights = 100.0 + 10.0 * np.arange(20)
    assert top == pytest.approx(VIEW_HEADROOM * np.percentile(heights, 90), rel=0.05)
    assert bottom < 0 < top < 1000


def test_spectrum_outside_the_range_is_clipped_to_the_data():
    ppm = np.linspace(3.0, 1.0, 500)
    xlim, _ = default_view(ppm, np.zeros(500))
    assert xlim == (3.0, 1.0)


def test_no_peaks_leaves_y_to_matplotlib():
    ppm = np.linspace(5.0, 0.0, 500)
    assert default_view(ppm, np.zeros((500, 2)))[1] is None

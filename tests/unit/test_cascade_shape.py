# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)

"""The cascade's shape agreement: signals weighted by their height, the
faint ones not heard."""
import math

from processing.quant_cascade import CASCADE_SHAPE_MIN_SNR, shape_agreement


def test_weighted_by_height_and_faint_signals_left_out():
    r = shape_agreement([(1.0, 30.0, 0.9), (2.0, 10.0, 0.1),
                         (3.0, CASCADE_SHAPE_MIN_SNR - 1, -1.0)])
    assert math.isclose(r, (30 * 0.9 + 10 * 0.1) / 40)


def test_nothing_clear_is_no_verdict():
    assert shape_agreement([(1.0, 2.0, 0.9)]) is None
    assert shape_agreement(None) is None
    assert shape_agreement([(1.0, 20.0, float('nan'))]) is None

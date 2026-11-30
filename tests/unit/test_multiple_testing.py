# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)
"""Benjamini-Hochberg q-values."""
import math

import pytest

from processing.multiple_testing import bh_fdr


def test_known_values_in_the_order_given():
    # p sorted 0.01, 0.02, 0.03, 0.04 (m = 4): 0.04, 0.04, 0.04, 0.04
    assert bh_fdr([0.04, 0.01, 0.03, 0.02]) == pytest.approx([0.04] * 4)
    assert bh_fdr([0.001, 0.5]) == pytest.approx([0.002, 0.5])


def test_q_never_falls_as_p_rises_and_never_exceeds_one():
    q = bh_fdr([0.9, 0.8, 0.01, 0.6])
    order = sorted(range(4), key=[0.9, 0.8, 0.01, 0.6].__getitem__)
    assert all(q[a] <= q[b] for a, b in zip(order, order[1:]))
    assert max(q) <= 1.0


def test_nan_is_not_a_test():
    q = bh_fdr([0.01, float('nan'), 0.02])
    assert math.isnan(q[1]) and q[0] == pytest.approx(0.02) and q[2] == pytest.approx(0.02)

# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)

"""Correcting many p-values at once.

Benjamini Y, Hochberg Y. Controlling the false discovery rate: a practical
and powerful approach to multiple testing. J R Stat Soc B 1995;57:289-300.
"""
from __future__ import annotations

import math


def bh_fdr(pvalues) -> list:
    """Benjamini-Hochberg q-values, in the order given; NaN stays NaN and is
    not counted among the tests.

    Step-up: q_i = min over j >= i of p_j * m / j, over the p-values sorted
    ascending, so q never falls as p rises and tied p-values share one q.
    """
    p = [float(v) for v in pvalues]
    ok = sorted((i for i, v in enumerate(p) if math.isfinite(v)), key=lambda i: p[i])
    m = len(ok)
    q = [float('nan')] * len(p)
    running = 1.0
    for rank in range(m, 0, -1):
        i = ok[rank - 1]
        running = min(running, p[i] * m / rank)
        q[i] = running
    return q

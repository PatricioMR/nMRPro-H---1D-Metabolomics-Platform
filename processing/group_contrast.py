# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)

"""Whether the groups of a study differ on one analyte.

The one-way ANOVA (Fisher RA. Statistical Methods for Research Workers.
Oliver and Boyd, 1925) asks whether the group means differ beyond what the
spread within the groups explains: F, its p-value and eta squared, the share
of the variance the groups account for. With two groups it is Student's
t-test. It says that the groups differ, not which pair does. The table
tests every analyte, so its p-values are read as Benjamini-Hochberg q-values
(processing.multiple_testing).

Only measured samples count. A ceiling or an undetected sample has no amount,
and a group with fewer than MIN_MEASURED measured samples has no spread to
test.
"""
from __future__ import annotations

import math

MIN_MEASURED = 2


def _measured(values, groups) -> dict:
    """``{group: [measured values]}`` of the groups with at least
    MIN_MEASURED of them."""
    out = {}
    for g, idx in groups.items():
        v = [float(values[i]) for i in idx
             if i < len(values) and math.isfinite(float(values[i])) and float(values[i]) > 0]
        if len(v) >= MIN_MEASURED:
            out[g] = v
    return out


def anova(values, groups) -> dict | None:
    """``{'f', 'p', 'eta2', 'groups'}`` of a one-way ANOVA over the groups
    with at least MIN_MEASURED measured values; None with fewer than two
    such groups or no spread to test.

    ``groups`` is ``{group: [sample indices]}``, blanks left out."""
    from scipy import stats
    data = _measured(values, groups)
    if len(data) < 2:
        return None
    f, p = stats.f_oneway(*data.values())
    if not (math.isfinite(f) and math.isfinite(p)):
        return None
    every = [v for vs in data.values() for v in vs]
    grand = sum(every) / len(every)
    total = sum((v - grand) ** 2 for v in every)
    between = sum(len(vs) * (sum(vs) / len(vs) - grand) ** 2 for vs in data.values())
    return {'f': float(f), 'p': float(p), 'eta2': between / total if total > 0 else float('nan'),
            'groups': len(data)}


def q_text(q) -> str:
    """A q-value as the table shows it."""
    if q is None or not math.isfinite(q):
        return '—'
    return '<0.001' if q < 0.001 else f'{q:.3f}'

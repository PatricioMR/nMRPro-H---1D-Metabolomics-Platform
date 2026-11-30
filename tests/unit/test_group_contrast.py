# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)
"""One-way ANOVA between the groups, on the measured samples only."""
import pytest
from scipy import stats

from processing.group_contrast import anova, q_text

NAN = float('nan')


def test_anova_matches_scipy_and_gives_the_share_the_groups_explain():
    v = [1.0, 1.2, 0.9, 2.0, 2.2, 1.9, 3.1, 2.9, 3.0]
    g = {'A': [0, 1, 2], 'B': [3, 4, 5], 'C': [6, 7, 8]}
    res = anova(v, g)
    f, p = stats.f_oneway(v[0:3], v[3:6], v[6:9])
    assert res['f'] == pytest.approx(f) and res['p'] == pytest.approx(p)
    assert 0.95 < res['eta2'] < 1.0 and res['groups'] == 3


def test_two_groups_anova_is_the_t_test():
    v = [1.0, 1.3, 0.8, 1.9, 2.4, 2.0]
    res = anova(v, {'A': [0, 1, 2], 'B': [3, 4, 5]})
    assert res['p'] == pytest.approx(stats.ttest_ind(v[:3], v[3:]).pvalue)


def test_only_measured_samples_count():
    """A ceiling or 'n.d.' comes in as NaN; zero is no amount either."""
    v = [NAN, 2.0, 4.0, 0.0, 3.0, 3.5]
    res = anova(v, {'A': [0, 1, 2], 'B': [3, 4, 5]})
    assert res['p'] == pytest.approx(stats.f_oneway([2.0, 4.0], [3.0, 3.5]).pvalue)


def test_a_group_without_two_measured_samples_is_left_out():
    v = [1.0, 1.2, 5.0, NAN, 2.0, 2.3]
    res = anova(v, {'A': [0, 1], 'B': [2, 3], 'C': [4, 5]})
    assert res['groups'] == 2
    assert anova([1, 1, 5, NAN], {'A': [0, 1], 'B': [2, 3]}) is None


def test_no_spread_is_no_test():
    assert anova([1, 1, 1, 1], {'A': [0, 1], 'B': [2, 3]}) is None


def test_q_text():
    assert q_text(0.0004) == '<0.001' and q_text(0.0123) == '0.012' and q_text(None) == '—'

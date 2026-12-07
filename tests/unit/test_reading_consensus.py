# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)

"""Two readings of one study: what both quantify keeps its best confidence;
what only one does is a candidate one dot lower; an analyst's Good mark is
not overruled by the reading that never saw it."""
from processing.reading_consensus import combine_readings


def _row(mid, dots, *, nq=False, conc=1.0, is_is=False):
    return {'hmdb_id': mid, '_confidence': 0 if nq else dots,
            '_not_quantified': nq, '_is_is': is_is, 'conc': conc,
            'status': {3: '●●●', 2: '●●○', 1: '●○○'}.get(dots, 'n.q.')}


def _by_id(rows):
    return {r['hmdb_id']: r for r in rows}


def test_both_readings_keep_the_complete_ones_row_at_the_mean_confidence_up():
    out = _by_id(combine_readings(
        [_row('A', 3, conc=1.0), _row('B', 3), _row('C', 1)],
        [_row('A', 2, conc=2.0), _row('B', 1), _row('C', 1)]))
    a = out['A']
    assert a['_confidence'] == 3 and a['status'] == '●●●'
    assert a['conc'] == 2.0                       # measured on every line
    assert 'both readings' in a['_reading']
    assert out['B']['_confidence'] == 2           # three and one: two
    assert out['C']['_confidence'] == 1


def test_one_reading_only_is_one_dot_lower_and_never_under_one():
    s = [_row('A', 3), _row('B', 1)]
    f = [_row('C', 2), _row('D', 1, nq=True)]
    out = _by_id(combine_readings(s, f))
    assert out['A']['_confidence'] == 2 and out['A']['status'] == '●●○'
    assert out['B']['_confidence'] == 1
    assert out['C']['_confidence'] == 1
    assert out['D']['_not_quantified']
    assert 'only one of the two readings' in out['A']['_reading']


def test_rows_are_copied_and_the_standard_passes_through():
    s = [_row('A', 2), _row('IS', 0, is_is=True)]
    f = [_row('A', 2), _row('IS', 0, is_is=True)]
    out = combine_readings(s, f)
    assert '_reading' not in s[0] and '_reading' not in f[0]
    assert any(r['_is_is'] for r in out)


def test_a_good_mark_is_not_overruled_by_the_reading_that_never_saw_it():
    out = _by_id(combine_readings([], [_row('A', 2)], trusted_ids={'A'}))
    assert out['A']['_confidence'] == 2 and '_reading' not in out['A']


def _cascade(mid, dots, score):
    return {**_row(mid, dots), '_by_cascade': True, '_cascade': {'score': score}}


def test_a_cascade_row_both_readings_scored_enough_is_raised_to_two_and_no_further():
    out = _by_id(combine_readings(
        [_row('A', 1), _row('B', 1), _cascade('C', 1, 0.9)],
        [_cascade('A', 1, 0.45), _cascade('B', 1, 0.35), _row('D', 1)]))
    assert out['A']['_confidence'] == 2 and out['A']['status'] == '●●○'
    assert 'both readings' in out['A']['_reading']
    assert out['B']['_confidence'] == 1            # under the bar
    assert out['C']['_confidence'] == 1            # one reading only: no raise
    assert out['D']['_confidence'] == 1


def _shaped(mid, dots, score, rs):
    row = _cascade(mid, dots, score)
    row['_cascade']['shape_r'] = [(1.0 + i, 20.0, r) for i, r in enumerate(rs)]
    return row


def test_a_two_dot_cascade_row_without_its_shape_goes_to_one():
    out = _by_id(combine_readings(
        [_row('A', 2), _row('B', 2), _row('C', 2)],
        [_shaped('A', 2, 0.8, [0.2, 0.3]), _shaped('B', 2, 0.8, [0.7, 0.9]),
         _cascade('C', 2, 0.8)]))
    assert out['A']['_confidence'] == 1 and out['A']['status'] == '●○○'
    assert 'both readings' in out['A']['_reading']
    assert out['B']['_confidence'] == 2
    assert out['C']['_confidence'] == 2            # no shape measured: kept


def test_a_raised_cascade_row_is_still_asked_its_shape():
    out = _by_id(combine_readings([_row('A', 1)], [_shaped('A', 1, 0.5, [0.1])]))
    assert out['A']['_confidence'] == 1

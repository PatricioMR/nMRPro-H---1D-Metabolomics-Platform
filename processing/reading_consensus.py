# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)
# processing/reading_consensus.py
"""Two readings of one study, and what they agree on.

The study is read twice, by the same engine: once on the lines the samples
show one by one (detection's per-sample union -- the reading the engine was
built and tuned on) and once on every line the mean of the samples shows,
shoulders included (ADR-110). Neither is the better reading on its own. On
the virtual bench's tube of 100 the complete list measures better (median
error 15-18% -> 11-13%) but identifies worse: identity is read from where
peaks coincide with a reference, and a complete list offers a stranger
more coincidences. A stranger elected on a borderline coincidence in one
reading seldom is in the other; an analyte really in the tube is found by
both.

So the two are combined analyte by analyte:

* quantified by both -- the complete reading's row (every resolved line
  measured), at the mean of the two confidences rounded up: the higher one
  where they agree or differ by a dot, two dots where one reading says
  three and the other one;
* quantified by one only -- that reading's row, one dot lower, never under
  one: a candidate, said to be one.

Chosen on the training tubes (seeds 3-5 of the tubes of 50 and 100) before
the evaluation tubes (seeds 0-2) were looked at. The higher of the two
confidences, the first choice, put two strangers at three dots on the
training tube of 100 once the complete reading stopped cutting the
internal standard (ADR-111); the rounded-up mean put none, with the same
reals at two dots or more. On the evaluation tubes, real/strangers: tube of
100 reals quantified 254 -> 270, three dots 64/0 -> 77/0, two or more
203/8 -> 210/10; tube of 50 134 -> 142, 44/0 -> 50/0, 92/5 -> 107/5; tube
of 18 52 -> 54, 26/0 -> 30/0, 47/0 -> 50/0. Strangers at one dot nearly
double: what one reading alone finds is a candidate, and is said to be.

A row the cascade took in, quantified by both readings and scored at least
CASCADE_BOTH_READINGS_TWO by the cascade's model, is raised from one dot to
two -- after the two are combined, so nothing downstream (signal links,
STOCSY, the mean of the readings) can carry it to three. Lowering the
cascade's own bar for two dots instead (CASCADE_SCORE_TWO 0.6 -> 0.4) put two
strangers at three dots on the tube of 100 (ADR-114). GISSMO tube of 100,
600 MHz, with the m* cap at two: seeds 3-5 two dots 136/19 -> 148/29 (88 ->
84%), three dots 66/0 unchanged; seeds 0-2 133/10 -> 146/12 (93 -> 92%).
One reading alone at the same scores was 16-36% real and stays at one dot.
Last, a cascade row at two dots whose fitted signals lack their listed shape
goes to one (quant_cascade.CASCADE_SHAPE_TWO, ADR-116).

Agreement between analyses whose errors differ as evidence: Dietterich TG.
Ensemble methods in machine learning. In: Multiple Classifier Systems,
LNCS 1857, Springer 2000:1-15.
"""
from __future__ import annotations

import copy
import math

from processing.quant_cascade import CASCADE_SHAPE_TWO, shape_agreement

STATUS_BY_DOTS = {3: '●●●', 2: '●●○', 1: '●○○'}
SINGLE_READING_PENALTY = 1
CASCADE_BOTH_READINGS_TWO = 0.4

READ_BY_BOTH = ('Found by both readings of the study -- the lines the '
                'samples show one by one and every line their mean shows.')
READ_BY_ONE = ('Found by only one of the two readings of the study ({which}); '
               'the other did not quantify it: one dot less ({was} -> {now}).')
CASCADE_RAISED = ('Quantified by both readings and taken in by the cascade, '
                  'its model scoring it {score:.0f}%: two dots.')
SHAPE_LOWERED = ('Taken in by the cascade, but what it was fitted to has its '
                 'listed shape only to r {r:.2f} (signal by signal, weighted by '
                 'height): one dot.')
WHICH = {'samples': 'the lines the samples show one by one',
         'full': 'every line the mean of the samples shows'}


def _quantified(row) -> bool:
    return (row is not None and not row.get('_not_quantified')
            and not row.get('_is_is'))


def _dots(row) -> int:
    return int(row.get('_confidence') or 0) if _quantified(row) else 0


def _set_dots(row, level, reason) -> None:
    row['_confidence'] = int(level)
    row['status'] = STATUS_BY_DOTS[int(level)]
    row.setdefault('_status_reasons', [])
    row['_status_reasons'] = list(row['_status_reasons']) + [reason]
    row['_reading'] = reason


def _lower_by_shape(row) -> None:
    """A cascade row at two dots whose fitted signals do not have their
    listed shape goes to one (quant_cascade.CASCADE_SHAPE_TWO)."""
    if not _quantified(row) or row.get('_confidence') != 2 or not row.get('_by_cascade'):
        return
    r = shape_agreement((row.get('_cascade') or {}).get('shape_r'))
    if r is not None and r < CASCADE_SHAPE_TWO:
        reading = row.get('_reading')
        _set_dots(row, 1, SHAPE_LOWERED.format(r=r))
        if reading is None:
            row.pop('_reading', None)
        else:
            row['_reading'] = reading


def combine_readings(samples_rows, full_rows, *, trusted_ids=()) -> list:
    """One table from the two readings' rows (``quantify_project`` output
    for each), keyed on the analyte's id. Rows are copied, never changed.

    ``trusted_ids``: analytes the analyst marked Good. The marks are made on
    the complete reading, the one the annotation window shows; the other
    reading never saw them, and a mark is not overruled by its absence."""
    trusted = {str(m) for m in trusted_ids or ()}
    by_s = {str(r.get('hmdb_id')): r for r in samples_rows or ()}
    by_f = {str(r.get('hmdb_id')): r for r in full_rows or ()}
    order = [str(r.get('hmdb_id')) for r in full_rows or ()]
    order += [m for m in (str(r.get('hmdb_id')) for r in samples_rows or ())
              if m not in by_f]
    out = []
    for mid in order:
        s, f = by_s.get(mid), by_f.get(mid)
        if (f or s).get('_is_is'):
            out.append(copy.deepcopy(f or s))
            continue
        ds, df = _dots(s), _dots(f)
        if mid in trusted and df:
            out.append(copy.deepcopy(f))
            continue
        if ds and df:
            row = copy.deepcopy(f)
            _set_dots(row, math.ceil((ds + df) / 2), READ_BY_BOTH)
            score = (row.get('_cascade') or {}).get('score')
            if (row['_confidence'] == 1 and row.get('_by_cascade')
                    and score is not None
                    and float(score) >= CASCADE_BOTH_READINGS_TWO):
                _set_dots(row, 2, CASCADE_RAISED.format(score=100 * float(score)))
                row['_reading'] = READ_BY_BOTH
        elif ds or df:
            row = copy.deepcopy(s if ds else f)
            was = max(ds, df)
            now = max(was - SINGLE_READING_PENALTY, 1)
            _set_dots(row, now, READ_BY_ONE.format(
                which=WHICH['samples' if ds else 'full'],
                was=STATUS_BY_DOTS[was], now=STATUS_BY_DOTS[now]))
        else:
            row = copy.deepcopy(f if f is not None else s)
        _lower_by_shape(row)
        out.append(row)
    return out

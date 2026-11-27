# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)

"""Quantification reads the study twice when detection kept the samples' own
reading, and once -- exactly as before -- when it did not."""
import types

import numpy as np
import pytest

qc = pytest.importorskip('gui.stages._quant_computation')


class _Var:
    def __init__(self, v):
        self.v = v

    def get(self):
        return self.v


def _row(mid, dots):
    return {'hmdb_id': mid, '_confidence': dots, '_not_quantified': False,
            '_is_is': False, 'status': '●' * dots}


def _stage(peaks_samples):
    st = types.SimpleNamespace()
    st.peak_stage = types.SimpleNamespace(
        peaks_samples=peaks_samples, noise_std=1.0,
        min_snr_var=_Var(6.0), min_width_var=_Var(0.004))
    st.app = types.SimpleNamespace(all_intensities=np.zeros((4, 3)),
                                   _last_db_path='x.db')
    st._combine_with_samples_reading = types.MethodType(
        qc._QuantCompMixin._combine_with_samples_reading, st)
    return st


ANN = types.SimpleNamespace(_last_results_args={'db_path': 'x.db'},
                            spectrometer_var=_Var(600.0),
                            annotatable_tiers=lambda: {'Good', 'Average'})
COMMON = {'ppm': np.arange(4.0), 'samples_info': []}


def test_one_reading_only_leaves_the_table_as_it_was():
    rows = [_row('A', 2)]
    out = _stage(None)._combine_with_samples_reading(
        rows, COMMON, ann=ANN, ann_params={'dj_gold_hz': 1.0}, tol=0.05,
        excluded=(), quality_marks={})
    assert out is rows


def test_two_readings_are_combined_and_the_reading_is_annotated_once(monkeypatch):
    import controllers.two_readings as tr
    calls = []
    monkeypatch.setattr(tr, 'annotate_reading',
                        lambda peaks, **kw: calls.append(peaks) or ([], {}))
    monkeypatch.setattr(qc, 'quantify_project',
                        lambda **kw: [_row('A', 2), _row('B', 3)])
    st = _stage([{'rank': 1, 'ppm': 1.0}])
    full = [_row('A', 3), _row('C', 2)]
    kw = dict(ann=ANN, ann_params={'dj_gold_hz': 1.0}, tol=0.05, excluded=(),
              quality_marks={('C', 7): 'good'})
    out = {r['hmdb_id']: r for r in st._combine_with_samples_reading(full, COMMON, **kw)}
    assert out['A']['_confidence'] == 3          # both: the higher
    assert out['B']['_confidence'] == 2          # samples only: one less
    assert out['C']['_confidence'] == 2          # marked Good: kept
    st._combine_with_samples_reading(full, COMMON, **kw)
    assert len(calls) == 1

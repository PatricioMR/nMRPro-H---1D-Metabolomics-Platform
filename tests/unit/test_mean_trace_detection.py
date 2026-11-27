# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)

"""Every line the mean of the samples shows gets a peak and a window of its
own -- the weak one no single sample shows, and the shoulder on a bigger
line's flank, which has no apex at all -- and noise does not.

20 sigma on the mean of 18 samples is ~5 sigma in any one, under the
per-sample gate. On the virtual bench's tube of 100 at 600 MHz only 55-59% of
the lines visible on the mean had a peak; shoulders 56 of 189.
"""
import contextlib
import io

import numpy as np
from scipy.signal import savgol_filter

from processing.peak_detection import (
    _mean_trace_features, detect_peaks, separate_overlapping_peaks)

PPM = np.linspace(6.0, 4.0, 8001)
STEP = abs(PPM[1] - PPM[0])
FWHM = 0.004
LW_PTS = int(round(FWHM / STEP))
N = 18
SIGMA = 1.0
SHOULDER = 5.50 - FWHM


def _lor(c, h, x=PPM):
    g = FWHM / 2.0
    return h * g ** 2 / ((x - c) ** 2 + g ** 2)


def _idx(ppm):
    return int(np.argmin(np.abs(PPM - ppm)))


# Clean lines elsewhere in the spectrum, as any study has: detection reads
# the linewidth off its tallest apices, and a study of one line gives it
# noise apices on that line's flanks to read.
OTHERS = sum(_lor(c, 300.0) for c in (4.20, 4.30, 4.40, 4.80, 4.90, 5.10))


def _study(signal):
    signal = signal + OTHERS
    rng = np.random.default_rng(3)
    X = np.column_stack([signal * rng.lognormal(0, 0.1)
                         + rng.normal(0, SIGMA, PPM.size) for _ in range(N)])
    info = [{'index': i, 'name': f'S{i}', 'label': 'A' if i < N // 2 else 'B'}
            for i in range(N)]
    return X, info


def _peaks(X, info, complete=True):
    with contextlib.redirect_stdout(io.StringIO()):
        det = detect_peaks(PPM, X, noise_std=None, min_snr=6.0,
                           min_distance=0.002, baseline_correct=False,
                           global_align=False, samples_info=info,
                           return_details=True, per_sample_detection=True,
                           detect_shoulders=False, min_group_presence=3,
                           mean_trace_lines=complete)
    return det['peaks']


def _shoulder():
    """A line one linewidth from one three times taller: no maximum of its
    own, a concave bump on the taller one's flank."""
    return _lor(5.50, 400.0) + _lor(SHOULDER, 400.0 / 3)


def test_the_shoulder_really_has_no_apex_of_its_own():
    y = _shoulder()
    i = _idx(SHOULDER)
    seg = y[i - 3:i + 4]
    assert not (seg[3] >= seg).all()
    d2 = -savgol_filter(y, LW_PTS | 1, 3, deriv=2)
    assert d2[i] > 0


def test_a_line_seen_only_on_the_mean_is_detected():
    # ~5 sigma per sample, ~20 on the mean of 18
    X, info = _study(_lor(5.50, 400.0) + _lor(4.60, 5.0))
    found = [p['ppm'] for p in _peaks(X, info)]
    assert any(abs(p - 5.50) < 0.002 for p in found)
    assert any(abs(p - 4.60) < 0.002 for p in found)


def test_a_shoulder_gets_a_peak_and_a_window_of_its_own():
    X, info = _study(_shoulder())
    peaks = _peaks(X, info)
    big = [p for p in peaks if abs(p['ppm'] - 5.50) < 0.3 * FWHM]
    sh = [p for p in peaks if abs(p['ppm'] - SHOULDER) < 0.3 * FWHM]
    assert len(big) == 1 and len(sh) == 1
    big, sh = big[0], sh[0]
    for p, other in ((big, sh), (sh, big)):
        lo, hi = sorted((p['start_idx'], p['end_idx']))
        assert not lo < other['index'] < hi
    # the cut between them is not on the shoulder's own point
    assert min(abs(sh['start_idx'] - sh['index']),
               abs(sh['end_idx'] - sh['index'])) >= 2


def test_the_cut_between_a_line_and_its_shoulder_is_between_them():
    y = _shoulder()
    a, b = _idx(5.50), _idx(SHOULDER)
    seps = separate_overlapping_peaks(y, [a, b], PPM, noise_std=0.1,
                                      shoulder_cuts=True)
    left, right = sorted(seps, key=lambda p: p['index'])
    assert left['end_idx'] == right['start_idx']
    assert left['index'] + 1 < left['end_idx'] < right['index'] - 1


def test_noise_alone_makes_about_one_feature_per_spectrum():
    rng = np.random.default_rng(7)
    got = [len(_mean_trace_features(rng.normal(0, 1.0, 70_000), [], 29,
                                    noise_sigma=1.0)) for _ in range(5)]
    assert sum(got) <= 8


def test_the_valley_between_two_lines_is_not_a_line():
    # flanked by two convex skirts, the valley is a curvature maximum too
    x = np.linspace(6.0, 4.0, 8001)
    y = (_lor(5.50, 2000.0, x) + _lor(5.50 - 4 * FWHM, 2000.0, x)
         + np.random.default_rng(2).normal(0, 1.0, x.size))
    got = _mean_trace_features(y, [], LW_PTS, noise_sigma=1.0)
    a, b = _idx(5.50) + LW_PTS // 2, _idx(5.50 - 4 * FWHM) - LW_PTS // 2
    assert not any(a < i < b for i in got)


def test_a_feature_beside_a_kept_apex_is_that_apex():
    y = _lor(5.50, 400.0) + np.random.default_rng(0).normal(0, 0.1, PPM.size)
    apex = _idx(5.50)
    assert not _mean_trace_features(y, [apex], LW_PTS, noise_sigma=0.1)


def test_the_bar_is_on_the_mean_trace_s_own_noise():
    y = np.random.default_rng(1).normal(0, 1.0, PPM.size)
    got = _mean_trace_features(y + _lor(4.60, 1.0), [], LW_PTS,
                               noise_sigma=1.0)
    assert not any(abs(PPM[i] - 4.60) < 0.002 for i in got)
    got = _mean_trace_features(y + _lor(5.00, 10.0), [], LW_PTS,
                               noise_sigma=1.0)
    assert any(abs(PPM[i] - 5.00) < 0.002 for i in got)


def test_a_shoulder_is_said_to_be_one_and_identifies_nobody():
    """Listed, windowed and fitted, but the cascade does not take a shoulder
    as an analyte's own apex (quant_shared: a shoulder identifies nobody)."""
    from processing.peak_detection import FOUND_ON_MEAN, as_app_peak
    from processing.quant_engine import _identifies
    X, info = _study(_shoulder())
    peaks = [as_app_peak(p) for p in _peaks(X, info)]
    sh = next(p for p in peaks if abs(p['ppm'] - SHOULDER) < 0.3 * FWHM)
    big = next(p for p in peaks if abs(p['ppm'] - 5.50) < 0.3 * FWHM)
    assert sh['shoulder'] and sh['found_on'] == FOUND_ON_MEAN
    assert not big['shoulder']
    assert not _identifies(sh) and _identifies(big)


def test_the_samples_own_reading_has_no_shoulder():
    """The reading the samples give one by one is detection as it was:
    the shoulder only the mean shows is not in it (ADR-111)."""
    X, info = _study(_shoulder())
    found = [p['ppm'] for p in _peaks(X, info, complete=False)]
    assert not any(abs(p - SHOULDER) < 0.3 * FWHM for p in found)


def test_a_very_tall_line_that_wanders_between_samples_stays_one_window():
    """The internal standard: thousands of sigma, its position moving a
    fraction of a linewidth between samples, so the mean is not quite a
    Lorentzian. The complete reading must not cut it -- a 'shoulder' on it,
    or its per-sample apex taken for a second line, halved its area and
    doubled every concentration (tube of 50, seeds 0 and 5)."""
    rng = np.random.default_rng(5)
    cols = [_lor(5.0 + rng.normal(0, 0.0004), 20000.0) + OTHERS
            + rng.normal(0, SIGMA, PPM.size) for _ in range(N)]
    X = np.column_stack(cols)
    info = [{'index': i, 'name': f'S{i}', 'label': 'A' if i < N // 2 else 'B'}
            for i in range(N)]
    win = {}
    for complete in (False, True):
        near = [p for p in _peaks(X, info, complete=complete)
                if abs(p['ppm'] - 5.0) < 6 * FWHM]
        assert len(near) == 1, (complete, [p['ppm'] for p in near])
        win[complete] = (near[0]['start_idx'], near[0]['end_idx'])
    assert win[True] == win[False]

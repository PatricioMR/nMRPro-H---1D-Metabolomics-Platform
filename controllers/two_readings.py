# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)
# controllers/two_readings.py
"""The second reading of a study: the lines its samples show one by one.

Detection lists every line the mean of the samples shows (ADR-110) and the
annotation window works on that list. Quantification also reads the study
on the samples' own lines -- the list detection made before -- annotated
by the application's own passes without a window, and keeps what the two
readings agree on (processing.reading_consensus).
"""
from __future__ import annotations

from processing.sample_selection import included_sample_indices
from processing.stocsy import compute_peak_correlation_matrix


def annotate_reading(peaks, *, ppm, intensities, samples_info, db_path,
                     field_mhz, tolerance_ppm, noise_std, min_snr,
                     min_distance_ppm, excluded_regions=(), tiers=None,
                     params=None):
    """``(metabolites, params)`` for ``peaks``, annotated exactly as the
    window annotates its own list, with the STOCSY matrix of these peaks."""
    from controllers.headless_annotation import annotate
    n = intensities.shape[1] if getattr(intensities, 'ndim', 1) == 2 else 1
    incl = included_sample_indices(samples_info, n)
    corr = (compute_peak_correlation_matrix(peaks, included=incl)
            if len(incl) >= 3 else {})
    kw = {} if tiers is None else {'tiers': tuple(tiers)}
    return annotate(peaks, ppm, intensities, samples_info, db_path=db_path,
                    field_mhz=float(field_mhz), tolerance_ppm=tolerance_ppm,
                    noise_std=float(noise_std or 0.0),
                    min_snr=float(min_snr or 0.0),
                    min_distance_ppm=float(min_distance_ppm or 0.0),
                    excluded_regions=list(excluded_regions or ()),
                    params=params, peak_correlation=corr,
                    n_samples_correlated=n, **kw)


def manual_good_ids(quality_marks) -> set:
    """Analytes the analyst marked Good on any signal."""
    return {str(k[0]) for k, v in (quality_marks or {}).items()
            if str(v).lower() == 'good'}

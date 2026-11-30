# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)
"""A bench study written out as a project opens with the settings it was
measured with: the application's defaults, read back by the project loader."""
import numpy as np

from controllers.analysis_defaults import DETECTION, QUANTIFICATION
from processing.spectral_regions import WATER_REGION


def _state():
    from validation import mixture_bench as mb
    from validation.export_bench_projects import project_state
    n = len(mb.SAMPLES)
    prep = {'raw': np.zeros((10, n)), 'excluded': [(5.0, 4.5)], 'noise_std': 1.0,
            'peaks': [], 'params': None, 'mets': []}
    return project_state(prep, [], np.linspace(10, 0, 10), 600.13)


def test_split_shared_windows_opens_as_it_was_measured():
    """Saved under its old key, 'j_resolve'; written False, the project
    opened with the box off while its numbers came from it on."""
    assert _state()['qnt']['j_resolve'] == QUANTIFICATION['split_shared']


def test_the_two_readings_are_saved():
    assert _state()['pd']['two_readings'] == DETECTION['two_readings']


def test_the_water_region_is_the_applications():
    ann = _state()['ann']
    assert (ann['water_lo'], ann['water_hi']) == tuple(WATER_REGION)

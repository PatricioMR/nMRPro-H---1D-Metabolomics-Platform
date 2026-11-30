# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)
# gui/stages/_quant_adapter.py
"""Feeding the new quantification engine from what the stages already hold.

The engine in ``processing.quant_engine`` takes plain data and returns plain
rows. This is the only place that knows about stage objects, Tk variables and
the shapes annotation left behind — so the engine stays testable without a GUI
and this file stays small enough to read.

Two functions, deliberately apart: one gathers the inputs, the other builds the
candidates. The gathering is where a wrong matrix or a missing selection does
its damage, and it should be possible to look at it without reading anything
else.
"""
from __future__ import annotations

import copy
import json

import numpy as np

from processing import signal_links, stocsy_evidence
from processing.annotation_scoring import (
    DJ_GOLD_HZ_DEFAULT, SCORING_DEFAULTS, annotate_drift_spread, is_singlet_like,
    reference_drift, study_drift)
from processing.multiplet_line_selector import multiplet_line_peaks
from processing.quant_engine import canonical_order, quantify, study_position_band
from processing.quant_shared import annotate_fingerprint_counts
from processing.quant_integration import (
    pattern_evidence,
    baseline_anchors, baseline_under_zero, integrate_sample,
    lorentzian_captured_fraction, without_baseline_under_zero)
from processing.quant_concentration import standard_per_proton
from processing.quant_predicted_window import (
    project_drift, project_noise)
from processing.quant_snr import noise_level, representative_snr, window_snr
from processing.spectral_regions import FALLBACK_LINEWIDTH_PPM, measure_linewidth_ppm
from processing.quantification import Candidate, eligible_metabolite_ids
from processing.sample_selection import included_sample_indices
from processing.signal_lines import manual_lines, singlet_on_peak


# A singlet's peak is chosen again, against the study's reference drift, among
# the detected peaks this far from where the database lists it (ppm); a peak
# must stand at least SINGLET_RESELECT_MARGIN_PPM closer to the listing plus
# the drift than the one annotation took, and within SINGLET_RESELECT_REACH_PPM
# of it. False leaves the annotation's choice, the nearest peak to the listing.
SINGLET_RESELECT = True
SINGLET_RESELECT_BAND_PPM = 0.03
SINGLET_RESELECT_MARGIN_PPM = 0.004
SINGLET_RESELECT_REACH_PPM = 0.008


def _unsupported(anchor, lines) -> bool:
    """A signal standing only on lines that only the mean of the samples
    shows (ADR-110): no sample's own detection gave any of them. It does
    not compete for a peak; it goes to the remainders, where the cascade
    asks more of it. Tube of 100, three seeds: two dots 123/12 -> 128/9,
    strangers 56 -> 59 (the remainders take some in)."""
    from processing.peak_detection import FOUND_ON_MEAN
    peaks = [p for p in [anchor, *lines] if p]
    return bool(peaks) and all(p.get('found_on') == FOUND_ON_MEAN for p in peaks)


def reselect_singlets(metabolites, peaks_by_rank):
    """The annotation took, for each listed singlet, the detected peak
    nearest its listing. Where the study's references stand some way from
    their listings (``reference_drift``) the right peak is the one nearest
    the listing plus that shift: in the NMR_Murilo extract the references
    stood +13 mppm, succinate's singlet listed at 2.3913 was matched to the
    peak at 2.3926 (SNR 69) and left the one at 2.4073 (SNR 160) unclaimed.

    Returns ``metabolites`` with the matched peaks of those singlets replaced
    by copies on the better peak; the annotation's own are not touched.
    """
    drift = reference_drift(metabolites)
    if not SINGLET_RESELECT or drift is None or abs(drift) < SINGLET_RESELECT_MARGIN_PPM:
        return metabolites
    common = study_drift(metabolites)
    peaks = [p for p in peaks_by_rank.values() if p.get('rank') is not None]
    out, changed = [], 0
    for met in metabolites or ():
        mps, touched = [], False
        for mp in met.get('matched_peaks') or ():
            db = mp.get('db_ppm')
            if (db is None or mp.get('peak_ppm') is None
                    or mp.get('annotation_quality') == 'bad'
                    or not is_singlet_like(mp.get('type') or mp.get('multiplicity'))):
                mps.append(mp)
                continue
            centre = float(db) + drift
            near = [p for p in peaks
                    if abs(float(p['ppm']) - float(db)) <= SINGLET_RESELECT_BAND_PPM]
            best = min(near, key=lambda p: abs(float(p['ppm']) - centre), default=None)
            if (best is None or best.get('rank') == mp.get('peak_rank')
                    or abs(float(best['ppm']) - centre) > SINGLET_RESELECT_REACH_PPM
                    or abs(float(mp['peak_ppm']) - centre) - abs(float(best['ppm']) - centre)
                    < SINGLET_RESELECT_MARGIN_PPM):
                mps.append(mp)
                continue
            mp2 = singlet_on_peak(mp, best, common)
            mp2['reselected'] = True
            mps.append(mp2)
            touched = True
            changed += 1
        out.append(dict(met, matched_peaks=mps) if touched else met)
    return out if changed else metabolites


def build_candidates(metabolites, peaks_by_rank, *, quality_marks=None,
                     eligible_ids=None, pool=None):
    """One Candidate per annotated signal that is not marked Bad.

    The evidence handed over is exactly what ``candidate_key`` reads, so the
    ranking here and the ranking the Annotation Results window shows are the
    same computation on the same numbers. Nothing is recomputed: a signal's ΔJ,
    its line counts and its intensity agreement were settled by the annotation
    search, and asking again would be asking a second time and risking a second
    answer.

    ``pool``, a list when given, receives the signals that do NOT become
    candidates -- marked Bad by the annotation, or of an analyte outside
    ``eligible_ids`` -- except those the analyst marked Bad and those of an
    analyte the fingerprint contradicted. They are what the remainder of a
    resolved window is offered (quant_shared.resolve_residuals): a shape the
    election could not verify line by line may still be the one thing that
    explains what the accepted shapes leave.
    """
    qm = quality_marks or {}
    annotate_drift_spread(metabolites)
    # where a signal is expected in this study: the database position at
    # the study's common drift (quant_shared places an intruder there when
    # detection gave it the owner's line instead of one of its own)
    _common = study_drift(metabolites)
    out = []
    for met in metabolites or ():
        mid = str(met.get('id', met.get('name', '')))
        if not mid:
            continue
        _eligible = eligible_ids is None or mid in eligible_ids
        _contradicted = bool(met.get('_fingerprint_contradictions'))
        from processing import quant_engine as _qe
        _mstar_min = _qe.M_STAR_COMPETE_MIN_GOOD
        _mstar_good = sum(
            1 for _m in met.get('matched_peaks', []) or ()
            if _m.get('peak_rank') is not None
            and str(_m.get('type') or _m.get('multiplicity') or '').lower()
            .strip() == 'm*' and _m.get('annotation_quality') == 'good')
        for mp in met.get('matched_peaks', []) or ():
            rank = mp.get('peak_rank')
            _manual_bad = ((qm.get((mid, rank)) or qm.get((met.get('id'), rank)))
                           == 'bad')
            _is_pattern = (str(mp.get('type') or mp.get('multiplicity') or '')
                           .lower().strip() == 'm*')
            # A complex multiplet never competes for a peak (it holds none
            # it found line by line); with the shapes switch on it is
            # offered to the spectrum's remainders like any refused signal
            # (quant_shared.resolve_residuals), and identified only where a
            # free apex, its own amount and its whole shape agree.
            # The analyst's Good mark on this signal overrides all three: it
            # is the one judgement the search does not have.
            _manual_good = ((qm.get((mid, rank)) or qm.get((met.get('id'), rank)))
                            == 'good')
            # a confirmed m* of an analyte with enough of them competes
            # (quant_engine.M_STAR_COMPETE_MIN_GOOD, held to one dot)
            _mstar = bool(_mstar_min and _is_pattern and rank is not None
                          and _eligible
                          and mp.get('annotation_quality') == 'good'
                          and _mstar_good >= int(_mstar_min))
            lines = multiplet_line_peaks(mp, peaks_by_rank)
            _to_pool = not (_manual_good or _mstar) and (
                (not _eligible) or mp.get('annotation_quality') == 'bad'
                or _is_pattern or _unsupported(peaks_by_rank.get(rank), lines))
            if _to_pool and (pool is None or _manual_bad or _contradicted):
                continue
            _target = pool if _to_pool else out
            # A multiplet judged as a shape (ADR-013) claims no peak: its
            # lines were never found one by one. It carries the fit instead,
            # and the engine measures it from its shape.
            _pf = mp.get('pattern_fit') or {}
            _shape = None
            # Lines the analyst chose are found one by one: the signal is
            # measured on them, not on the shape (processing.signal_lines).
            if (manual_lines(mp) is None
                    and _pf.get('snr') is not None and mp.get('peak_ppm') is not None
                    and mp.get('study_linewidth_hz')
                    and mp.get('pattern_field_mhz')):
                _shape = {
                    'origin_ppm': float(mp['peak_ppm']) - float(
                        mp.get('pattern_centre_offset_ppm') or 0.0),
                    'field_mhz': mp.get('pattern_field_mhz'),
                    'study_linewidth_hz': mp.get('study_linewidth_hz'),
                    'pattern_profile': mp.get('pattern_profile'),
                    'profile_fwhm_hz': mp.get('profile_fwhm_hz'),
                    'pattern_lines': (json.loads(mp['pattern_lines'])
                                      if isinstance(mp.get('pattern_lines'), str)
                                      else mp.get('pattern_lines')),
                    'snr': _pf.get('snr'), 'explained': _pf.get('explained'),
                    'apex_ppms': [l.get('ppm') for l
                                  in (mp.get('predicted_lines') or ())],
                    'apex_rel': [l.get('rel_intensity', 1.0) for l
                                 in (mp.get('predicted_lines') or ())],
                }
            # ...except the one the analyst marked Good on its peak: that peak
            # is this signal, so it is claimed, and the shape still measures it
            if (_shape is not None and _target is out
                    and not (_manual_good or _mstar)):
                rank, lines = None, []
            _target.append(Candidate(
                met_id=mid,
                peak_rank=rank,
                line_ranks=frozenset(p['rank'] for p in lines
                                     if p.get('rank') is not None),
                evidence={
                    'multiplicity': mp.get('type') or mp.get('multiplicity'),
                    'delta_j_hz': mp.get('delta_j_hz'),
                    # How well the reference coupling itself is known, where
                    # the DB measured it. The ranking judges delta-J no finer
                    # than this.
                    'j_sigma_hz': mp.get('j_sigma'),
                    'ppm_diff': mp.get('ppm_diff'),
                    'n_found': mp.get('_n_found_lines'),
                    'n_expected': mp.get('_n_exp_lines'),
                    'intensity_agreement': mp.get('intensity_agreement'),
                    'lines_explained': mp.get('lines_explained'),
                    'lines_covary': mp.get('lines_covary'),
                    'drift_spread_ppm': mp.get('drift_spread_ppm'),
                    'ppm_off_drift': mp.get('ppm_off_drift'),
                    # The corroboration criterion. Annotation measured it; the
                    # election has to see the same number, or the winner here
                    # and the winner the Annotation window shows would be
                    # decided on different evidence.
                    'stocsy_partners': mp.get('stocsy_partners'),
                    'cosine': mp.get('_s_cosine'),
                    'fp_contradicted': mp.get('fp_contradicted'),
                    'fp_consistent': mp.get('fp_consistent'),
                    'fp_checked': mp.get('fp_checked'),
                    'quality': mp.get('annotation_quality'),
                    # whether the analyte may be quantified at all: a signal
                    # in the pool of one that may is owed a row, measured
                    # or not
                    'eligible': _eligible,
                    'manual_quality': (qm.get((mid, rank))
                                       or qm.get((met.get('id'), rank))),
                    'mstar_compete': _mstar,
                    'score': mp.get('composite_score',
                                    mp.get('multiplet_score', 0.0)),
                    **pattern_evidence(mp),
                    'shape_fit': _shape,
                    # The shape the reference measured for this signal,
                    # letter or singlet, for a shared window's fit
                    # (quant_shared): the pure compound's profile placed on
                    # the found lines.
                    'pattern_profile': mp.get('pattern_profile'),
                    'profile_fwhm_hz': mp.get('profile_fwhm_hz'),
                    'pattern_field_mhz': mp.get('pattern_field_mhz'),
                    'db_ppm': mp.get('db_ppm'),
                    'study_drift_ppm': _common,
                    'expected_ppm': (float(mp['db_ppm']) + float(_common)
                                     if _common is not None
                                     and mp.get('db_ppm') is not None
                                     else None),
                    # The reference's lines at the found centre, for the
                    # plots: never integrated, never placed by them.
                    'reference_ppms': [float(l['ppm']) for l
                                       in (mp.get('reference_lines') or ())
                                       if l.get('ppm') is not None],
                },
                payload={'name': met.get('name', mid), 'met': met, 'mp': mp},
            ))
    return out


def _standard_neighbours(ref_peak, other_peaks):
    """The detected peaks that may bound the standard's window.

    A shoulder found only on the mean trace is not one. The rigid alignment
    moves the standard a few mppm in each sample, and the mean of those
    copies has a flank that the curvature reads as a shoulder. On the GISSMO
    composition bench at 600 MHz (tube of 50, composition 202), the per-sample
    DSS apices lay between -4.4 and +2.3 mppm. The mean grew a "shoulder" at
    -3.8 mppm with SNR 510, and the window shrank to +/-1.9 mppm. The DSS area
    fell from 45,000 to 13,000, and every concentration of the study came out
    x2.9. No single spectrum holds that line.
    """
    from processing.peak_detection import FOUND_ON_MEAN
    rank = ref_peak.get('rank')
    return [p for p in (other_peaks or ())
            if p.get('rank') != rank and p.get('ppm') is not None
            and not (p.get('found_on') == FOUND_ON_MEAN and p.get('shoulder'))]


def standard_window(ref_peak, linewidth_ppm=None, other_peaks=()):
    """A window centred on the standard, not one bounded by its neighbours.

    Detection records a peak's extent valley to valley, which for a peak with
    no close neighbour on one side is wildly asymmetric: measured on a
    synthetic study, TSP at 0.0 ppm got ``[-0.0117, +0.7206]`` — its apex at
    1.6% of a window 440 Hz wide, because nothing stood between it and the next
    signal 0.72 ppm away. At one drift setting the apex landed exactly on the
    boundary and half the peak was integrated away, and since every
    concentration is divided by this area, every concentration in that study
    more than doubled.

    Nothing could have shown it from the results: the standard's recovery is
    computed against itself and reads 1.00 whatever the window does.

    So the window is symmetric about the apex and sized by the study's
    linewidth. Five half-widths holds about 87% of a Lorentzian, and the same
    fraction for every signal measured this way, which is what a ratio needs.

    It is shortened only by a real neighbour — half the distance to the nearest
    other detected peak — never by the recorded extent, which is the
    unreliable quantity being corrected. Clamping to that extent instead made
    the window swing between 4.6 and 31.8 Hz across drift settings on the
    synthetic study, since the boundary it clamped to was itself an artefact.
    """
    apex = float(ref_peak.get('ppm', 0.0))
    lw = abs(float(linewidth_ppm or 0.0))
    if lw <= 0:
        lw = abs(float(ref_peak.get('width_ppm', 0.0) or 0.0)) or 0.006
    half = 5.0 * lw
    gaps = [abs(float(p['ppm']) - apex)
            for p in _standard_neighbours(ref_peak, other_peaks)]
    gaps = [g for g in gaps if g > 0]
    if gaps:
        half = min(half, min(gaps) / 2.0)
    return apex - half, apex + half


def standard_areas_from_peak(ref_peak, ppm, intensities, *,
                             local_baseline=True, linewidth_ppm=None,
                             other_peaks=()):
    """The reference's area in every sample, integrated exactly as an analyte.

    The same baseline, and a window centred on the signal — see
    ``standard_window`` for why the recorded extent will not do. A standard
    measured differently from what it standardises is not a standard, and the
    difference goes into every concentration in the study.
    """
    if ref_peak is None:
        return {}
    lo, hi = standard_window(ref_peak, linewidth_ppm, other_peaks)
    arr = np.asarray(intensities, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    anchors = (baseline_anchors(
        lo, hi, [ref_peak.get('ppm')] + [q['ppm'] for q in _standard_neighbours(
            ref_peak, other_peaks)],
        linewidth_ppm, trace=(ppm, arr.mean(axis=1)))
        if local_baseline and linewidth_ppm else None)
    # Corrected for what the window leaves outside, the same way an analyte's
    # area is. Uncorrected, the standard held 94% of its line while a doublet
    # held 83%, and every concentration in the study carried the difference.
    captured = lorentzian_captured_fraction(
        [float(ref_peak.get('ppm', 0.0))], [1.0], lo, hi,
        (linewidth_ppm or 0.0) / 2.0,
        anchors=anchors[:2] if anchors else None) or 1.0
    out = {}
    for s in range(arr.shape[1]):
        a = integrate_sample(ppm, arr[:, s], lo, hi,
                             local_baseline=local_baseline, anchors=anchors)
        if a is not None:
            out[s] = float(a) / captured
    return out


def standard_vector(ref_peak, ppm, intensities, ref_nh, *,
                    external_is_samples=None, local_baseline=True):
    """The standard's area per proton as one value per sample.

    The manual region editor recomputes a single analyte's concentration when
    the analyst drags its window, and it has to divide by exactly what the run
    divided by. Computing its own standard would let one row be measured
    against a different reference than the rest of the table.
    """
    arr = np.asarray(intensities, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    per = standard_per_proton(
        standard_areas_from_peak(ref_peak, ppm, arr,
                                 local_baseline=local_baseline),
        ref_nh, external_samples=external_is_samples)
    if not per:
        return None
    return [float(per.get(s, 0.0)) for s in range(arr.shape[1])]


def sample_groups(samples_info, n_samples=None):
    """``{group: [sample indices]}`` as the analyst labelled them.

    Blanks are not a group. They are the measurement of what the window
    collects without the analyte, and averaging them in with the samples would
    pull every group mean towards the buffer.
    """
    groups = {}
    for i, info in enumerate(samples_info or ()):
        if n_samples is not None and i >= n_samples:
            break
        info = info or {}
        g = info.get('label') or info.get('group') or 'Unknown'
        if str(info.get('type', g)).upper() == 'BLK':
            continue
        groups.setdefault(str(g), []).append(i)
    return groups


def blank_indices(samples_info, n_samples=None):
    """The samples labelled BLK, by the same rule the groups exclude them."""
    out = []
    for i, info in enumerate(samples_info or ()):
        if n_samples is not None and i >= n_samples:
            break
        info = info or {}
        lbl = info.get('label', 'Unknown')
        if str(info.get('type', lbl)).upper() == 'BLK':
            out.append(i)
    return out


def dilution_and_correction(samples_info, group_dilution, n_samples):
    """``(dilution, correction)`` per sample, as two separate mappings.

    They are separate because they enter the calculation at different points:
    the correction factor is always applied, while the dilution cancels in the
    ratio when the standard sits in the sample and does not when it was
    injected on its own. Folding them into one number made that distinction
    impossible to honour.
    """
    dil, corr = {}, {}
    gd = group_dilution or {}
    for i, info in enumerate(samples_info or ()):
        if i >= n_samples:
            break
        info = info or {}
        lbl = info.get('label', 'Unknown')
        c = float(info.get('correction_factor', 1.0) or 1.0)
        dil[i] = float(gd.get(lbl, 1.0)) * c
        corr[i] = c
    return dil, corr


def project_field_mhz(metabolites):
    """The spectrometer frequency annotation ran at, as it wrote on every
    matched peak; None when nothing was matched."""
    for m in metabolites or ():
        for mp in m.get('matched_peaks') or ():
            f = mp.get('pattern_field_mhz')
            if f:
                return float(f)
    return None


def anchor_metabolite_ids(anchor_lines):
    """``_anchor_lines`` is keyed ``(met_id, peak_rank)``; this is the ids."""
    return {str(k[0]) for k in (anchor_lines or {})}


def manual_good_ids(quality_marks):
    return {str(k[0]) for k, v in (quality_marks or {}).items() if v == 'good'}


def gate_manual_marks(metabolites, quality_marks, params):
    """``(marks, refused)``: the analyst's marks with every Good taken off a
    signal that fails ``annotation_scoring.manual_gate`` -- its position or
    its coupling past what the annotation allows -- and ``refused``, one
    ``{'met_id', 'name', 'db_ppm', 'why'}`` per mark taken off. On
    ``metabolites`` (the quantification's own copy) such a signal goes back
    to undecided: the Good the mark wrote on it does not reach the election
    either. Bad marks are kept as they are."""
    from processing.annotation_scoring import manual_gate
    marks = dict(quality_marks or {})
    refused = []
    for met in metabolites or ():
        mid = met.get('id')
        for mp in met.get('matched_peaks') or ():
            rank = mp.get('peak_rank')
            keys = [k for k in ((mid, rank), (str(mid), rank)) if marks.get(k) == 'good']
            if not keys:
                continue
            why = manual_gate(mp, params)
            if why is None:
                continue
            for k in keys:
                marks.pop(k, None)
            mp['annotation_quality'] = None
            refused.append({'met_id': str(mid), 'name': met.get('name', mid),
                            'db_ppm': mp.get('db_ppm'), 'why': why})
    return marks, refused


def baseline_under_zero_text(under) -> str:
    """What a row says when the study's baseline ran under zero
    (``quant_integration.baseline_under_zero``)."""
    return (f"The baseline runs under zero between the peaks ({-under['level_sd']:.0f} noise "
            f"sd under it at {under['ppm']:.2f} ppm): the baseline read between the "
            f"signals was taken out of every sample before anything was measured.")


def manual_refused_reason(item) -> str:
    db = item.get('db_ppm')
    at = f' at {float(db):.3f} ppm' if db is not None else ''
    return (f"The analyst's Good mark on its signal{at} was not applied: {item['why']}. "
            f"A manual mark still answers to J and Δppm.")


ANNOTATION_MANUAL, ANNOTATION_AUTOMATIC = 'Manual', 'Automatic'
MANUAL_KEY = '_annotation_manual'


def mark_analyst_confirmed(rows, quality_marks):
    """Flag the rows of the analytes the analyst confirmed by hand -- a signal
    marked Good in the Annotation Results, or lines saved in the STOCSY
    window, which mark it Good -- so every export says which identities rest
    on the analyst's judgement rather than the search's. Rows changed in
    place."""
    ids = manual_good_ids(quality_marks)
    for r in rows or ():
        if str(r.get('hmdb_id')) in ids:
            r[MANUAL_KEY] = True
        else:
            r.pop(MANUAL_KEY, None)
    return rows


def annotation_column(row) -> str:
    """'Manual' for an analyte the analyst confirmed by hand, else
    'Automatic': the exports' Annotation column."""
    return ANNOTATION_MANUAL if row.get(MANUAL_KEY) else ANNOTATION_AUTOMATIC


# The per-sample fields the engine returns are {sample_index: value}, because
# a sample it could not measure is absent rather than present with a zero.
# Everything downstream — the statistics matrix, the CSV export, the manual
# region editor, the per-sample peak view, the lipidomics path — indexes them
# by position instead, and has since before the engine was rewritten.
#
# Handing a dict to those readers is not a crash so much as a silent lie:
# ``list(a_dict)`` yields its KEYS, so the export would have written 0, 1, 2 in
# the concentration column, and the statistics stage would have raised on a
# slice. One boundary converts, here, because this module is the only one that
# knows both shapes.
_PER_SAMPLE_FIELDS = ('_concs_per_sample', '_areas_per_sample',
                      '_snr_per_sample', '_ceiling_per_sample')


def _as_sample_list(mapping, n_samples):
    """``{index: value}`` as a list of ``n_samples``, NaN where unmeasured.

    NaN and not zero: a sample the analyte was not measured in has no number,
    and a zero there would enter a group mean as a real measurement of nothing.
    """
    if isinstance(mapping, list):
        return mapping
    out = [float('nan')] * int(n_samples)
    for k, v in (mapping or {}).items():
        try:
            i = int(k)
        except (TypeError, ValueError):
            continue
        if 0 <= i < len(out):
            out[i] = bool(v) if isinstance(v, bool) else float(v)
    return out


# What a cell of the table is. MEASURED: the engine's amount. CEILING: the
# engine found nothing in the sample (a zero, or no amplitude) and the cell
# holds the integral of the analyte's reference window there -- everything
# under it, the neighbours' tails too, so an upper bound, not a quantity (on
# the virtual bench 90 % of these stood at or above the true amount).
# NOT_DETECTED: a sample of the study with no number at all (the integral
# found nothing above the baseline either, or a row with no ceiling).
# NOT_MEASURED: the sample is not in the study (a blank, an excluded one).
MEASURED = 'measured'
CEILING = 'ceiling'
NOT_DETECTED = 'n.d.'
NOT_MEASURED = 'NA'


def _sample_concs(row, n_samples):
    """``[concentration]`` for ``n_samples`` samples, NaN where the engine
    has no number."""
    concs = list(row.get('_concs_per_sample') or [])
    out = []
    for i in range(int(n_samples)):
        c = concs[i] if i < len(concs) else float('nan')
        try:
            out.append(float(c))
        except (TypeError, ValueError):
            out.append(float('nan'))
    return out


def reported_cells(row, n_samples):
    """``[(value, kind)]`` -- what the table holds for each of ``n_samples``
    samples, and what kind of number it is.

    The engine's amount where it has a positive one (MEASURED), and where it
    has none, the CEILING its row carries. Writing the engine's zero there
    would say the analyte is absent from a sample of a study that proved it;
    writing a bare number would say it was measured. The kind says which.
    Where not even the integral of the window holds anything, the cell is
    NOT_DETECTED.
    """
    ceil = list(row.get('_ceiling_per_sample') or [])
    inc = row.get('_included')
    inc = None if inc is None else {int(i) for i in inc}
    cells = []
    for i, c in enumerate(_sample_concs(row, n_samples)):
        if np.isfinite(c) and c > 0:
            cells.append((c, MEASURED))
            continue
        ceiling = float(ceil[i]) if i < len(ceil) and ceil[i] == ceil[i] else 0.0
        in_study = i in inc if inc is not None else np.isfinite(c)
        if not in_study:
            cells.append((float('nan'), NOT_MEASURED))
        elif ceiling > 0:
            cells.append((ceiling, CEILING))
        else:
            cells.append((float('nan'), NOT_DETECTED))
    return cells


def reported_values(row, n_samples):
    """``(values, not_detected)`` -- the number the table holds for each of
    ``n_samples`` samples (``reported_cells``), and which of the others are
    'n.d.'. A ceiling is a number here; whether it enters a model as one is
    the statistics' choice (``statistics_values``). Whatever reads the table
    -- the statistics, both exports -- reads it from here."""
    cells = reported_cells(row, n_samples)
    return ([v for v, _k in cells], [k == NOT_DETECTED for _v, k in cells])


def upper_bound_cells(row, n_samples):
    """``[bool]``: samples whose number is a ceiling, not an amount."""
    return [k == CEILING for _v, k in reported_cells(row, n_samples)]


def statistics_values(row, n_samples, censored=True):
    """The column a model reads. With ``censored`` (the default) a cell that
    is not a measurement -- a ceiling -- is NaN,
    and the statistics treat it as any other missing value (filter, then 1/5
    of the metabolite's minimum, ``processing.missing_values``): a ceiling put
    in as an amount was +220 to +260 % on the virtual bench where an analyte
    stands at a twentieth of its other group, and moved a fold change by 2.5
    to 4 times. Without it the table's numbers go in as they are."""
    cells = reported_cells(row, n_samples)
    if not censored:
        return [v for v, _k in cells]
    return [v if k == MEASURED else float('nan') for v, k in cells]


def identity_columns(row):
    """``(confidence, origin, basis)`` of a row as the exports write them.

    The dots are the engine's identity confidence (3 confirmed, 2 supported,
    1 a candidate): a table that carries only the numbers hides that a row at
    one dot may be a stranger. Origin says what produced the number -- an
    integral of a window, a joint fit, the cascade's estimate -- and basis is
    the engine's own reason for the confidence.
    """
    if row.get('_by_cascade'):
        origin = 'Cascade estimate'
    elif row.get('_joint_fit'):
        origin = 'Joint fit'
    elif row.get('_fit_refused'):
        origin = 'Integral (joint fit refused)'
    elif row.get('_deconv') and row.get('_used_j_resolve'):
        origin = 'Window resolved by shape'
    else:
        origin = str(row.get('_integ_mode') or 'Integration')
    dec = row.get('_analyst_decision')
    if dec:
        origin += f' + {dec} by the analyst'
    manual = row.get('_manual_regions') or {}
    if manual:
        origin += f' + window set by hand in {len(manual)} sample(s)'
    conf = row.get('_confidence')
    try:
        conf = int(conf)
    except (TypeError, ValueError):
        conf = ''
    return conf, origin, str(row.get('_identity_why') or '')


def _rows_indexed_by_sample(rows, n_samples):
    for r in rows:
        for key in _PER_SAMPLE_FIELDS:
            if key in r:
                r[key] = _as_sample_list(r.get(key), n_samples)
    return rows


def _for_display(rows, metabolites, peaks_by_rank):
    """Fill in what the table and everything after it read.

    The engine works in metabolite ids, because two analytes can share a
    display name and an id cannot. Names, the annotation hit and the detected
    peak are display concerns, and they belong on this boundary rather than in
    the stage: a caller that gets rows from here should get complete ones.
    """
    name_by_id = {str(m.get('id', '')): m.get('name', m.get('id', ''))
                  for m in (metabolites or ())}
    for r in rows:
        if r.get('_is_is'):
            continue
        mid = str(r.get('hmdb_id', ''))
        r['metabolite'] = name_by_id.get(mid, mid)
        payload = (r.get('_hits') or [None])[0]
        if isinstance(payload, dict) and 'mp' in payload:
            r['_hits'] = [payload['mp']]
        pr = r.get('_peak_rank')
        if pr is not None and pr in peaks_by_rank:
            pk = peaks_by_rank[pr]
            r['_peak'] = pk
            r['start_idx'] = pk.get('start_idx')
            r['end_idx'] = pk.get('end_idx')
    return rows


def quantify_project(*, metabolites, peaks, ppm, intensities, samples_info,
                     ambiguous_ranks=(), quality_marks=None, anchor_lines=None,
                     ref_peak=None, ref_nh=1.0, ref_conc=0.0,
                     ref_name='Internal standard',
                     external_is_samples=None, group_dilution=None,
                     dj_gold_hz=None, annotation_params=None, use_pqn=True,
                     local_baseline=True, proton_correction=True, align=False,
                     subtract_blanks=False, noise_sigma=None,
                     excluded_regions=(), deconvolve=True,
                     quantify_shapes=True, resolve_shared=False,
                     shared_overrides=None, diagnostics=None,
                     singlet_min_snr=None, cascade=False, ppm_band_ppm=None,
                     claim_signals=True, max_disagreement=None,
                     raw_intensities=None, joint_fit=False, progress=None):
    """Quantify one project and return the rows the results window reads.

    ``intensities`` must be the project's corrected matrix — what
    ``app.corrected_intensities()`` returns. Handing the raw one over would
    integrate whatever broad component the baseline model was there to remove,
    and would do it silently, since a raw spectrum integrates to a perfectly
    plausible number.

    Blanks and excluded samples are dropped by the same rule detection uses, so
    a study's three engines cannot disagree about which samples it contains.

    ``diagnostics``, when a dict is passed, comes back holding what the run did
    that the rows cannot show -- see ``quant_engine.quantify``.

    ``cascade`` adds, after the election, the analytes the cascade finds on
    what the quantified ones leave (quant_engine.quantify).

    ``progress`` is the engine's (quant_engine.quantify), told 'prepare'
    first.
    """
    if progress is not None:
        progress('prepare')
    peaks_by_rank = {p.get('rank'): p for p in (peaks or ())
                     if p.get('rank') is not None}
    # A copy of its own: the steps below write their working values onto
    # the metabolites (drift spread, fingerprint verdicts). Written onto the
    # annotation's list, a second run started from the first one's values --
    # the same Mice ISS project quantified 45 analytes, then 39 on every run
    # after, with nothing changed but that. What the last run marked on the
    # annotation's list is the one thing written there, and it goes first.
    annotated = list(metabolites or ())
    signal_links.forget_marks(annotated, quality_marks)
    metabolites = reselect_singlets(
        canonical_order(copy.deepcopy(annotated)), peaks_by_rank)
    arr = np.asarray(intensities, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n_s = arr.shape[1]
    ppm = np.asarray(ppm, dtype=float)
    included = included_sample_indices(samples_info, n_s)
    blanks = blank_indices(samples_info, n_s)
    dilution, correction = dilution_and_correction(
        samples_info, group_dilution, n_s)

    gold = dj_gold_hz
    if gold is None:
        gold = float((annotation_params or {}).get(
            'dj_gold_hz', SCORING_DEFAULTS.get('dj_gold_hz',
                                               DJ_GOLD_HZ_DEFAULT)))

    # the analyst's Good marks, each still held to J and Δppm
    gated_marks, manual_refused = gate_manual_marks(
        metabolites, quality_marks, {**SCORING_DEFAULTS, **(annotation_params or {})})
    if diagnostics is not None:
        diagnostics['manual_refused'] = manual_refused
    eligible = eligible_metabolite_ids(
        metabolites,
        anchor_met_ids=anchor_metabolite_ids(anchor_lines),
        manual_good_ids=manual_good_ids(gated_marks))

    _lw = measure_linewidth_ppm(ppm, arr, peaks) or FALLBACK_LINEWIDTH_PPM
    # A baseline that runs under zero between the peaks is taken out before
    # anything is measured: from zero, the shapes and windows measure the
    # baseline as much as the analyte (ADR-108).
    _peak_ppms = [p.get('ppm') for p in peaks or ()]
    under = baseline_under_zero(
        ppm, arr[:, [i for i in included if 0 <= i < n_s] or list(range(n_s))],
        _peak_ppms, _lw, noise_sigma)
    if under is not None:
        arr = without_baseline_under_zero(ppm, arr, _peak_ppms, _lw)
    if diagnostics is not None:
        diagnostics['baseline_under_zero'] = under
    std_areas = standard_areas_from_peak(ref_peak, ppm, arr,
                                         local_baseline=local_baseline,
                                         linewidth_ppm=_lw,
                                         other_peaks=peaks or ())
    std_snr = None
    if ref_peak is not None and std_areas:
        lo, hi = standard_window(ref_peak, _lw, peaks or ())
        std_snr = representative_snr(window_snr(
            ppm, arr, lo, hi, noise_level([ref_peak], ppm, arr),
            included=included))

    # What the rest of each analyte's fingerprint says about each of its
    # candidate peaks, at the amount that peak implies -- the election's
    # second key after the manual mark (annotation_scoring.candidate_key).
    # Read on the mean of the measured samples with the study's drift.
    if noise_sigma and included:
        _mean = arr[:, [i for i in included if 0 <= i < arr.shape[1]]].mean(axis=1)
        annotate_fingerprint_counts(
            metabolites, ppm, _mean, noise=noise_sigma, linewidth_ppm=_lw,
            drift_ppm=float(study_drift(metabolites) or 0.0),
            excluded_regions=excluded_regions)
    _pool: list = []
    _cands = build_candidates(metabolites, peaks_by_rank,
                              quality_marks=gated_marks,
                              eligible_ids=eligible,
                              pool=_pool if resolve_shared else None)
    rows = _rows_indexed_by_sample(quantify(
        candidates=_cands,
        residual_pool=_pool,
        peaks_by_rank=peaks_by_rank,
        ppm=ppm,
        intensities=arr,
        samples_info=samples_info,
        included=included,
        groups=sample_groups(samples_info, n_s),
        dj_gold_hz=gold,
        ambiguous_ranks=ambiguous_ranks,
        standard_areas=std_areas,
        standard_nh=ref_nh,
        standard_conc=ref_conc,
        standard_name=ref_name,
        standard_ppm=float((ref_peak or {}).get('ppm', 0.0)),
        standard_snr=std_snr,
        external_standard_samples=external_is_samples,
        dilution=dilution,
        correction=correction,
        use_pqn=use_pqn,
        local_baseline=local_baseline,
        proton_correction=proton_correction,
        align=align,
        blank_indices=blanks if subtract_blanks else None,
        # The study's own noise, linewidth and drift, so what is read off a
        # window is this experiment's and not a constant.
        #
        # The caller's sigma comes first because a detected peak carries no
        # 'noise' key -- detection keeps one noise_std for the spectrum, on the
        # stage; the per-peak fallback made project_noise return NaN.
        noise_sigma=(float(noise_sigma)
                     if noise_sigma not in (None, 0)
                     else project_noise(peaks)),
        # Measured on the trace, not from the peaks' recorded widths. Those
        # are valley-to-valley and move with min_distance -- 4.40 to 7.81 Hz
        # across one sweep on one dataset -- so a window padded by them would
        # be wide or narrow according to a detection setting rather than to
        # the spectrum. It is the same measurement the detection panel's
        # resolution warning uses, so the project has one linewidth.
        linewidth_ppm=_lw,
        drift_ppm=project_drift(metabolites),
        # Detection was told to ignore these; nothing measured there is the
        # analyte's.
        excluded_regions=excluded_regions,
        deconvolve=deconvolve,
        quantify_shapes=quantify_shapes,
        resolve_shared=resolve_shared,
        shared_overrides=shared_overrides,
        # the analyst's accept / reject from the deconvolution review ride in
        # the same per-analyte record as the shared-window decisions
        analyst_rejected=[m for m, o in (shared_overrides or {}).items()
                          if (o or {}).get('decision') == 'reject'],
        analyst_accepted=[m for m, o in (shared_overrides or {}).items()
                          if (o or {}).get('decision') == 'accept'],
        diagnostics=diagnostics,
        singlet_min_snr=singlet_min_snr,
        cascade=cascade,
        ppm_band_ppm=(ppm_band_ppm if ppm_band_ppm is not None
                      else study_position_band(metabolites)),
        claim_signals=claim_signals,
        max_disagreement=max_disagreement,
        raw_intensities=raw_intensities,
        joint_fit=joint_fit,
        metabolites=metabolites,
        field_mhz=project_field_mhz(metabolites),
        progress=progress,
    ), n_s)
    if stocsy_evidence.STOCSY_LIFT:
        rows = stocsy_evidence.lift_by_covariation(
            rows, metabolites, peaks, samples_info)
    if signal_links.SIGNAL_LINKS:
        rows = signal_links.apply_links(
            rows, annotated, metabolites, peaks, ppm, arr, samples_info,
            tolerance=float((annotation_params or SCORING_DEFAULTS)['dppm_gold']),
            noise_sigma=(float(noise_sigma) if noise_sigma not in (None, 0)
                         else project_noise(peaks)),
            local_baseline=local_baseline, align=align, manual_marks=quality_marks)
    mark_analyst_confirmed(rows, gated_marks)
    _refused_by_id = {}
    for item in manual_refused:
        _refused_by_id.setdefault(item['met_id'], []).append(manual_refused_reason(item))
    for r in rows:
        for text in _refused_by_id.get(str(r.get('hmdb_id')), ()):
            r.setdefault('_status_reasons', []).append(text)
        if under is not None:
            r['_baseline_under_zero'] = dict(under)
            r.setdefault('_status_reasons', []).append(baseline_under_zero_text(under))
    return _for_display(rows, metabolites, peaks_by_rank)

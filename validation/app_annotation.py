# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)

"""The application's annotation without a window lives in
controllers.headless_annotation; what stays here is the bench's own use of
it: annotating every sample on its own trace."""
from __future__ import annotations

import numpy as np

from controllers.headless_annotation import (  # noqa: F401  (re-exported)
    PASSES, Window, annotate)


# Fields of a peak that place it on the axis, moved together when the peak is
# read at its apex in one sample instead of on the study's reference.
_PPM_FIELDS = ('ppm', 'start_ppm', 'end_ppm', 'cluster_lo_ppm', 'cluster_hi_ppm')
_IDX_FIELDS = ('index', 'start_idx', 'end_idx', 'cluster_lo', 'cluster_hi')


def peaks_of_sample(peaks, s, ppm):
    """The study's peaks as sample ``s`` alone shows them: only those
    detected in it, each moved to its own apex there, with that sample's
    share of the height and area. Ranks are the study's, so a signal
    matched here is the same peak the quantification measures."""
    ppm = np.asarray(ppm, dtype=float)
    step = float(ppm[1] - ppm[0])
    out = []
    for p in peaks:
        pres = p.get('aligned_per_sample')
        if pres is not None and s < len(pres) and not pres[s]:
            continue
        q = dict(p)
        per = p.get('ppm_per_sample')
        delta = (float(per[s]) - float(p['ppm'])
                 if per is not None and s < len(per) else 0.0)
        for k in _PPM_FIELDS:
            if q.get(k) is not None:
                q[k] = float(q[k]) + delta
        dpts = int(round(delta / step)) if step else 0
        for k in _IDX_FIELDS:
            if q.get(k) is not None:
                q[k] = int(np.clip(int(q[k]) + dpts, 0, ppm.size - 1))
        areas = p.get('area_per_sample')
        areas = np.asarray(areas if areas is not None else (), dtype=float)
        if areas.size > s and np.mean(areas) > 0:
            share = max(float(areas[s]) / float(np.mean(areas)), 0.0)
            q['area'] = float(areas[s])
            q['height'] = float(p.get('height', 0.0)) * share
            q['snr'] = float(p.get('snr', 0.0)) * share
        out.append(q)
    return out


def _signal_key(met, mp):
    return (str(met.get('id')), round(float(mp.get('db_ppm') or 0.0), 3))


def annotate_per_sample(peaks, ppm, intensities, samples_info, *,
                        min_group_presence=3, log=lambda *a: None, **kw):
    """Annotate every sample on its own trace, then keep a signal where the
    samples agree.

    Each analytical sample is annotated alone, exactly as ``annotate`` does
    a study, on the peaks it holds at its own apices
    (``peaks_of_sample``). A signal of the study's annotation is then
    accepted where at least ``min_group_presence`` samples of one group
    (all of a smaller group) accepted it -- detection's own presence rule
    -- and Good where that many marked it Good; otherwise it is Bad. A
    sample with an artefact then speaks for itself only, instead of
    entering the trace every verdict is read on.

    The study's annotation is still made: it is the structure the
    quantification reads (lines, windows, anchors), and only the verdicts
    are taken from the samples. A metabolite no study-level match holds
    is taken from the first sample, in index order, that accepted it.

    Returns ``(metabolites, params, votes)``; ``votes`` maps each signal
    to the samples that accepted it and those that marked it Good.
    """
    from processing.sample_selection import included_sample_indices

    X = np.asarray(intensities, dtype=float)
    base, sc = annotate(peaks, ppm, X, samples_info, log=log, **kw)
    incl = included_sample_indices(samples_info, X.shape[1])
    group = {s: samples_info[s].get('label', samples_info[s].get('group', '?'))
             for s in incl}
    sizes = {}
    for g in group.values():
        sizes[g] = sizes.get(g, 0) + 1
    votes, first = {}, {}
    for s in incl:
        info = dict(samples_info[s], index=0)
        mets_s, _ = annotate(peaks_of_sample(peaks, s, ppm), ppm, X[:, [s]],
                             [info], **kw)
        for met in mets_s:
            for mp in met.get('matched_peaks') or ():
                if mp.get('peak_rank') is None:
                    continue
                q = mp.get('annotation_quality')
                if q == 'bad':
                    continue
                v = votes.setdefault(_signal_key(met, mp),
                                     {'accepted': [], 'good': []})
                v['accepted'].append(s)
                if q == 'good':
                    v['good'].append(s)
                first.setdefault(str(met.get('id')), met)
        log(f'  sample {s} ({group[s]}): {len(mets_s)} metabolites')

    def _enough(samples):
        cnt = {}
        for s in samples:
            cnt[group[s]] = cnt.get(group[s], 0) + 1
        return any(n >= min(int(min_group_presence), sizes[g])
                   for g, n in cnt.items())

    def _apply(met):
        for mp in met.get('matched_peaks') or ():
            v = votes.get(_signal_key(met, mp), {'accepted': [], 'good': []})
            mp['_per_sample_accepted'] = list(v['accepted'])
            if _enough(v['good']):
                mp['annotation_quality'] = 'good'
            elif _enough(v['accepted']):
                mp['annotation_quality'] = None
            else:
                mp['annotation_quality'] = 'bad'
                mp.setdefault('_status_reasons', []).append(
                    f'accepted in {len(v["accepted"])} sample(s), fewer than '
                    f'{min_group_presence} of any group')

    in_base = {str(m.get('id')) for m in base}
    for mid in sorted(set(first) - in_base):
        base.append(first[mid])
    for met in base:
        _apply(met)
    return base, sc, votes

"""Matched, descriptive comparisons of strain amplitudes for new studies."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .build import sha


def amplitude_summary(paths, output):
    """Rank amplitudes only where all candidates share source, clocks and window."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    rows = []
    for path in map(Path, paths):
        response = json.loads(path.read_text())
        meta = response.get('metadata', {})
        source = meta.get('source_sha256') or meta.get('source')
        noise = response.get('relative_spectral_noise')
        distortion = response.get('harmonic_distortion_2to5')
        if not source or any(k not in meta for k in ('temperature_K', 'strain_amplitude', 'velocity_seed')):
            raise ValueError(f'Analysis requires prepared-source and condition metadata from case.json: {path}')
        if noise is None or distortion is None or not np.isfinite([noise, distortion]).all():
            raise ValueError(f'A resolved H1 and off-harmonic spectral bins are required: {path}')
        rows.append(dict(polymer=meta.get('polymer', 'custom'), repeat_units=meta.get('repeat_units'),
                         chains=meta.get('chains'), forcefield=json.dumps(meta.get('forcefield'), sort_keys=True),
                         operator=response['operator'], temperature_K=meta['temperature_K'],
                         frequency_GHz=response['frequency_GHz'], prepared_source=source,
                         velocity_seed=meta['velocity_seed'], retained_cycles=response['complete_cycles'],
                         retained_start_ps=response['retained_start_ps'], samples_per_cycle=response['samples_per_cycle'],
                         strain_amplitude=meta['strain_amplitude'], relative_noise=noise, harmonic_distortion=distortion,
                         strain_screen_score=float(np.hypot(noise, distortion)),
                         storage_MPa=response['storage_modulus_MPa'], loss_MPa=response['loss_modulus_MPa'],
                         response=str(path.resolve()), response_sha256=sha(path)))
    frame = pd.DataFrame(rows)
    systems = ['polymer', 'repeat_units', 'chains', 'forcefield', 'operator']
    conditions = ['temperature_K', 'frequency_GHz']
    clocks = ['velocity_seed', 'retained_cycles', 'retained_start_ps', 'samples_per_cycle']
    amplitude = 'strain_amplitude'
    matches = systems + conditions + ['prepared_source']
    if frame.duplicated(matches + [amplitude]).any():
        raise ValueError('Supply one response per prepared source, condition and candidate amplitude.')
    for _, group in frame.groupby(systems, dropna=False):
        n_amplitudes = group[amplitude].nunique()
        matched = group.groupby(conditions + ['prepared_source'], dropna=False)
        if n_amplitudes < 2 or not matched[amplitude].nunique().eq(n_amplitudes).all():
            raise ValueError('Every ranked amplitude must cover the same temperatures, frequencies and prepared sources.')
        if (matched[clocks].nunique() != 1).any().any():
            raise ValueError('Keep velocity seeds, retained windows and acquisition clocks matched between amplitudes.')
    by_condition = frame.groupby(systems + conditions + [amplitude], dropna=False)
    summaries = by_condition.agg(
        prepared_sources=('prepared_source', 'nunique'), relative_noise_median=('relative_noise', 'median'),
        harmonic_distortion_median=('harmonic_distortion', 'median'),
        strain_screen_score_median=('strain_screen_score', 'median'),
        storage_MPa_mean=('storage_MPa', 'mean'), loss_MPa_mean=('loss_MPa', 'mean'),
        storage_MPa_source_SD=('storage_MPa', 'std'), loss_MPa_source_SD=('loss_MPa', 'std'),
    ).reset_index()
    loss_scale = summaries.loss_MPa_mean.abs().where(summaries.loss_MPa_mean.abs() > 1e-12)
    summaries['loss_relative_source_SD'] = summaries.loss_MPa_source_SD / loss_scale
    ranked = summaries.groupby(systems+[amplitude], dropna=False).agg(
        conditions=('strain_screen_score_median', 'size'),
        score=('strain_screen_score_median', 'median'),
        relative_noise=('relative_noise_median', 'median'),
        harmonic_distortion=('harmonic_distortion_median', 'median'),
    ).reset_index().sort_values(['score', amplitude])
    ranked['candidate_rank'] = ranked.groupby(systems, dropna=False).cumcount()+1
    ranked['lowest_noise_rank'] = ranked.groupby(systems, dropna=False).relative_noise.rank(method='min').astype(int)
    output.mkdir(parents=True)
    frame.to_csv(output/'per_case.csv', index=False)
    summaries.to_csv(output/'per_condition.csv', index=False)
    ranked.to_csv(output/'amplitude_ranking.csv', index=False)
    (output/'screen_scope.json').write_text(json.dumps(dict(
        relative_noise='RMS nonharmonic FFT amplitude in five bins either side of H1, divided by H1',
        distortion='root-sum-square of H2 through H5 amplitudes divided by H1',
        score='quadrature of relative noise and distortion per case; median across prepared sources at each condition, then across conditions',
        interpretation='compare noise, waveform distortion, amplitude dependence and source spread before selecting an amplitude',
        physical_linearity_established=False,
    ), indent=2)+'\n')
    return output/'amplitude_ranking.csv'

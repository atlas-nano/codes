"""Contracts for externally parameterized structures and NEMD units."""
import json
from pathlib import Path

import pytest

from dmax2.publication.build import validate_data
from dmax2.publication.cli import main


FIXTURE = Path(__file__).parent / 'fixtures' / 'tiny_pvdf.data'


def test_imported_cell_needs_no_repeat_and_retains_active_interactions(tmp_path):
    settings = tmp_path / 'parameters.json'
    settings.write_text(json.dumps({
        'name': 'Example external LJ model',
        'special_bonds': 'lj 0 0 .5 coul 0 0 .8333',
        'mixing': 'arithmetic',
        'cutoff_A': 9,
        'pppm_accuracy': 1e-4,
    }))
    output = tmp_path / 'study'
    main(['init', '--parameterized-data', str(FIXTURE), '--chains', '2',
          '--forcefield-settings', str(settings), '--output', str(output)])
    study = output / 'study.json'
    main(['build', str(study)])
    main(['plan', str(study)])
    report = json.loads(study.read_text())
    assert report['packings'] == 1
    assert report['polymer']['repeat_units'] is None
    deck = (output / 'runs' / 'p01_hot' / 'in.lammps').read_text()
    assert 'special_bonds lj 0 0 .5 coul 0 0 .8333' in deck
    assert 'pair_modify mix arithmetic' in deck
    assert 'pair_style lj/cut/coul/long 9' in deck


@pytest.mark.parametrize('units,timestep,damping,period,clock,pressure_factor', [
    ('real', '0.5', '100', '40000', 'time/1000', '0.101325'),
    ('metal', '0.0005', '0.1', '40', 'time', '0.1'),
])
def test_external_measurement_preserves_physical_units(tmp_path, units, timestep, damping, period, clock,
                                                       pressure_factor):
    output = tmp_path / 'study'
    main(['init', '--polymer', 'PVDF', '--output', str(output)])
    study = output / 'study.json'
    header = tmp_path / 'interactions.in'
    header.write_text(f'units {units}\nboundary p p p\natom_style full\nread_data @PREPARED_DATA@\n')
    case = tmp_path / 'case'
    main(['write-external-measurement', str(study), '--prepared-data', str(FIXTURE),
          '--interaction-input', str(header), '--temperature', '300', '--frequency', '25',
          '--strain', '.01', '--velocity-seed', '987', '--output', str(case)])
    deck = (case / 'in.lammps').read_text()
    assert f'read_data "{FIXTURE.resolve()}"' in deck
    assert f'timestep {timestep}\n' in deck
    assert f'fix TH all nvt temp 300 300 {damping} tchain 3' in deck
    assert f'wiggle ${{AMP}} {period} remap x units box' in deck
    assert f'variable V1 equal {clock}\n' in deck
    assert f'variable V15 equal -c_DP[3]*{pressure_factor}' in deck
    assert 'run 4000000 start 0 stop 4000000' in deck
    assert json.loads((case / 'case.json').read_text())['lammps_units'] == units


def test_default_writer_rejects_skew_and_different_pair_contract(tmp_path):
    path = tmp_path / 'external.data'
    fixture = FIXTURE.read_text()
    path.write_text(fixture.replace('Masses', '1 0 0 xy xz yz\n\nMasses', 1))
    with pytest.raises(ValueError, match='orthorhombic'):
        validate_data(path)
    path.write_text(fixture.replace('Pair Coeffs', 'PairIJ Coeffs', 1))
    with pytest.raises(ValueError, match='Pair-specific'):
        validate_data(path)

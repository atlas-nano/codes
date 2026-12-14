"""Optional providers for explicitly selected coordinates and force fields."""
from __future__ import annotations

from importlib.metadata import version
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np

from .build import sha, validate_data


COORDINATE_FORMATS = ('bgf', 'mol2', 'pdb', 'cif', 'poscar', 'mol', 'sdf')


def _coordinates(path, format_name, bond_path, box):
    """Read one cell and a reviewed graph, using 1-based indices on disk."""
    if format_name in ('cif', 'poscar'):
        try:
            from ase.io import read
        except ImportError as exc:
            raise ImportError('CIF/POSCAR import requires ASE in the parameterization environment.') from exc
        if bond_path is None:
            raise ValueError('CIF/POSCAR require --bonds with the reviewed graph in ASE atom order.')
        atoms = read(path, format='vasp' if format_name == 'poscar' else 'cif')
        if not np.allclose(atoms.cell.angles(), 90, atol=1e-7, rtol=0):
            raise ValueError('The compatible writer requires an orthorhombic cell.')
        numbers = atoms.numbers
        # Fractional positions also handle orthogonal cells whose vectors are rotated.
        coords = atoms.get_scaled_positions(wrap=False) * atoms.cell.lengths()
        lengths = atoms.cell.lengths() if box is None else box
        bonds = []
    else:
        try:
            from openbabel import openbabel, pybel
        except ImportError as exc:
            raise ImportError('BGF/MOL2/PDB/MOL/SDF import requires Open Babel Python bindings.') from exc
        pdb_graph = format_name == 'pdb' and bond_path is None
        # Disable Open Babel's proximity bonding for PDB. CONECT is read below.
        if format_name == 'bgf':
            content = path.read_text()
            if sum(line.startswith(('BIOGRF', 'XTLGRF')) for line in content.splitlines()) != 1:
                raise ValueError('Supply one BIOGRF or XTLGRF coordinate record.')
            mol = pybel.readstring(format_name, content)
        else:
            options = {'b': None} if format_name == 'pdb' else {}
            records = pybel.readfile(format_name, str(path), opt=options)
            mol = next(records, None)
            if mol is None or next(records, None) is not None:
                raise ValueError('Supply one coordinate record for one packing.')
        numbers = [atom.atomicnum for atom in mol]
        coords = [atom.coords for atom in mol]
        if box is None:
            unitcell = mol.unitcell if mol.OBMol.HasData(openbabel.UnitCell) else None
            if unitcell is None:
                raise ValueError('Supply --box LX LY LZ in angstrom for coordinates without cell information.')
            if not np.allclose([unitcell.GetAlpha(), unitcell.GetBeta(), unitcell.GetGamma()], 90, atol=1e-7, rtol=0):
                raise ValueError('The compatible writer requires an orthorhombic cell.')
            box = [unitcell.GetA(), unitcell.GetB(), unitcell.GetC()]
        lengths = box
        bonds = []
        if pdb_graph:
            lines = path.read_text().splitlines()
            serials = [line[6:11] for line in lines if line.startswith(('ATOM  ', 'HETATM'))]
            if len(serials) != len(numbers) or len(set(serials)) != len(numbers):
                raise ValueError('PDB must contain one unambiguous model; use reviewed --bonds if connectivity is absent.')
            atom_index = {serial: i for i, serial in enumerate(serials, start=1)}
            edges = set()
            for line in lines:
                if not line.startswith('CONECT'):
                    continue
                atom_ids = [line[i:i + 5] for i in range(6, len(line), 5) if line[i:i + 5].strip()]
                for other in atom_ids[1:]:
                    if atom_ids[0] not in atom_index or other not in atom_index:
                        raise ValueError('PDB CONECT references an unknown serial.')
                    edges.add(tuple(sorted((atom_index[atom_ids[0]], atom_index[other]))))
            bonds = [(i, j, 1) for i, j in sorted(edges)]
        elif bond_path is None:
            bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondOrder())
                     for b in openbabel.OBMolBondIter(mol.OBMol)]

    if bond_path is not None:
        bonds = json.loads(Path(bond_path).read_text())
    coords = np.asarray(coords, float)
    lengths = np.asarray(lengths, float)
    if (lengths.shape != (3,) or not np.isfinite(lengths).all() or np.any(lengths <= 0)
            or coords.shape != (len(numbers), 3) or not np.isfinite(coords).all()
            or not len(numbers) or any(number < 1 for number in numbers)):
        raise ValueError('Finite element-resolved coordinates and three positive box lengths are required.')
    if not isinstance(bonds, list) or not bonds:
        raise ValueError('No reviewed bonds found. Supply --bonds with the full covalent graph.')
    graph = [set() for _ in numbers]
    ordered_bonds = []
    for row in bonds:
        if not isinstance(row, (list, tuple)) or len(row) not in (2, 3):
            raise ValueError('Bond records must be [atom_i, atom_j] or [atom_i, atom_j, order].')
        i, j = row[:2]
        order = row[2] if len(row) == 3 else 1
        if (type(i) is not int or type(j) is not int or type(order) is not int
                or not (1 <= i <= len(numbers) and 1 <= j <= len(numbers) and i != j)
                or order not in (1, 2, 3) or j - 1 in graph[i - 1]):
            raise ValueError('Invalid or duplicate bond; use distinct 1-based atom indices and integer orders 1–3.')
        graph[i - 1].add(j - 1)
        graph[j - 1].add(i - 1)
        ordered_bonds.append((i - 1, j - 1, order))

    molecule_ids = np.zeros(len(numbers), dtype=int)
    unwrapped = coords.copy()
    molecule = 0
    for start in range(len(numbers)):
        if molecule_ids[start]:
            continue
        molecule += 1
        molecule_ids[start] = molecule
        unwrapped[start] %= lengths
        pending = [start]
        while pending:
            i = pending.pop()
            for j in graph[i]:
                delta = coords[j] - coords[i]
                candidate = unwrapped[i] + delta - lengths * np.rint(delta / lengths)
                if molecule_ids[j]:
                    if not np.allclose(candidate, unwrapped[j], atol=1e-6, rtol=0):
                        raise ValueError('Periodic winding is incompatible with a finite molecular packing.')
                    continue
                molecule_ids[j] = molecule
                unwrapped[j] = candidate
                pending.append(j)
    return numbers, unwrapped, lengths, ordered_bonds, molecule_ids


def parameterize_coordinates(source, xml, output, format_name=None, bonds=None, box=None):
    """Type a reviewed atomistic graph with Foyer XML and export compatible real-unit MD data."""
    source, xml, output = map(Path, (source, xml, output))
    format_name = format_name or ('poscar' if source.name.upper() in ('POSCAR', 'CONTCAR')
                                  or source.suffix.lower() == '.vasp' else source.suffix[1:].lower())
    if format_name not in COORDINATE_FORMATS:
        raise ValueError('Specify a supported --format for this coordinate file.')
    if output.exists():
        raise FileExistsError(output)
    try:
        from foyer import Forcefield
        from gmso.abc.abstract_site import Molecule
        from gmso.external import from_parmed
        from parmed import Atom, Bond, Structure
        from parmed.periodic_table import Element, Mass
    except ImportError as exc:
        raise ImportError('Install Foyer, GMSO and ParmEd in the optional parameterization environment.') from exc

    numbers, coords, lengths, graph, molecule_ids = _coordinates(source, format_name, bonds, box)
    structure = Structure()
    for number, xyz, molecule in zip(numbers, coords, molecule_ids):
        element = Element[number]
        atom = Atom(name=element, atomic_number=int(number), mass=Mass[element])
        atom.xx, atom.xy, atom.xz = xyz
        structure.add_atom(atom, 'MOL', int(molecule))
    for i, j, order in graph:
        structure.bonds.append(Bond(structure.atoms[i], structure.atoms[j], order=order))
    structure.box = [*lengths, 90, 90, 90]
    forcefield = Forcefield(forcefield_files=str(xml))
    typed = forcefield.apply(structure)
    # Reproduce the writer's exact functional forms and nonbonded conventions.
    if any((typed.impropers, typed.dihedrals, typed.urey_bradleys, typed.cmaps)):
        raise ValueError('This export requires Ryckaert–Bellemans/OPLS torsions and no additional bonded forms. Use a dedicated LAMMPS deck.')
    if any(torsion.type.c5 != 0 for torsion in typed.rb_torsions):
        raise ValueError('A fifth-order Ryckaert–Bellemans torsion cannot be encoded in four-term OPLS form.')
    if any(atom.atom_type.nbfix for atom in typed.atoms):
        raise ValueError('Pair-specific overrides require a dedicated LAMMPS deck.')
    mixing = {'geometric': 'geometric', 'lorentz': 'arithmetic'}[forcefield.combining_rule]
    lj14, coul14 = float(forcefield.lj14scale), float(forcefield.coulomb14scale)
    if not all(math.isfinite(scale) and 0 <= scale <= 1 for scale in (lj14, coul14)):
        raise ValueError('Unsupported 1–4 scaling. Use a dedicated LAMMPS deck.')
    topology = from_parmed(typed)
    for site, molecule in zip(topology.sites, molecule_ids):
        site.molecule = Molecule(name='MOL', number=int(molecule) - 1)
    output.mkdir(parents=True, exist_ok=False)
    data = output / 'system.data'
    topology.save(data, overwrite=False)
    if typed.rb_torsions and 'Dihedral Coeffs #OPLSTorsionPotential' not in data.read_text():
        raise ValueError('GMSO did not export the required OPLS torsion coefficients.')
    result = validate_data(data, chains=int(molecule_ids.max()))
    settings = dict(name='Foyer_XML', mixing=mixing,
                    special_bonds=f'lj 0 0 {lj14:.17g} coul 0 0 {coul14:.17g}')
    (output / 'lammps_forcefield.json').write_text(json.dumps(settings, indent=2) + '\n')
    result.update(coordinate_sha256=sha(source), topology_sha256=sha(bonds) if bonds else None,
                  forcefield_xml_sha256=sha(xml), coordinate_format=format_name, box_lengths_A=lengths.tolist(),
                  connectivity='reviewed sidecar' if bonds else 'coordinate file bond records',
                  provider_versions={tool: version(tool) for tool in ('foyer', 'gmso', 'ParmEd')},
                  forcefield_settings=settings)
    (output / 'import_manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    return data


# Invoked by an explicit external PSP interpreter, which may be older than DMAx.
_PSP_DRIVER = """\
import json
from pathlib import Path
import pandas as pd
from psp import AmorphousBuilder

options = json.loads(Path('psp_request.json').read_text())
row = ['polymer', options['smiles'], options['repeats'], options['chains'], options['conformers'], options['cyclic']]
table = pd.DataFrame([row], columns=['ID', 'smiles', 'Len', 'Num', 'NumConf', 'Loop'])
builder = AmorphousBuilder.Builder(table, density=options['density'],
                                   box_type='c' if options['box'] is None else 'r',
                                   box_size=options['box'] or [0.0] * 6, OutDir='models')
builder.Build()
if options['forcefield'] == 'oplsaa':
    charge_options = {'neutralize': True} if options['neutralize'] else {}
    builder.get_opls(output_fname='parameterized.data', **charge_options)
elif options['forcefield'] == 'gaff2':
    builder.get_gaff2(output_fname='parameterized.data')
"""


def build_with_psp(output, python, smiles, repeats, chains, density, conformers=1,
                   cyclic=False, forcefield='none', box=None, neutralize=False):
    """Delegate one external packing to PSP; retain its native outputs and log."""
    executable = shutil.which(str(python))
    if executable is None:
        raise FileNotFoundError(python)
    if forcefield not in ('none', 'oplsaa', 'gaff2'):
        raise ValueError('Choose a documented PSP force-field provider.')
    if neutralize and forcefield != 'oplsaa':
        raise ValueError('PSP charge neutralization requires an OPLS-AA backend that supports it.')
    if chains % max(1, conformers):
        raise ValueError('PSP distributes chains evenly across conformers. Use a chain count divisible by the conformer count.')
    if min(repeats, chains, conformers) < 1 or not math.isfinite(density) or density <= 0:
        raise ValueError('Specify positive PSP lengths, counts and density.')
    if box is not None and (len(box) != 6 or any(not math.isfinite(value) for value in box)
                            or any(low >= high for low, high in zip(box[::2], box[1::2]))):
        raise ValueError('Provide PSP bounds as XLO XHI YLO YHI ZLO ZHI in angstrom.')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    request = dict(smiles=smiles, repeats=repeats, chains=chains, density=density,
                   conformers=conformers, cyclic=cyclic, forcefield=forcefield, box=box, neutralize=neutralize)
    (output / 'psp_request.json').write_text(json.dumps(request, indent=2) + '\n')
    (output / 'build_psp.py').write_text(_PSP_DRIVER)
    with (output / 'psp.log').open('x') as log:
        result = subprocess.run([executable, 'build_psp.py'], cwd=output, stdout=log,
                                stderr=subprocess.STDOUT, check=False)
    models = output / 'models'
    artifact = models / ('amor_model.data' if forcefield == 'none' else 'parameterized.data')
    if result.returncode or not artifact.is_file():
        raise RuntimeError(f'PSP did not produce {artifact.name}. See {output / "psp.log"}.')
    (output / 'psp_manifest.json').write_text(json.dumps({
        'interpreter': executable, 'provider': 'PSP', 'request': request, 'artifact': str(artifact),
        'artifact_sha256': sha(artifact), 'physical_equilibrium_established': False,
    }, indent=2) + '\n')
    return artifact


def compatible_forcefield_settings(path):
    """Validate user settings consumed by the diagonal-LJ/OPLS input writer."""
    settings = json.loads(Path(path).read_text())
    allowed = {'name', 'mixing', 'special_bonds', 'cutoff_A', 'pppm_accuracy'}
    if not isinstance(settings, dict) or not settings.keys() <= allowed:
        raise ValueError('Force-field settings contain keys outside the compatible writer contract.')
    if settings.get('mixing') not in ('geometric', 'arithmetic', 'sixthpower'):
        raise ValueError('Specify the compatible LAMMPS pair mixing rule explicitly.')
    terms = str(settings.get('special_bonds', '')).split()
    keywords = terms[::4]
    if len(terms) not in (4, 8) or keywords not in (['lj/coul'], ['lj', 'coul'], ['coul', 'lj']):
        raise ValueError('Specify LJ/Coulomb bonded-neighbor weights explicitly.')
    try:
        weights = [float(term) for i, term in enumerate(terms) if i % 4]
    except ValueError as exc:
        raise ValueError('Bonded-neighbor weights must be numeric.') from exc
    if not all(math.isfinite(weight) and 0 <= weight <= 1 for weight in weights):
        raise ValueError('Bonded-neighbor weights must be within [0, 1].')
    for key in ('cutoff_A', 'pppm_accuracy'):
        if key in settings and (type(settings[key]) not in (float, int)
                                or not math.isfinite(settings[key]) or settings[key] <= 0):
            raise ValueError(f'{key} must be positive and finite.')
    settings['special_bonds'] = ' '.join(terms)
    return settings

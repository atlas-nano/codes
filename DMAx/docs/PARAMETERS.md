# Parameter and builder provenance

The package vendors the actual PVDF parameter/topology tables and PDMS typed
writer used for the validation campaign, rather than assigning a new force
field from a chemical name. `provenance/chemistry_sources.json` records exact
source SHA256 values; generated build manifests also pin the shipped asset.
Archive paths identify provenance only; they are not runtime dependencies.

PVDF coefficients and cap-aware topology are extracted from
`generate_pvdf_1600x2_psp_oplsaa.py` (source SHA
`f8c91c767eb9721a00c97e437567b325d2dca351bee72518b2da7fcdf84141f4`).
The modern builder extends unconfined periodic coils with carbon–carbon bond
length 1.529 Å and angle 112.7°. Initial trans/gauche probabilities 0.6/0.2/0.2
are geometry initialization heuristics, not force-field-derived equilibrium
populations or phase assignments. Nominal VDF count includes the cap convention.

PDMS uses the actual cap-aware OPLS-AA writer
`adv1_pdms_builder_v1_pdms_oplsaa.py` (SHA
`adc137fd59ecdac4d682f7dd0cc2e2854905dc30feedd8c8be7a06aef91c8bd2`),
whose parameter provenance names Xiang et al., *J. Phys. Chem. B* **129**,
1864–1873 (2025), Supporting Information Table S4. End/interior partial charges
differ even for one LAMMPS atom type. The writer retains the explicit small
uniform neutralization correction of the rounded charge table; it is recorded
per build. Do not replace the actual atom charges by an atom-type lookup.

PDMS follows the modern heavy-first route: one independent ETKDGv3 conformer
per chain (`useRandomCoords=True`), explicit hydrogens, UFF starting geometry,
then Packmol at 0.1 g cm⁻³. UFF success/status is recorded without relabeling
an iteration-limited optimizer as converged. Packmol's outcome and periodic
interchain geometry are checked. Charge-preserving soft initialization compresses
the box to 0.65 g cm⁻³ before physical hot conditioning. UFF and Packmol do not
define the production force field or establish equilibration.

Production conventions are `units real`, full atoms, harmonic bonds/angles,
OPLS dihedrals, `special_bonds lj/coul 0 0 0.5`, geometric mixing and PPPM
accuracy 10⁻⁵. Presets retain the archived 10 Å PVDF and 11 Å PDMS cutoffs.
The pressure temperature compute, total/virial definitions, timestep, stress
acquisition interval, neighbor policy, thermostat chain, actual velocities and
all finite preparation stages appear in generated inputs. Inputs are evidence;
scientific suitability still requires the diagnostics and comparisons described
in the paper.

The tiny typed exports in `tests/fixtures/` test chemistry/connectivity/export
contracts. They are **not** equilibrated samples. The 13 November 2026 allocated
LAMMPS run-0 smoke integrated zero MD steps and checked syntax plus finite
compute values only. The tiny PVDF box has very large initial forces and is
unsuitable for dynamics before full initialization. The smoke does not validate
physical equilibrium, force-field accuracy, modulus convergence, or the complete
preparation trajectory. See `provenance/lammps_run0_validation.json`.

## External structures and interaction models

The archived `provenance/package_source_manifest.json` and
`provenance/validation_report.json` describe the original 0.3.0 publication
snapshot at Git commit `9b3f086`. Use the checkout's Git commit to identify a
later source revision that includes these input paths.

### Supply parameterized LAMMPS data

```bash
dmax init --parameterized-data model.data --chains 15 --output study
dmax build study/study.json
dmax plan study/study.json
```

Supply `--repeats` if the repeat count is meaningful. A repeat SMILES is
optional for an already parameterized cell. Specify the actual number of
connected molecules with `--chains`. Each coordinate file is one packing,
irrespective of velocity seeds. The built-in preparation writer requires a
periodic orthorhombic full-style LAMMPS data file using real units, diagonal
Lennard–Jones parameters, harmonic bonds and angles, four-coefficient OPLS
dihedrals and no impropers. This writer checks connected neutral molecules.
Use `--forcefield-settings settings.json` to pass the validated mixing rule and
bonded-neighbor scaling of a compatible model. You may also record `cutoff_A`
and `pppm_accuracy` there. Without this file, the generator uses the default
OPLS-style mixing and 1–4 settings.

### Delegate structure generation to PSP

With the Polymer Structure Predictor, its dependencies and Packmol already
installed in a separate environment, run in a compute allocation:

```bash
dmax build-psp --python /path/to/psp-env/bin/python \
  --smiles '[*]O[Si](C)(C)O[*]' --repeats 10 --chains 20 --density 0.1 \
  --forcefield none --output psp_box
```

PSP owns polymerization, end-group conventions and packing. `--box` supplies
orthorhombic bounds as XLO XHI YLO YHI ZLO ZHI in Å for upstream PSP builders
that use explicit bounds. PSP can use multiple conformers through
`--conformers`. `--cyclic` requests PSP's cyclic builder. These are PSP-specific
inputs and can produce a different topology from the DMAx paper presets.
The native output, request, build log and output checksum are retained.

By default PSP generates coordinates. `--forcefield oplsaa` or
`--forcefield gaff2` delegates to PSP's installed OPLS-AA or GAFF2 backend.
General PSP OPLS-AA requires the separate LigParGen/BOSS dependencies. GAFF2
requires PSP's GAFF2 dependencies. Availability and chemistry coverage depend
on that environment. `--neutralize` explicitly requests the OPLS-AA backend's
charge correction when it supports that option. Review its actual atom types, charges, functional forms,
mixing, bonded-neighbor weights and parameters. A native PSP export with
impropers or non-OPLS torsions needs its own interaction header and
conditioning input. The paper uses the dedicated DMAx PVDF and PDMS builders.

### Parameterize reviewed coordinates with Foyer XML

Install the optional Foyer, ParmEd, GMSO and reader dependencies in a
compatible environment. Open Babel Python bindings read BGF, MOL2, PDB, MOL
and SDF. ASE reads CIF and POSCAR. All-atom coordinates must already include
hydrogens and any explicit sites expected by the validated force field.

```bash
dmax parameterize polymer.mol2 --foyer-xml model.xml --box 35 35 35 --output typed
dmax init --parameterized-data typed/system.data --chains 15 \
  --forcefield-settings typed/lammps_forcefield.json --output study
```

For a PDB with no complete `CONECT` graph, use `--bonds bonds.json`. BGF,
MOL2, MOL and SDF use their bond records by default. CIF and POSCAR require
`--bonds`, in ASE's atom order after reading the structure. The sidecar is a
JSON array of 1-based `[i, j]` or `[i, j, order]` entries, where the order
defaults to 1. Supply the entire reviewed covalent graph, including bonds across
periodic boundaries. Bond inference used to create that graph is external to
DMAx. Review structures with missing records or non-single PDB bond orders
before parameterizing. An orthorhombic box may come from the coordinate file
or be given explicitly with `--box LX LY LZ` in Å.

Foyer assigns parameters from the supplied XML. The GMSO export is accepted
only within the built-in LAMMPS writer's functional-form contract. The manifest
pins coordinate, bond-list and force-field checksums and records the XML
mixing and 1–4 conventions. Alternate force fields, special pair overrides,
periodic covalent networks and complex interaction styles can use the
external workflow below with a dedicated LAMMPS deck.

### Use an externally prepared cell with custom LAMMPS interactions

Run the force-field-specific preparation in the applicable LAMMPS setup and
write a prepared data file. Provide a LAMMPS interaction header containing
`units real` or `units metal`, `boundary p p p`, `read_data @PREPARED_DATA@`, the appropriate
atom and interaction styles and coefficients, and any necessary neighbors or
long-range settings. The writer substitutes the prepared cell path and adds the
fixed-lateral axial driving, thermostat and synchronized strain and stress
logging. Both unit styles write the same physical time and stress units (ps
and MPa) to the trace. The study controls timestep, acquisition and finite runtime. Use
absolute paths for any additional potential assets. Run the generated deck with
the applicable LAMMPS executable inside a compute allocation.

```bash
dmax write-external-measurement study/study.json --prepared-data prepared.data \
  --interaction-input interactions.in --temperature 300 --frequency 25 \
  --strain 0.01 --velocity-seed 12345 --output external_case
cd external_case
lmp -in in.lammps
dmax analyze trace.dat --frequency 25 --case-json case.json --output response
```

This path depends on the supplied cell and interaction model and bypasses
DMAx's preset preparation inputs. For a fully user-written LAMMPS loading
deck, including other LAMMPS unit styles or dynamics, supply normalized trace
data directly to `dmax analyze`. The trace must
report synchronous time in ps, measured `eps_z` (or `strain_box`), and the
selected tensile-positive stress components in MPa (`tot_xx`, `tot_yy`,
`tot_zz` and/or their `vir_*` counterparts). Tensor conversions retain their
loading, linearity and isotropy conditions irrespective of the force field.

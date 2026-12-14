# DMAx

DMAx measures high-frequency mechanical response by applying sinusoidal axial
strain in atomistic molecular dynamics. This standalone publication package
contains structure builders, explicit LAMMPS preparation/measurement inputs,
an execution entrypoint, measured-strain Fourier harmonics, finite-window runtime
diagnostics, independent-packing summaries and native-frequency/TTS diagnostics.
It preserves the earlier `lockin` and `legacy` estimators for comparison.

**Scientific scope:** fixed transverse dimensions give the constrained
longitudinal response **M₁***. They do not directly give Young's modulus.
The 1% default is a starting amplitude for qualification on each new material.
Preparation is finite, with separate diagnostics for density and chain structure.
Experimental WLF and VFT markers are conditional projections from the declared
relaxation observable and reference.

## Installation

Use Python 3.10 or later:

```bash
python -m pip install '.[structures,test]'
python -m pytest -q
dmax --help
```

Install **LAMMPS** separately with MOLECULE, KSPACE and EXTRA-PAIR support
(`pair_style soft`, `lj/cut/coul/long`, harmonic bonds/angles and OPLS dihedrals).
PDMS packing also requires **Packmol** on `PATH`, or `dmax build --packmol /path/to/packmol`.
RDKit supplies PDMS starting conformers and general repeat-graph parsing;
PVDF can be built from the built-in model without RDKit. No credentials,
scheduler, site account, or network download is hidden in the commands below.

## Minimal polymer input

```bash
dmax init --polymer PVDF --output pvdf
dmax init --smiles '[*:1]O[Si](C)(C)[*:2]' --output pdms
```

Alternatively use `--monomer-file repeat.smi` or a MOL/SDF file with two
attachment dummy atoms. Supported parameterized chemistries are PVDF and PDMS;
recognizing a chemical graph does not create force-field parameters.

| Preset | Repeat/end-group convention | Starting architecture |
|---|---|---|
| PVDF | CH₃–[CF₂–CH₂]ₙ–CF₃; nominal VDF count = n+1 | 20 chains × 100 nominal VDF |
| PDMS | M–Dₙ–M; terminal trimethylsiloxy M; n+1 siloxane O links | 40 chains × 30 internal D |

These intermediate architectures are benchmarked starting points, **not** a
size-convergence or entanglement certification. Override with `--repeats`,
`--chains` and `--packings`. The default is three independently built packings.
The builder verifies chain connectivity, caps, typed composition and neutrality.
It records all geometry seeds, force-field asset hashes, RDKit/Packmol details
and the initial-data checksum. Starting coordinates can overlap and require
the complete preparation protocol before measurement.

The workflow can also import a pre-parameterized LAMMPS file, delegate polymer
packing to an external Polymer Structure Predictor (PSP) environment, or
parameterize reviewed BGF, MOL2, PDB, CIF, POSCAR, MOL and SDF coordinates with
Foyer XML. A supplied coordinate file is one packing, regardless of how many
velocity seeds are drawn. A compatible external force-field header can be used
to generate the measurement input from an externally prepared cell. See
[external structures and interaction models](docs/PARAMETERS.md#external-structures-and-interaction-models)
for requirements and commands.

## Build, prepare and measure

Build substantial structures and execute MD **inside a compute allocation**:

```bash
dmax build pvdf/study.json
dmax plan pvdf/study.json
```

This writes a dependency-aware plan and full input files without running MD.
`study.json` is editable before planning. Defaults are:

- Charge-preserving soft initialization (75 ps) and limited integration (25 ps).
- Hot conditioning: 1000 ps NPT then 200 ps NVT (450 K PVDF; 400 K PDMS).
- Each target: 150 ps ramp, two 750 ps NPT density stages, then 500 ps NVT hold.
- 0.5 fs integration; 2 fs synchronous stress/strain acquisition; total and
  virial stress tensors stored separately; 1 atm preparation pressure.
- Fixed lateral cell; NVT during axial oscillation; thermostat chain length 3.
- First driven check: 50 complete cycles at 1% strain and 25 GHz. Choose the
  subsequent cycle count after inspecting the runtime diagnostics.
- Production frequencies: 10, 25, 50, 100, 250 and 500 GHz. Set temperatures
  and production frequencies with `dmax init --temperatures ... --frequencies ...`.
  Use `dmax plan --screen-frequencies ...` to customize the pilot or amplitude screen.

The quoted 3350 ps preparation age excludes the 100 ps soft/limited initialization.
Target preparations differ with temperature and packing, while frequencies and
amplitudes branch from the same prepared endpoint. NEMD has no barostat: its
reference density is inherited from NPT and its instantaneous volume oscillates
with axial strain. The source-specific LJ cutoff is 10 Å for PVDF and 11 Å for
PDMS; change such settings only as a new, recorded protocol.

Execute, for example, with an explicit MPI command in your allocation:

```bash
dmax run pvdf/runs/plan.json --command-json '["srun","-n","64","-c","2","--exact","--exclusive","lmp"]'
```

For two independent workers on a sufficiently large allocation add
`--workers 2 --worker-logical-cpus 128`. Dependencies ensure that a measurement
waits for its own preparation. Worker counts must fit the allocated CPUs; tune
MPI ranks/threads to the actual node and system size. `dmax run` never submits
Slurm jobs. It preserves failed inputs, launcher logs and execution receipts.
`--resume` skips only previously successful, checksum-matching endpoints;
it does not overwrite or blindly retry failures. Successful execution is a
numerical completion, not a physical equilibrium or linearity result.

## Preparation and amplitude qualification

```bash
dmax assess-preparation --trace pvdf/runs/p01_T300_preparation/thermal.dat \
  --data pvdf/runs/p01_T300_preparation/prepared.data \
  --stages pvdf/runs/p01_T300_preparation/stages.json --polymer PVDF \
  --geometry pvdf/runs/p01_T300_preparation/geometry.lammpstrj --output prep_check
```

This compares consecutive, fixed-temperature windows for density, potential
energy per mass, pressure, backbone radius of gyration Rg and end-to-end distance
Re. Density is imposed in NVT and is not treated as its convergence test.
`--targets targets.json` supplies **explicit, observable-specific** tolerances;
without targets the result remains descriptive. Neither immobile chains nor
passing finite windows prove global polymer equilibrium. See
[scientific conventions](docs/SCIENTIFIC_CONVENTIONS.md).

After analyzing the runtime pilot, choose a driven cycle count and generate an
amplitude screen from the same prepared states:

```bash
dmax plan pvdf/study.json --amplitude-screen --cycles 50 \
  --reuse-preparation pvdf/runs --workdir pvdf/amplitude_runs
dmax amplitude-summary response_p01_a*/response.json --output strain_check
```

The default screen tests 0.25, 0.5, 1, 1.5, 2, 4 and 6% at 25 GHz. Edit
`measurement.amplitude_screen` to specify candidate amplitudes as fractions.
Analyze each completed condition using its own trace and case metadata before
summarizing responses. The ranking combines off-drive stress noise near H1 and
H2–H5 magnitudes relative to H1. Review the individual diagnostics, amplitude
dependence of the moduli, and packing variability before selecting production
strain. Point harmonic magnitudes have positive noise bias.

```bash
dmax plan pvdf/study.json --production --cycles 50 --strain 0.01 \
  --reuse-preparation pvdf/runs --workdir pvdf/production_runs
```

The two `50` values are example decisions. Enter your selected number of driven
cycles. Reusing preparation keeps the recorded state of each temperature and
packing across the stages.

## Analyze harmonics, runtime and uncertainty

```bash
dmax analyze pvdf/runs/p01_T300_f25_a0.01/trace.dat --frequency 25 \
  --case-json pvdf/runs/p01_T300_f25_a0.01/case.json --operator total --output response_total
dmax analyze pvdf/runs/p01_T300_f25_a0.01/trace.dat --frequency 25 \
  --case-json pvdf/runs/p01_T300_f25_a0.01/case.json --operator virial --output response_virial
dmax plot response_total
```

Analysis projects measured strain and stress onto H1–H5 over complete,
uniformly sampled cycles. Equivalent constant-plus-harmonic least squares is
checked numerically. A drift-adjusted fit is a different model and is exposed
as a diagnostic. Irregular sampling, missing points and incomplete cycles are
rejected rather than silently interpolated. A duplicated right endpoint is
explicitly removed. Outputs retain signed storage/loss, actual strain amplitude
and phase, harmonic coefficients, cumulative estimates and source checksums.

Runtime diagnostics bootstrap **joint stress/strain coefficients** in physical
time blocks (default 200 ps, rounded up to whole cycles), and compare disjoint
early/late halves. These are conditional temporal intervals for one history,
not independent-packing confidence intervals. Specify precision and consistency
targets using `--precision-targets` and `--consistency-targets`, each a JSON file
or dictionary with `storage_MPa`, `loss_MPa` and `tan_delta` **relative** tolerances
(optional `phase_deg` is absolute). No universal tolerance is imposed. At least
six blocks are needed for a positive finite-window decision. Use `dmax plot`
to inspect joint relative interval reach against retained cycles. The analysis
reports early/late contrasts and reads available LAMMPS and launcher timings
alongside the system and run metadata. Compare the resulting precision and cost
for your system before choosing a cycle count.

```bash
dmax write-continuation --case-json pvdf/runs/p01_T300_f25_a0.01/case.json \
  --checkpoint pvdf/runs/p01_T300_f25_a0.01/final.restart \
  --references pvdf/runs/p01_T300_f25_a0.01/reference_state.dat \
  --study pvdf/study.json --additional-ps 400 --output continuation_1
```

This writes a continuation with the original reference cell, deformation phase,
thermostat ID and checkpoint clock, without reseeding. Verify boundary continuity
before stitching records. The command plans an extension; it does not execute
MD or claim bitwise trajectory equivalence. The proposed 200 ps extension and
2400 ps cap in `study.json` are finite workflow settings, not automatic claims
of runtime convergence. Do not remove initial cycles merely to force a pass.
The extension includes `plan.json` for the same `dmax run` execution command and
an updated `case.json` for a further, separately reviewed continuation.

Aggregate genuinely independent packings after analysis:

```bash
dmax aggregate response_p1/response.json response_p2/response.json response_p3/response.json --output packings
dmax plot-summary packings/packing_summary.csv --output packing_figures
dmax sampling-check trace.dat --frequency 25 --strides 2 5 10 --output sampling_check
```

The aggregation rejects cloned initial coordinates with new labels or velocities.
It reports per-packing values, sample SD and SEM; ratios of mean moduli are kept
distinct from means of individual loss tangents. Sampling checks compare one
dense record with every phase offset of integer-stride decimation, separately
for total and virial stress. They do not substitute for a timestep-convergence test.

## Native-frequency comparison and relaxation models

```bash
dmax tts-diagnostics packings/packing_summary.csv --reference-temperature 400 --output tts_check
dmax relaxation-fit packings/packing_summary.csv --model vft \
  --observable longitudinal-loss --time-convention angular --output fit.json
dmax relaxation-marker --model wlf --target-time-s 6.366197723675813e-12 \
  --observable alpha-relaxation --source 'Experiment with standard WLF coefficients' \
  --parameters '{"reference_temperature_K":238.15,"reference_time_s":100,"C1":17.44,"C2_K":51.6}' \
  --output marker.json
```

TTS diagnostics compare independent storage/loss shifts with one common shift
within measured frequency overlap. A numerical shift optimum by itself cannot
establish TTS. The exploratory fit uses resolved interior loss maxima across
native frequency sweeps. Choose `angular` for τ = 1/(2πf) or `cyclic` for τ = 1/f.
A fitted relaxation model requires one matched cohort and sufficient distinct
temperatures. The report retains the native peak audit and conditioning checks.

For a literature marker, supply the authors’ observable, source, and WLF
parameters as above, or VFT parameters `tau0_s`, `B_K`, and `T0_K`. Convert the
target time using the same convention as the input parameters and supply the
reported temperature calibration interval with `--calibration-range-k` when
available. The projection is conditional on those choices. The frequency-based
`dmax wlf-marker` command defaults to the paper’s standard WLF constants,
C1 = 17.44 and C2 = 51.6 K. Override them with `--c1` and `--c2`.

## Undriven specific-volume scan inputs

```bash
dmax specific-volume-plan pvdf/study.json prepared_packings.json pvdf/volume_scan --tg-k 238.15
```

The JSON inventory contains one equilibrated full-style LAMMPS data file
with velocities and its temperature per study packing. Relative paths are based
on the inventory location. For a one-packing study, an example inventory is
`[{"packing":1,"data_file":"prepared.data","temperature_K":300}]`. The planner
writes independent undriven NPT branches at 1 atm, with a ramp from the supplied
state if the target temperature differs. Set `--below-k`, `--above-k`, and
`--spacing-k` to override the defaults of 100 K below and above the supplied
estimate and 25 K increments. Use `--conditioning-ps` and `--sampling-ps` to
select hold lengths. The study supplies the interaction settings. The Tg
estimate centers the scan and is independent of any subsequent fit to the
sampled specific volumes. See [specific-volume scan inputs](docs/SPECIFIC_VOLUME.md)
for the preparation, sampling, and provenance settings.

## Paper reproduction and compatibility

```bash
dmax reproduce-data --output paper_source_tables
dmax reproduce-figures --data paper_source_tables --output paper_figures
```

This verifies and exports the bundled reduced CSVs and their provenance manifest.
See [paper reproduction](docs/PAPER_REPRODUCTION.md) for table/figure regeneration
and the distinction between rebuilding reduced results and new MD realizations.
The measured paper grid uses **1%**, with 400–2400 ps retained from each
2.4 ns record. Historical checkpoint bit patterns require the original
checkpoint and its provenance.

To generate all six **new statistical realizations** of the 432-history grid:

```bash
for polymer in PVDF PDMS; do
  for architecture in short intermediate long; do
    dmax init --polymer "$polymer" --paper-grid --architecture "$architecture" --output "${polymer}_${architecture}"
  done
done
```

Then use `build`, `plan` and allocated `run` for each study. The presets preserve
the material-specific four temperatures, six 10–500 GHz frequencies, three
packings, 1% strain and 2.4 ns duration; use `analyze --start-ps 400`. This can be
expensive. No MD is triggered by `init`. Exact archived checkpoint/seed and
exceptional neighbor-control ancestry remain external-archive requirements;
fresh generated samples should not be presented as the original measurements.

The `dmax2` CLI and import API preserve earlier estimators/interfaces for
comparison. Its original synthetic demonstrations and automatic legacy Tg/TTS
paths are compatibility examples, **not** the recommended publication workflow.
Use the explicit `dmax` entrypoint above for the current workflow.

Parameter origins, source hashes and validation limits are recorded in
`provenance/` and [parameter provenance](docs/PARAMETERS.md). No simulation
trajectories, manuscript documents, private credentials or scheduler controllers
are required by the installed package.

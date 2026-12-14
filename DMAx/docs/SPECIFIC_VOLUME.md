# Undriven specific-volume scans

Prepare a study for the desired architecture and force field. Give the planner
a prepared LAMMPS data file and its source temperature for each packing in the
study. The parent files must contain the complete topology, coefficients, box,
and velocities in `real` units. The planner uses the study's compatible
LJ/Coulomb, harmonic bond and angle, and OPLS dihedral settings.

For a one-packing study, a parent inventory can be written as

```json
[
  {"packing": 1, "data_file": "packing_01/prepared.data", "temperature_K": 300.0}
]
```

Paths are relative to the inventory. An optional `sha256` on each parent
record verifies it against a known endpoint. The plan records the checksums of
all parents and generated decks.

```bash
dmax specific-volume-plan study.json parents.json volume_scan --tg-k 238.15
```

`--tg-k` sets the reference temperature in kelvin. The default window extends
100 K on each side at 25 K intervals. Use `--below-k`, `--above-k`, and
`--spacing-k` to change it. These temperature differences are equal in kelvin
and degrees Celsius. The grid includes the reference and both endpoints, with
shorter outer intervals if an endpoint falls between regular grid points.
Select a smaller lower offset if the default would reach 0 K.

Each target branches independently from its packing's parent with its
velocities intact. If needed, the temperature ramps at 0.5 K/ps by default
before a constant-temperature hold under 1 atm anisotropic pressure control.
PVDF defaults to 250 ps of target conditioning and 125 ps of sampling at
0.5 ps output intervals. PDMS defaults to 500 ps of conditioning and 250 ps of
sampling at 1 ps output intervals. Use `--conditioning-ps`, `--sampling-ps`,
`--output-interval-ps`, and `--ramp-rate-k-per-ps` to set different values.
For a different polymer, set the conditioning and sampling durations explicitly.
The deck follows the configured integration timestep, damping times, and
neighbor policy. The default drag of 1 reproduces the archived extension's
barostat setting. Drag affects the sampled ensemble, so document its use when
making quantitative equilibrium comparisons.
[LAMMPS thermostat and barostat documentation](https://docs.lammps.org/fix_nh.html)

Run the generated `plan.json` with `dmax run` and your own LAMMPS executable
or MPI launcher in an appropriate compute allocation. Each branch writes
`specific_volume_trace.dat` and `final.data`. The trace gives sampling age,
temperature, pressure, density, specific volume, box volume, and the three
periodic edge lengths. Each specific-volume sample equals the reciprocal of
its density in g/cm³, expressed in cm³/g. Average those reciprocals over the
retained sampling window when estimating mean specific volume.

The input temperature is a reference for grid construction. A specific-volume
break requires analysis of the completed traces and depends on the thermal
history and the sampled temperature window.

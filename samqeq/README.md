# samQEq

**samQEq** is a configurable fluctuating-charge (charge-equilibration) package for LAMMPS. The choices
that usually distinguish one charge-equilibration code from another, namely the shielding kernel, the
long-range treatment and the charge constraint, are run-time settings of one energy functional and one
matrix-free solver. The package provides `fix qeq/sam`, the companion pair style `coul/shield/intra`, the
per-atom reciprocal-space solver `kspace_style pppm/samqeq`, `compute dipole/samqeq`,
`compute samqeq/frontier`, and Kokkos device versions of the fix, pair and kspace styles. Version 1.1.0
adds band-aligned charge transfer between fragments (the gate) and the environment-screened local hardness
`eta_loc`.

## Contents

- [What the package solves](#what-the-package-solves)
- [Build](#build)
- [Usage](#usage)
  - [Parameter file](#parameter-file)
  - [Units convention](#units-convention)
  - [Molecule-optional solve](#molecule-optional-solve)
- [Long-range routes](#long-range-routes)
- [Shielding kernels](#shielding-kernels)
- [Conductors](#conductors)
- [Charge transfer between fragments (the gate)](#charge-transfer-between-fragments-the-gate)
- [Solver and run-time controls](#solver-and-run-time-controls)
- [Coupling to other potentials](#coupling-to-other-potentials)
- [Observables and free energies](#observables-and-free-energies)
- [Fix output](#fix-output)
- [GPU (Kokkos)](#gpu-kokkos)
- [OpenMP threading](#openmp-threading)
- [Verification](#verification)
- [Limitations](#limitations)
- [Changes from 1.0.x](#changes-from-10x)
- [License](#license)

Step-by-step guides are in [`doc/`](doc/README.md).

## What the package solves

At every solve the fix minimizes the second-order charge-equilibration energy

    E(q) = Σ_i (χ_i q_i + ½ η_i q_i²) + ½ Σ_{i≠j} J_ij(r_ij) q_i q_j

subject to a neutrality constraint, where χ and η are the per-type electronegativity and hardness and
`J_ij` is a shielded Coulomb kernel that tends to `1/r` at large separation. Charges are written as
`q = q⁰ + Δ`, so an ion keeps its formal charge `q⁰` and only the response `Δ` is solved for.

- **Kernel.** Three shielding kernels (cube-root, Gaussian overlap and the exact Slater-orbital Coulomb
  integral) are selectable at run time, and the pair style mirrors the choice so that forces and the charge
  solve use one kernel.
- **Long range.** The reciprocal-space contribution is evaluated inside the matrix-vector product, so a
  single projected Krylov solve returns fully long-range charges with no self-consistent outer loop.
- **Constraint.** An orthogonal projector imposes one neutrality constraint per fragment (molecule ID), or a
  single global constraint when the system has no molecule IDs.
- **Charge transfer.** On the gated routes an inter-fragment channel, weighted by a Lorentzian of the band
  alignment of the two fragments, lets aligned fragments exchange fractional charge; the solve is then a
  saddle point of an ACKS2-type Lagrangian.
- **Conductors.** The finite-width self-energy of a Gaussian charge can be added to the on-site hardness of
  designated types, which keeps the operator positive definite in the metallic limit.
- **Dynamics.** Charges are minimized each step (Born–Oppenheimer), predicted and corrected (ASPC), or
  propagated by an extended Lagrangian.

## Build

The package builds inside a LAMMPS source tree with CMake. It is tested against LAMMPS version 2 Sep 2026
(the `develop` branch at commit `d71abe6102`). It requires the **KSPACE, MOLECULE, RIGID and
EXTRA-FIX** packages; the device styles additionally require **KOKKOS**. The ACKS2/QEq solver base
and the per-atom reciprocal routine ship in-package, so neither REAXFF nor ELECTRODE is needed.
The CPU package was tested on the 2 Sep 2026 core. The `kokkos/` sources were compiled and tested against
the LAMMPS 30 Mar 2026 core; a Kokkos build on 2 Sep 2026 has not been tested.

Three edits to the host tree are required, and all three ship as patches in `patches/`; apply each with
`patch -p1` from the LAMMPS root:

| patch | purpose |
|---|---|
| `cmake_register_samqeq.patch` | registers `SAMQEQ` in `cmake/CMakeLists.txt` (the `STANDARD_PACKAGES` list and `pkg_depends(SAMQEQ KSPACE)`) |
| `kspace_pppm_peratom_brick_zeroing.patch` | zeroes the per-atom particle–mesh accumulators in `PPPM::allocate_peratom()`; without it a per-atom energy can be read from uninitialized memory |
| `fix_efield-friend.patch` | a friend declaration in `src/fix_efield.h`, so the fix can read an applied field |

Without the registration CMake completes without error and produces a LAMMPS binary that carries none of
the package's styles, so check every new build (step 5 below).

```bash
cp -r src <lammps>/src/SAMQEQ # 1. the package sources
cp kokkos/* <lammps>/src/SAMQEQ # only for a Kokkos build
cd <lammps> && for p in <this-release>/patches/*.patch; do patch -p1 < $p; done # 2. host-tree edits
mkdir build && cd build # 3. configure
cmake ../cmake -D PKG_SAMQEQ=on -D PKG_KSPACE=on -D PKG_MOLECULE=on -D PKG_RIGID=on \
      -D PKG_EXTRA-FIX=on # + -D PKG_KOKKOS=on ... for GPU, -D PKG_REAXFF=on for examples/reaxff_rdx
make -j # 4. build
./lmp -h | grep -c samqeq # 5. smoke test: a positive count means the styles are registered
LMP=$PWD/lmp bash <this-release>/tests/run_tests.sh # 6. test suite: expect failed=0
```

The `kokkos/` sources are kept apart because CMake compiles every `.cpp` in the package directory: copied
into a build without KOKKOS, they fail to compile. A LAMMPS version bump can silently drop a host-tree patch,
so re-apply all three after updating LAMMPS; the patches carry context and apply to nearby versions, but
only the version above is tested.

## Usage

```lammps
units metal
atom_style full # molecule IDs define the fragments
fix chg all qeq/sam <Nevery> <cutlo> <cuthi> <tol> <paramfile>
```

The command layout follows `fix qeq/reaxff`. Optional trailing keywords on the fix command:

| keyword | effect |
|---|---|
| `maxiter <N>` | Krylov iteration cap (default 1000). |
| `nowarn` | Suppress the non-convergence warning. It hides the one signal that the charges are not converged, so use it only when the cause is understood. |

### Parameter file

```
gamma_align kappa_bond r_ov [r_loc] [lr_alpha] [lr_ewald] [lr_ridge] [r_bond] [graph_wedge] [pd_lam_min] [graph_hop_max]
<type> <chi> <eta> <gamma> <q0> <eHOMO> <eLUMO> [<c3> <c4>] # one line per atom type
```

- `chi`, `eta`: electronegativity and hardness. `eta` must exceed the Coulomb coupling at bonding distance.
- `gamma`: the fourth column is the kernel parameter (γ for `cbrt`, the Gaussian radius `Rc` for
  `gaussian`, the Slater exponent ζ for `slater`).
- `q0`: reference charge.
- `eHOMO`, `eLUMO`: the molecular frontier levels (`eHOMO = −IP`, `eLUMO = −EA`). They are inert unless
  `gatelevels frontier` or `chilevels frontier` is set (see [the gate](#charge-transfer-between-fragments-the-gate));
  otherwise supply placeholders such as `-7 3`.
- `c3`, `c4` (optional, default 0): cubic and quartic on-site coefficients, adding `c3 q³ + c4 q⁴` to the
  site energy. A nonzero value turns on the nonlinear solve described under `quartic` below.
- `gamma_align`: the gate width γ of the gated routes (deck energy units); must be positive.
- `kappa_bond`, `r_ov`: amplitude and length of the intra-fragment bond softness `κ·exp(−r²/r_ov²)`; `r_ov` is
  also the length of the default Gaussian inter-fragment gate overlap.
- `r_loc`: radius of the local cluster of the local hardness `eta_loc` (default 2.5 Å).
- `lr_alpha`: damping α of the damped-shifted-force route (0 selects the short-range route).
- `lr_ewald`: route, 0, 1, 2 or 3 (see [below](#long-range-routes)). Any other value is refused.
- `lr_ridge`: Tikhonov diagonal hardness (eV/e²), 0 = off.
- `r_bond`: read and unused. `graph_wedge`, `pd_lam_min`, `graph_hop_max` (defaults 0.8 eV, 0.6 eV, 3):
  the edge threshold, eigenvalue floor and excluded hop count of the `eta_loc` cluster (`doc/03_charge_transfer_gate.md`).

### Units convention

`fix qeq/sam` supports `units metal` (eV) and `units real` (kcal/mol); any other unit style is refused.

- **Everything typed in the deck is in the deck's own energy units.** Every parameter-file column and every
  numeric `fix_modify` argument is read as eV under `units metal` and as kcal/mol under `units real`. The same
  physical model under `units real` needs its energy-dimensioned numbers scaled by 23.060549; charges are
  unchanged.
- **Internal constants are anchored in eV** and converted once, so they have the same physical meaning in
  both unit systems.
- **Solver tolerances mean the same physical convergence in both unit systems** (the residual criteria are
  rescaled internally).

`fix efield` coupling works in both `metal` and `real`. Log lines that report an energy print eV regardless of
the unit style.

### Molecule-optional solve

Molecule IDs are not required. Under `atom_style charge` every atom in the group belongs to one fragment, and
the projector enforces global charge neutrality, the standard QEq constraint for a bare solid. The Kokkos fix
refuses this case; use `fix qeq/sam`. Test case: `tests/cases/charge_solid_global`.

## Long-range routes

`lr_ewald` selects the route. The real-space part of the Ewald split is assembled with the short-range
operator, and the reciprocal per-atom potential comes from `kspace_style pppm/samqeq`, evaluated inside the
matrix-vector product. The solve is a projected conjugate gradient in the per-fragment-neutral subspace.

| `lr_ewald` | route |
|---|---|
| `0` | gas-phase saddle (short-range or, with `lr_alpha > 0`, damped-shifted force) with the inter-fragment gate; with `kspace_style pppm/samqeq` defined, the header `0` runs on route `3` |
| `1` | intramolecular shielding only; intermolecular pairs are bare `1/r` |
| `2` | all pairs shielded, `J(r) → 1/r` at long range; stable, energy-conserving NVE |
| `3` | gated Ewald: route `2` plus the inter-fragment gate, solved as a saddle point (BiCGStab) |

Routes 1 and 2 are a projected conjugate gradient with no inter-fragment charge transfer; routes 0 and 3 carry
the gate (see [below](#charge-transfer-between-fragments-the-gate)).

**Which one to pick.** All-pair shielding (`lr_ewald 2`) is the native samQEq choice for a model parameterized
under it. Published fluctuating-charge models with bare intermolecular Coulomb shield only the fixed
intramolecular geometry, and porting one faithfully (its own raw parameters, no refit) needs `lr_ewald 1`. With
the exact Slater kernel and Rick's raw exponents, `lr_ewald 1` reproduces TIP4P-FQ's gas dipole (1.8611 D
against 1.85 D) and liquid dipole (2.635 ± 0.002 D over eight 100 ps runs, against 2.637 D), while `lr_ewald 2` under the same kernel
under-polarizes the liquid by about 11% (2.340 D). The difference is structural (which pairs are shielded), not a
kernel-fit residual. `lr_ewald 1` runs closer to criticality and needs NVT.

Force consistency uses `coul/shield/intra` overlaid on `coul/long`:

```lammps
pair_style hybrid/overlay lj/cut 10.0 coul/long 10.0 coul/shield/intra 5.0 all
pair_coeff * * coul/long
pair_coeff 1 1 coul/shield/intra <gamma_1>
pair_coeff 1 2 coul/shield/intra <sqrt(gamma_1*gamma_2)>
pair_coeff 2 2 coul/shield/intra <gamma_2>
kspace_style pppm/samqeq 1.0e-6
```

The pair scope (`intra` or `all`) must match `lr_ewald` (`intra` for 1, `all` for 2 and 3); the fix checks this at
initialization and refuses a mismatch, because the charges are identical either way and only the forces move.
Under `hybrid/overlay`, give the `coul/shield/intra` coefficients one line per type pair: LAMMPS does not mix a
sub-style across type pairs that another sub-style (here `coul/long`) already covers, so per-type lines alone
leave the cross pairs with bare Coulomb in the forces while the solve shields them. For the `cbrt` kernel the
cross value is `sqrt(gamma_i*gamma_j)` from the parameter file's fourth column; a single `pair_coeff * *` value
is right only when every type carries the same value. The fix checks every type pair from the type tables at
initialization (the verdict does not depend on the rank count): an unassigned pair is refused at `lr_ewald` 2
and warned at `lr_ewald` 1, and a `cbrt` pair value that differs from `sqrt(gamma_i*gamma_j)` by more than the
`shieldcheck` tolerance, or a `gaussian`/`slater` per-type value that differs from the fourth column, is refused. The check covers every type with a positive fourth column in the parameter file, inside the fix group or not, including neutral spectator types: give every such type pair a `coul/shield/intra` line, or drop types the solve never sees from the parameter file.
The fix takes the Ewald split from the kspace style, so `kspace_modify gewald` is optional.

## Shielding kernels

`fix_modify <id> shield cbrt|gaussian [<lambda>]|slater [2s <type>...]`, mirrored by
`pair_style coul/shield/intra <cut> [intra|all] [cbrt|gaussian|slater] [2s <type>...]`:

| mode | `J(r)` | fourth column | notes |
|---|---|---|---|
| `cbrt` (default) | `1/∛(r³ + 1/γ³)` | γ | the native samQEq kernel |
| `gaussian` | `erf(α_ij r)/r` | Gaussian radius `Rc` | PQEq-form Gaussian overlap, optional `λ` |
| `slater` | exact Slater-orbital Coulomb integral | exponent ζ (1/Å) | published Slater-overlap models port with no refit; `2s <type>...` marks types with the 2s form factor (default 1s) |

All three tend to `1/r` at large `r` and are unit-correct in both `metal` and `real`. The tabulated Slater
kernel agrees with an independent reference quadrature to a maximum relative deviation of 5.2×10⁻¹⁵
(`doc/02_long_range_and_solvers.md`). `shield slater` with `lr_alpha > 0` is refused.

- **`fix_modify <id> iondamp <typeI> <typeJ> <b> [<n>]`** applies Tang–Toennies damping `f_n(b·r)` on top of the
  active kernel for designated ion pairs (mirrored by the pair keyword `iondamp`), quenching contact
  over-transfer while leaving the long-range complement untouched. Supported on `lr_ewald 2` and the
  short-range route; refused on `lr_ewald 1`, damped-shifted force and the Kokkos fix.
- **`fix_modify <id> shieldpair <ti> <tj> <R_ij>`** sets a per-type-pair Gaussian radius in place of the
  combination rule. The fix pushes the table into `coul/shield/intra` so that forces and solve share one
  kernel. Not available on the Kokkos kernels.

## Conductors

`fix_modify <id> gself on|off [width <Å>] [types <t1> ...]` adds the finite-width self-energy
`K_e/(√π w)` of a Gaussian charge of width `w` to the on-site hardness of the listed types (default: all
types, `w` = 0.5 Å). Widths above about 0.75 Å let the layer charges of a slab alternate in sign, so keep
`w` at or below 0.5 Å. Without it, the operator of a metallic slab becomes
indefinite once η falls below the contact value of its own kernel (about 3.5 eV for the Au(111) slab of the paper); with it, the smallest eigenvalue stays positive.

## Charge transfer between fragments (the gate)

On routes 0 and 3 two fragments `i`, `j` are coupled by `W_ij = Ω(r)·g(d)`, where `g(d) = γ/(d² + γ²)` is a
Lorentzian of the band alignment `d = ½(η_loc,i + η_loc,j) − |Δχ|` (the Mulliken charge-transfer energy) with
width `γ = gamma_align`, and `Ω` is an overlap. Aligned donor–acceptor pairs exchange a fraction of an electron;
mismatched pairs, whose `d` is many times `γ`, exchange almost nothing. The gate width uses the per-atom local
hardness `eta_loc`, the Schur complement of each site's local cluster within `r_loc`.

| `fix_modify <id> ...` | effect |
|---|---|
| `gateoverlap gaussian` \| `slater <λ>` \| `orbital <λ>` | Inter-fragment overlap: `exp(−r²/r_ov²)` (default), `exp(−r/λ)`, or `exp(−r/λ)` weighted by the Hückel frontier-orbital amplitudes. |
| `gatelevels atomic` \| `frontier` | Gate centre from the per-atom χ and `eta_loc` (default) or from the molecular `eHOMO`/`eLUMO`. |
| `chilevels atomic` \| `frontier` | Driving χ: atomic (default), or each fragment's χ shifted rigidly to its molecular electronegativity `−½(eHOMO + eLUMO)`. For a molecule on a metal, use `chilevels frontier` without `gatelevels frontier`. |
| `gateforce on` \| `off`, `gatechain on` \| `off` | The gate force `∂E_X/∂x` and its `eta_loc(R)` chain term (both default on). Neither changes the charges. |
| `xreg <value>` | Regularization of the saddle's u-block (default 10⁻⁶ eV); a closed gate leaks charge in proportion to it. |
| `gateguard on` \| `off` | Initialization diagnostics for type pairs at gate resonance (default on). |
| `indefcheck on` \| `off` [`maxsteps N`] [`every N`] | On `lr_ewald 1` or `2`, at the first solve of a run, warn when a Lanczos estimate of the smallest constrained eigenvalue is negative, and log the estimate otherwise (default on). `maxsteps` caps the Lanczos steps (default 1000, range 24 to 5000); `every` skips the check when the previous one was fewer than N steps earlier (default 10000; 0 = every run). On the other routes (`lr_ewald 0`, `lr_ewald 3`, `bondsoft`, `xl`) one log line says the check is not run. |
| `etaloc diagonal on` \| `off` | Put `eta_loc` on the solve diagonal (default off). |
| `etaloc exclude component` \| `hops` | Drop the site's whole finite molecule from its own cluster (default), or hops 1..`graph_hop_max` of the edge graph. |
| `etaloc envself solve` \| `gas` | Environment rows of `gself`-folded types carry the solve diagonal `η + E_self` (default) or the bare `η`. |
| `etaloc gselfedges off` \| `on` | Whether unbonded atoms of `gself`-folded types form edges of the cluster graph (default off). |
| `etaloc ...` | Further options (`edges`, `envdiag`, `molcharge`, `force`, `taper`, `kernel`, `floor`, `maxcluster`) and `etacache`: see `doc/03_charge_transfer_gate.md`. |

The gate energy `E_X = ½ Σ_{i<j} W_ij (u_i − u_j)² + ½ (xreg + lr_ridge) Σ_i u_i²` (with `u` the saddle
potentials) is reported as `f_<id>[4]` and is not part of `pe`; the conserved NVE quantity is
`ke + pe + f_<id>[4]`. Guide: [`doc/03_charge_transfer_gate.md`](doc/03_charge_transfer_gate.md).

## Solver and run-time controls

| `fix_modify <id> ...` | effect |
|---|---|
| `energy yes` | Count the on-site self-energy `Σ(χ_i q_i + ½ η_i q_i²)` in the potential energy (force-free). |
| `eselfref qs` \| `q` | Basis of the reported self-energy (reporting only). |
| `xl <q_mass> <q_tdamp>` [`<T_q>`] [`<seed>`] [`masswt`] | Extended-Lagrangian charge dynamics (velocity-Verlet charges, `lr_ewald 1` or `2`; refused on header `lr_ewald 3` and with `bondsoft`). On the same benchmark in NVE the nuclear temperature falls from 320 to 69 K in 10 ps; use it under a thermostat. `T_q` adds a fluctuation–dissipation-balanced Langevin charge thermostat; `masswt` sets `m_i = m0·eta[type]` for a uniform fictitious frequency. |
| `aspc <n_corr>` [`order`] \| `rtol <v>` \| `off` | Always-stable predictor–corrector (`lr_ewald 2`); `order` is the predictor order k = 1, 2 (default) or 3, and other values are refused. A corrected step is accepted only if it is bounded and its relative residual is below `rtol` (default 0.01); otherwise the step falls back to the exact solve. The acceptance test does not bound energy conservation: on the 64-molecule water benchmark in NVE, `aspc 2` needs 2 matvecs per step against 18 for the exact solve, accepts every step at residuals near 5×10⁻⁴, and cools the system by about 1100 K/ns. Use it under a thermostat. |
| `spikeguard <q_spike> <k_spike>` \| `off` | Soft restoring force on any charge above `q_spike` under XL (default on; inactive in normal dynamics). |
| `quartic_solver picard` \| `newton`, `quartic_scftol <x>`, `quartic_prox <P>` [`<maxdbl>` [`<dmax>`]], `quarticrescue <rounds>` [`<ratio>`] [`<tolfac>`] | Controls of the quartic solve: the solver (default Picard), its stopping tolerance on max\|dq\| (default 10⁻⁵), a proximal term for the Newton solver, and the rescue rounds of a stalled Picard solve (defaults 2, 0.75, 0.1; 0 = off). |
| `setup_skip error` \| `allow` | A run-boundary setup that skips the solve on a moved geometry is an error (default) or a warning. |
| `ridge eig <floor>` [`<m>`] [`<every>`] [`<delta>`] | Near-critical regularizer: an `m`-step Lanczos estimate of the smallest eigenvalue sets a Tikhonov ridge so that `λ_min + ridge ≥ floor`. The Lanczos value is an upper bound, so use `m ≥ 60` on interface cells; `<delta>` budgets the estimate error. Other modes: `ridge <q_onset> <gain>`, `ridge local ...`, `ridge off`. |
| `rnd off` \| `<qfreeze>` [`<maxconsec>`] | Freeze charges above `qfreeze` for at most `maxconsec` steps instead of aborting a near-critical solve. |
| `precond ilu` [`drop_tol`] \| `diag` | Preconditioner for the ACKS2 saddle: diagonal (default) or a centralized block-ILUT for the near-singular metallic limit. |
| `saddlestop <f>` | The saddle BiCGStab (host and device) stops when the relative residual falls below `f`×tolerance (default 0.01; `f` in (0,1]) and certifies that exit against the true residual `b − Ax`, restarting the recurrence from it (at most three times) when it is above the stop. The tolerance bounds the residual, not the charges: on the saddle BiCGStab's charge error per unit residual is 10–200×, so the default stop costs about two extra matvecs per solve for charges converged to the stated tolerance. Convergence counts and warnings still use the tolerance itself; `SOLVER-DIAG` reports `nonconv=` (uncapped solves returned above it), `rr=` (residual replacements) and `rec=` (the recurrence residual at the last converged exit). MINRES stops on `‖r‖/‖b‖` and is unaffected. |
| `bondsoft off` \| `<kappa> <bcut>` | Standard ACKS2 bond softness. Arming it selects MINRES and the Gaussian taper-cutoff operator. |
| `recip_self peratom` \| `auto` \| `<raw>` | Grid self-term subtracted from the diagonal. `peratom`: the exact per-atom value from `pppm/samqeq` (recommended where the mesh allows, at least 9 points per direction at order 5; not on Kokkos). `auto` (default): a scalar calibrated by deterministic probes. `<raw>`: pin the scalar, in the kspace style's internal units (1/Å; multiply by the Coulomb constant for eV/e²). A pin belongs to one Ewald split; the fix warns when it departs by more than 2% from the converged-mesh limit `2 g_ewald/√π` of the current split. |
| `recip_probes <K>` | Number of deterministic probe pairs for the grid self-term calibration (default 16). The calibration is repeated only when the grid changes, and a jump at an unchanged grid is refused. |
| `devsolve on` \| `off` | Kokkos only: run the solve on the device (default off). The device CG stops on the same criterion as the host CG, publishes the same residual (read by the ASPC acceptance test) and prints the same `SOLVER-DIAG` line. The quartic, the per-atom ridge and `solver minres` run on the host; the Lanczos estimate of `ridge eig` uses the device operator, and a host solve on a device-solve step rebuilds the host matrix first. |
| `solver cg` \| `minres [<qcap>]` \| `cg nofallback` | Krylov solver (default `cg`, with automatic MINRES fallback on divergence; `nofallback` disables it). `<qcap>` enables the stall-gated charge truncation of MINRES. |
| `solver warmstart on` \| `off` | Seed the solve from the previously converged charges (default off). |
| `shieldcheck <tol>` \| `on` \| `off` | Initialization checks that the pair style and the fix use the same kernel, parameters, cutoff range, scope, type-pair assignment and per-type-pair kernel parameter. `<tol>` is the tolerance of the range and `cbrt` pair-parameter checks in eV per unit charge pair (default 0.02). `off` disables every check and warns. |
| `ionfield on` \| `off` | Fixed charges outside the fix group enter the solve through their field (`on`). A deck with such charges must say which it intends; `off` acknowledges an ion-blind solve. |
| `quartic <group> <c4>` [`<c>`] [`<niter>`] [`<mix>`] [`<fld0>`] [`<qref>`] | Quartic on-site wall `c4 q⁴` on the group (with `qref > 0`, on `|q| − qref` only), solved by damped Picard iteration (`niter` passes, mixing `mix`). It acts on the charges only and adds no force term, so dynamics under it do not conserve energy. |
| `shield ...`, `iondamp ...`, `shieldpair ...`, `gself ...` | See the sections above. |

## Coupling to other potentials

`fix qeq/sam` builds its own neighbor list and reads its own parameter file, so it can be overlaid on any
LAMMPS potential.

- **Fixed-charge force fields.** Overlay `coul/shield/intra` and `coul/long` on the existing pair style as in
  [Long-range routes](#long-range-routes).
- **ReaxFF.** Replace `fix qeq/reaxff` with `fix qeq/sam` (enable `PKG_REAXFF`). The fix needs its own
  parameter file; ReaxFF was parameterized against its own charges, so re-validate after swapping the charge
  method.

## Observables and free energies

- **`compute dipole/samqeq [debye]`** returns per-molecule dipoles from the live charges: the mean `|μ|` and a
  5-vector. A molecule with nonzero net charge has an origin-dependent dipole; the compute handles it
  explicitly (see the header of `compute_dipole_samqeq.cpp`). Molecule ID 0 is excluded.
- **`compute samqeq/frontier`** reads the per-fragment frontier levels (HOMO, LUMO, gap) out of the live
  solve, on a global (whole-fragment) and a local (`eta_loc`) route. See
  [`doc/12_frontier_levels.md`](doc/12_frontier_levels.md).
- **`energy yes`** makes `pe` the complete samQEq energy (pair + kspace + self-energy), and `compute fep` then
  works directly with `fix qeq/sam` for pair-coefficient and fixed-charge perturbations. See
  [`doc/10_free_energy.md`](doc/10_free_energy.md).

## Fix output

- `f_<id>`: the on-site self-energy `Σ(χ_i q_i + ½ η_i q_i²)` (extensive).
- `f_<id>[1..4]` (intensive): [1] Picard iterations of the most recent quartic solve, [2] its final max|dq| (e),
  [3] the cumulative count of quartic solves that hit the iteration cap unconverged (all three 0 without a quartic
  Picard solve), [4] the gate energy `E_X` (0 on routes 1 and 2 and before the first solve).
- `f_<id>` per atom: `eta_loc`.

## GPU (Kokkos)

`-sf kk` selects `fix qeq/sam/kk`, `coul/shield/intra/kk` and `pppm/samqeq/kk`. On a single node of four V100
GPUs the largest tested systems run at about twice the throughput of a 128-core CPU node. Multi-node GPU
scaling is limited by the collective communication inside the iterative solve.

The device path refuses, at initialization, the configurations it does not implement: molecule-free
long-range systems, `recip_self peratom`, `kspace_modify slab`, `iondamp` and `shieldpair`. The gate force runs
through the host routine; see `tests/kk/expect.txt` for the device class of every test case.
Routes the device solve does not cover run on the host. With GPU-aware MPI, pass
`-pk kokkos gpu/aware on`.

## OpenMP threading

`package omp N` threads the hot loops inside the fix, with no new keyword or style variant. Threading engages
only above about 4096 atoms per rank, because fork/join overhead makes small cells slower. Results are
bit-identical run to run at a fixed thread count but not across thread counts. On a 5184-atom deck with one
MPI rank, four threads give 1.23×; two MPI ranks give 1.80×, so MPI ranks remain the first choice.

## Verification

- **A published model, without refitting.** TIP4P-FQ with the exact Slater kernel and `lr_ewald 1`
  reproduces the gas and liquid dipoles quoted above (`examples/tip4pfq_liquid/`).
- **ReaxFF charge equilibration.** The native ReaxFF charge-equilibration step is reproduced to about
  10⁻⁹ e.
- **Kernel comparison.** `examples/kernel_comparison/` runs the same system under two kernels, with both decks
  and the reference output.
- **Test suite.** `tests/` holds self-contained cases, each compared against committed per-atom
  charges at 10⁻⁹ relative tolerance. `tests/CASES.txt` lists them. Run with

  ```bash
  LMP=/path/to/lmp tests/run_tests.sh # all cases, np=1
  LMP=/path/to/lmp tests/run_tests.sh <case> ...
  ```

- **Initialization checks.** At startup the fix asserts that the pair style and the solve use the same kernel,
  kernel parameters, cutoff and pair scope, and refuses a mismatch rather than integrating forces from one
  operator while solving charges against another.

## Limitations

- Physical validation is limited to water models, one gold-slab configuration and two ReaxFF systems.
- The gate has been calibrated against DFT for aromatic molecules on Au(111) and Ag(111) and for one
  donor–acceptor complex; `gamma_align` is not transferable as a literature Γ.
- The default atomic-charge solve should not be used for the longitudinal response of long molecules; the
  bond-softness kernel that restores the correct scaling needs two parameters the shipped sets do not supply.
- MINRES is unpreconditioned.
- The device solve covers the atomic-charge path on a single node; other routes solve on the host.

## Changes from 1.0.x

- New: the gated routes (`lr_ewald 3`, and the inter-fragment gate on `lr_ewald 0`), the gate and `eta_loc`
  keywords above, `compute samqeq/frontier`, the four-slot fix vector, the quartic-solve controls
  and `setup_skip`.
- **Behaviour change on `lr_ewald 0`.** In 1.0.x route 0 had no inter-fragment coupling; in 1.1.0 it carries the
  gate. A multi-fragment deck on route 0 whose fragments come within the overlap range now exchanges a small amount
  of charge, so its charges and energy differ from 1.0.x. Atoms with molecule ID 0, and every atom of a
  molecule-free system, are coupled pairwise by the gate as well. Decks with a single molecule are unchanged. No
  keyword restores the 1.0.x route 0 (`gamma_align` must be positive); use route 1 or 2 for strictly neutral
  fragments. When route 0 couples at least one inter-fragment pair, the log prints a one-time
  `samqeq: NOTE lr_ewald 0 gate: ...` line saying so (a note, not a warning).
- A header `lr_ewald 0` with `kspace_style pppm/samqeq` now runs on route 3 instead of being refused.
- New: the `indefcheck` certificate (on by default). On `lr_ewald 1` or `2` it prints one `samqeq: indefcheck:` log
  line per run with the Lanczos estimate of the smallest constrained eigenvalue (a WARNING when the operator is
  INDEFINITE); 1.0.x had no such check, so these decks now log one more line per run.
- `xl` is refused on header `lr_ewald 3` (new in 1.1.0) and, a change from 1.0.x, with `bondsoft`: 1.0.x accepted
  `xl` with `bondsoft` but propagated the charges without the bond-softness block.
- **Behaviour change in the grid self-term (`recip_self`) calibration.** When a calibration probe finds no
  fix-group partner inside the pair window (fine meshes, small groups), 1.1.0 calibrates `recip_self` from K lone
  probe charges; 1.0.x fell back to a single legacy pair. Charges and energies of such decks differ from 1.0.x.
  `fix_modify <id> recip_probes 0` restores the 1.0.x value. Three 1.0.2 test decks, run unchanged on 1.1.0, move
  for this reason and only this one: `gself_cluster_energy` (charges by up to 7.2e-4 e), `metal_slab_gself`
  (9.5e-6 e) and `shield_special00` (6.1e-3 e; pe −116.50 → −117.09 eV); with `recip_probes 0` added all three
  reproduce their 1.0.2 goldens exactly. A restart file written by 1.0.x is read, and its grid self-term is
  re-calibrated on the 1.1.0 route.
- The 1.1.0 goldens in `tests/` reflect both behaviour changes above and the edits to some shared decks; they are
  not interchangeable with the 1.0.x goldens.

## Version and citation

This is samQEq 1.1.0, archived at Zenodo, https://doi.org/10.5281/zenodo.25764278. Version 1.0.2 is archived at
https://doi.org/10.5281/zenodo.23629400 and 1.0.1 at https://doi.org/10.5281/zenodo.23051745. If you use
the package, please cite the record of the version you use and the accompanying paper: N. Solan, D. Sun and T. A. Pascal, "samQEq: universal charge equilibration
for molecules and conductors", Computer Physics Communications (submitted).

## License

Derived from LAMMPS (`fix_acks2_reaxff`) and distributed under the GNU General Public License, version 2.

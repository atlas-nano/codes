# 12 — Frontier levels as an observable (`compute samqeq/frontier`)

Reads out the **per-fragment frontier orbital levels** ε_HOMO / ε_LUMO (hence IP, EA, and the gap)
from the live samQEq charge solve, every step, with no QM call. This is the measurement side of the
χ/η ≡ HOMO/LUMO thesis: the charge solve already *is* a frontier-level calculation, and this compute
projects the answer out of it.

Typical uses: electrolyte **oxidative/reductive stability windows**, which species in a mixture is
least stable (species accounting), and how those levels **shift with environment and applied
potential** — the last one being what post-hoc cluster-DFT structurally cannot do.

---

## The convention — read this before you interpret any number

samQEq's `eta` is the **FULL frontier gap**, `η = IP − EA`. That follows from the energy form the
solver actually minimizes, `E = Σ_i(χ_i q_i + ½ η_i q_i²) + …`, and it is the definition of the
Rappé `Xo`/`Jo` columns every `.param` file is built from. Therefore:

```
IP = χ + η/2 EA = χ − η/2
ε_HOMO = −(χ + η/2) ε_LUMO = −(χ − η/2) gap = η
```

> ⚠ The **Parr–Pearson** symbol set uses `η` for the HALF-gap and carries the full gap separately as
> `J⁰`. That is a different η from the one in your param file, and mixing the two puts a **factor of 2**
> into every level. When in doubt, trust the param file.

> ⚠ Not to be confused with the per-type `eHOMO`/`eLUMO` **columns 6–7 of the param file**. Those are
> inert unless you turn on `fix_modify <ID> gatelevels frontier` or `chilevels frontier` (guide 03), so in most decks they hold
> placeholders like `-7 3`. This compute ignores them entirely and derives levels from the solve.

---

## Minimal deck

```lammps
units metal # metal => chi/eta are already eV; real works too (auto-converted)
atom_style full # REQUIRED: fragments are molecule IDs
# ... box, atoms, pair_style ...

fix chg all qeq/sam 1 0.0 12.0 1.0e-9 my.param
compute fr all samqeq/frontier verbose

thermo_style custom step pe c_fr
run 0 # one solve is enough; levels exist as soon as charges do
```

`run 0` is sufficient — the levels are a property of the current geometry, not of a trajectory.

### Keywords

| keyword | default | meaning |
|---|---|---|
| `fix <fixID>` | auto-detect | which `qeq/sam` fix to read. Required only if you have more than one. |
| `primary local\|global` | `local` | which route feeds the scalar and `vector[7]`. |
| `center chi\|mu` | `chi` | centre of the local route: the per-type χ, or the fragment chemical potential μ_f (the charge-constraint multiplier, which carries the local electrostatic potential). `mu` needs `fix_modify <fixID> frontier mu on` and costs about one matvec per output step. |
| `verbose` | off | print a per-fragment table to the log at every invocation. Use this for one-shot molecule work. |
| `maxatom <N>` | 20000 | safety cap (see *Cost* below). |

---

## The two routes, and why there are two

Every fragment is reported **twice**. This is not redundancy — the routes answer different questions
and they disagree in a known direction.

**GLOBAL (`chi_mol`, `eta_mol`, cols 3–6).** The EEM/Sanderson projection onto the uniform
charge-addition direction: assemble the fragment's energy Hessian (diagonal = bare atomic η,
off-diagonal = the solver's own shielded `J_AB(r)`), invert it, then

```
S_f = 1ᵀ (η^f)⁻¹ 1 η_mol = 1/S_f χ_mol = [1ᵀ (η^f)⁻¹ χ^f] / S_f
```

This is the thermodynamic response to adding an electron to the *whole* fragment.
**It over-softens as the fragment grows** — a documented, reproducible artifact: −(X^f)⁺ annihilates
precisely the uniform mode η_mol probes, so the predicted gap keeps shrinking with size even for an
insulator (reference run: η_mol 7.31 → 1.16 eV over N = 2..32).

**LOCAL (cols 7–8).** Uses the solver's relaxed local hardness `eta_loc,i` (the Schur
complement / inverse-diagonal it already computes every step) with the per-atom driving `χ_i`,
scalarized by **which site ionizes first**:

```
ε_HOMO = max_i [ −(χ_i + η_loc,i/2) ] ε_LUMO = min_i [ −(χ_i − η_loc,i/2) ]
```

`eta_loc` is size-stable over the same series (7.16 → 7.80) **and** it carries the environment: it is
the Neaton image-charge renormalization, so the local route is the one that responds to a nearby
metal surface or a polarizable interface. That makes it the default `primary`.

**Rule of thumb:** for a small isolated molecule the two agree and either is fine. For anything
larger than a few heavy atoms, or anything near an interface, use **local** — and if you are
calibrating against reference IPs, score both and report which tracks, rather than assuming.

> ### ⚠ The global route is not trustworthy at covalent bond lengths
>
> This was measured, not feared. Against NIST **vertical** ionization energies for 13 small molecules
> built from universal Rappé parameters, the global route scored **r = 0.29** and ordered same-group
> pairs *backwards* — predicted H₂O < H₂S when experiment has H₂O > H₂S, and HF < HCl when experiment
> has HF > HCl. A geometry-free average of the same atomic parameters scores r = 0.60, i.e. **the
> projection destroys information relative to its own inputs.**
>
> Cause: when the shielded off-diagonal `J_AB` rivals the atomic `η` (measured `J/η` = 0.65–1.18 at
> bond distances), two things break. The EEM weights escape `[0,1]`, so `χ_mol` leaves the atomic
> range entirely (NH₃ → 9.92 eV when both atomic χ ≤ 6.90). And — separately — the Hessian goes
> **indefinite on the charge-conservation subspace** for 7 of those 13 molecules, meaning the level is
> a saddle of an ill-posed energy model rather than a minimum. The two do not coincide: H₂S is
> indefinite with all weights fine, H₂O is definite with a negative weight. **Column 11 detects the
> second; there is no flag for the first — check `chi_mol` against your atomic χ range yourself.**
>
> The repair is **SQE/ACKS2 bond hardness** (a bond-graph Laplacian added to the Hessian), not a
> reparameterization: a single untuned κ anywhere in 2–40 eV removes both pathologies and fixes both
> inversions (hydride r 0.094 → 0.75). That term is not yet wired into this compute — until it is,
> treat global-route *absolute* levels as indicative only. Relative levels within one chemical family,
> at fixed geometry, degrade more gracefully. The **local** route is unaffected by all of this.

---

## Output

Scalar = mean fragment IP (eV) on the primary route.

`c_fr[i]` — 8-slot summary vector:

| slot | meaning |
|---|---|
| 1 | number of fragments scored |
| 2 / 3 / 4 | mean IP / mean EA / mean gap — **global** route |
| 5 / 6 / 7 | mean IP / mean EA / mean gap — **local** route |
| 8 | **minimum** fragment IP in the system, primary route — i.e. *what oxidizes first* |

`c_fr[f][c]` — one row per fragment, 11 columns:

| col | meaning |
|---|---|
| 1 | molecule ID |
| 2 | atoms in the fragment |
| 3 / 4 | `chi_mol` / `eta_mol` (global; `eta_mol` is the FULL gap) |
| 5 / 6 | ε_HOMO / ε_LUMO — global route |
| 7 / 8 | ε_HOMO / ε_LUMO — local route |
| 9 | index (0-based, within the fragment) of the site carrying ε_HOMO — the site that ionizes |
| 10 | fragment net charge |
| 11 | **status: 0 = ok · 1 = Hessian not positive definite on the Σq=0 subspace · 2 = singular.** Always check this before using a global-route level. |

**All energies are eV regardless of deck units.** Rows are ordered by ascending molecule ID, so they
are stable across runs and across processor counts.

---

## Worked example (also the regression case)

Two fragments 10 Å apart, `units metal`, Rappé O/H/Li rows:

* **mol 1** — one isolated Li-like atom → must return the atomic values exactly.
* **mol 2** — an O-like + H-like diatomic at r = 2.0 Å → must match the closed form
  `η_mol = (η_Aη_B − J²)/(η_A + η_B − 2J)`, `J = qqrd2e/∛(r³ + 1/γ³)`.

| | χ_mol | η_mol | ε_HOMO (g) | ε_LUMO (g) |
|---|---:|---:|---:|---:|
| mol 1 (atom) | 3.004900 | 4.773700 | −5.391750 | −0.618050 |
| mol 2 (diatomic) | 6.569766 | 10.080583 | −11.610057 | −1.529474 |

For the isolated atom the **local route must reproduce the global route exactly** (an atom with no
neighbours inside `r_loc` has `eta_loc = eta`) — that equality is the sharpest single check that the
plumbing is right.

Both numbers are pinned by the regression case `tests/cases/frontier_levels`.

---

## Gotchas

- **`atom_style full` (or any style with molecule IDs) is required** — fragments *are* molecule IDs.
  A deck on bare `atom_style charge` will be rejected at construction.
- **One solve must have happened.** The compute errors out if `eta_loc` is not populated yet; `run 0`
  after the fix is defined is enough. Defining the compute before the fix and invoking it in the same
  breath is the usual way to trip this.
- **Molecule ID 0 is a real fragment here.** Unlike `compute dipole/samqeq`, mol-0 is not excluded —
  in a deck where bare ions or metal atoms all carry mol 0, they are pooled into one giant
  "fragment" whose global-route level is meaningless. Give physically distinct species distinct
  molecule IDs.
- **★ On a small ISOLATED molecule the local route degenerates to atomic levels.** `eta_loc` is built
  from a local cluster that *excludes* the site's own molecule (by default the whole finite molecule,
  `etaloc exclude component`; with `etaloc exclude hops` its 1-2/1-3/1-4 neighbours, `graph_hop_max`,
  default 3) — by design, since it exists to measure **environment** screening, not intramolecular
  bonding. So in a 2-atom fragment each atom's cluster is just itself and `eta_loc = η_bare`. In the
  worked example above the diatomic's local levels decode to exactly 12.9841 and 13.3640 eV — the
  bare H and O hardness. Consequences: (i) for a gas-phase molecule the local ε_HOMO is *the least-bound
  atom's* level, not a molecular one — do not read it as a molecular IP; (ii) the local route only
  becomes informative once there is something within `r_loc` to screen against (solvent, a
  counter-ion, a metal surface), which is precisely the regime it is meant for. Calibrating against
  gas-phase molecular IPs? Score the **global** route — or disable the exclusion with
  `etaloc exclude hops` and `graph_hop_max = 0`, which is **header field 11** of the param file (there
  is no `fix_modify` for the hop count, so you must spell out all eleven: `gamma_align kappa_bond r_ov
  r_loc lr_alpha lr_ewald lr_ridge r_bond graph_wedge pd_lam_min graph_hop_max`; a field 11 given
  explicitly selects `etaloc exclude hops` unless the keyword is set).
- **Cost.** Every rank gathers the whole group and inverts a dense matrix per fragment; it is built
  for molecular and cluster cells, not bulk slabs. The `maxatom` cap (default 20000) stops you
  pointing it at a 200k-atom metal slab by accident. Raising it is legal — just mean it.
- **A fragment bonded to its own periodic image** (an infinite polymer, a metal slab) has no finite
  molecular level; `η_mol → 0` is the metallic limit, not a bug. Use the local route there.
- Fragments whose hardness matrix is numerically singular fall back to the local route and raise a
  one-time warning rather than emitting a garbage level.
- **A clean inverse does not mean a valid level.** An indefinite-on-the-constraint-subspace Hessian
  inverts perfectly well; that is why column 11 exists and why a pivot/singularity test alone is not
  enough. A counted warning fires when any fragment is flagged.

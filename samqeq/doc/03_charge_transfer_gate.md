# 03 — Band-aligned charge transfer (the gate)

On the plain routes (`lr_ewald 1` and `2`) charge cannot move between molecules. The gated routes
(`lr_ewald 0`, the gas-phase saddle, and `lr_ewald 3`, gated Ewald) add an inter-fragment
charge-transfer channel that opens only when the two fragments' electronic levels align, so a
donor–acceptor complex transfers fractional charge while mismatched molecules do not.

## The physics in one line

The gate is a Lorentzian `g(d) = γ/(d² + γ²)` of the band alignment
`d = cross_gap = ½(η_loc,i + η_loc,j) − |Δχ|` (the Mulliken charge-transfer energy `IP_D − EA_A`), with
the width `γ = gamma_align` (param header field 1) playing the role of the Newns–Anderson resonance
broadening Γ. Charge flows to equalize the chemical potential (driven by `Δχ`), but a large-gap partner
suppresses it unless the driving exceeds the gap-set threshold. The inter-fragment coupling is
`W_ij = Ω(r_ij)·g(d_ij)`, with an overlap `Ω` set by `gateoverlap`; the intra-fragment coupling is the
bond softness `κ·exp(−r²/r_ov²)` (header fields 2 and 3).

`gamma_align` is in the deck's energy units (eV under `units metal`, kcal/mol under `units real`).

## Minimal deck (a donor–acceptor pair)

```
units metal
atom_style full
boundary p p p
read_data da.data # donor molecule (one mol-ID) + acceptor molecule (another mol-ID)

pair_style hybrid/overlay lj/cut 12.0 coul/long 12.0 coul/shield/intra 5.0 all
pair_coeff ... # your vdW
pair_coeff * * coul/long
pair_coeff * * coul/shield/intra 1.11
kspace_style pppm/samqeq 1.0e-4

fix chg all qeq/sam 1 0.0 12.0 1.0e-6 da.param # header field 6 (lr_ewald) = 3
fix_modify chg gateoverlap slater 1.2 # inter-fragment overlap S(r)=exp(-r/lambda)
fix_modify chg gatelevels frontier # gate centred on the molecular eHOMO/eLUMO
fix_modify chg precond ilu # block-ILUT saddle preconditioner
run 0
compute qd donor reduce sum c_q # the transferred charge is the net charge each molecule acquires
```

The parameter header is

```
gamma_align kappa_bond r_ov [r_loc] [lr_alpha] [lr_ewald] [lr_ridge] [r_bond] [graph_wedge] [pd_lam_min] [graph_hop_max]
```

(`r_loc` default 2.5 Å, `lr_ewald` default 0; `r_bond` is read and unused; fields 9–11 condition the local
hardness, see *Local hardness* below). Per-type rows carry `type chi eta gamma q0 eHOMO eLUMO [c3 c4]`.

A header `lr_ewald 0` with a `pppm/samqeq` kspace style is run on the gated Ewald route (`lr_ewald 3`); the log
says so.

## Gate controls (`fix_modify <id> ...`)

| keyword | effect |
|---|---|
| `gateoverlap gaussian` | Inter-fragment overlap `exp(−r²/r_ov²)` (default). It shares `r_ov` with the intra-fragment bond softness, so fitting the CT decay through `r_ov` also moves every molecule's internal charges; `slater` and `orbital` decouple the two through `λ`. |
| `gateoverlap slater <λ>` | Slater overlap `exp(−r/λ)`, a gentler distance response. |
| `gateoverlap orbital <λ>` | Hückel frontier-amplitude-weighted overlap `(|c_H,i c_L,j| + |c_L,i c_H,j|)·exp(−r/λ)`: charge transfer is routed through the frontier lobes, which removes the spurious molecule-size scaling of the isotropic per-atom sum. |
| `gatelevels atomic` | Gate centred on the per-atom χ and `eta_loc` (default). |
| `gatelevels frontier` | Gate centred on the molecular frontier levels `eHOMO`/`eLUMO` of the param file (each type must have `eLUMO > eHOMO`). |
| `chilevels atomic` | The QEq driving χ is the per-type atomic χ (default). |
| `chilevels frontier` | Each fragment's atomic χ values are shifted rigidly so that their mean equals the fragment's molecular electronegativity `−½(eHOMO + eLUMO)` (one-sided rule: a gap below 0.05 eV takes `−eLUMO`). Only the inter-fragment driving force moves; every intra-fragment χ difference is kept. Independent of `gatelevels`. |
| `xreg <value>` | Regularization of the saddle's u-block (deck energy units, default 10⁻⁶ eV). A closed gate leaks charge in proportion to `xreg + lr_ridge`; use `xreg 0` with a tight tolerance where exact per-fragment conservation matters. |
| `precond ilu [drop_tol]` \| `diag` | Saddle preconditioner (default `diag`); `ilu` for the dense and metallic limits. |
| `gateguard on` \| `off` | Initialization diagnostics for type pairs at gate resonance (`d ≤ gamma_align`); messages only (default on). |
| `gateforce on` \| `off` | The gate force (below; default on). |
| `gatechain on` \| `off` | The `eta_loc(R)` chain term of the gate force (default on). |
| `indefcheck on` \| `off` [`maxsteps N`] [`every N`] | At the first solve of a run on `lr_ewald 1` or `2`, a Lanczos estimate of the smallest eigenvalue of the constrained operator; warns when it is negative (default on). On the gated route (`lr_ewald 3`) one log line says the check is not run. |

The `eHOMO`/`eLUMO` columns (set `eHOMO = −IP`, `eLUMO = −EA` of the molecular frontier orbitals) are inert
unless `gatelevels frontier` or `chilevels frontier` is set; otherwise placeholders such as `-7 3` are fine.

### Driving force for a molecule on a metal

For a molecule on a metal surface, use `chilevels frontier` **without** `gatelevels frontier`. In a held-out
test against dispersion-corrected DFT on four aromatic molecules on Au(111) and Ag(111), the frontier centre
transferred between molecules (the CT(z) log-slope spread was 0.10 /Å against DFT's 0.40 /Å), whereas the
frontier width of `gatelevels frontier` predicted a flattening with molecule size that DFT does not show
(spread 0.80 /Å), and `gamma_align` then had to be re-fitted per molecule. Keep `etaloc diagonal` off on these
decks: the gated path already solves the metal and the molecule explicitly, and a screened diagonal
double-counts that response. Scope `gself` to the metal type (`gself on types <metal>`).

For molecule–molecule transfer the `benzene_tcne` test cases use `gatelevels frontier`.

## Local hardness `eta_loc` (`fix_modify <id> etaloc ...`)

The gate width uses the per-atom local hardness `eta_loc`, the Schur complement of the site's local cluster
(atoms within `r_loc`, at most `etaloc maxcluster` of them). It is computed on the gated routes by default and,
with `etaloc diagonal on`, also replaces the solve's on-site diagonal.

| keyword | effect |
|---|---|
| `diagonal on` \| `off` | Put `eta_loc` on the solve diagonal (default off). |
| `exclude component` \| `hops` | Which neighbours leave a site's own cluster: `component` (default) drops the site's whole finite molecule and keeps hops 1..`graph_hop_max` for extended networks; `hops` drops hops 1..`graph_hop_max` (header field 11, default 3) of the edge graph for every site. An explicit header field 11 selects `hops` unless the keyword is given. Each run prints one NOTE with the census. |
| `edges distance` \| `topology` \| `auto` | How the edge graph is built (default `auto`). |
| `gselfedges off` \| `on` | `off` (default): no edge between two atoms of `gself`-folded types when either has no declared bond (a metal and its image sites do not form one network); `on` keeps those edges. Inert without a `gself ... types` list. |
| `envself solve` \| `gas` | The diagonal of environment rows of `gself`-folded types: `solve` (default) uses the solve's diagonal `D = η + E_self` and prints one NOTE per run; `gas` uses the bare `η`. Not stored in restart files: reissue after `read_restart`. |
| `envdiag bare` \| `scr` \| `quartic` | Diagonal of the other environment rows (default `bare`). |
| `molcharge on` \| `off` \| `legacy` | Constrain the environment response to zero net charge per molecule (default off). |
| `force on` \| `off` | The position force of `eta_loc` on the solve diagonal (default on). |
| `taper interp` \| `soft` \| `bond` | Cluster-boundary taper of the bond term (default `interp`). |
| `kernel match` \| `cbrt` \| `gaussian` [`wscale`] | Cluster Coulomb kernel (default `match`, the solve's kernel). |
| `floor <frac>` [`band <b>`] [`exclude <group>`] [`ions on\|off`] \| `off` | Lower bound on `eta_loc` as a fraction of the bare η (default 0.5). |
| `maxcluster N` | Cluster size cap including the centre (default 64). Not stored in restart files. |

`etacache yes|no` (default `no`) recomputes `eta_loc` only on reneighbor steps; it is refused with the gate chain term on.

## The gate's energy and force

The gated solve is the stationary point of the saddle Lagrangian
`L(q,u) = E_qeq(q) + u·(q − q0) + ½ uᵀ X u`, with `X = −L(W) − (xreg + lr_ridge)·I` built from the weights
`W_ij`. Its value is `L* = pe + E_X`, with

```
E_X = −½ uᵀ X u = ½ Σ_{i<j} W_ij (u_i − u_j)² + ½ (xreg + lr_ridge) Σ_i u_i² ≥ 0
```

and the Hellmann–Feynman force at the saddle is `F = F_pair + ∂E_X/∂x|_u`. `fix qeq/sam` applies that force
on the gated routes in `post_force`, with its virial (`press` includes it). It has two parts: the overlap part
`Ω'(r)·g(d)` at fixed `eta_loc`, and the chain term through `d eta_loc/dR` (`gatechain`), which needs
`r_loc` no larger than the neighbor cutoff. A `fix shake` or `rattle` must be defined after `fix qeq/sam` on a
gated deck with `gateforce on`.

`E_X` is reported as `f_<id>[4]` and is **not** in `pe`. In NVE the conserved quantity is
`ke + pe + f_<id>[4]`. Under `minimize` the minimizer's energy includes `E_X` (the log says so once per
minimize); after `minimize` returns, `$(pe)` keeps that cached value until the next `run 0`.

Neither `gateforce` nor `gatechain` enters the solve: charges, `pe` and `E_X` at a fixed geometry are the same
under every setting; only forces, pressure and trajectories move.

`coul/shield/intra` is the intramolecular shield correction on top of `coul/long` + kspace, never a Coulomb
on its own: a deck that drops `coul/long` or kspace is not the solve's functional.

The Kokkos fix runs the gate force through the host routine (one device↔host round trip per step).

## What you should see

- Aligned donor/acceptor: a few tenths of an electron transferred, in the donor → acceptor direction.
- A Δχ sweep: the transferred charge is near zero at zero alignment, rises with alignment and saturates; a
  narrower gate gives a sharper onset.
- Mismatched molecules: almost no transfer (the gate stays nearly closed).

## Gotchas

- The gate is emergent, not forced: if you see no transfer, check that the levels align (`cross_gap` near 0)
  and that the molecules are within the overlap range.
- Keep distinct molecule IDs per fragment; the intra/inter split is keyed on `atom->molecule`.
- `gamma_align` must be positive.

## Next

Frontier levels as an observable → [12](12_frontier_levels.md).

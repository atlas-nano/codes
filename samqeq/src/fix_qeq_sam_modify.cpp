// clang-format off
/* ----------------------------------------------------------------------
   samQEq (fix qeq/sam): on-site self-energy (compute_scalar), fix vector, fix_modify keywords.
   Split out of fix_qeq_sam.cpp; all routines are members of class FixQEqSam
   (declared in fix_qeq_sam.h) -- a separate translation unit, not a new class.
-------------------------------------------------------------------------*/

#include "fix_qeq_sam.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "group.h"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "update.h"
#include "kspace.h"
#include "pppm_samqeq.h"
#include "random_mars.h"   // RanMars: the XL thermostat noise (delete needs the full type)
#include "modify.h"        // soft attribution: the fix scan of the init checks
#include "fix.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ----------------------------------------------------------------------
   compute_scalar: the on-site samQEq self-energy (the diagonal of the QEq
   energy functional), summed over the fix group:

       E_self = Σ_i (χ_b(i)·q_i + ½ η_i q_i²) [eV]

   χ_b(i) is the driving level (chi, + chi_molshift under chilevels frontier). η_i is the solve's harmonic
   diagonal, eself_diag_of (gself-folded, screened under etaloc; the adaptive ridge is a crash-guard, not physical, so it is
   excluded). The OFF-diagonal Coulomb ½Σ_{i≠j} J_ij q_i q_j
   is already accounted for in pe by the coul/shield/intra + coul/long pairs
   and kspace, so pe + E_self = the complete samQEq potential energy.
   Position-independent ⇒ zero force / zero virial.
   CONSISTENCY NOTES (forceless, so dynamics/density/pressure are unaffected):
   (1) In the Ewald path q* is variational w.r.t. pe + E_self (the off-diagonal
       solve operator matches the i≠j Coulomb in pe; the reciprocal grid self is
       removed in add_reciprocal so the diagonal == eself_diag_of). The DSF path
       (lr_ewald=0) instead carries a per-atom e_self ∝ q² inside pe (coul/dsf)
       that the bare-eta solve omits ⇒ a forceless absolute-energy offset there.
   (2) Under an ACTIVE ridge the SOLVE uses (eself_diag_of+ridge) => q* minimises
       pe + E_self + 1/2 sum r (q-q0)^2; E_self here stays the harmonic part (the ridge term is not reported).
-------------------------------------------------------------------------*/
double FixQEqSam::compute_scalar()
{
  const double e = eself_local();
  double eall = 0.0;
  MPI_Allreduce(&e, &eall, 1, MPI_DOUBLE, MPI_SUM, world);
  // Under `minimize` the gated saddle's E_X joins the fix's energy, so the minimizer's energy is the function its forces
  // are the gradient of (Min::energy_force reads pe_compute->compute_scalar() right after modify->min_post_force, where
  // add_gate_forces ran at the current x). Only when this fix's energy counts (`fix_modify <id> energy no` keeps the
  // MD-convention value). MD, run 0 and rerun (whichflag 0/1) never fold. gate_ex_min is 0 unless the gate force was
  // applied in this evaluation.
  if (update->whichflag == 2 && thermo_energy) eall += gate_ex_min;
  return eall;
}


double FixQEqSam::eself_local()
{
  const double *q = atom->q;
  const int *type = atom->type;
  const int *mask = atom->mask;
  const int nlocal = atom->nlocal;
  // The curvature reported here is the solve's own harmonic diagonal, eself_diag_of (fix_qeq_sam_lr.cpp):
  // gself-folded eta on the plain path, eta_scr + the gself delta under `etaloc diagonal on`.
  // Pre-quartic; anh_energy_add below supplies the quartic. It was eta0 / eta_scr,
  // which dropped gself's E_self from pe -- the
  // forces integrate pe + E_self only when this equals the solve diagonal (gself_energy_20260916).
  double e = 0.0;
  for (int i = 0; i < nlocal; i++)
    if (mask[i] & groupbit) {
      const double qi = q[i];
      // optional solve-basis quadratic (`fix_modify eselfref qs`): the lr/base solves are
      // variational in qs = q - q0, so reporting 1/2 eta qs^2 (gradient chi + eta*qs =
      // the solve's stationarity) makes etotal the conserved functional for q0!=0 models (an apparent NVE band of
      // Sum eta*q0*q rides on the legacy physical-q report -- see the eself_qs block in fix_qeq_sam.h).
      // Default eself_qs=1 (only the physical basis setting reverts an unset basis to 0 in init()).
      // The parabola is centred on q0 only,
      // not on a shifted centre.
      const double qref = eself_qs ? q0[type[i]] : 0.0;
      const double qsi = qi - qref;
      e += chi_b(i) * qi + 0.5 * eself_diag_of(i, true) * qsi * qsi;   // loop is already in-group
      // staircase + global gated quartic: the shared on-site anharmonic model (fix_qeq_sam.h, Tier-A)
      // (NB stays on the PHYSICAL q in either basis — the quartic bounds physical over-polarization.)
      anh_energy_add(e, qi, type[i], mask[i] & quartic_groupbit, quartic_gate[i]);
    }
  return e;
}

/* ----------------------------------------------------------------------
   compute_vector(n), 1-based f_ID[1..4]:
     f_ID[1] Picard iterations of the most recent quartic solve
     f_ID[2] its final max|dq| (e)
     f_ID[3] cumulative count of quartic solves that hit the iteration cap unconverged
     f_ID[4] E_X = -1/2 u^T X_eff u of the gated saddle (NOT in pe; 0 on the other routes and before a solve)
   The Picard entries are 0 without a quartic Picard solve.
-------------------------------------------------------------------------*/
double FixQEqSam::compute_vector(int n)
{
  switch (n) {
    case 0: return (double) picard_last_it;
    case 1: return picard_last_dq;
    case 2: return picard_caphits;
    case 3: return gate_ex;
    default: return 0.0;
  }
}


/* ----------------------------------------------------------------------
   fix_modify keywords of fix qeq/sam
-------------------------------------------------------------------------*/
int FixQEqSam::modify_param(int narg, char **arg)
{
  route_dirty = 1; { const int envself_used = envself_modify_param(narg, arg); if (envself_used) return envself_used; } { const int indefcheck_used = indefcheck_modify_param(narg, arg); if (indefcheck_used) return indefcheck_used; }   // `etaloc envself`; any keyword may change the route predicate; re-checked before the next solve (route_guard)
  if (strcmp(arg[0], "xl") == 0) {     // fix_modify ID xl <q_mass> <q_tdamp> [<T_q> [<seed>]] [masswt] -> extended-Lagrangian charges
    if (narg < 3) error->all(FLERR, "Illegal fix_modify xl: need <q_mass> <q_tdamp> [<T_q> [<seed>]] [masswt]");
    // parse-time checks read the HEADER route (lr_ewald may already be remapped 0 -> 3 by an earlier run's init)
    if (!lr_ewald_hdr) error->all(FLERR, "fix_modify xl requires lr_ewald=1 (long-range Ewald mode)");
    // eta_loc (Neaton-screened diagonal) is only ever filled by compute_local_levels (BO pre_force, which
    // early-returns in XL mode) -- lr_etaloc is unsupported under XL (fenced defensively again in xl.cpp
    // final_integrate, in case `etaloc on` is issued AFTER this fix_modify).
    if (lr_etaloc) error->all(FLERR, "samqeq: fix_modify xl does not support etaloc (eta_loc is not computed in XL mode)");
    lr_xl = 1;
    xl_masswt = 0;                              // reset (a re-issue without the keyword clears mass-weighting)
    q_mass  = utils::numeric(FLERR, arg[1], false, lmp);
    q_tdamp = utils::numeric(FLERR, arg[2], false, lmp);
    // optional 4th arg: FD-balanced Langevin charge-thermostat target temperature T_q (K). 0 = pure friction (byte-id).
    // optional 5th arg: RNG seed for the per-proc Langevin noise stream (default 54321, matching the prior hardcode).
    xl_Tq = 0.0; int nret = 3; int seed = 54321;
    if (narg >= 4 && strcmp(arg[3], "masswt") != 0) { xl_Tq = utils::numeric(FLERR, arg[3], false, lmp); nret = 4; }
    if (narg >= 5 && strcmp(arg[4], "masswt") != 0) { seed  = utils::inumeric(FLERR, arg[4], false, lmp); nret = 5; }
    // optional trailing `masswt` keyword: reinterpret <q_mass> as m0 and set per-atom mass m_i = m0·eta[type]
    // (uniform fictitious frequency ω0=√(1/m0) across all types; the Car-Parrinello cure for a wide eta spectrum).
    if (narg > nret && strcmp(arg[nret], "masswt") == 0) { xl_masswt = 1; nret++; }
    delete xl_random; xl_random = nullptr;
    if (xl_Tq > 0.0) xl_random = new RanMars(lmp, seed + comm->me);   // per-proc FDT noise RNG (noise is local per-atom)
    if (comm->me == 0) {
      const char *mw = xl_masswt ? " [MASS-WEIGHTED: per-atom mass m0*eta[type], m0=q_mass, uniform charge freq]" : "";
      if (xl_Tq > 0.0)
        utils::logmesg(lmp, "samqeq: extended-Lagrangian charge dynamics ON (q_mass={:.4g} eV ps^2/e^2, "
                            "q_tdamp={:.4g} ps); FD-balanced Langevin charge thermostat T_q={:.4g} K (noise projected per-molecule){}\n",
                            q_mass, q_tdamp, xl_Tq, mw);
      else
        utils::logmesg(lmp, "samqeq: extended-Lagrangian charge dynamics ON (q_mass={:.4g} eV ps^2/e^2, "
                            "q_tdamp={:.4g} ps); pure friction (T_q=0); charges propagate by velocity-Verlet (no per-step solve){}\n",
                            q_mass, q_tdamp, mw);
    }
    return nret;
  }
  if (strcmp(arg[0], "aspc") == 0) {   // fix_modify ID aspc <n_corr> [<order k>] | off | rtol <val> | saddle allow|refuse
    if (narg < 2) error->all(FLERR, "Illegal fix_modify aspc: need <n_corr> [<order>] | off | rtol <val>");
    if (strcmp(arg[1], "off") == 0) { aspc_on = 0; if (comm->me==0) utils::logmesg(lmp,"samqeq: ASPC off (Born-Oppenheimer)\n"); return 2; }
    if (strcmp(arg[1], "saddle") == 0) {   // opt in/out of ASPC on the ACKS2 saddle (default: refused)
      if (narg < 3) error->all(FLERR, "fix_modify aspc saddle: need allow|refuse");
      if (strcmp(arg[2], "allow") == 0)       aspc_saddle_allow = 1;
      else if (strcmp(arg[2], "refuse") == 0) aspc_saddle_allow = 0;
      else error->all(FLERR, "fix_modify aspc saddle: use allow|refuse");
      if (comm->me == 0)
        utils::logmesg(lmp, "samqeq: ASPC on the ACKS2 saddle = {}{}\n",
                       aspc_saddle_allow ? "ALLOWED" : "REFUSED (default)",
                       aspc_saddle_allow ? " -- behind the accept/reject gate. MEASURED COST on the gated "
                                           "saddle: 581x worse charge conservation and ~30% corruption of the "
                                           "CT observable for 9.6% wall-clock. You almost certainly want `aspc off`."
                                         : "; a deck that asks for ASPC there runs exact Born-Oppenheimer instead");
      return 3;
    }
    if (strcmp(arg[1], "rtol") == 0) {   // accept the capped corrector only if its rel-residual < val (else BO).
      if (narg < 3) error->all(FLERR, "fix_modify aspc rtol: need <value>");
      aspc_rtol = utils::numeric(FLERR, arg[2], false, lmp);
      if (aspc_rtol <= 0.0) error->all(FLERR, "fix_modify aspc rtol: value must be > 0");
      if (comm->me == 0) utils::logmesg(lmp, "samqeq: ASPC accept rel-residual tol = {:.3g} (corrector falls to BO above this)\n", aspc_rtol);
      return 3;
    }
    // ASPC works on the per-molecule-neutral subspace: the predictor runs the matching project_neutral and
    // RE-projects after the omega-mix, so every fragment total holds exactly each step.
    aspc_on = 1;
    aspc_ncorr = utils::inumeric(FLERR, arg[1], false, lmp);
    if (narg > 2) aspc_korder = utils::inumeric(FLERR, arg[2], false, lmp);
    if (aspc_ncorr < 1) error->all(FLERR, "fix_modify aspc: n_corr must be >= 1");
    // only k = 1..3 have Kolafa coefficients (aspc_setup). The old check admitted 4, which aspc_setup then
    // silently clamped to k=2 (an `aspc 2 4` deck ran k=2 with no warning).
    if (aspc_korder < 1 || aspc_korder > 3)
      error->all(FLERR, "fix_modify aspc: order k must be 1, 2 or 3 (got {}); k >= 4 has no Kolafa coefficients here", aspc_korder);
    aspc_setup();
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: ASPC q-direct predictor-corrector ON (order k={}, n_corr={}, omega={:.4g}, "
                          "rtol={:.3g}); fixed-iteration corrector off a time-reversible predictor, accept only if "
                          "rel-resid<rtol else BO (BO<->XL middle ground)\n",
                          aspc_korder, aspc_ncorr, aspc_omega, aspc_rtol);
    return (narg > 2) ? 3 : 2;
  }
  if (strcmp(arg[0], "setup_skip") == 0) {   // fix_modify ID setup_skip error|allow
    if (narg < 2) error->all(FLERR, "Illegal fix_modify setup_skip: use `setup_skip error|allow`");
    if (strcmp(arg[1], "error") == 0)      setup_skip_allow = 0;
    else if (strcmp(arg[1], "allow") == 0) setup_skip_allow = 1;
    else error->all(FLERR, "fix_modify setup_skip: use error|allow (got {})", arg[1]);
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: setup_skip = {} -- a run-boundary setup that keeps the stored charges although the atoms "
                          "moved since they were solved (read_dump / displace_atoms / change_box / ...) {}\n", arg[1],
                     setup_skip_allow ? "WARNS and reports energies/forces on those STALE charges (deliberate opt-out)"
                                      : "is an ERROR for `run 0` / minimize / rerun and a loud WARNING for `run N > 0` "
                                        "(default; cure: `reset_timestep 0` before the run)");
    return 2;
  }
  if (strcmp(arg[0], "eselfref") == 0) {   // fix_modify ID eselfref qs|q — self-energy reporting basis
    if (narg < 2) error->all(FLERR, "Illegal fix_modify eselfref: need qs|q");
    if (strcmp(arg[1], "qs") == 0) eself_qs = 1;
    else if (strcmp(arg[1], "q") == 0) eself_qs = 0;
    else error->all(FLERR, "fix_modify eselfref: unknown basis {} (use qs|q)", arg[1]);
    eself_qs_explicit = 1;   // an explicit basis is never overridden by init()
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: on-site self-energy reporting basis = {} (reporting-only, no forces; "
                          "qs basis makes the monitored etotal the solve's conserved functional for "
                          "q0!=0 models)\n", eself_qs ? "qs = q - q0" : "q (legacy)");
    return 2;
  }
  if (strcmp(arg[0], "gateguard") == 0) {   // fix_modify ID gateguard on|off (gate-resonance diagnostics)
    if (narg < 2) error->all(FLERR, "Illegal fix_modify gateguard: use `gateguard on|off`");
    if (strcmp(arg[1], "on") == 0) gateguard = 1;
    else if (strcmp(arg[1], "off") == 0) gateguard = 0;
    else error->all(FLERR, "fix_modify gateguard: unknown mode {} (use on|off)", arg[1]);
    if (comm->me == 0) utils::logmesg(lmp, "samqeq: GATE-GUARD diagnostics {}\n", gateguard ? "on" : "off");
    return 2;
  }
  if (strcmp(arg[0], "gateforce") == 0) {   // fix_modify ID gateforce on|off (the gated saddle's dW/dr force)
    if (narg < 2) error->all(FLERR, "Illegal fix_modify gateforce: use `gateforce on|off`");
    if (strcmp(arg[1], "on") == 0) gate_force = 1;
    else if (strcmp(arg[1], "off") == 0) gate_force = 0;
    else error->all(FLERR, "fix_modify gateforce: unknown mode {} (use on|off)", arg[1]);
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: gate force (dE_X/dx of the saddle u-block) {}{}\n", gate_force ? "on" : "off",
                     gate_force ? "" : " -- earlier dynamics (forces are not the gradient of pe + E_X); E_X stays "
                                       "reported on the last fix vector slot");
    return 2;
  }
  if (strcmp(arg[0], "gatechain") == 0) {   // fix_modify ID gatechain on|off (the eta_loc(R) chain term of the gate force)
    if (narg < 2) error->all(FLERR, "Illegal fix_modify gatechain: use `gatechain on|off`");
    if (strcmp(arg[1], "on") == 0) gate_chain = 1;
    else if (strcmp(arg[1], "off") == 0) gate_chain = 0;
    else error->all(FLERR, "fix_modify gatechain: unknown mode {} (use on|off)", arg[1]);
    etaloc_gbuf_step = -1;   // the gradient cache's site set follows the switch (gate-only decks, metal rows): rebuild it
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: gate force eta_loc(R) chain term {}{}\n", gate_chain ? "on" : "off",
                     gate_chain ? " -- the inter-fragment gate force is the full gradient of E_X (needs `etacache no`)"
                                : " -- the force at FIXED eta_loc (non-conservative near resonance; warned once "
                                  "per run when open inter-fragment pairs exist)");
    return 2;
  }
  if (strcmp(arg[0], "xreg") == 0) {   // fix_modify ID xreg <value> (u-block regularization, deck energy units)
    if (narg < 2) error->all(FLERR, "Illegal fix_modify xreg: use `xreg <value>` (deck energy units, >= 0)");
    const double v = utils::numeric(FLERR, arg[1], false, lmp);
    if (v < 0.0)
      error->all(FLERR, "fix_modify xreg: value must be >= 0 (0 = exact per-fragment charge conservation on "
                        "closed gates); got {}", v);
    xreg = v;
    if (comm->me == 0) utils::logmesg(lmp, "samqeq: xreg = {:.6g} (deck energy units){}\n", xreg,
                                      xreg == 0.0 ? " -- no u-block regularization: closed-gate fragments "
                                                    "conserve their charge exactly" : "");
    return 2;
  }
  if (strcmp(arg[0], "precond") == 0) {   // fix_modify ID precond ilu|diag (metal-limit solver)
    if (narg < 2) error->all(FLERR, "Illegal fix_modify precond: need ilu|diag");
    if (strcmp(arg[1], "ilu") == 0) {
      precond_mode = 1; ilu_valid = 0;             // (re)config ⇒ rebuild the ILU on the next solve
      if (narg > 2) { ilu_droptol = utils::numeric(FLERR, arg[2], false, lmp); }   // ILUT drop tolerance
    }
    else if (strcmp(arg[1], "diag") == 0) precond_mode = 0;
    else if (strcmp(arg[1], "mol") == 0) {   // molecular block-Jacobi (q-direct CG)
      precond_mode = 2;
      if (lr_ewald_hdr < 2)   // header route (a remapped header-0 deck stays refused, as before)
        error->all(FLERR, "fix_modify precond mol needs the Ewald-split operator (lr_ewald>=2); the "
                          "block is built from the same J_shield - erf(ar)/r the solve uses");
    }
    else error->all(FLERR, "fix_modify precond: unknown mode {} (use ilu|diag|mol)", arg[1]);
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: preconditioner = {} (gated BiCGStab), drop_tol={:.2g}\n",
                          precond_mode == 1 ? "block-ILUT saddle [centralized]" :
                          (precond_mode == 2 ? "molecular block-Jacobi (per-molecule Cholesky)" : "diagonal"),
                          ilu_droptol);
    return (precond_mode == 1 && narg > 2) ? 3 : 2;
  }
  if (strcmp(arg[0], "ionfield") == 0) {   // fix_modify ID ionfield on|off
    // Fixed non-group ION charges -> QEq RHS (add_fixed_charge_field).
    // `off` is the explicit acknowledgement that an ion-blind solve is intended — it silences
    // check_ionfield_consistency() and changes no physics.
    if (narg < 2 || (strcmp(arg[1], "on") != 0 && strcmp(arg[1], "off") != 0))
      error->all(FLERR, "fix_modify ionfield: need `ionfield on` or `ionfield off`");
    if (strcmp(arg[1], "off") == 0) {
      ionfield_flag = 0; ionfield_ack = 1; ionfield_explicit = 1;
      if (comm->me == 0)
        error->warning(FLERR, "samqeq: ionfield explicitly OFF — fixed non-group charged atoms (ions) are in "
                              "the FORCES but NOT in the QEq solve (ion-blind Hamiltonian, acknowledged by the "
                              "deck). Valid as a control or a legacy reproduction; say so when quoting physics.");
      return 2;
    }
    ionfield_flag = 1; ionfield_ack = 0; ionfield_explicit = 1;
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: ionfield ON — fixed non-group charges enter the QEq RHS as a shielded field "
                          "(real + reciprocal, Ewald-complete). "
                          "NOTE: this supplies the ion's electrostatic field only — necessary but NOT "
                          "sufficient (~56% of the QM dipole response at contact)\n");
    return 2;
  }
  if (strcmp(arg[0], "etacache") == 0) {  // fix_modify ID etacache yes|no (reneighbor caching of eta_loc)
    if (narg < 2) error->all(FLERR, "Illegal fix_modify etacache: need yes|no");
    if (strcmp(arg[1], "yes") == 0) etaloc_cache = 1;
    else if (strcmp(arg[1], "no") == 0) etaloc_cache = 0;
    else error->all(FLERR, "fix_modify etacache: unknown mode {} (use yes|no)", arg[1]);
    etaloc_valid = 0;     // force a fresh recompute on the next solve after any toggle
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: eta_loc reneighbor caching = {} (recompute {}); a smooth-width "
                          "approximation valid within the neighbor skin\n",
                          etaloc_cache ? "ON" : "OFF",
                          etaloc_cache ? "only on reneighbor steps" : "every solve");
    return 2;
  }
  if (strcmp(arg[0], "frontier") == 0) {
    // ★ fix_modify ID frontier mu on|off (default off => byte-identical)
    // Arms the on-demand mu readout used by `compute samqeq/frontier ... center mu`. mu_f is the
    // fragment charge-constraint multiplier dE/dQ_f -- the site-independent chemical potential that
    // carries the local electrostatic potential (via Sum_j J_ij q_j).
    // Without it a species has NO field response at all. Costs ~1 matvec per invoking
    // output step, taken off the solve path.
    if (narg < 3 || strcmp(arg[1], "mu") != 0)
      error->all(FLERR, "Illegal fix_modify frontier: use `frontier mu on|off`");
    if (strcmp(arg[2], "on") == 0)       frontier_mu = 1;
    else if (strcmp(arg[2], "off") == 0) frontier_mu = 0;
    else error->all(FLERR, "fix_modify frontier mu: unknown mode {} (use on|off)", arg[2]);
    mu_valid = 0;
    if (frontier_mu && lr_ewald_hdr == 3)   // header route; a remapped header-0 deck is refused at run time (lr.cpp)
      error->all(FLERR, "fix_modify frontier mu: not supported on the gated-Ewald saddle (lr_ewald=3) "
                        "-- the gradient carries X-block charge-transfer terms");
    if (comm->me == 0 && frontier_mu)
      utils::logmesg(lmp, "samqeq: frontier mu readout ENABLED (on-demand unprojected-gradient solve, "
                          "off the solve path; ~1 matvec per invoking output step)\n");
    return 3;
  }
  // note every etaloc sub-option the deck sets, so init() can say when nothing reads them (a template
  // carried `etaloc edges distance` alone, which looked etaloc-configured while the solve ran the bare diagonal).
  if (strcmp(arg[0], "etaloc") == 0 && narg >= 2 && strcmp(arg[1], "diagonal") != 0 &&
      etaloc_subopts.find(std::string(" ") + arg[1]) == std::string::npos)
    etaloc_subopts += std::string(" ") + arg[1];
  if (strcmp(arg[0], "etaloc") == 0 && narg >= 2 && strcmp(arg[1], "molcharge") == 0) {
    // ★ fix_modify ID etaloc molcharge on|off|legacy
    // Constrain the eta_loc Schur ENVIRONMENT response to per-molecule ZERO NET CHARGE.
    // WHY: the environment block is otherwise inverted unconstrained, so neighbouring molecules may
    // absorb NET charge -- a grand-canonical/metallic response. That is CORRECT for the metal
    // image-charge physics eta_loc was validated on, and WRONG for a molecular liquid, where the
    // solver's own project_neutral pins Sum q per fragment. The screening therefore exploits a
    // relaxation channel the model itself forbids, and over-screens: measured 2.3x too much solvation
    // shift for SPC-FQ water (-3.04 eV vs experiment -1.31).
    // Constrains molecules with ID != 0: multi-atom molecules with >=2 atoms in the cluster, AND
    // genuinely MONATOMIC fragments (Cl-/Li+/Zn2+ — detected via the central
    // atom's full neighbor list; a multi-atom molecule truncated by r_loc/MAXC is still skipped).
    // mol-0 (the pooled metal / bare-ion fragment) keeps the unconstrained response deliberately.
    // Default OFF => byte-identical (eta_loc feeds the gate, quartic, and the lr diagonal).
    // ★ `on` now means the CONTINUOUS construction —
    // a molecule only PARTLY inside the cluster is constrained through a virtual reservoir of its outside in-group
    // atoms (1/eta_res = sum 1/eta_j), which is exactly what an inside member at taper S = 0 already is, so
    // eta_scr no longer jumps when a member crosses r_loc (it did at EVERY n->n+1 crossing: +0.35 eV/e^2 at 1->2,
    // -0.42 at 2->3, and +7.1 eV/ps of NVE drift at r_loc 3.5 A). `legacy` reproduces the switch for
    // re-running old results.
    if (narg < 3) error->all(FLERR, "Illegal fix_modify etaloc molcharge: use on|off|legacy");
    if (strcmp(arg[2], "on") == 0)           etaloc_molq = 1;
    else if (strcmp(arg[2], "off") == 0)     etaloc_molq = 0;
    else if (strcmp(arg[2], "legacy") == 0)  etaloc_molq = 2;
    else error->all(FLERR, "fix_modify etaloc molcharge: unknown mode {} (use on|off|legacy)", arg[2]);
    etaloc_valid = 0;                     // force a fresh recompute
    etaloc_molres_valid = 0;              // the reservoir table must be (re)built for this mode
    etaloc_molres_census = 0;
    if (comm->me == 0) {
      utils::logmesg(lmp, "samqeq: eta_loc environment response = {}\n",
                     etaloc_molq == 1 ? "per-molecule CHARGE-CONSERVING, continuous (a partly-included molecule is "
                                        "penalised by a reservoir of its outside atoms, 1/eta_res = sum 1/eta_j; wholly "
                                        "included molecules and monatomic fragments keep the hard projection)"
                   : etaloc_molq == 2 ? "per-molecule CHARGE-CONSERVING, LEGACY switch (mol!=0; truncated "
                                        "molecules skipped) — eta_scr JUMPS when a member crosses r_loc; reproduction only"
                                      : "unconstrained (grand-canonical)");
      if (etaloc_molq == 2)
        error->warning(FLERR, "samqeq: etaloc molcharge legacy is the constraint switch: eta_scr jumps at every "
                              "membership crossing of a constrained molecule (+0.35/-0.42 eV/e^2 measured) and NVE does "
                              "not conserve energy at r_loc > ~2.5 A (+7.1 eV/ps at 3.5 A). Use it only to reproduce "
                              "earlier results");
    }
    return 3;
  }
  if (strcmp(arg[0], "etaloc") == 0 && narg >= 2 && strcmp(arg[1], "kernel") == 0) {
    // ★ OPTION-B (/133): the cluster J kernel was HARDCODED cbrt with col 4 silently
    // reinterpreted as a cbrt width regardless of `shield` mode — production ran a screening kernel
    // nobody chose. This makes it explicit: `etaloc kernel <cbrt|gaussian> [wscale]` (`pqeq` renamed). wscale scales the
    // param col-4 width INSIDE the cluster only. Default = `match` (fix_qeq_sam.h), NOT cbrt; wscale 1.0.
    // NB: this is kernel-selection site. It is EXEMPT from the
    // pair↔fix agreement check by design: the cluster J is a SCREENING-MODEL kernel (Neaton image
    // class), not the electrostatics kernel — its banner below is the audit trail.
    if (narg < 3) error->all(FLERR, "Illegal fix_modify etaloc kernel: use `etaloc kernel <match|cbrt|gaussian> [wscale]`");
    if      (strcmp(arg[2], "match") == 0) etaloc_kernel = 2;
    else if (strcmp(arg[2], "cbrt") == 0)  etaloc_kernel = 0;
    else if (strcmp(arg[2], "gaussian") == 0) etaloc_kernel = 1;
    else if (strcmp(arg[2], "pqeq") == 0)     // renamed `gaussian`; alias removed
      error->all(FLERR, "fix_modify etaloc kernel: " "the Gaussian shielding kernel keyword `pqeq` was renamed `gaussian` in samQEq (same kernel, same numbers); replace `pqeq` with `gaussian` in the deck");
    else error->all(FLERR, "fix_modify etaloc kernel: unknown kernel {} (use match|cbrt|gaussian; match follows the solve incl. slater)", arg[2]);
    int used = 3;
    if (narg > 3) { etaloc_wscale = utils::numeric(FLERR, arg[3], false, lmp); used = 4;
      if (etaloc_wscale <= 0.0) error->all(FLERR, "fix_modify etaloc kernel: wscale must be > 0");
      if (etaloc_kernel == 2 && etaloc_wscale != 1.0)
        error->all(FLERR, "fix_modify etaloc kernel match: wscale must be 1.0 (deviations use explicit cbrt|gaussian modes)"); }
    etaloc_valid = 0;
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: eta_loc cluster kernel = {}{} — consistent with solve: {}\n",
                     etaloc_kernel == 2 ? "MATCH (solve kernel via shielded_coulomb: mode+col4+lambda+iondamp)" :
                     etaloc_kernel == 1 ? "gaussian (explicit)" : "cbrt (ACCIDENTAL legacy escape)",
                     etaloc_kernel == 2 ? "" : fmt::format(" wscale {:.4f}", etaloc_wscale),
                     etaloc_kernel == 2 ? "YES" : "NO (deliberate deviation)");
    return used;
  }
  if (strcmp(arg[0], "etaloc") == 0 && narg >= 2 && strcmp(arg[1], "envdiag") == 0) {
    etaloc_molres_valid = 0;   // the reservoir table sums the env diagonals, which this changes
    // ★ OPTION-B: the Schur ENVIRONMENT-row diagonal, previously always bare eta[type].
    //   bare = eta[type] (legacy, default)
    //   scr = the env atom's own LAGGED eta_scr (recursive Neaton screening — softening amplifier;
    //             lag = previous solve, ghost-shipped via pack 12 ⇒ decomposition-independent)
    //   quartic = eta[type] + anh secant at the env atom's current q (deliberate operating-point
    //             coupling; gate taken as 1.0 — valid for fld0=0 decks, see banner)
    // The CENTRAL row always stays bare (it is the quantity being screened).
    if (narg < 3) error->all(FLERR, "Illegal fix_modify etaloc envdiag: use `etaloc envdiag <bare|scr|quartic>`");
    if      (strcmp(arg[2], "bare") == 0)    etaloc_envdiag = 0;
    else if (strcmp(arg[2], "scr") == 0)     etaloc_envdiag = 1;
    else if (strcmp(arg[2], "quartic") == 0) etaloc_envdiag = 2;
    else error->all(FLERR, "fix_modify etaloc envdiag: unknown mode {} (use bare|scr|quartic)", arg[2]);
    int used_ed = 3;
    if (narg > 3 && etaloc_envdiag == 1) { etaloc_scrmix = utils::numeric(FLERR, arg[3], false, lmp); used_ed = 4;
      if (etaloc_scrmix <= 0.0 || etaloc_scrmix > 1.0) error->all(FLERR, "fix_modify etaloc envdiag scr: mix must be in (0,1]"); }
    etaloc_valid = 0;
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: eta_loc environment-row diagonal = {}{}\n",
                     etaloc_envdiag == 0 ? "bare eta[type] (legacy)" :
                     etaloc_envdiag == 1 ? "LAGGED eta_scr (recursive screening)" :
                                           "eta[type] + quartic secant at env q",
                     etaloc_envdiag == 2 ? " (gate taken as 1.0 — exact for fld0=0 decks)" : "");
    if (comm->me == 0 && etaloc_envdiag == 1)
      utils::logmesg(lmp, "samqeq: eta_loc envdiag scr mixing = {:.3f} (1.0 = undamped)\n", etaloc_scrmix);
    return used_ed;
  }
  if (strcmp(arg[0], "etaloc") == 0 && narg >= 3 && strcmp(arg[1], "force") == 0) {
    // fix_modify ID etaloc force on|off -- the -1/2 s^2 d eta_scr/dR position force.
    if (strcmp(arg[2], "on") == 0)       etaloc_force = 1;
    else if (strcmp(arg[2], "off") == 0) etaloc_force = 0;
    else error->all(FLERR, "fix_modify etaloc force: unknown mode {} (use on|off)", arg[2]);
    etaloc_virial_flags();
    etaloc_gbuf_step = -1;                // rebuild the gradient cache on the next force pass
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: etaloc position force = {} (-1/2 s^2 d eta_scr/dR; off = the earlier "
                          "non-conservative dynamics, for A/B only)\n", etaloc_force ? "ON" : "off");
    return 3;
  }
  if (strcmp(arg[0], "etaloc") == 0 && narg >= 3 && strcmp(arg[1], "taper") == 0) {
    // fix_modify ID etaloc taper soft|bond -- cluster-boundary taper of the bond term
    if (strcmp(arg[2], "interp") == 0)    etaloc_taper = 2;
    else if (strcmp(arg[2], "soft") == 0) etaloc_taper = 1;
    else if (strcmp(arg[2], "bond") == 0) etaloc_taper = 0;
    else error->all(FLERR, "fix_modify etaloc taper: unknown mode {} (use interp|soft|bond)", arg[2]);
    etaloc_valid = 0; etaloc_gbuf_step = -1;
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: etaloc cluster-boundary taper = {} ({})\n",
                     etaloc_taper == 2 ? "interp" : (etaloc_taper == 1 ? "soft" : "bond"),
                     etaloc_taper == 2 ? "presence interpolation of each molecule's bond term: a leaving atom is exactly "
                                         "absent at r_loc; eta_scr continuous (default)"
                     : etaloc_taper == 1 ? "transparent bond: continuous for a terminal leaver only; a hub leaver still "
                                           "jumps (reproduction of an earlier build)"
                                         : "legacy weight taper: eta_scr JUMPS when a bonded environment pair straddles "
                                           "r_loc (reproduction only)");
    return 3;
  }
  if (strcmp(arg[0], "etaloc") == 0 && narg >= 3 && strcmp(arg[1], "edges") == 0) {
    // fix_modify ID etaloc edges distance|topology|auto (default auto; distance -)
    if (strcmp(arg[2], "distance") == 0)      etaloc_edges = 0;
    else if (strcmp(arg[2], "topology") == 0) etaloc_edges = 1;
    else if (strcmp(arg[2], "auto") == 0)     etaloc_edges = 2;
    else error->all(FLERR, "fix_modify etaloc edges: unknown mode {} (use distance|topology|auto)", arg[2]);
    etaloc_valid = 0; etaloc_gbuf_step = -1;   // resolved (and announced) at init
    return 3;
  } if (strcmp(arg[0], "etaloc") == 0 && narg >= 2 && strcmp(arg[1], "exclude") == 0) return etaloc_parse_exclude(narg, arg); if (strcmp(arg[0], "etaloc") == 0 && narg >= 2 && strcmp(arg[1], "gselfedges") == 0) return etaloc_parse_gselfedges(narg, arg);
  if (strcmp(arg[0], "etaloc") == 0 && narg >= 3 && strcmp(arg[1], "floor") == 0) {
    // fix_modify ID etaloc floor <frac> [band <b>] [exclude <group>] [ions on|off] | off
    // Each command sets the whole state: omitted options return to their defaults.
    int used = 3;
    const char *xname = nullptr;
    etaloc_fband = 0.1; etaloc_floor_xbit = 0; etaloc_floor_ions = 0;
    if (strcmp(arg[2], "off") == 0) etaloc_floor = 0.0;
    else {
      etaloc_floor = utils::numeric(FLERR, arg[2], false, lmp);
      if (etaloc_floor <= 0.0 || etaloc_floor >= 1.0)
        error->all(FLERR, "fix_modify etaloc floor: <frac> must be in (0,1) (a fraction of the chemical eta0), or `off`");
    }
    while (used + 1 < narg) {
      if (strcmp(arg[used], "band") == 0) {
        etaloc_fband = utils::numeric(FLERR, arg[used+1], false, lmp); used += 2;
      } else if (strcmp(arg[used], "exclude") == 0) {
        const int ig = group->find(arg[used+1]);
        if (ig < 0) error->all(FLERR, "fix_modify etaloc floor exclude: group {} does not exist", arg[used+1]);
        etaloc_floor_xbit = group->bitmask[ig]; xname = arg[used+1]; used += 2;
      } else if (strcmp(arg[used], "ions") == 0) {
        if (strcmp(arg[used+1], "on") == 0)       etaloc_floor_ions = 1;
        else if (strcmp(arg[used+1], "off") == 0) etaloc_floor_ions = 0;
        else error->all(FLERR, "fix_modify etaloc floor ions: use on|off (got {})", arg[used+1]);
        used += 2;
      } else break;
    }
    if (etaloc_floor > 0.0 && (etaloc_fband <= 0.0 || etaloc_fband > etaloc_floor || etaloc_floor + etaloc_fband >= 1.0))
      error->all(FLERR, "fix_modify etaloc floor: need 0 < band <= frac and frac + band < 1 (got {} band {})",
                 etaloc_floor, etaloc_fband);
    etaloc_valid = 0; etaloc_gbuf_step = -1; floor_census_done = 0;
    if (comm->me == 0) {
      if (etaloc_floor > 0.0)
        utils::logmesg(lmp, "samqeq: etaloc floor = {:.3f} eta0 (band +-{:.3f}, C2 smoothstep: exact above {:.3f} eta0, "
                            "held at {:.3f} below {:.3f}){}; monatomic sites {}\n", etaloc_floor,
                       etaloc_fband, etaloc_floor + etaloc_fband, etaloc_floor, etaloc_floor - etaloc_fband,
                       xname ? fmt::format(", excluding group {}", xname) : std::string(),
                       etaloc_floor_ions ? "floored (`ions on`)" : "exempt");
      else utils::logmesg(lmp, "samqeq: etaloc floor = off (the raw Schur hardness)\n");
    }
    return used;
  }
  if (strcmp(arg[0], "etaloc") == 0 && narg >= 2 && strcmp(arg[1], "maxcluster") == 0) { return etaloc_parse_maxcluster(narg, arg); } if (strcmp(arg[0], "etaloc") == 0) {    // fix_modify ID etaloc diagonal on|off (environment-renorm lr diagonal); maxcluster
    if (narg < 3 || strcmp(arg[1], "diagonal") != 0)
      error->all(FLERR, "Illegal fix_modify etaloc: use `etaloc diagonal on|off`, `etaloc molcharge on|off|legacy`, `etaloc kernel <match|cbrt|gaussian> [wscale]`, `etaloc envdiag <bare|scr|quartic>`, `etaloc envself gas|solve`, `etaloc force on|off`, `etaloc taper interp|soft|bond`, `etaloc edges distance|topology|auto`, `etaloc maxcluster N`, or `etaloc floor <frac> [band <b>] [exclude <group>] [ions on|off]|off`");
    if (strcmp(arg[2], "on") == 0)       lr_etaloc = 1;
    else if (strcmp(arg[2], "off") == 0) lr_etaloc = 0;
    else error->all(FLERR, "fix_modify etaloc diagonal: unknown mode {} (use on|off)", arg[2]);
    etaloc_virial_flags();                // the (default-on) position force brings a virial
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: lr-path solve diagonal = {} (metallic screening emergent — re-fit a "
                          "hand-tuned water model for the screened diagonal)\n",
                          lr_etaloc ? "eta_loc (environment-renormalized)" : "eta[type] (bare)");
    return 3;
  }
  if (strcmp(arg[0], "shieldcheck") == 0) {
    // Change A escape hatch: `fix_modify ID shieldcheck <tol> | off | on`. <tol> = the channel-1
    // residual tolerance in eV per unit charge pair (default 0.02; see check_shield_consistency()'s
    // banner for the repo-wide separation). `off` disables ALL four channels -- it makes a known
    // force<->solve kernel split runnable, so it warns loudly rather than passing quietly.
    if (narg < 2) error->all(FLERR, "Illegal fix_modify shieldcheck: use `shieldcheck <tol>|off|on`");
    if (strcmp(arg[1], "off") == 0) {
      shieldchk_on = 0;
      if (comm->me == 0)
        error->warning(FLERR, "samqeq: shieldcheck OFF -- the pair<->fix shielding-kernel consistency "
                              "assertion is disabled; forces and the charge solve may integrate different "
                              "kernels (the melt-NVE-runaway bug class)");
    } else if (strcmp(arg[1], "on") == 0) {
      shieldchk_on = 1;
    } else {
      shieldchk_tol = utils::numeric(FLERR, arg[1], false, lmp);
      if (shieldchk_tol <= 0.0)
        error->all(FLERR, "fix_modify shieldcheck: tol must be > 0 eV (use `off` to disable the check)");
      shieldchk_on = 1;
      if (comm->me == 0)
        utils::logmesg(lmp, "samqeq: shieldcheck range tolerance = {:.4g} eV/e^2 (default 0.02)\n",
                       shieldchk_tol);
    }
    return 2;
  }
  if (strcmp(arg[0], "recip_probes") == 0) {   // fix_modify ID recip_probes <K>
    // K=0 keeps the LEGACY single-pair calibration (decomposition- and atom-order-dependent).
    // K>=4 selects the K lowest GLOBAL tags and averages, which is order-independent by construction.
    // Default 0 so the shipped behaviour is unchanged until this path is built and checked against
    // baselines.
    if (narg < 2) error->all(FLERR, "Illegal fix_modify recip_probes: use `recip_probes <K>` (0 = legacy)");
    const int knew = utils::inumeric(FLERR, arg[1], false, lmp);
    if (knew < 0 || knew == 1 || knew == 2 || knew == 3)
      error->all(FLERR, "fix_modify recip_probes: use 0 (legacy single pair) or >=4");
    // re-issuing the SAME K is a no-op on the calibration. Unchanged means: with a HELD
    // calibration, K equals the K it was measured under (lr_calib_K; the -110 restart record carries it, so a restart deck that
    // re-issues its line keeps the restored value instead of re-measuring at the restart geometry -- 0.147 eV in one
    // development probe); with none, K equals the configured one (then only the drift origin is at stake,
    // and the same route keeps its origin). A legacy (-5) restart (lr_calib_K -1), a pin, or a legacy FALLBACK (-2) never
    // match, so those re-arm exactly as before.
    const bool same = lr_calibrated ? (knew == lr_calib_K) : (knew == lr_recip_probes);
    lr_recip_probes = knew;
    lr_recip_probes_user = 1;                              // explicit (log-only; a window miss / 1-atom group takes the lone route)
    if (same && lr_calibrated) {
      if (comm->me == 0)
        utils::logmesg(lmp, "samqeq: recip_probes {} unchanged -- calibration kept ({:.5f} raw, measured under this K)\n",
                       knew, lr_self_meas);
      return 2;
    }
    if (!same) {                                           // same && !calibrated: nothing to re-arm, keep the drift origin
      lr_calibrated = 0;                                   // re-arm so the new route measures
      lr_self_first = 0.0;                                 // a route switch starts a new drift origin (drift guard)
    }
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: recip_self calibration = {}\n",
                     lr_recip_probes ? "deterministic multi-probe (K lowest global tags)"
                                     : "LEGACY single pair (ilist order; decomposition-dependent)");
    return 2;
  }

  if (strcmp(arg[0], "recip_self") == 0) {   // fix_modify ID recip_self <raw> | auto
    // Pin the PPPM grid reciprocal self-term instead of measuring it. The measurement picks a probe
    // pair by local ilist order, so it depends on the MPI decomposition AND on atom ordering in the
    // data file: measured 0.35516/0.35516/0.35311/0.33655 at np 1/2/4/8 on one configuration, moving
    // the liquid dipole 2.4377 -> 2.1055 D, and 0.33655 -> 0.34339 from permuting the data file alone.
    // Pinning makes the operator reproducible and is how a published run is re-run exactly.
    if (narg < 2) error->all(FLERR, "Illegal fix_modify recip_self: use `recip_self <raw value> | auto | peratom`");
    if (strcmp(arg[1], "peratom") == 0) {   // Exact per-atom grid self (no calibration)
      // Per-atom c_i is force-free by construction -- do not differentiate it (its
      // x-dependence cancels the grid self-energy stock PPPM keeps in E but not in F; see compute_self_peratom_now).
      if (strstr(style, "/kk"))
        error->all(FLERR, "fix_modify recip_self peratom is not supported by fix {} (device add_reciprocal carries a scalar self-term)", style);
      lr_self_peratom = 1; lr_self_pinned = 0; lr_calibrated = 0; lr_self_first = 0.0;
      if (comm->me == 0)
        utils::logmesg(lmp, "samqeq: recip_self = EXACT PER-ATOM grid self-coefficient (pppm/samqeq compute_self_peratom): "
                            "no probe calibration, no drift guard; refreshed at every solve; force-free by construction "
                            "(do not differentiate c_i)\n");
      return 2;
    }
    if (strcmp(arg[1], "auto") == 0) {
      lr_self_peratom = 0;
      lr_self_pinned = 0; lr_calibrated = 0; lr_self_first = 0.0;   // un-pinning re-measures from a fresh drift origin
      if (comm->me == 0) utils::logmesg(lmp, "samqeq: recip_self un-pinned (will be re-measured)\n");
      return 2;
    }
    lr_self_meas = utils::numeric(FLERR, arg[1], false, lmp);
    lr_self_pinned = 1; lr_calibrated = 1; lr_self_peratom = 0;
    lr_calib_K = -1;                                       // a pin is not a measured route (recip_probes re-arms as before)
    // force->qqrd2e is assigned ONLY in Force::init(), which runs at setup -- i.e. AFTER every
    // fix_modify is parsed -- so it is still 0 here and the eV/e column printed 0.0000. Use the
    // identical expression init() will use, from members the `units` command has already set
    // (qqr2e at units time, dielectric = 1.0 from the Force ctor). Same number, valid earlier.
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: grid reciprocal self-term PINNED at recip_self={:.5f} (raw) = {:.4f} eV/e "
                          "(not measured; operator is decomposition- and atom-order-independent)\n",
                     lr_self_meas, lr_self_meas*(force->qqr2e/force->dielectric)/ev_scale);
    return 2;
  }



  if (strcmp(arg[0], "gself") == 0) {     // fix_modify ID gself on|off [width <A>] [types <t1> <t2> ...]
    etaloc_molres_valid = 0; etaloc_gsnote_done = 0; if (etaloc_comp) etaloc_comp->valid = 0;   // the reservoir table sums the env diagonals, which this changes; the gself types shape the W-edge set
    if (narg < 2) error->all(FLERR, "Illegal fix_modify gself: use `gself on|off [width <Angstrom>] [types <t1> ...]`");
    if (strcmp(arg[1], "on") == 0) gself_flag = 1;
    else if (strcmp(arg[1], "off") == 0) gself_flag = 0;
    else error->all(FLERR, "fix_modify gself: expected on|off, got {}", arg[1]);
    int used = 2;
    if (narg > used && strcmp(arg[used], "width") == 0) {
      if (narg < used + 2)
        error->all(FLERR, "fix_modify gself width: need <Angstrom>");
      gself_width = utils::numeric(FLERR, arg[used+1], false, lmp);
      if (gself_width <= 0.0) error->all(FLERR, "fix_modify gself width must be > 0");
      used += 2;
    }
    // `types <t1> <t2> ...` restricts the self-energy to those atom types. Consumes to the end
    // of the keyword list. Omitted => every type (legacy, byte-identical).
    if (narg > used && strcmp(arg[used], "types") == 0) {
      const int nt = atom->ntypes;
      if (narg < used + 2) error->all(FLERR, "fix_modify gself types: need at least one type");
      memory->destroy(gself_type);
      memory->create(gself_type, nt+1, "samqeq:gself_type");
      for (int t = 0; t <= nt; t++) gself_type[t] = 0;
      gself_ntype = nt+1;
      int n = 0;
      for (int k = used+1; k < narg; k++) {
        if (!utils::is_integer(arg[k])) break;
        int t = utils::inumeric(FLERR, arg[k], false, lmp);
        if (t < 1 || t > nt)
          error->all(FLERR, "fix_modify gself types: type {} out of range 1..{}", t, nt);
        gself_type[t] = 1; n++; used++;
      }
      if (n == 0) error->all(FLERR, "fix_modify gself types: no valid type given");
      used++;   // the `types` keyword itself
      if (comm->me == 0) {
        std::string ts;
        for (int t = 1; t <= nt; t++) if (gself_type[t]) ts += fmt::format(" {}", t);
        utils::logmesg(lmp, "samqeq: gself RESTRICTED to type(s){} -- the self-energy is a lattice "
                            "regulariser (metal sites, where eta is a bulk TF quantity with no width "
                            "in it) and a DOUBLE COUNT on molecular sites, whose eta was fit to the "
                            "IP/EA of a finite-width atom\n", ts);
      }
    } else if (narg > used) {
      error->all(FLERR, "fix_modify gself: unknown trailing keyword {} (use `width <A>` and/or "
                        "`types <t1> ...`)", arg[used]);
    }
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: gself {} -- finite-width charge self-energy K_e*sqrt(2a/pi) {} the on-site "
                          "diagonal (width {}); folded into eta from eta0 at init()\n",
                     gself_flag ? "ON" : "OFF", gself_flag ? "ADDED to" : "removed from",
                     //(a) : the scope and the default-width formula were both stale here -- the banner said
                     // "for all types" under a `types` list, and "Rc*sqrt(lambda)" for a width computed as
                     // gamma[t]/sqrt(shield_lambda) (fix_qeq_sam.cpp:504). Say what the code does.
                     (gself_width > 0.0 ? fmt::format("{:.3f} A", gself_width)
                                        : std::string("= per-type PQEq Gaussian, Rc/sqrt(lambda)"))
                       + (gself_type ? std::string(" for the listed type(s) only") : std::string(" for all types")));
    return used;
  }

  if (strcmp(arg[0], "shieldpair") == 0) {   // fix_modify ID shieldpair <ti> <tj> <R_ij>|off (option A)
    if (narg < 4) error->all(FLERR, "Illegal fix_modify shieldpair: use `shieldpair <ti> <tj> <R_ij Angstrom>|off`");
    const int ti = utils::inumeric(FLERR, arg[1], false, lmp), tj = utils::inumeric(FLERR, arg[2], false, lmp);
    if (ti < 1 || tj < 1 || ti > atom->ntypes || tj > atom->ntypes)
      error->all(FLERR, "fix_modify shieldpair: type pair ({},{}) out of range 1..{}", ti, tj, atom->ntypes);
    shield_rpair_ensure();
    double r = 0.0;
    if (strcmp(arg[3], "off") != 0) {
      r = utils::numeric(FLERR, arg[3], false, lmp);
      if (r <= 0.0) error->all(FLERR, "fix_modify shieldpair: R_ij must be > 0 (or `off`)");
    }
    shield_rpair[ti][tj] = shield_rpair[tj][ti] = r;
    if (comm->me == 0) {
      const double rdef = sqrt(0.5*(gamma[ti]*gamma[ti] + gamma[tj]*gamma[tj]));
      utils::logmesg(lmp, "samqeq: shieldpair ({},{}) pair Gaussian radius {} (combination-rule value {:.4f} A; "
                          "a_ij = sqrt(lambda)/(2 R)); pushed to pair coul/shield/intra at init\n",
                     ti, tj, r > 0.0 ? fmt::format("= {:.4f} A", r) : std::string("OFF (rule)"), rdef);
    }
    return 4;
  }
  if (strcmp(arg[0], "shield") == 0) {    // fix_modify ID shield gaussian|cbrt|slater [<lambda>] [2s <type>...]
    if (narg < 2) error->all(FLERR, "Illegal fix_modify shield: use `shield gaussian|cbrt|slater [lambda|2s ...]`");
    if (strcmp(arg[1], "gaussian") == 0)     shield_gauss = SHIELD_GAUSSIAN;
    else if (strcmp(arg[1], "pqeq") == 0)    // renamed `gaussian`; alias removed
      error->all(FLERR, "fix_modify shield: " "the Gaussian shielding kernel keyword `pqeq` was renamed `gaussian` in samQEq (same kernel, same numbers); replace `pqeq` with `gaussian` in the deck");
    else if (strcmp(arg[1], "cbrt") == 0)    shield_gauss = SHIELD_CBRT;
    else if (strcmp(arg[1], "slater") == 0)  shield_gauss = SHIELD_SLATER;
    else error->all(FLERR, "fix_modify shield: unknown mode {} (use gaussian|cbrt|slater)", arg[1]);
    int used = 2;
    if (shield_gauss == SHIELD_GAUSSIAN) {
      if (narg > 2) { shield_lambda = utils::numeric(FLERR, arg[2], false, lmp); used = 3; }
    } else if (shield_gauss == SHIELD_SLATER) {
      // Slater per-type 2s(O/M)-vs-1s(H) form-factor selector: `shield slater 2s <type> <type> ...` -- the
      // list runs to the END of this fix_modify invocation (no closing keyword), mirroring the spec's
      // documented syntax; issue "2s" as its own separate fix_modify command if other keywords follow it.
      if (narg > 2) {
        if (strcmp(arg[2], "2s") != 0)
          error->all(FLERR, "fix_modify shield slater: unknown trailing keyword {} (use `2s <type>...`)", arg[2]);
        for (int k = 3; k < narg; k++) {
          int t = utils::inumeric(FLERR, arg[k], false, lmp);
          if (t < 1 || t > atom->ntypes)
            error->all(FLERR, "fix_modify shield slater 2s: bad type {} (ntypes={})", t, atom->ntypes);
          is2s[t] = 1;
        }
        used = narg;
      }
    }
    if (comm->me == 0) {
      const char *modestr = shield_gauss == SHIELD_SLATER ? "Slater J(r) (Rick JCP101,6141)" :
                            (shield_gauss == SHIELD_GAUSSIAN  ? "PQEq Gaussian erf(a_ij r)/r" : "cbrt J_shield");
      const char *colstr  = shield_gauss == SHIELD_SLATER ? "zeta (Slater exponent, 1/Angstrom)" :
                            (shield_gauss == SHIELD_GAUSSIAN  ? "Rc (Gaussian radius)" : "gamma");
      utils::logmesg(lmp, "samqeq: lr-solve shielding = {} (param 4th col = {}); routed through compute_H + "
                          "add_fixed_charge_field + the legacy gas path (calc_Hval)\n", modestr, colstr);
    }
    return used;
  }
  if (strcmp(arg[0], "iondamp") == 0) {   // fix_modify ID iondamp <typeI> <typeJ> <b> [<n>] | off (damped interionic kernel)
    // Tang-Toennies-damp the OFF-DIAGONAL shielded Coulomb between designated (ion) type pairs:
    // J_damp(r) = f_n(b r)·J_shield(r) -- bounds the contact charge-transfer sloshing (qZn->+4/qCl->-2)
    // while leaving the large-r Coulomb/Ewald complement untouched. Repeatable
    // per type pair (LAMMPS type wildcards, e.g. `iondamp 3*5 3*5 2.0`); stored SYMMETRIC in both triangles
    // (reversibility). The matching pair-side keyword (pair_style coul/shield/intra ... iondamp ...) MUST
    // carry the same pairs/b/n for force<->solve consistency. b is 1/Angstrom (length^-1 family, NO ev_scale
    // -- same convention as the slater zeta).
    if (narg < 2) error->all(FLERR, "Illegal fix_modify iondamp: need <typeI> <typeJ> <b> [<n>] | off");
    if (strcmp(arg[1], "off") == 0) {
      lr_iondamp = 0;
      if (iondamp_b)
        for (int i = 0; i <= atom->ntypes; i++)
          for (int j = 0; j <= atom->ntypes; j++) { iondamp_b[i][j] = 0.0; iondamp_n[i][j] = 4; }
      if (comm->me == 0) utils::logmesg(lmp, "samqeq: interionic TT damping (iondamp) OFF -- all pairs cleared\n");
      return 2;
    }
    // HOST-ONLY (device-fallback precedent, like slater): the kokkos fix's device H-build/matvec hardcode the
    // undamped kernels -- reject at parse rather than silently solving an undamped operator on the device.
    if (kokkosable)
      error->all(FLERR, "fix_modify iondamp is host-only (the qeq/sam/kk device H-build does not apply the "
                        "TT damping); use the host fix qeq/sam");
    if (narg < 4) error->all(FLERR, "Illegal fix_modify iondamp: need <typeI> <typeJ> <b> [<n>] | off");
    const int nt = atom->ntypes;
    if (!iondamp_b) {                     // lazy (nt+1)^2 alloc; freed in the dtor
      memory->create(iondamp_b, nt+1, nt+1, "samqeq:iondamp_b");
      memory->create(iondamp_n, nt+1, nt+1, "samqeq:iondamp_n");
      for (int i = 0; i <= nt; i++)
        for (int j = 0; j <= nt; j++) { iondamp_b[i][j] = 0.0; iondamp_n[i][j] = 4; }
    }
    int ilo, ihi, jlo, jhi;
    utils::bounds(FLERR, arg[1], 1, nt, ilo, ihi, error);
    utils::bounds(FLERR, arg[2], 1, nt, jlo, jhi, error);
    double bdamp = utils::numeric(FLERR, arg[3], false, lmp);
    if (bdamp <= 0.0) error->all(FLERR, "fix_modify iondamp: b must be > 0 (use `iondamp off` to clear)");
    int used = 4, ttn = 4;                // default TT order n=4 (the CL&Pol convention)
    if (narg > 4 && utils::is_integer(arg[4])) { ttn = utils::inumeric(FLERR, arg[4], false, lmp); used = 5; }
    if (ttn < 1 || ttn > 8) error->all(FLERR, "fix_modify iondamp: TT order n must be 1..8 (got {})", ttn);
    for (int i = ilo; i <= ihi; i++)
      for (int j = jlo; j <= jhi; j++) {  // fill BOTH triangles -> symmetric kernel by construction
        iondamp_b[i][j] = iondamp_b[j][i] = bdamp;
        iondamp_n[i][j] = iondamp_n[j][i] = ttn;
      }
    lr_iondamp = 1;
    if (comm->me == 0) {
      double dfdx; double fres = samqeq_tt_damp(bdamp*swb, ttn, dfdx);
      utils::logmesg(lmp, "samqeq: interionic TT damping ON -- types {}..{} x {}..{}: J_damp = f_{}(b r)*J_shield, "
                          "b={:.4g} 1/A (f at swb={:.2f}: {:.6f}); pair coul/shield/intra must carry the SAME "
                          "iondamp pairs (force<->solve consistency)\n", ilo, ihi, jlo, jhi, ttn, bdamp, swb, fres);
      if (1.0 - fres > 1.0e-3)
        error->warning(FLERR, "iondamp: TT damping not converged at the solve cutoff (1-f(b*swb)={:.2e} at "
                              "swb={:.2f}) -- the net Ewald kernel is discontinuous there; raise b (or swb)",
                              1.0 - fres, swb);
    }
    return used;
  }
  if (strcmp(arg[0], "cutoff") == 0) {    // fix_modify ID cutoff on|off (Gaussian-shielded taper-cutoff QEq solve, no reciprocal)
    if (narg < 2) error->all(FLERR, "Illegal fix_modify cutoff: use `cutoff on|off`");
    if (strcmp(arg[1], "on") == 0)       lr_nrecip = 1;
    else if (strcmp(arg[1], "off") == 0) lr_nrecip = 0;
    else error->all(FLERR, "fix_modify cutoff: use on|off");
    if (lr_nrecip) lr_calibrated = 0;     // drop any stale reciprocal calibration; the cutoff solve never uses it
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: QEq solve long-range = {} -- the SOLVE operator is {} (forces unchanged)\n",
                     lr_nrecip ? "TAPER-CUTOFF at swb (PQEq-faithful, no reciprocal)" : "full Ewald (reciprocal)",
                     lr_nrecip ? "strictly short-ranged (drops the k=0 collective soft mode)" : "all-to-all");
    return 2;
  }
  if (strcmp(arg[0], "saddlestop") == 0) {  // fix_modify ID saddlestop <f> (BiCGStab stops at f*tolerance)
    if (narg < 2) error->all(FLERR, "Illegal fix_modify saddlestop: use a factor in (0,1] (default 0.01; 1 =)");
    const double f = utils::numeric(FLERR, arg[1], false, lmp);
    if (!(f > 0.0 && f <= 1.0)) error->all(FLERR, "fix_modify saddlestop: factor must be in (0,1], got {}", f);
    acks2_stopscale = f;
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: saddle BiCGStab stops at {:.3g} x tolerance{}\n", f, f == 1.0 ? " (stop)" : "");
    return 2;
  }
  if (strcmp(arg[0], "bondsoft") == 0) {  // fix_modify ID bondsoft {off | <kappa> <bcut>} (standard ACKS2 bond-softness; helpers at the end of this file)
    if (narg < 2) error->all(FLERR, "Illegal fix_modify bondsoft: use `bondsoft off` or `bondsoft <kappa> <bcut>`");
    if (strcmp(arg[1], "off") == 0) {
      lr_bondsoft = 0; bs_parse_restore();   // + put back the lr_nrecip / acks2_use_minres the first bondsoft found
      if (comm->me == 0) utils::logmesg(lmp, "samqeq: bond-softness ACKS2 = OFF\n");
      return 2;
    }
    if (narg < 3) error->all(FLERR, "fix_modify bondsoft: need <kappa> <bcut>");
    bs_parse_legacy_save(); lr_bondsoft   = 1;
    bond_softness = utils::numeric(FLERR, arg[1], false, lmp);   // ACKS2 bond-softness scale (kappa)
    bcut_global   = utils::numeric(FLERR, arg[2], false, lmp);   // bond-softness cutoff (Å)
    lr_nrecip     = 1;                                           // bondsoft uses the Gaussian taper-cutoff H (noise-free)
    acks2_use_minres = 1;                                       // the indefinite KKT saddle needs MINRES (BiCGStab breaks)
    if (bcut) { memory->destroy(bcut); bcut = nullptr; }         // force re-fill at next setup
    if (bond_softness <= 0.0 || bcut_global <= 0.0)
      error->all(FLERR, "fix_modify bondsoft: kappa and bcut must be > 0");
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: bond-softness ACKS2 ON (Verstraelen X-block, kappa={:.4g}, bcut={:.3g} Ang) + "
                          "Gaussian taper-cutoff H — gaps the FQ close-pair soft mode so the eta~J_shield(0) "
                          "operator stays solvable at low eta (target polarization)\n", bond_softness, bcut_global);
    return 3;
  }
  if (strcmp(arg[0], "quartic") == 0) {   // fix_modify ID quartic <group> <c4> [<c>] [<niter>] [<mix>] [<fld0>] [<qref>] ((B) near-crit cure)
    if (narg < 3) error->all(FLERR, "Illegal fix_modify quartic: use `quartic <group> <c4> [c] [niter] [mix] [fld0] [qref]`");
    int g = group->find(arg[1]);
    if (g < 0) error->all(FLERR, "fix_modify quartic: group {} does not exist", arg[1]);
    quartic_groupbit = group->bitmask[g];
    quartic_c4 = utils::numeric(FLERR, arg[2], false, lmp);
    if (narg > 3) quartic_c     = utils::numeric(FLERR, arg[3], false, lmp);
    if (narg > 4) quartic_niter = utils::inumeric(FLERR, arg[4], false, lmp);
    if (narg > 5) quartic_mix   = utils::numeric(FLERR, arg[5], false, lmp);
    if (narg > 6) quartic_fld0  = utils::numeric(FLERR, arg[6], false, lmp);   // (B') FIELD-GATE scale (eV/e); 0 = un-gated
    if (narg > 7) quartic_qref  = utils::numeric(FLERR, arg[7], false, lmp);   // CHARGE-OFFSET wall: c4 acts on max(|q|-qref,0); 0 = centered
    int stair = 0;   // per-type IP-staircase (c3_type/c4_type) also auto-enables lr_quartic, else it's silently inert
    for (int t = 1; t <= atom->ntypes; t++)
      if ((c3_type && c3_type[t] != 0.0) || (c4_type && c4_type[t] != 0.0)) { stair = 1; break; }
    lr_quartic = (quartic_c4 != 0.0 || quartic_c != 0.0 || stair) ? 1 : 0;
    if (lr_quartic && lr_etaloc && comm->me == 0)   // PHASE A: MERGED diagonal η_eff = η_screened + (c4_eff/6)q²
      utils::logmesg(lmp, "samqeq: MERGED floating diagonal — eta_loc (Neaton env screening) SOFTENS the base, the "
                          "field-gated quartic STIFFENS it: eta_eff(i)=eta_screened(i)+1/6 c4*gate*q^2 (Phase A; "
                          "the two faces of one field/charge functional now coexist)\n");
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: QUARTIC near-crit cure {} (group {} c4={:.4g} c={:.4g} niter={} mix={:.2f} "
                          "fld0={:.4g} qref={:.4g}); c4 term {}{}; damped-Picard SCF, q-only (no force term)\n",
                          lr_quartic ? "ON" : "OFF", arg[1], quartic_c4, quartic_c, quartic_niter, quartic_mix,
                          quartic_fld0, quartic_qref,
                          quartic_qref > 0.0 ? "ONE-SIDED WALL on (|q|-qref)" : "centered on q",
                          quartic_fld0 > 0.0 ? " ·gate(field)" : "");
    return narg;
  }
  if (strcmp(arg[0], "quartic_solver") == 0) {   // fix_modify ID quartic_solver picard|newton
    if (narg < 2) error->all(FLERR, "Illegal fix_modify quartic_solver: use picard|newton");
    if (strcmp(arg[1], "newton") == 0) quartic_newton = 1;
    else if (strcmp(arg[1], "picard") == 0) quartic_newton = 0;
    else error->all(FLERR, "fix_modify quartic_solver: unknown mode {} (use picard|newton)", arg[1]);
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: quartic solve = {} (Newton: tangent diagonal + RHS shift, exact nonlinear stationary "
                          "point, FULL steps -- quartic_mix is ignored; Picard: secant diagonal + quartic_mix, the default)\n", quartic_newton ? "NEWTON" : "PICARD");
    return 2;
  }
  if (strcmp(arg[0], "q0shift_bnorm") == 0) {   // fix_modify ID q0shift_bnorm ref|raw
    if (narg < 2 || (strcmp(arg[1], "ref") != 0 && strcmp(arg[1], "raw") != 0))
      error->all(FLERR, "Illegal fix_modify q0shift_bnorm: use `q0shift_bnorm ref|raw` (default raw)");
    q0shift_bnorm_ref = (strcmp(arg[1], "ref") == 0) ? 1 : 0;
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: q0shift_bnorm {}: the q0-shift (staircase) CG stop uses the {} RHS norm (the shift "
                          "inflated |b| up to 10.5x on a raw-q wall, loosening the stop by the same factor)\n",
                     q0shift_bnorm_ref ? "ref" : "raw", q0shift_bnorm_ref ? "shift-free |b|ref" : "shifted |b| (pre-249)");
    return 2;
  }
  if (strcmp(arg[0], "quartic_prox") == 0) {   // Wall fix: fix_modify ID quartic_prox <P> [<maxdbl> [<dmax>]] (fix_qeq_sam.h)
    if (narg < 2) error->all(FLERR, "Illegal fix_modify quartic_prox: use `quartic_prox <P> [<maxdbl> [<dmax>]]` (P in energy/e^2; "
                                    "0 = off; maxdbl = P doublings per SCF, default 3; dmax = light-path wall-row reject in eV/e, default 1)");
    quartic_prox = utils::numeric(FLERR, arg[1], false, lmp);
    if (quartic_prox < 0.0) error->all(FLERR, "fix_modify quartic_prox: P must be >= 0 (0 = off)");
    int used = 2;
    if (narg > 2 && utils::is_integer(arg[2])) {
      quartic_prox_maxdbl = utils::inumeric(FLERR, arg[2], false, lmp); used = 3;
      if (quartic_prox_maxdbl < 0) error->all(FLERR, "fix_modify quartic_prox: maxdbl must be >= 0");
      if (narg > 3 && utils::is_double(arg[3])) {   // the wall-row consistency threshold (eV/e; x ev_scale at use)
        quartic_prox_dmax = utils::numeric(FLERR, arg[3], false, lmp); used = 4;
        if (quartic_prox_dmax <= 0.0) error->all(FLERR, "fix_modify quartic_prox: dmax must be > 0 (eV/e)");
      }
    }
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: wall-Newton bundle (quartic_prox) {}: P={:.4g} per e^2, up to {} doublings per SCF, "
                          "light-path wall-row reject at max|D| > {:.3g} eV/e (needs `quartic_solver newton`; proximal Newton "
                          "in quartic_scf, Newton-form ASPC corrector on the shift-free residual scale, wall-row consistency "
                          "reject, reject -> quartic_scf, freeze != converged)\n",
                     quartic_prox > 0.0 ? "ON" : "OFF", quartic_prox, quartic_prox_maxdbl, quartic_prox_dmax);
    return used;
  }
  if (strcmp(arg[0], "quartic_scftol") == 0) {   // fix_modify ID quartic_scftol <x> (default 1e-5)
    // The Picard loop stops when max|dq| between iterates < x. That is only a convergence test while the inner CG is
    // much tighter than x: a damped mix (< 1) or a loose inner tolerance makes dq understate the remaining error.
    if (narg < 2) error->all(FLERR, "Illegal fix_modify quartic_scftol: need <x> (e; default 1e-5)");
    quartic_scftol = utils::numeric(FLERR, arg[1], false, lmp);
    if (!(quartic_scftol > 0.0)) error->all(FLERR, "fix_modify quartic_scftol: <x> must be > 0");
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: quartic Picard stop = max|dq| < {:.3g} e (default 1e-5). With `solver warmstart on` "
                          "the inner CG tolerance (the fix's QTOL) is the binding control; tighten it too\n", quartic_scftol);
    return 2;
  }
  if (strcmp(arg[0], "quarticrescue") == 0) {   // fix_modify ID quarticrescue <rounds> [<ratio>] [<tolfac>] (0 = legacy)
    if (narg < 2) error->all(FLERR, "Illegal fix_modify quarticrescue: need <rounds> [<ratio>] [<tolfac>] (0 = off; defaults 2, 0.75, 0.1)");
    quartic_rescue = utils::inumeric(FLERR, arg[1], false, lmp);
    if (quartic_rescue < 0) error->all(FLERR, "fix_modify quarticrescue: rounds must be >= 0");
    if (narg > 2) quartic_rescue_ratio = utils::numeric(FLERR, arg[2], false, lmp);
    if (quartic_rescue_ratio <= 0.0 || quartic_rescue_ratio > 1.0)
      error->all(FLERR, "fix_modify quarticrescue: ratio must be in (0, 1] (default 0.75)");
    if (narg > 3) quartic_rescue_tolfac = utils::numeric(FLERR, arg[3], false, lmp);
    if (quartic_rescue_tolfac <= 0.0 || quartic_rescue_tolfac > 1.0)
      error->all(FLERR, "fix_modify quarticrescue: tolfac must be in (0, 1] (default 0.1)");
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: quartic Picard chatter rescue = {} round(s): when the cap is exhausted on a non-decaying "
                          "residual (max dq of the last 4 iterations >= {:.3g}^4 x the 4 before) continue +niter iterations "
                          "with the inner CG tolerance x{:.3g}; a step that converges within the cap is byte-identical\n",
                     quartic_rescue, quartic_rescue_ratio, quartic_rescue_tolfac);
    return narg > 3 ? 4 : (narg > 2 ? 3 : 2);
  }
  if (strcmp(arg[0], "gatelevels") == 0) {  // fix_modify ID gatelevels frontier|atomic (driving channel)
    if (narg < 2) error->all(FLERR, "Illegal fix_modify gatelevels: need frontier|atomic");
    if (strcmp(arg[1], "frontier") == 0) {
      gate_frontier = 1;
      // validate: each set type must have a positive HOMO–LUMO gap (eLUMO > eHOMO)
      for (int t = 1; t <= atom->ntypes; t++)
        if (elumo[t] - ehomo[t] <= 0.0)
          error->all(FLERR, "fix_modify gatelevels frontier: type {} has eLUMO<=eHOMO ({:.3f}<={:.3f}); "
                            "set MOLECULAR frontier levels (eHOMO=-IP, eLUMO=-EA) in the param file", t,
                            elumo[t], ehomo[t]);
      if (comm->me == 0)
        utils::logmesg(lmp, "samqeq: gate uses MOLECULAR FRONTIER levels (eHOMO/eLUMO) -> cross_gap = "
                            "Mulliken CT energy IP_D-EA_A; gate width decoupled from per-atom solve eta\n");
    }
    else if (strcmp(arg[1], "atomic") == 0) {
      gate_frontier = 0;
      if (comm->me == 0) utils::logmesg(lmp, "samqeq: gate uses per-atom atomic chi + eta_loc (default)\n");
    }
    else error->all(FLERR, "fix_modify gatelevels: unknown mode {} (use frontier|atomic)", arg[1]);
    return 2;
  }
  if (strcmp(arg[0], "chilevels") == 0) {  // fix_modify ID chilevels frontier|atomic
    // Make the QEq DRIVING chi consistent with the frontier gate. gatelevels frontier sets only the gate
    // OPENING (cross_gap); the direction of CT is still the atomic chi. Here each fragment's atomic chis
    // are shifted RIGIDLY so their mean equals the molecular Mulliken EN -(eHOMO+eLUMO)/2 -- the inter-
    // fragment driving force becomes the frontier-level one while every intra-fragment chi difference
    // (the calibrated within-ion charge distribution) is preserved exactly. Fragment membership is read
    // from the param: types sharing identical (eHOMO, eLUMO) are one fragment. Types with eLUMO<=eHOMO
    // (e.g. shell types left at 0/0) are NOT fragments: no shift, and they do not enter any mean.
    if (narg < 2) error->all(FLERR, "Illegal fix_modify chilevels: need frontier|atomic");
    const int nt = atom->ntypes;
    if (strcmp(arg[1], "frontier") == 0) {
      chi_frontier = 1;
      for (int t = 1; t <= nt; t++) chi_molshift[t] = 0.0;
      int nfrag = 0;
      for (int t = 1; t <= nt; t++) {
        if (elumo[t] - ehomo[t] <= 0.0) continue;                 // not a fragment type
        // already handled as part of an earlier type's fragment?
        int seen = 0;
        for (int u = 1; u < t; u++)
          if (elumo[u] - ehomo[u] > 0.0 && ehomo[u] == ehomo[t] && elumo[u] == elumo[t]) { seen = 1; break; }
        if (seen) continue;
        double sum = 0.0; int n = 0;
        for (int u = t; u <= nt; u++)
          if (elumo[u] - ehomo[u] > 0.0 && ehomo[u] == ehomo[t] && elumo[u] == elumo[t]) { sum += chi[u]; n++; }
        // CENTRE. The Mulliken average -(eHOMO+eLUMO)/2 is right for an AMPHOTERIC fragment (can donate
        // and accept). It is wrong by tens of eV for a ONE-SIDED species: a closed-shell cation such as
        // Na+ has eHOMO = -IP2 = -47 eV, a level CT never touches, and the average would weight it equally
        // with the 5 eV EA that is the only level CT into it can use (dimer test: q_Na = -6.34).
        // A one-sided species is declared in the param by collapsing the inaccessible
        // level onto the accessible one (eHOMO ~ eLUMO), which the gatelevels guard accepts as long as the
        // gap stays > 0: gap < CHI_ONESIDED_GAP -> centre = -eLUMO (= EA, pure acceptor). A pure donor is
        // the same rule from the other side (centre = -eHOMO = IP), which the collapsed pair also gives.
        const double CHI_ONESIDED_GAP = 0.05 * ev_scale;   // 0.05 eV in deck units: far below any real gap
        const double gap     = elumo[t] - ehomo[t];
        const int    oneside = (gap < CHI_ONESIDED_GAP);
        const double chi_mol = oneside ? -elumo[t] : -0.5 * (ehomo[t] + elumo[t]);
        const double shift   = chi_mol - sum / n;
        for (int u = t; u <= nt; u++)
          if (elumo[u] - ehomo[u] > 0.0 && ehomo[u] == ehomo[t] && elumo[u] == elumo[t]) chi_molshift[u] = shift;
        nfrag++;
        if (comm->me == 0)
          utils::logmesg(lmp, "samqeq: chilevels frontier: fragment {} ({} types, first type {}): "
                              "<chi_atomic>={:.4f} -> chi_mol={:.4f} ({}), rigid shift {:+.4f}\n",
                         nfrag, n, t, sum / n, chi_mol,
                         oneside ? "ONE-SIDED: centre = -eLUMO, gap collapsed" : "Mulliken -(eHOMO+eLUMO)/2",
                         shift);
      }
      if (nfrag == 0)
        error->all(FLERR, "fix_modify chilevels frontier: no type has eLUMO>eHOMO -- set MOLECULAR frontier "
                          "levels (eHOMO=-IP, eLUMO=-EA) in the param file first");
      if (comm->me == 0)
        utils::logmesg(lmp, "samqeq: QEq driving chi = atomic chi + per-fragment rigid shift to the molecular "
                            "Mulliken EN ({} fragments)\n", nfrag);
    }
    else if (strcmp(arg[1], "atomic") == 0) {
      chi_frontier = 0;
      for (int t = 1; t <= nt; t++) chi_molshift[t] = 0.0;
      if (comm->me == 0) utils::logmesg(lmp, "samqeq: QEq driving chi = atomic chi[type] (default)\n");
    }
    else error->all(FLERR, "fix_modify chilevels: unknown mode {} (use frontier|atomic)", arg[1]);
    return 2;
  }
  if (strcmp(arg[0], "gateoverlap") == 0) {  // fix_modify ID gateoverlap gaussian | slater <lambda> (step 1)
    if (narg < 2) error->all(FLERR, "Illegal fix_modify gateoverlap: need gaussian|slater [lambda]");
    if (strcmp(arg[1], "gaussian") == 0) {
      gate_overlap = 0;
      if (comm->me == 0) utils::logmesg(lmp, "samqeq: inter-fragment gate overlap = Gaussian exp(-r^2/r_ov^2) (default)\n");
      return 2;
    }
    if (strcmp(arg[1], "slater") == 0) {
      gate_overlap = 1;
      if (narg > 2) r_ov_slater = utils::numeric(FLERR, arg[2], false, lmp);
      if (r_ov_slater <= 0.0) error->all(FLERR, "fix_modify gateoverlap slater: lambda must be > 0");
      if (comm->me == 0)
        utils::logmesg(lmp, "samqeq: inter-fragment gate overlap = Slater-type exp(-r/lambda), lambda={:.3f} A "
                            "(gentler distance-response; step 1)\n", r_ov_slater);
      return (narg > 2) ? 3 : 2;
    }
    if (strcmp(arg[1], "orbital") == 0) {   // step 2: Hückel frontier-amplitude-weighted overlap
      gate_overlap = 2;
      if (narg > 2) r_ov_slater = utils::numeric(FLERR, arg[2], false, lmp);
      if (r_ov_slater <= 0.0) error->all(FLERR, "fix_modify gateoverlap orbital: lambda must be > 0");
      if (comm->me == 0)
        utils::logmesg(lmp, "samqeq: inter-fragment gate overlap = ORBITAL (Hückel frontier amplitudes "
                            "|c^HOMO||c^LUMO|) x exp(-r/lambda), lambda={:.3f} A; CT flows through the "
                            "frontier-orbital lobes (removes molecule-size scaling; step 2)\n", r_ov_slater);
      return (narg > 2) ? 3 : 2;
    }
    error->all(FLERR, "fix_modify gateoverlap: unknown mode {} (use gaussian|slater|orbital)", arg[1]);
  }
  if (strcmp(arg[0], "spikeguard") == 0) {  // fix_modify ID spikeguard <q_spike> <k_spike> | off (XL)
    if (narg < 2) error->all(FLERR, "Illegal fix_modify spikeguard: need <q_spike> <k_spike> | off");
    if (strcmp(arg[1], "off") == 0) {
      xl_qspike = -1.0;
      if (comm->me == 0) utils::logmesg(lmp, "samqeq: XL charge spike-guard OFF\n");
      return 2;
    }
    if (narg < 3) error->all(FLERR, "Illegal fix_modify spikeguard: need <q_spike> <k_spike>");
    xl_qspike = utils::numeric(FLERR, arg[1], false, lmp);
    xl_kspike = utils::numeric(FLERR, arg[2], false, lmp);
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: XL charge spike-guard q_spike={:.3g} e, k_spike={:.3g} eV/e^2 "
                          "(soft restoring force on |q| above q_spike, per-molecule projected)\n",
                          xl_qspike, xl_kspike);
    return 3;
  }
  if (strcmp(arg[0], "solver") == 0) {  // fix_modify ID solver {cg | minres [<qcap>] | warmstart on|off}
    if (narg < 2) error->all(FLERR, "Illegal fix_modify solver: need cg | minres [<qcap>] | warmstart on|off");
    if (strcmp(arg[1], "warmstart") == 0) {       // charge predictor: seed qs from the previous solve
      if (narg < 3) error->all(FLERR, "Illegal fix_modify solver warmstart: need on|off");
      warmstart = (strcmp(arg[2], "on") == 0);
      if (!warmstart && strcmp(arg[2], "off") != 0) error->all(FLERR, "fix_modify solver warmstart: use on|off");
      if (comm->me == 0)
        utils::logmesg(lmp, "samqeq: charge predictor (warm-start from the previous converged charges) = {} "
                            "(cuts BO iteration count; first/single-point solve still cold-starts)\n",
                            warmstart ? "ON" : "off");
      return 3;
    }
    use_minres = (strcmp(arg[1], "minres") == 0);
    if (!use_minres && strcmp(arg[1], "cg") != 0) error->all(FLERR, "fix_modify solver: must be cg or minres");
    int used = 2;
    minres_qcap = 0.0;
    if (use_minres && narg > 2) { minres_qcap = utils::numeric(FLERR, arg[2], false, lmp); used = 3; }
    if (!use_minres && narg > 2 && strcmp(arg[2], "nofallback") == 0) { lr_autofb = 0; used = 3; }  // disable CG->MINRES rescue
    if (comm->me == 0)
      // NB: MINRES is indefinite-safe as an algorithm, which is why it is kept for the ACKS2/gated
      // saddles. It does NOT cure a "close-pair" indefiniteness of the plain QEq operator — that
      // mechanism was refuted by direct diagonalization; see the correction note at FixQEqSam::qeq_minres.
      utils::logmesg(lmp, "samqeq: lr solver = {}{} (symmetric, indefinite-safe){}\n",
                     use_minres ? "MINRES" : "CG",
                     (use_minres && minres_qcap > 0.0) ? fmt::format(", |q|-truncate at {:.3g}", minres_qcap) : "",
                     (!use_minres && lr_autofb) ? "; CG->MINRES auto-fallback on divergence" : "");
    return used;
  }
  if (strcmp(arg[0], "rnd") == 0) {  // fix_modify ID rnd {off | <qfreeze> [<maxconsec>]} (RIDE-NOT-DIE: ride through near-crit)
    if (narg < 2) error->all(FLERR, "Illegal fix_modify rnd: need off | <qfreeze> [<maxconsec>]");
    if (strcmp(arg[1], "off") == 0) {
      lr_qfreeze = 0.0; freeze_nconsec = 0;
      if (comm->me == 0) utils::logmesg(lmp, "samqeq: ride-not-die (rnd) = OFF\n");
      return 2;
    }
    lr_qfreeze = utils::numeric(FLERR, arg[1], false, lmp);
    if (lr_qfreeze <= 0.0) error->all(FLERR, "fix_modify rnd: <qfreeze> must be > 0 (or 'off')");
    int used = 2;
    if (narg > 2) { freeze_max = utils::inumeric(FLERR, arg[2], false, lmp); used = 3; }   // optional consecutive cap
    freeze_nconsec = 0;
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: ride-not-die (rnd) ON (max|q|>{:.3g} -> hold previous charges; cap "
                          "{} consecutive steps) -- bounds energy injection from over-polarized near-critical "
                          "solves without committing them\n", lr_qfreeze, freeze_max);
    return used;
  }
  if (strcmp(arg[0], "ridge") == 0) {   // fix_modify ID ridge {off | <q_onset> <gain> | eig <lam_floor> [<m>] | local <q_onset> <gain>}
    if (narg < 2) error->all(FLERR, "Illegal fix_modify ridge: need off | <q_onset> <gain> | eig <lam_floor> [<m>] | local <q_onset> <gain>");
    if (strcmp(arg[1], "off") == 0) {                 // mode 0: legacy discrete x4 escalation
      ridge_mode = 0;
      if (comm->me == 0) utils::logmesg(lmp, "samqeq: ridge mode = discrete x4 escalation (legacy)\n");
      return 2;
    }
    if (strcmp(arg[1], "local") == 0) {               // mode 3: per-atom LOCAL ratchet ridge
      if (narg < 4) error->all(FLERR, "Illegal fix_modify ridge local: need <q_guard> <factor>");
      ridge_mode = 3;
      ridge_qonset = utils::numeric(FLERR, arg[2], false, lmp);   // per-atom runaway threshold (e)
      ridge_gain   = utils::numeric(FLERR, arg[3], false, lmp);   // escalation factor (>=... default 4 if <=1)
      if (comm->me == 0)
        utils::logmesg(lmp, "samqeq: ridge mode = LOCAL per-atom ratchet: where |q_i|>{:.3g} e, multiply that atom's "
                            "diagonal ridge by {:.3g} and re-solve (bounds runaway charges; bulk untouched)\n",
                            ridge_qonset, (ridge_gain > 1.0 ? ridge_gain : 4.0));
      return 4;
    }
    if (strcmp(arg[1], "eig") == 0) {                 // mode 2: Lanczos lambda_min-driven (b)
      if (narg < 3) error->all(FLERR, "Illegal fix_modify ridge eig: need <lam_floor> [<m>] [<every>] [<delta>] "
                                      "[tol <eV>] [mmax <n>] [conv on|off]");
      ridge_mode = 2;
      lam_floor = utils::numeric(FLERR, arg[2], false, lmp);
      if (lam_floor < 0.0)   // A negative engage floor can only leave lambda_min(A + ridge) < 0
        error->all(FLERR, "fix_modify ridge eig: floor {} must be >= 0 (a positive floor such as 3.0, or floor 0 with "
                          "<delta> > 0, keeps the shifted operator PD)", lam_floor);
      int used = 3;
      // positional <m> [<every>] [<delta>]: consumed while numeric, exactly as before; the keywords may follow.
      if (narg > 3 && utils::is_integer(arg[3])) { nlanczos = utils::inumeric(FLERR, arg[3], false, lmp); used = 4; }
      if (nlanczos < 4 || nlanczos > LANCZOS_HARD_CAP) {   // the old cap of 200 is gone -- m is now the MINIMUM
        const int mc = nlanczos < 4 ? 4 : LANCZOS_HARD_CAP;  // step count and the recurrence converges past it (see below)
        if (comm->me == 0)
          error->warning(FLERR, "samqeq ridge eig: m = {} is outside [4, {}]; using m = {}", nlanczos, LANCZOS_HARD_CAP, mc);
        nlanczos = mc;
      }
      if (used == 4 && narg > 4 && utils::is_integer(arg[4])) {   // λ_min recompute cadence
        ridge_every = utils::inumeric(FLERR, arg[4], false, lmp); used = 5; }
      if (ridge_every < 1) ridge_every = 1;
      ridge_delta = 0.0;                              // Ritz-estimate error budget (engage target = floor + delta);
      if (used == 5 && narg > 5 && utils::is_double(arg[5])) {   // a re-issue without it resets it; consumed only if numeric
        ridge_delta = utils::numeric(FLERR, arg[5], false, lmp); used = 6;
        if (ridge_delta < 0.0) error->all(FLERR, "fix_modify ridge eig: delta must be >= 0");
      }
      // The m-step Ritz value is an UPPER bound on lambda_min (a Rayleigh quotient on the Krylov space);
      // m = 16 missed a -0.58 eV/e^2 Li-contact-Cu mode on a Li-metal cell and m = 24 (the default) reads
      // +1.33 on a 3074-atom Li/Cu cell whose converged value is -1.18, with the value moving only 0.17 over its last 10
      // steps -- a plateau, so neither the step count nor the stall readout alone certifies anything. The estimate now
      // CONTINUES past m until the lowest Ritz PAIR is converged (residual bound beta_j|s_j| <= tol and the value moved
      // <= tol over 10 steps), capped at mmax. `conv off` restores the exact-m legacy estimate bitwise. Re-issuing the
      // command without these keywords resets them to the defaults (same policy as delta).
      lanczos_conv = 1; lanczos_tol = 1.0e-6*ev_scale; lanczos_mmax = 1000;
      while (narg > used) {
        if (strcmp(arg[used], "tol") == 0) {
          if (narg < used + 2) error->all(FLERR, "fix_modify ridge eig tol: need <tol>");
          lanczos_tol = utils::numeric(FLERR, arg[used+1], false, lmp);
          if (lanczos_tol <= 0.0) error->all(FLERR, "fix_modify ridge eig tol: must be > 0");
          used += 2;
        } else if (strcmp(arg[used], "mmax") == 0) {
          if (narg < used + 2) error->all(FLERR, "fix_modify ridge eig mmax: need <mmax>");
          lanczos_mmax = utils::inumeric(FLERR, arg[used+1], false, lmp);
          if (lanczos_mmax < 4) error->all(FLERR, "fix_modify ridge eig mmax: must be >= 4");
          if (lanczos_mmax > LANCZOS_HARD_CAP) {
            if (comm->me == 0)
              error->warning(FLERR, "samqeq ridge eig: mmax = {} is above the cap {}; using {}", lanczos_mmax,
                             LANCZOS_HARD_CAP, LANCZOS_HARD_CAP);
            lanczos_mmax = LANCZOS_HARD_CAP;
          }
          used += 2;
        } else if (strcmp(arg[used], "conv") == 0) {
          if (narg < used + 2) error->all(FLERR, "fix_modify ridge eig conv: need on|off");
          lanczos_conv = utils::logical(FLERR, arg[used+1], false, lmp);
          used += 2;
        } else break;                                 // not ours: leave it to the caller
      }
      if (lanczos_mmax < nlanczos) lanczos_mmax = nlanczos;   // m is the minimum; the cap can never cut it short
      lmin_step = -1;                                 // force a fresh estimate on the next solve
      if (comm->me == 0) {
        if (lanczos_conv)
          utils::logmesg(lmp, "samqeq: ridge mode = Lanczos lambda_min: ridge = max(lr_ridge, {:.4g} + {:.4g} - lambda_min) "
                              "eV (floor + delta), recomputed every {} step(s) (continuous in config; matrix kept PD for floor + delta > 0 -- "
                              "floor + delta <= 0 on an INDEFINITE operator is refused). "
                              "The estimate runs at least {} Lanczos steps and continues until the lowest Ritz pair is "
                              "converged (residual and 10-step movement <= {:.1e}), at most {} steps; an "
                              "estimate that hits mmax is still an UPPER bound and is warned. delta is the "
                              "estimate-error budget: lambda_min(A+ridge) >= floor whenever the estimate is within delta "
                              "of the true value\n",
                              lam_floor, ridge_delta, ridge_every, nlanczos, lanczos_tol, lanczos_mmax);
        else
          utils::logmesg(lmp, "samqeq: ridge mode = Lanczos lambda_min: ridge = max(lr_ridge, {:.4g} + {:.4g} - lambda_min) "
                              "eV (floor + delta), exactly {} Lanczos steps (conv off: the earlier estimate), recomputed "
                              "every {} step(s). The Ritz estimate is an UPPER bound on lambda_min: an unconverged m can "
                              "only MISS a negative mode, never invent one; delta is the estimate-error budget, so "
                              "lambda_min(A+ridge) >= floor whenever the estimate is within delta of the true value\n",
                              lam_floor, ridge_delta, nlanczos, ridge_every);
      }
      return used;
    }
    if (narg < 3) error->all(FLERR, "Illegal fix_modify ridge: need <q_onset> <gain>");
    ridge_mode = 1;                                   // mode 1: smooth max|q| ramp (a)
    ridge_qonset = utils::numeric(FLERR, arg[1], false, lmp);
    ridge_gain   = utils::numeric(FLERR, arg[2], false, lmp);
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: ridge mode = smooth max|q|: ridge = lr_ridge + {:.4g}*(max|q|-{:.3g})^2 eV\n",
                          ridge_gain, ridge_qonset);
    return 3;
  }
  return 0;
}

/* the driving electronegativity: chi[type] (+ the fragment-mean shift under `chilevels frontier`).*/
double FixQEqSam::chi_b(int i) const
{
  double c = chi[atom->type[i]];
  if (chi_frontier) c += chi_molshift[atom->type[i]];   // fragment mean -> molecular Mulliken EN
  return c;
}


/* ----------------------------------------------------------------------
   the `bondsoft` parse helpers. `bondsoft <k> <b>` arms lr_nrecip and acks2_use_minres; the values the FIRST bondsoft
   found are remembered (bs_saved) and put back when bondsoft is switched off. A deck that never issued bondsoft has
   bs_saved == 0 and nothing is written. A `cutoff on` / saddle-solver selection issued AFTER the bondsoft is lost at the restore
   (the save predates it).
-------------------------------------------------------------------------*/
void FixQEqSam::bs_parse_restore()
{
  if (bs_saved) { lr_nrecip = bs_save_nrecip; acks2_use_minres = bs_save_minres; bs_saved = 0; }
}

void FixQEqSam::bs_parse_legacy_save()
{
  if (lr_bondsoft != 1 && !bs_saved) { bs_save_nrecip = lr_nrecip; bs_save_minres = acks2_use_minres; bs_saved = 1; }
}

/* fix_modify ID etaloc maxcluster N -- the eta_loc local-cluster cap at run
   time (cluster size including the centre; default MAXC = 64, the earlier constant). Appended here so that no FLERR
   line of this file moves; modify_param reaches it from the generic `etaloc` branch (same physical line).*/
int FixQEqSam::etaloc_parse_maxcluster(int narg, char **arg)
{
  if (narg < 3)
    error->all(FLERR, "Illegal fix_modify etaloc maxcluster: use `etaloc maxcluster N` (2 <= N <= {}; default {})",
               (int) ETALOC_MAXC_LIMIT, (int) MAXC);
  const int n = utils::inumeric(FLERR, arg[2], false, lmp);
  // per-thread scratch (review S-1): 19 N^2 doubles + N^2 bytes = 153 N^2 B (cluster matrices, force and interp scratch);
  // with `taper interp` + a gradient the subset L+ store adds up to 256 N^2 doubles = 2048 N^2 B (guarded at run time)
  const double mb = 153.0 * (double) n * (double) n / 1.0e6, mbg = 2048.0 * (double) n * (double) n / 1.0e6;
  if (n < 2 || n > ETALOC_MAXC_LIMIT)
    error->all(FLERR, "fix_modify etaloc maxcluster {}: out of range -- 2 <= N <= {} (per site two O(N^3) Jacobi "
                      "eigensolves, ~2 s each at N = 512; per-thread scratch ~{:.0f} MB at the limit, ~{:.0f} MB more under "
                      "`taper interp` with a gradient); the default is {}", arg[2], (int) ETALOC_MAXC_LIMIT,
               153.0 * ETALOC_MAXC_LIMIT * (double) ETALOC_MAXC_LIMIT / 1.0e6,
               2048.0 * ETALOC_MAXC_LIMIT * (double) ETALOC_MAXC_LIMIT / 1.0e6, (int) MAXC);
  etaloc_maxc = n; etaloc_maxc_set = 1;
  etaloc_valid = 0; etaloc_gbuf_step = -1;   // rebuild the cached eta_loc and the gradient cache on the next pass
  if (comm->me == 0)
    utils::logmesg(lmp, "samqeq: etaloc maxcluster = {} (cluster size incl. the centre: the nearest {} in-group atoms "
                        "within r_loc by (distance, tag); default {}; per-thread scratch up to {:.1f} MB, plus up to "
                        "{:.0f} MB under `taper interp` with a gradient, refused there above N = {}; not stored in restart "
                        "files -- reissue after read_restart; the cap census prints each run)\n", n, n - 1, (int) MAXC, mb,
                   mbg, (int) ETALOC_MAXC_GRAD_INTERP);
  return 3;
}

/* `fix_modify <id> etaloc envself gas|solve`.
   solve (DEFAULT) = environment rows of gself-folded types carry the charge solve's diagonal D = eta[t] (fix_qeq_sam.h
   etaloc_env_base); gas (opt-out) = every eta_loc row carries eta0, the earlier block, bitwise. Silent at parse: under solve
   the NOTE is printed at the first levels pass of each run when some environment holds a gself atom (D is known only after
   init() refolds gself); under gas nothing new is printed. Returns 0 for any other keyword so modify_param continues. Not
   stored in restart files: reissue `gas` after read_restart.*/
int FixQEqSam::envself_modify_param(int narg, char **arg)
{
  if (narg < 2 || strcmp(arg[0], "etaloc") != 0 || strcmp(arg[1], "envself") != 0) return 0;
  if (narg < 3) error->all(FLERR, "Illegal fix_modify etaloc envself: use `etaloc envself gas|solve`");
  int mode;
  if      (strcmp(arg[2], "gas") == 0)   mode = 0;
  else if (strcmp(arg[2], "solve") == 0) mode = 1;
  else error->all(FLERR, "fix_modify etaloc envself: unknown mode {} (use gas|solve)", arg[2]);
  if (mode != etaloc_envself) {         // the cached field and the reservoir table summed the other diagonal
    etaloc_envself = mode;
    etaloc_valid = 0;
    etaloc_molres_valid = 0;
  }
  etaloc_esnote_done = 0;               // a (re)issued `solve` prints its NOTE at the next levels pass
  return 3;
}

/* fix_modify ID indefcheck on|off [maxsteps N].
   on (DEFAULT, every deck) = the first charge solve of a run takes one Lanczos lambda_min of the bare constrained operator and
   WARNS when it is negative (indef_check, fix_qeq_sam_lr.cpp); off = skip it (no matvecs, no output). maxsteps N (default
   INDEF_MAXSTEPS_DEF) caps the Lanczos steps of the check (>= 24); it never touches the `ridge eig` settings. Reached from the
   head of modify_param (same physical line) and appended here so that no FLERR line of this file moves. Returns 0 for any other
   keyword. every N (default INDEF_EVERY_DEF): a run whose first solve is < N steps after the last check (same or later
   timestep) skips it silently; 0 = every run. Not stored in restart files: reissue after read_restart.*/
int FixQEqSam::indefcheck_modify_param(int narg, char **arg)
{
  if (strcmp(arg[0], "indefcheck") != 0) return 0;
  if (narg < 2)
    error->all(FLERR, "Illegal fix_modify indefcheck: use `indefcheck on|off [maxsteps N] [every N]` (default on, {}, {})",
               (int) INDEF_MAXSTEPS_DEF, (bigint) INDEF_EVERY_DEF);
  if (strcmp(arg[1], "on") == 0)       indefcheck_on = 1;
  else if (strcmp(arg[1], "off") == 0) indefcheck_on = 0;
  else error->all(FLERR, "fix_modify indefcheck: unknown mode {} (use on|off [maxsteps N] [every N])", arg[1]);
  int used = 2;
  while (used < narg) {
    if (strcmp(arg[used], "maxsteps") == 0 && used + 1 < narg) {
      const int n = utils::inumeric(FLERR, arg[used+1], false, lmp);
      if (n < 24 || n > LANCZOS_HARD_CAP)
        error->all(FLERR, "fix_modify indefcheck maxsteps {}: out of range [24, {}]", n, (int) LANCZOS_HARD_CAP);
      indef_maxsteps = n; used += 2;
    } else if (strcmp(arg[used], "every") == 0 && used + 1 < narg) {
      const bigint n = utils::bnumeric(FLERR, arg[used+1], false, lmp);
      if (n < 0) error->all(FLERR, "fix_modify indefcheck every {}: must be >= 0 (0 = every run)", n);
      indef_every = n; used += 2;
    } else error->all(FLERR, "fix_modify indefcheck: unknown keyword {} (use on|off [maxsteps N] [every N])", arg[used]);
  }
  return used;
}

/* -*- c++ -*- ----------------------------------------------------------
   samQEq — a FAMILY of QEq functionals for condensed-phase charge response.
   Inter-fragment charge transfer is gated by a LORENTZIAN of the band alignment
   (continuous, deterministic).

   ARCHITECTURE: samQEq IS "ACKS2 with a band-alignment-gated response kernel",
   so it INHERITS FixACKS2Sam and overrides only what differs. The entire
   augmented (Δ,u) saddle-point machinery — allocate_storage (2N+2), BiCGStab,
   sparse_matvec_acks2, all MPI comm, the shielded-Coulomb compute_H, vector
   ops — is reused unchanged. This makes samQEq a drop-in ACKS2/QEq-family fix
   (switchable with `fix qeq/*` / `fix acks2/*`; usable by any code that
   already drives ACKS2). NOTE: lives in / depends on the REAXFF package
   (where the ACKS2 base lives).

   OVERRIDES (all virtual in FixQEqBaseSam):
     pertype_parameters — read samQEq file (adds q0, eHOMO, eLUMO; header γ_align, κ_bond)
     init — skip ACKS2 init_bondcut (we gate by levels, not bcut)
     init_matvec — build gated X + reference-charge field into b_s
     calculate_Q — q = q0 + Δ (SQE+Q0 references)
   NEW (gating kernel): compute_X, calc_w, gate, cross_gap
   Inherited verbatim: everything else.

   Integration notes from the original bring-up are marked in the comments.

   UNITS: samQEq supports units metal (energy eV) and
   units real (energy kcal/mol; 1 eV = 23.060549 kcal/mol; charge = e in BOTH).
     ALL user-facing values are NATIVE DECK UNITS: param-file columns (chi/eta/ehomo/elumo/c3/c4)
          and header values (gamma_align, kappa_bond, lr_ridge, pd_lam_min, ...), plus every fix_modify
          numeric arg (ridge onset/gain/eig, quartic c4/c/fld0, xl q_mass/tdamp, spikeguard k, ...)
          A real-units deck supplies kcal/mol
          numbers (e.g. nod_11.4_real.param = metal params x23.0605).
     internal hardcoded constants are written eV-ANCHORED and scaled by the inherited ev_scale
          member at point of use (or once in the ctor for stored defaults).
     solver tolerances are corrected per-criterion so convergence means the same PHYSICAL
          tightness in both unit systems (e.g. qeq_cg's e/sqrt(E) criterion uses tolerance/sqrt(ev_scale)).
   ev_scale == 1.0 in metal, so every change is an exact x1.0 / /1.0 there (byte-identical).
-------------------------------------------------------------------------*/

#ifdef FIX_CLASS
// clang-format off
FixStyle(qeq/sam,FixQEqSam);
// clang-format on
#else

#ifndef LMP_FIX_QEQ_SAM_H
#define LMP_FIX_QEQ_SAM_H

#include "fix_acks2_sam.h"     // base: augmented ACKS2 solver (self-contained in SAMQEQ; no REAXFF pkg)
#include "slater_jtable.h"     // Rick Slater-overlap J(r) kernel + per-type-pair table (shield slater)
#include "samqeq_ttdamp.h"     // Tang-Toennies f_n(br) for the damped interionic kernel (fix_modify iondamp)

#include <cmath>               // fabs in the inline on-site functional below (strict GCC: no transitive include)
#include <array>             // attr_flip history tuples
#include <map>
#include <string>
#include <set>
#include <utility>             // std::pair keys
#include <vector>

namespace LAMMPS_NS {

class FixQEqSam : public FixACKS2Sam {
 public:
  FixQEqSam(class LAMMPS *, int, char **);
  ~FixQEqSam() override;
  void post_constructor() override;   // after the header is parsed, raise thermo_virial on the gated routes
  void init() override;
  double calc_Hval(double r, int ti, int tj) override;   // legacy/gas-path H.val hook: routes through the
                                                         // Slater J(r) table when shield_gauss==SHIELD_SLATER,
                                                         // else delegates to the base (byte-identical cbrt).
  double compute_vector(int n) override;   // f_ID[1..4]: Picard iterations, max|dq|, cap hits, E_X
  double compute_scalar() override;   // on-site self-energy E_self = Σ_i(χ_i q_i + ½ η_i q_i²) [deck E units];
                                      // completes pe (off-diagonal Coulomb is already in pairs+kspace).
                                      // Enable in thermo with: fix_modify <ID> energy yes
  double eself_local();               // this rank's share of compute_scalar's E_self at the live atom->q (no comm)
  // Per-step quartic Picard diagnostics, the first three compute_vector entries (f_ID[1..3]; f_ID[4] is E_X).
  // Set at the exit of quartic_scf / gated_saddle_solve; 0 on decks that never run a quartic Picard.
  int    picard_last_it = 0;       // iterations (passes) of the most recent Picard solve, rescue rounds included
  double picard_last_dq = 0.0;     // its final max|dq| (global, the convergence test's own value)
  double picard_caphits = 0.0;     // cumulative solves that hit the cap unconverged (difference it per step)

  // ---- THE on-site anharmonic model, single source of truth ----
  // E_anh(q) = (1/6)c3_t q³ + (1/24)c4_t q⁴ [per-type IP staircase, ungated]
  //          + (1/24)c4·gate·d⁴ + (1/6)c·q³, d = max(|q|−qref, 0) [global field-gated quartic wall]
  // Three derivative orders, consumed by compute_scalar (energy), xl_chargeforce
  // (−dE/dq), apply_quartic_eta (secant (dE_anh/dq)/q). They ACCUMULATE into the caller's variable with
  // the exact historical expression trees and term order, so replacing the four hand-copies is
  // bit-identical. Any change to the model happens HERE, in all derivative orders at once.
  // ★ q0-REFERENCED QUARTIC (the quartic q0 reference). Default OFF => byte-identical.
  // The anharmonic wall exists to stiffen a site that is over-polarizing. It has always acted on
  // `atom->q`. Under a DRUDE partition that is the CORE charge, while the site's PHYSICAL charge is
  // q - q0 (rexscrRD gives every core q0 = +1.0 against a fixed -1.0 shell). At the fit point the
  // O core sits at q ~ -0.4 while the physical O is ~ -1.4, so the wall was evaluated ~12x too weak
  // exactly where it was needed.
  // Consequence measured: the liquid solve stayed NEAR-CRITICAL (ridge 0.5 eV) at the nominal
  // c4 = 5.0 and only cleared at c4 >= 17.5 (3.5x) -- i.e. c4 became a FREE PARAMETER. It is not a
  // harmless one: over c4 17.5..140 the gas->liquid frontier shift moved 1.018 eV, the same size as
  // the ~0.8-1.3 eV effect being resolved, and gas and liquid do NOT move together (the gas leg
  // is non-monotonic), so no cancellation rescues it.
  // Fix: shift the ARGUMENT to (q - q0). Because d(q-q0)/dq = 1 the same shift is correct in every
  // derivative order with no chain-rule factor, which is why it belongs here rather than at the four
  // historical call sites. c4 = 5.0 then carries over from the blessed 3-site model unchanged -- the
  // point is to REMOVE the choice, not to retune it (a scaled c4 cannot substitute: the required
  // factor (q-q0)^2/q^2 varies with q itself).
  // ⚠ SECANT CONVENTION, stated because it is a real judgement call: anh_secant_add returns
  // (dE/dq)/q for the eta_eff diagonal. With the shift the numerator uses (q-q0) while the divisor
  // stays the SOLVE variable q, preserving the established secant scheme rather than silently
  // changing it. At q = q0 the numerator vanishes => no stiffening at the reference charge, which is
  // the physically right limit.
  inline double anh_q(double qi, int t, bool in_qgrp) const {
    return (quartic_q0ref && in_qgrp) ? qi - type_q0(t) : qi;
  }
  // The quartic q0 reference now also references the per-type c3/c4 STAIRCASE too. Before, only the wall branch saw (q − q0);
  // the staircase always acted on raw atom->q -- on a core with q0 = +1 that is the CORE charge, and decks set
  // the reference believing it covered their c4 = 100 staircase. Same
  // d(q−q0)/dq = 1 argument as the wall: every derivative order shifts with no chain-rule factor. reference off => qi.
  inline double anh_qs(double qi, int t) const {
    return quartic_q0ref ? qi - type_q0(t) : qi;
  }

  inline void anh_energy_add(double &e, double qi, int t, bool in_qgrp, double gate) const {
    if (lr_quartic && (c3_type[t] != 0.0 || c4_type[t] != 0.0)) {
      const double qs = anh_qs(qi, t);
      e += (1.0/24.0)*c4_type[t]*qs*qs*qs*qs + (1.0/6.0)*c3_type[t]*qs*qs*qs;
    }
    if (lr_quartic && in_qgrp) {
      const double qw = anh_q(qi, t, in_qgrp);         // wall argument (q-q0 when q0ref)
      double c4e;                                      // offset one-sided wall (qref=0 ⇒ centered, byte-id)
      if (quartic_qref > 0.0) { const double qd = fabs(qw) - quartic_qref; c4e = (qd > 0.0) ? qd*qd*qd*qd : 0.0; }
      else c4e = qw*qw*qw*qw;
      e += (1.0/24.0)*quartic_c4*gate*c4e + (1.0/6.0)*quartic_c*qw*qw*qw;
    }
  }
  inline void anh_force_add(double &f, double qi, int t, bool in_qgrp, double gate) const {  // f += −dE_anh/dq
    if (c3_type[t] != 0.0 || c4_type[t] != 0.0) {      // staircase types imply lr_quartic (auto-set at load)
      const double qs = anh_qs(qi, t);
      f -= 0.5*c3_type[t]*qs*qs + (1.0/6.0)*c4_type[t]*qs*qs*qs;
    }
    if (lr_quartic && in_qgrp) {
      const double qw = anh_q(qi, t, in_qgrp);         
      double c4f;                                      // E'_c4 = (1/6)c4·gate·d³·sign(q)
      if (quartic_qref > 0.0) { const double aq = fabs(qw), qd = aq - quartic_qref;
        c4f = (qd > 0.0) ? qd*qd*qd*(qw > 0.0 ? 1.0 : -1.0) : 0.0; }
      else c4f = qw*qw*qw;
      f -= (1.0/6.0)*quartic_c4*gate*c4f + 0.5*quartic_c*qw*qw;
    }
  }
  inline bool anh_secant_add(double &e, double qi, int t, bool in_qgrp, double gate) const {
    bool anh = false;                                  // e += (dE_anh/dq)/q; callers only run under lr_quartic
    if (c3_type[t] != 0.0 || c4_type[t] != 0.0) {
      const double qs = anh_qs(qi, t);                 // (dE/dqs)/qs, divisor = the operator variable
      e += 0.5*c3_type[t]*qs + (1.0/6.0)*c4_type[t]*qs*qs;
      anh = true;
    }
    if (in_qgrp) {
      // ★ THE path the solve actually uses (fix_qeq_sam_levels.cpp:523/541 build
      // eta_loc from this secant).
      // ⚠⚠ CORRECTED. The first version divided by the RAW q while the
      // numerator used qw = q - q0. That is a SIGN ERROR WITH A POLE: qw and q have opposite signs
      // over the physical range (q_core +0.37 while qw -0.63), so the wall SOFTENED the diagonal on
      // every oxygen instead of stiffening it, and it blows up at q = 0 -- which the range straddles.
      // Measured consequence: the Picard diverged (dq 2.6e-01 vs tol 1e-5), the adaptive ridge
      // escalated 0.5 -> 2 -> 8 eV on a diagonal of eta ~ 11-13 eV, and THE RIDGE, not the wall, set
      // the answer -- which is what produced's bogus "no c4 reconciles the liquid".
      // The solve is variational in qs = q - q0 (fix_qeq_sam_lr.cpp:1567), so the secant divisor IS
      // qs. The adjacent `quartic_qref > 0` branch below already had this right (it divides by |qw|);
      // I wrote a new branch that contradicted the one three lines above it and documented the
      // contradiction as a "judgement call".
      // Correct form: (dE/dq)/qs = (1/6)c4*qw^3/qw = (1/6)c4*qw^2 >= 0 -- ALWAYS stiffens, no pole.
      // Reduces to q^2 when q0 = 0 => byte-identical for every q0 = 0 deck.
      const double qw = anh_q(qi, t, in_qgrp);
      double c4diag;                                   // (1/6)c4·gate·d³/|q|; qref=0 ⇒ q² (byte-id)
      if (quartic_qref > 0.0) {
        const double aq = fabs(qw), qd = aq - quartic_qref;
        c4diag = (qd > 0.0) ? qd*qd*qd/aq : 0.0;
      } else c4diag = qw*qw;                           // q0ref: qw²; legacy (q0=0): qw==qi ⇒ qi² (byte-id)
      e += (1.0/6.0)*quartic_c4*gate*c4diag + 0.5*quartic_c*qw;
      anh = true;
    }
    return anh;
  }
  // the TANGENT d²E_anh/dq² of the same model, for the Newton quartic solve (`quartic_solver newton`).
  inline void anh_tangent_add(double &e, double qi, int t, bool in_qgrp, double gate) const {
    if (c3_type[t] != 0.0 || c4_type[t] != 0.0) { const double qs = anh_qs(qi, t); e += c3_type[t]*qs + 0.5*c4_type[t]*qs*qs; }
    if (in_qgrp) {
      const double qw = anh_q(qi, t, in_qgrp);
      double c4t;                                      // E''_c4 = (1/2)c4·gate·d², d = |q|−qref (> 0) or q
      if (quartic_qref > 0.0) { const double qd = fabs(qw) - quartic_qref; c4t = (qd > 0.0) ? qd*qd : 0.0; }
      else c4t = qw*qw;
      e += 0.5*quartic_c4*gate*c4t + quartic_c*qw;
    }
  }
  double type_q0(int t) const { return q0 ? q0[t] : 0.0; }

  // --- restart persistence ---
  // GLOBAL: the recip_self calibration state (see write_restart). PER-ATOM: the XL qdot/qddot
  // charge-velocity state (fix_qeq_sam.cpp, alongside the GROW/exchange migration). q_hist (ASPC) is
  // deliberately NOT persisted -- it re-warms benignly over a few steps.
  void   write_restart(FILE *) override;
  void   restart(char *) override;
  int    pack_restart(int, double *) override;
  void   unpack_restart(int, int) override;
  int    maxsize_restart() override;
  int    size_restart(int) override;

  // --- ★ frontier-level READ-ONLY accessors (`compute samqeq/frontier`) -------------------
  // The frontier-level compute needs the solve's OWN diagonal + the
  // shielded off-diagonal kernel to project per-fragment frontier levels.
  // Every accessor is const and returns state the solver already owns -- nothing here is called on any
  // solve path, so the fix remains byte-identical. UNITS: chi/eta/eta_loc are NATIVE deck energy units
  // (kcal/mol in real, eV in metal); divide by ev_scale() for eV. CONVENTION: eta is the FULL frontier gap, eta = IP - EA, so
  //     eps_HOMO = -(chi + eta/2), eps_LUMO = -(chi - eta/2), gap = eta.
  // Do NOT substitute a half-gap eta.
  double frontier_chi_type(int t)  const { return chi[t]; }        // per-type bare chi
  double frontier_eta_type(int t)  const { return eta[t]; }        // per-type bare eta (= FULL gap)
  double frontier_chi_atom(int i)  const { return chi_b(i); }      // per-atom driving chi (chi_b)
  double frontier_eta_loc(int i)   const { return eta_loc ? eta_loc[i] : 0.0; }  // per-atom relaxed local hardness
  int    frontier_etaloc_ready()   const { return etaloc_valid; }  // 0 => eta_loc not yet populated
  double frontier_ev_scale()       const { return ev_scale; }      // native energy units per eV
  // ★ mu readout. frontier_mu_ready() is 0 unless `fix_modify <id> frontier mu on` armed it
  // AND frontier_mu_solve() has run this step; the compute must call the solve then read these.
  int    frontier_mu_armed()       const { return frontier_mu; }
  int    frontier_mu_ready()       const { return mu_valid; }
  double frontier_mu_atom(int i)   const { return mu_atom ? mu_atom[i] : 0.0; }
  double frontier_mu_spread(int i) const { return mu_spread ? mu_spread[i] : 0.0; }
  void   frontier_mu_solve();      // on-demand, COLLECTIVE; never called on a solve path. Public
                                   // because `compute samqeq/frontier center mu` is its only caller.
  // shielded Coulomb J_AB(r) in NATIVE ENERGY units (already x qqrd2e), matching the H off-diagonal that
  // compute_H assembles -- so a fragment hardness matrix built from these is the solver's own operator.
  // (Defined in fix_qeq_sam.cpp: needs force.h, which this header deliberately does not pull in.)
  double frontier_Jij(int ti, int tj, double r);

  // does the HOST need the CSR H matrix this step? Its only consumers are the host matvec
  // (csr_matvec_add, i.e. the host solves) and the ILU preconditioner, so when the whole solve runs on
  // device the host build is ~23M erf/erfc evaluations of pure waste on ONE core — measured 4.07 s of a
  // 5.75 s 10-step run at 29k atoms, against 56 ms for the device's own build of the same matrix.
  // Overridden in the kokkos fix; the base always says yes, so every host path is untouched.
  virtual bool host_H_needed() { return true; }
  /* ---- HOST-side phase timing (env SAMQEQ_HOST_TIME=1), printed by post_run ----
     With the solve on device, the remaining host work is 34% of an A100 run at 99k atoms and nobody
     has ever measured what is IN it. Same discipline as the device-side timers: instrument, then
     optimise. Free when the env var is unset.*/
  int    th_on = -1;
  double th_pre = 0.0, th_molinv = 0.0, th_q0field = 0.0, th_proj = 0.0, th_cg = 0.0, th_solve = 0.0;
  long   th_steps = 0, th_projcalls = 0;
  void   post_run() override;

  long host_mv_calls = 0;   // probe: how many times the HOST csr matvec ran (it is the
                            // only consumer of the CSR H, so a nonzero count on a device-solve step
                            // means skipping the host build is unsafe)
  // the CSR H's build stamp -- the neighbor build (neighbor->ncalls) and the timestep compute_H
  // last assembled it for. csr_matvec_add refuses (error->one) a consumer whose H predates the current neighbor list
  // (its jlist indexes a list that no longer exists) or, on a path where the host build is skipped (host_H_needed()
  // false: the engaged device solve), a step other than the build step (its values are an older geometry). Every
  // host path builds H in pre_force before any consumer, so the test never fires there; same-step reuse (the ASPC
  // corrector, the Picard iterations) stays legal. Plain scalars: the Kokkos fix is copied per
  // dispatch.
  // Neighbor::init() sets ncalls = 0 at EVERY run, so an H stamped with build k of run N compared equal to
  // build k of run N+1 (the tripwire missed exactly when the two runs had made the same number of builds, e.g. `run 0`
  // then a run whose setup is its only build). FixQEqSam::setup_pre_force resets both stamps to -1 at every run setup:
  // a solving setup rebuilds H (compute_H stamps it) before any consumer, so host decks are unchanged; a host consumer
  // of H at a solve-SKIPPING run-boundary setup now always stops (before: only when the previous run had reneighbored).
  bigint h_build_ncalls = -1, h_build_step = -1;

 protected:
  // samQEq-specific per-type params (inherited: chi, eta, gamma[shielding], H, X, s, b_s, ...)
  double *q0;                 // reference (formal/oxidation-state) charge per type
  // FLOATING-DIAGONAL Phase B: per-type on-site anharmonicity from the IP STAIRCASE. The on-site energy
  // is E(q)=chi q + 1/2 eta q^2 + 1/6 c3 q^3 + 1/24 c4 q^4, so the solve diagonal is the running curvature
  // eta_eff(q)=E''(q)=eta + c3 q + 1/2 c4 q^2 (the charge-dependent hardness). c3_type/c4_type are param
  // columns 8/9 (default 0 => the plain parabola => byte-identical). Fed into apply_quartic_eta IN ADDITION to
  // the global fix_modify-quartic scalars (orthogonal: the staircase is the ion's true hardness, ungated; the
  // global quartic stays the water-O over-pol bounding knob). lr_quartic auto-set if any type carries c3/c4.
  double *c3_type = nullptr;  // per-type cubic on-site coeff (eV/e^3); E'''(0). staircase: spans oxidation states
  double *c4_type = nullptr;  // per-type quartic on-site coeff (eV/e^4); E''''. trivalent 3-charge curvature fit
  double *ehomo, *elumo;      // per-type MOLECULAR frontier levels (eV): eHOMO=−IP, eLUMO=−EA. DEAD by
                              // default; consumed by the gate ONLY when gate_frontier=1, where
                              // χ_gate=−(eHOMO+eLUMO)/2=(IP+EA)/2 and η_gate=eLUMO−eHOMO=IP−EA, so the gate
                              // centre becomes the Mulliken CT energy IP_donor−EA_acceptor. Opt-in via
                              // `fix_modify ID gatelevels frontier` (default atomic ⇒ byte-identical).
  int    chi_frontier = 0;    // 0 = the QEq DRIVING chi is the atomic chi[type] (default, byte-
                              // identical); 1 = chi_b(i) = chi[type] + chi_molshift[type], where chi_molshift
                              // RIGIDLY shifts each fragment's atomic chis so their mean equals the molecular
                              // Mulliken EN -(eHOMO+eLUMO)/2. Shifts the INTER-fragment driving force to the
                              // frontier-level value while leaving every INTRA-fragment chi difference (which
                              // sets the within-ion charge distribution) exactly as calibrated. Opt-in via
                              // `fix_modify ID chilevels frontier`. ONE-SIDED species (a closed-shell cation
                              // that can only accept): declare by collapsing eHOMO onto eLUMO in the param;
                              // the centre is then -eLUMO = EA instead of the Mulliken average, which for
                              // Na+ would weight the 47 eV IP2 equally with the 5 eV EA.
                              // Motivation: with gatelevels frontier alone
                              // the gate OPENS at the correct (near-resonant) IP_D-EA_A but the direction of CT
                              // is still set by atomic chi, and the Na/FSI dimer ran to q_Na=+5.1.
  double *chi_molshift = nullptr; // per-type rigid chi shift (deck units); 0 unless chi_frontier=1
  int    gate_frontier = 0;   // 0 = gate uses per-atom atomic χ + eta_loc (default); 1 = gate uses the
                              // per-type MOLECULAR frontier levels (eHOMO/eLUMO), with eta_loc's environment
                              // screening transferred onto the molecular-gap base (preserves Neaton/metal).
  int    gate_overlap = 0;    // INTER-fragment overlap form (fix_modify gateoverlap). 0 = Gaussian
                              // exp(-r²/r_ov²) (default); 1 = Slater exp(-r/r_ov_slater) (gentler distance);
                              // 2 = ORBITAL: |c_i^HOMO||c_j^LUMO|+|c_i^LUMO||c_j^HOMO| (Hückel frontier
                              // amplitudes) × exp(-r/r_ov_slater) — concentrates CT on frontier lobes, fixes
                              // molecule-size scaling (step 2; unsigned, no interference). compute_huckel_amps.
  double r_ov_slater = 1.0;   // Slater overlap decay length λ (Å) for gate_overlap=1/2
  double *c_homo, *c_lumo;    // per-atom (local+ghost) |frontier-orbital coeff| for the orbital gate (step 2)
  double gamma_align;         // alignment-gate width γ (metallicity knob) — NOT the inherited Coulomb gamma
  double kappa_bond;          // fixed intra-fragment bond softness
  double r_ov;                // overlap length scale for Ω(r)=exp(-(r/r_ov)^2) (X-matrix; distinct from
                              // the long Coulomb cutoff swb used by compute_H)
  double xreg;                // tiny u-block regularization X→X−xreg·I (deck energy units; fix_modify xreg).
                              // A CONDITIONING aid only: the saddle is nonsingular at xreg = 0 (Schur complement
                              // X−(H+η)⁻¹ is negative definite). Not free: a fragment whose gate edges are all
                              // closed carries Δq_F = (xreg+lr_ridge)·Σ_F u_i (seen in molten salts)
  int    gateguard = 1;       // fix_modify gateguard on|off (default on). Messages only.
  int    gateguard_done = 0;  // step-0 census printed once per run
  std::vector<double> leak_type;   // per-type max |(xreg+ridge)·u_i| at the last tally step (gateguard_census)
  int    gate_count_now = 0;  // set by init_matvec on printing steps: compute_X tallies resonant inter edges
  bigint gate_nres = 0, gate_ninter = 0;   // local tallies (reduced in gateguard_census)
  double gate_wres = 0.0;                  // summed X weight of the resonant inter-fragment edges (local)
  std::vector<bigint> gate_nres_tt;        // per-type-pair live-resonant edge tally [(nt+1)*(nt+1)], local, tally steps only

  // --- per-atom LOCAL frontier levels ---
  double *eta_loc;            // per-atom local hardness η_loc=1/(η_eff^local⁻¹)_ii (incl ghosts via fwd comm)
  double *eta_scr = nullptr;  // PHASE A: saved Neaton-screened base η_bare·F_screen[env] (= eta_loc post
                              // compute_local_levels) so the merged diagonal η_eff = η_screened + (c4_eff/6)q²
                              // can read the SOFTENED base while apply_quartic_eta overwrites eta_loc each Picard
                              // iter. Only populated/used when lr_etaloc && lr_quartic (else apply_quartic_eta
                              // keeps the bare eta[type] base ⇒ each-alone byte-identical).
  double r_loc;               // local-cluster radius for the η_loc Schur computation
  double r_bond;              // LEGACY distance bond cutoff (superseded by the graph exclusion below)
  // eta_loc conditioning: GRAPH exclusion (1-2/1-3/1-4 by hops along same-fragment W-edges; the X
  // bond-softness is a weighted Laplacian, its edges = bond topology) + PD eigenvalue floor (so the
  // dense-metal cluster Schur can't fall back / blow up).
  double graph_wedge;        // W-edge threshold (def 0.8: between metallic W~0.25 and covalent C-C W~1.2)
  double pd_lam_min;         // ENVIRONMENT-block (H_rest) eigenvalue floor in the Schur screening sum
                             // (def 0.6); regularizes the near-singular metal block. Metal limit ->
                             // ELOC_MIN (perfect screening); molecule/insulator sit above the floor.
  int    graph_hop_max;      // drop same-fragment neighbors at hops 1..graph_hop_max (def 3 = 1-2/1-3/1-4; 0 = off)
  static constexpr int MAXC = 64;     // DEFAULT local-cluster cap (runtime `etaloc maxcluster N`); still the Hückel pi limit
  // ★ the eta_loc cluster cap is a runtime option,
  // `fix_modify <id> etaloc maxcluster N` (2 <= N <= ETALOC_MAXC_LIMIT = 512; default MAXC = 64 => the same code path, the same
  // arithmetic order and the same nearest-(N-1) (distance, then tag) selection as before). On a dense substrate the
  // 64-atom cap binds (benzene on graphite: the cluster was the 52 nearest graphite atoms, a ~7 A patch, at every
  // height <= 10 A with r_loc 12), so the per-site scratch is heap storage sized by N (EtalocScratch, one per thread,
  // function-local thread_local in compute_local_levels -- not a member, so the Kokkos per-dispatch copy is unaffected).
  // The cap census (fraction of sites whose r_loc cluster was truncated, the largest untruncated size) prints at the first
  // levels pass of a run and at post_run whenever the cap binds or maxcluster was set; silent otherwise.
  static constexpr int ETALOC_MAXC_LIMIT = 512;        // ~2 s/site at 512 already; 1024 ~10 s per eigensolve
  static constexpr int ETALOC_MAXC_GRAD_INTERP = 256;  // taper interp + gradient refused above (iLp store 2048 N^2 B)
  int    etaloc_maxc = MAXC;           // runtime cap N (cluster size including the centre)
  int    etaloc_maxc_set = 0;          // 1 once the deck issued `etaloc maxcluster` (census then always prints)
  int    etaloc_cap_census_done = 0;   // first-pass census of this run printed (reset in init)
  bigint etaloc_cap_passes = 0, etaloc_cap_sites = 0, etaloc_cap_trunc = 0;   // RANK-LOCAL run tallies (reduced at post_run)
  int    etaloc_cap_maxn = 0;          // rank-local largest untruncated cluster size this run
  bigint etaloc_cap_isites = 0, etaloc_cap_isubs = 0;   // rank-local: sites on the taper-interp subset path, their subset solves
  int    etaloc_cap_iwarned = 0;       // the large-N taper-interp cost warning was printed this run
  int    etaloc_cap_gwarned = 0;       // the interp+gradient memory warning was printed this run
  // A NOTE at the first levels pass of a run
  // whenever the eta_loc cluster kernel has NO positive-semidefinite (Gram) guarantee. Gram = the base kernel is the Coulomb
  // energy of two positive single-site charge clouds: `etaloc kernel gaussian` (any width / wscale), or `match` under a
  // Gaussian or Slater shield; then lambda_min(H_rest) >= min_a (d_a - S_a^2 qqrd2e K_aa(0)). cbrt -- explicit, or `match`
  // falling through to it on an unshielded solve (shielded_coulomb's last branch) -- has no such bound, so the pd_lam_min
  // floor can set eta_loc without saying so. The census reads the environment-block eigenvalues the Schur step already
  // computes (no new eigensolve); it runs only on the non-Gram decks that print the NOTE, and only on that first pass.
  int    etaloc_knote_done = 0;        // first-pass kernel NOTE handled this run (reset in etaloc_cap_reset_run)
  struct EtalocKCensus {               // per-thread first-pass census of the environment block H_rest (pre-floor eigenvalues)
    long sites = 0, proj = 0, fl_sites = 0, fl_modes = 0, neg_sites = 0; double lmin = 1.0e300;
  };
  int  etaloc_kernel_nongram() const   // 0 = Gram (gaussian / slater base kernel), 1 = explicit cbrt, 2 = match -> cbrt
  { if (etaloc_kernel == 0) return 1;
    if (etaloc_kernel == 2 && shield_gauss != SHIELD_GAUSSIAN && shield_gauss != SHIELD_SLATER) return 2;
    return 0; }
  void etaloc_kc_site(EtalocKCensus &c, const double *w, int mr, int nc) const;   // one site's H_rest eigenvalues
  void etaloc_kernel_note(const std::vector<EtalocKCensus> &kc);               // collective; first levels pass only
  // The etaloc environment-row diagonal: `fix_modify <id> etaloc envself gas|solve`.
  // The diagonal of the eta_loc
  // ENVIRONMENT rows (a != 0) of a conductor-treated (gself) type: 1 = solve (DEFAULT, after a
  // test-charge check: block/solve image ratio 0.96-1.00 with D, 1.16-1.43 with gas eta) = the charge
  // solve's own diagonal D = eta[t] = eta0[t] + E_self(w), so the block is the Schur complement of the functional the solve
  // minimises; 0 = gas = eta0 (the opt-out; restores the earlier numbers bitwise). The CENTRAL row stays eta0 in both modes (every
  // consumer subtracts eta0, and the screening term does not contain H_00). Orthogonal to `envdiag`: under solve
  // bare -> D, quartic -> D + secant, scr -> the lagged eta_scr shifted by E_self (the screened hardness in the D convention;
  // its first-pass / non-group fallback eta[t] is then D, which is consistent). Non-gself types are unchanged in both modes.
  // E_self is a per-type constant, so no position (force) term is added. etaloc_env_diag() and the molcharge reservoir follow.
  int    etaloc_envself = 1;           // 1 solve (default) | 0 gas (opt-out)
  int    etaloc_esnote_done = 0;       // the first-pass `samqeq: NOTE etaloc envself solve` census was taken this run
  bool   etaloc_envself_any() const;   // solve mode AND some type is gself-folded (rank-uniform; levels.cpp)
  bool   etaloc_envself_on(int t) const   // type t's environment rows carry D: solve mode AND t is a gself-folded type
  { return etaloc_envself && eta0 && gself_flag && !(gself_type && t < gself_ntype && !gself_type[t]); }
  double etaloc_env_base(int t) const     // env-row base diagonal before envdiag: eta[t] (= the solve's D) or eta0[t] (gas)
  { return etaloc_envself_on(t) ? eta[t] : (eta0 ? eta0[t] : eta[t]); }
  int    envself_modify_param(int narg, char **arg);   // `etaloc envself gas|solve` (dispatched first in modify_param)
  void   etaloc_envself_note(const std::vector<long> &es);   // collective; first levels pass of a run, only if envself_any
  struct EtalocScratch {               // per-thread eta_loc cluster scratch, grown on demand, never shrunk
    int nc = 0;
    std::vector<int> idx, hop, bq, gid, Tl, Fl, nodes;
    std::vector<tagint> gmol;
    std::vector<unsigned char> adj;
    std::vector<char> above;
    std::vector<double> idr2, Ssw, dSsw, Lap, He, wL, VL, Hr, hvec, C, v, wR, VR, y, xg, gacc;
    void ensure(int n);
  };
  int  etaloc_thread_id() const;                     // omp thread slot (0 outside a parallel region)
  int  etaloc_parse_maxcluster(int narg, char **arg);
  void etaloc_cap_pass(const std::vector<long> &s, const std::vector<long> &t, const std::vector<int> &mx,
                       const std::vector<long> &is, const std::vector<long> &isub);   // collective
  void etaloc_cap_report_run();                      // post_run summary (collective)
  void etaloc_cap_interp_warn(double isites, double isubs);   // large-N taper-interp cost warning (once per run)
  void etaloc_cap_reset_run();                       // init()
  void etaloc_maxc_guard(bool want_grad);            // interp+gradient memory guard
  // reneighbor caching (opt-in via `fix_modify ID etacache yes`; default OFF ⇒ byte-identical).
  // eta_loc is a smooth screening width; its staleness between neighbor rebuilds is bounded by the same
  // skin/2 displacement that bounds the neighbor list, so on non-reneighbor steps reuse the cached
  // per-atom (+ghost) eta_loc instead of redoing the BFS + two Jacobi eigensolves per atom.
  // ★ etaloc molcharge: constrain the eta_loc Schur ENVIRONMENT response to per-molecule zero NET charge
  // (`fix_modify <id> etaloc molcharge on|off`). Default 0 = unconstrained = byte-identical.
  // ★ frontier mu readout (`fix_modify <id> frontier mu on`; default OFF => nothing is
  // allocated and no arithmetic runs anywhere near the solve => byte-identical).
  // mu_f = the fragment charge-constraint Lagrange multiplier = dE/dQ_f (envelope theorem): the
  // site-INDEPENDENT chemical potential the solve equalizes within each fragment. It carries
  // the electrostatic potential of everything around the fragment through Sum_j J_ij q_j, which is what makes a field response possible at all. The solve converges
  // the PROJECTED residual, which annihilates exactly this number, so it is recovered on demand from
  // the UNPROJECTED gradient.
  int     frontier_mu = 0;
  double *mu_atom = nullptr;      // per-atom copy of mu_f (uniform within a fragment), native units
  double *mu_spread = nullptr;    // per-atom copy of spread_f = max_i|g_i - mu_f| (equalization witness)
  double *mu_phi = nullptr;       // scratch: unprojected off-diagonal field Sum_j J_ij q_j
  int     mu_valid = 0;           // 1 once mu_atom/mu_spread hold a current-step result
  // etaloc molcharge: 0 = off | 1 = on, the continuous RESERVOIR
  // construction | 2 = legacy, the earlier cnt<2 skip/pin switch (reproduction only -- it jumps at EVERY n->n+1
  // crossing of a constrained molecule, +0.35 eV/e^2 at 1->2 and -0.42 at 2->3, and drifts +7.1 eV/ps under NVE at
  // r_loc 3.5 A). Under `on` a molecule only PARTLY inside the cluster is constrained through a virtual reservoir of
  // its outside in-group atoms (1/eta_res = sum 1/eta_j), which is exactly what "inside at S=0" means => continuous.
  int    etaloc_molq = 0;
  // reservoir table, per RAW molecule id (raw-keyed so a ghost member resolves; cmol is local-only).
  // Filled by etaloc_build_molres() (collective); the rebuild verdict is Allreduce(MAX)'d so the collective is
  // unanimous even though the flag is rank-local (the lesson: never gate a collective on a rank-local flag).
  int    *etaloc_molres_n = nullptr;   // in-group atom count of the molecule
  double *etaloc_molres_s = nullptr;   // sum of 1/eta_env over its in-group atoms
  int     etaloc_molres_cap = 0;       // allocated length (>= maxmol+1)
  bigint  etaloc_molres_step = -1;     // levels pass that filled it (envdiag scr|quartic => refill every pass)
  int     etaloc_molres_valid = 0;     // rank-local validity of the table contents
  bigint  etaloc_molres_natoms = -1;   // atom->natoms when filled (membership guard)
  int     etaloc_molres_census = 0;    // one penalty-census line per run
  void    etaloc_build_molres();       // collective: (re)fills the table
  double  etaloc_env_diag(int j) const;   // the levels.cpp env-row diagonal rule (bare | lagged | quartic),
                                          // factored so the table and the cluster block agree by construction
  int    etaloc_cache = 0;   // 0 = recompute every solve (default); 1 = recompute only on reneighbor steps
  int    etaloc_valid = 0;   // 1 once eta_loc holds a valid computed field (local + ghosts) to reuse
  // OPTION-B: explicit screening-channel controls for the eta_loc cluster.
  // The cluster J kernel was HARDCODED cbrt with param col 4 silently reinterpreted as a cbrt width
  // (found); these knobs make the screening channel a deliberate model choice.
  // All defaults reproduce the legacy behavior byte-identically.
  int    etaloc_kernel = 2;      // cluster J kernel: 2 = match the SOLVE kernel via shielded_coulomb()
                                 //   (REGULARIZATION DEFAULT — the cluster follows shield_gauss+col4+λ
                                 //   +iondamp+taper, one source of truth) | 0 = cbrt (the
                                 //   ACCIDENTAL legacy, kept as an explicit reproduction escape)
                                 //   | 1 = pqeq Gaussian (explicit, duplicated form, wscale-able)
  double etaloc_wscale = 1.0;    // width scale applied to param col 4 INSIDE the cluster only
  int    etaloc_envdiag = 0;     // env-row diagonal: 0 bare eta[type] | 1 scr (lagged eta_scr, recursive
                                 //   Neaton screening) | 2 quartic (bare + anh secant at the env atom's q).
                                 //   The CENTRAL row always stays bare — it is the quantity being screened.
  double *eta_scr_lag = nullptr; // envdiag=scr: previous solve's eta_scr, lagged + ghost-shipped (pack 12)
  double etaloc_scrmix = 1.0;    // scr fixed-point mixing (lag <- mix*new + (1-mix)*old); 1.0 = undamped
  // use the environment-renormalized eta_loc (Neaton screening) on the lr-path SOLVE DIAGONAL instead of the
  // bare eta[type], so metallic screening EMERGES (replaces the soft-η metal fudge; the ion/metal become one
  // shared parameter set differing only in q0). Applied to ALL fix-group atoms. Default 0 = off (byte-identical).
  // NB enabling it screens water too ⇒ the SPC-FQ χ/η must be re-fit for the screened diagonal.
  // `fix_modify <id> etaloc diagonal on|off`. Conditioning: the metal block goes near-singular ⇒ needs MINRES/ridge.
  int    lr_etaloc = 0;
  std::string etaloc_subopts;   // etaloc sub-options the deck set (" edges force …"), for the init no-effect warning
  // The position force of the screened hardness, F_k = -1/2 sum_i s_i^2 d eta_scr_i/dR_k. Without it `etaloc diagonal on` dynamics
  // integrate a force that is not the gradient of the reported energy (near-atom FD residual 60 % of |F| on the probe
  // cluster; a tethered NVE probe heated +78 eV in 2 ps). Default ON; `fix_modify <id> etaloc force off` restores the
  // pre-fix dynamics for A/B. Every new line is gated on lr_etaloc => decks without etaloc are byte-identical.
  int    etaloc_force = 1;
  // Cluster-boundary taper of the intra-fragment bond term. 1 = soft (DEFAULT): transparent bond, w~ = w /
  // max(S_a S_b, ETALOC_SMIN), so a leaving atom's L+ footprint fades with its couplings and eta_scr is continuous at
  // r_loc; 0 = bond: the legacy weight taper w S_a S_b, which makes eta_scr JUMP (+2.7 eV/e^2 on the demo) when a
  // bonded environment pair straddles r_loc (reproduction only). Identical for metals, ions and clusters inside r_on.
  // 2 = interp, the DEFAULT -- per-molecule multilinear presence interpolation of
  // the sub-graph pseudo-inverses, continuous for terminal, hub and sole-link leavers alike; 1 = soft (continuous for a
  // terminal leaver only, it shorts a hub's neighbours); 0 = bond. soft and bond are kept for reproduction.
  int    etaloc_taper = 2;
  static constexpr int ETALOC_KMAX = 8;   // interp: at most 2^8 subset solves per molecule group
  long   etaloc_kmax_hits = 0;      // groups that exceeded ETALOC_KMAX (warned once). A plain long, summed from per-thread
                                   //   counters after the levels loop: a std::atomic member deletes the copy constructor
                                   //   that FixQEqSamKokkos needs (Kokkos copies the functor).
  int    kmax_warned = 0;
  static constexpr double ETALOC_SMIN = 1.0e-4;   // softening cap: lambda_max(L) <= 2 kappa/ETALOC_SMIN keeps the relative
                                                  //   rank cut (1e-9 lambda_max) below every intact bond
  // graph edges for the hop pruning. 0 distance (edge iff kappa exp(-r^2/r_ov^2) > graph_wedge; the design feature
  // for bond-free MLIP / reactive systems), 1 topology (1-2 partners from the bond topology), 2 auto (topology whenever
  // the system carries bonds, the user is told). An earlier default of 0 = distance was chosen because topology pruning
  // dropped a small molecule's own atoms from its clusters and eta_scr -> 0 detonated a CH3F liquid under `etaloc force on`.
  // DEFAULT 2 = auto -- the lone-ion fix + floor
  // and the continuous molcharge closed that (NVE r_loc 3.5 A: auto -0.009 vs distance -0.011 eV/ps; 2.5 A: -0.006 vs
  // -0.010), meeting the floor criterion.
  int    etaloc_edges = 2;
  int    etaloc_edges_eff = 0;    // resolved in init(): 0 distance | 1 topology
  static constexpr int NB12 = 8;  // 1-2 partners carried per atom for ghost-side topology tests (MOLECULAR systems)
  tagint **b12 = nullptr; int *nb12 = nullptr; int b12_nmax = 0; bigint b12_lastcall = -1;
  int    edges_logged = 0;        // the one-shot "edge criteria differ" tally has been printed
  void   etaloc_build_b12();      // fill locals from special, forward comm (pack_flag 17) on reneighbor steps
  bool   etaloc_edge12(int ia, int ib) const;   // 1-2 partner test valid for local AND ghost ia, ib
  void   etaloc_resolve_edges();  // init(): resolve etaloc_edges -> etaloc_edges_eff and tell the user
  // ★ Whole-molecule exclusion is the default (extended networks
  // are "finite only"). The graph exclusion now drops a site's WHOLE bonded component from its eta_loc cluster when that
  // component is a FINITE molecule (its own far atoms, e.g. benzene's para-H at hop 4, must not screen it), and keeps the
  // hop rule (hops 1..graph_hop_max) for sites of an EXTENDED network (a bonded component that wraps a periodic boundary:
  // a periodic graphite sheet, a framework). Components are the connected components of the SAME W-edge graph the hop
  // BFS walks (same nonzero molecule id AND a topology / distance edge), labelled system-wide by a min-tag flood with an
  // unwrapped-coordinate offset d = u - x carried along the spanning tree: a component is EXTENDED iff some edge closes
  // with a nonzero lattice offset (d_i != d_j), i.e. a closed cycle with a net lattice translation. A ghost j is the SAME
  // copy of i's molecule iff lab_j == lab_i and d_j == d_i.
  //   fix_modify <id> etaloc exclude component|hops (unset: component, unless param header field 11 is given => hops)
  int    etaloc_exclude = -1;       // -1 unset (default rule above) | 0 component | 1 hops (the earlier hop-only rule)
  int    graph_hop_explicit = 0;    // param header field 11 (graph_hop_max) was supplied explicitly
  int    etaloc_comp_noted = 0;     // the one-shot exclusion NOTE of this run has been printed (reset at init)
  struct EtalocComp {               // per-atom (local + ghost) component state; held by pointer (FixQEqSam must stay
    std::vector<tagint> lab;        //   cheaply copyable for Kokkos). lab = min tag of the component
    std::vector<double> d;          //   3 per atom: lattice offset u - x of this copy (u = unwrapped coordinate)
    std::vector<unsigned char> ext; //   1 = the component is an EXTENDED network
    std::vector<int> e0, e1;        //   CSR edge list of local atoms (scratch)
    bigint ncalls = -1; bigint natoms = -1; double tolc2 = 0.0; int valid = 0;
    long nfin = 0, afin = 0, nsing = 0, next = 0, aext = 0, amol0 = 0;
  };
  EtalocComp *etaloc_comp = nullptr;
  bool   etaloc_comp_mode() const { return etaloc_exclude == 0 || (etaloc_exclude < 0 && !graph_hop_explicit); }
  void   etaloc_build_components();   // collective: flood + wrap test + ghost comm (pack_flag 21)
  int    etaloc_comp_pack(int n, int *lst, double *buf);
  void   etaloc_comp_unpack(int n, int first, double *buf);
  int    etaloc_parse_exclude(int narg, char **arg);   // fix_modify <id> etaloc exclude component|hops
  const EtalocComp *etaloc_comp_prepare();   // per levels pass: refresh + return the state (nullptr = hop rule for every site)
  int    etaloc_comp_prune(const EtalocComp *ecp, int i, int *idx, double *idr2, int m) const;
  // ★ Merge into the metal network: NO W-edge between two atoms that are BOTH conductor-treated
  // (types listed in `fix_modify <id> gself on ... types ...`), for distance AND topology edges, in the hop BFS and in the
  // component flood alike. A metal's NN is already edge-free (W < graph_wedge); this keeps a metal's
  // image sites (h ~1.6 A, W above graph_wedge) out of the bonded graph too, so a slab with its sites forms no finite
  // component and each site screens its parent again (top-plane Zn of a Zn(100) slab: eta_loc 3.886 -> 3.017 eV).
  // Global gself (no `types` list: every type folded, the legacy form) leaves the edge set alone: it cannot tell a
  // conductor from a molecule.
  //   fix_modify <id> etaloc gselfedges off|on (default off = no gself-gself edges; on = the earlier edge set)
  int    etaloc_gselfedges = 0;     // 0 (default) drop gself-gself edges | 1 keep them (bitwise the earlier rule)
  int    etaloc_gsnote_done = 0;    // the one-shot NOTE (only printed when the rule removed some pair) is done
  // UNBONDED ONLY. The edge is removed only if at least one of the two atoms has NO declared bond
  // (zero 1-2 partners: nspecial[i][0] on owners, shipped to ghosts as nb12 by etaloc_build_b12, pack_flag 17; a molecule
  // template's nspecial for TEMPLATE systems). Metal atoms and their image sites are unbonded; a declared covalent sheet listed in
  // `gself types` (graphite) keeps its edges, bitwise the earlier behaviour.
  bool   etaloc_gself_rule_on() const { return !etaloc_gselfedges && gself_flag && gself_type; }
  bool   etaloc_unbonded(int i) const;   // levels.cpp: no declared 1-2 partner (valid for local AND ghost i)
  bool   etaloc_gself_noedge(int ia, int ib) const;   // levels.cpp: both gself types AND >= 1 of them unbonded (atom indices)
  int    etaloc_parse_gselfedges(int narg, char **arg);   // fix_modify <id> etaloc gselfedges on|off
  void   etaloc_gself_note();       // collective, first levels pass of a run: count the removed pairs, NOTE iff > 0
  // Soft floor on the Schur-screened hardness
  // under `etaloc diagonal on`: phi(x) = x above a+d, a + d v^3(2-v) in the band, a on the plateau (a = floor*eta_gas,
  // d = fband*eta_gas, v = (x-a+d)/2d); applied to eta_loc/eta_scr at their assignment in compute_local_levels, phi'
  // folded into the gradient. `exclude <group>` opts sites out (e.g. a metal that should keep its Thomas-Fermi limit);
  // single-atom fragments are exempt unless `ions on`. Exact above the band, so sites that never enter it are bit-identical. floor <= 0 = off.
  double etaloc_floor = 0.5;
  double etaloc_fband = 0.1;
  int    etaloc_floor_xbit = 0;                 // group bitmask of `exclude` (0 = none)
  int    etaloc_floor_ions = 0;                 // 0 (default): single-atom fragments exempt; 1 = `ions on`, floored
  std::vector<bigint> floor_band_run, floor_plat_run;   // per-type site-pass totals of this run (global; small)
  bigint floor_passes = 0, floor_site_band = 0, floor_site_plat = 0;
  int    floor_census_done = 0;                 // the first-pass census of this run has been printed
  bigint nwarn_floor = 0;                       // warn budget for plateau events
  // state 0 = untouched (returns x exactly), 1 = band, 2 = plateau
  static inline double floor_phi(double x, double a, double d, double &dphi, int &state) {
    if (x >= a + d) { dphi = 1.0; state = 0; return x; }
    if (x <= a - d) { dphi = 0.0; state = 2; return a; }
    const double v = (x - a + d) / (2.0 * d);
    dphi = v * v * (3.0 - 2.0 * v); state = 1;
    return a + d * v * v * v * (2.0 - v);
  }
  struct EtalocGrad { int site, k; double g[3]; };    // d eta_scr[site]/d x[k], k a local or ghost index (eta_scr == eta_loc at caching)
  // per-thread append buffers, filled by compute_local_levels. Held by POINTER: FixQEqSamKokkos is copied by value into
  // every Kokkos dispatch (copymode), and a by-value cache would be deep-copied each time (MBs on a large etaloc cell).
  // Two consumers since: add_etaloc_forces contracts it with -1/2 s_i^2 (the screened-hardness energy) and
  // add_gate_forces with Lambda_i = dE_X/d eta_loc_i (the gate's chain term) -- different energies, one gradient, additive.
  std::vector<std::vector<EtalocGrad>> *etaloc_gbuf = nullptr;
  double **f_scr = nullptr; int f_scr_nmax = 0;       // fix-owned force buffer (local+ghost), pack_flag 16 reverse comm
  int    host_f_dirty = 0;        // a host position-force helper wrote atom->f (the Kokkos wrapper marks F_MASK)
  void   add_etaloc_forces(bool force_refresh = false);   // post-solve pass: F_k -= 1/2 s_i^2 g_ik, reverse comm,
                                  // fdotr virial; rebuilds a stale gradient cache (force_refresh: always)
  void   etaloc_refresh_levels();  // skip paths: refresh list pointers, grow storage, recompute the levels pass
  bigint etaloc_gbuf_step = -1, etaloc_gbuf_lastcall = -1;   // step + neighbor-build stamp of the gradient cache
  void   etaloc_virial_flags();   // raise thermo_virial when the etaloc force is live (NPT must see its virial)
  // Per-atom on-site ANHARMONIC diagonal for the GATED (lr_ewald=3) saddle.
  // The IP-staircase c3/c4 and the `fix_modify quartic` wall enter the STANDARD solve through
  // apply_quartic_eta() -> eta_loc (fix_qeq_sam_lr.cpp:276), but the gated branch returns from pre_force
  // BEFORE that call (l.173 vs l.190) and init_matvec's H diagonal is the bare eta[type] -- so under the
  // gate both were silently INERT while the "IP-STAIRCASE active" banner still printed (measured:
  // c3 = 60/100/150 bit-identical to c3 = 0; and the deck's watO quartic stopping is why the isolated
  // monomer shifted 3831 -> 3799 cm-1 under lr_ewald=3). deta_anh[i] = (dE_anh/dq)/q, the SAME secant
  // anh_secant_add() builds for the standard path at the same lagged atom->q, routed through the existing
  // onsite_extra hook (summed with any other onsite addition). Zero whenever no type carries
  // c3/c4 and no quartic group is set => byte-identical default. eta_loc is NOT touched: on the gated
  // path it is the local Schur hardness that sets the gate WIDTH (cross_gap), a different quantity.
  double *deta_anh = nullptr;
  double *deta_scr = nullptr;     // eta_scr - eta[type] on the GATED diagonal when `etaloc diagonal on` (0 otherwise)
  double *onsite_sum = nullptr;   // deta_cn + deta_anh when both are active (onsite_extra points here)
  void   compute_gated_onsite();  // fill deta_anh (+onsite_sum), re-point onsite_extra; gated path only

  // --- (B) /-II Part B: QUARTIC near-criticality cure on the FQ on-site energy ---
  // E_i(q) = chi q + 1/2 eta q^2 + 1/24 c4 q^4 [+ 1/6 c q^3] <=> eta_eff(q) = eta + 1/6 c4 q^2 [+ 1/2 c q].
  // The quartic (c4>0) Landau-bounds the soft collective FQ mode -> a FINITE polarization through k<=0, replacing
  // the artificial adaptive ridge with a physical bound. The term is q-ONLY (no field/position dependence) =>
  // variational at the SCF charge minimum => NO new force term (positions feel only the existing pairwise Coulomb).
  // The diagonal becomes charge-dependent => damped-Picard SCF (quartic_niter, quartic_mix) wraps qeq_solve.
  // Default off (lr_quartic=0) => zero diagonal/energy change => byte-identical. Applied to quartic_groupbit atoms
  // (e.g. water O). `fix_modify <id> quartic <group> <c4> [<c>] [<niter>] [<mix>]`. Combines with etaloc via the
  // PHASE A merged diagonal (eta_scr above): eta_eff = eta_screened + (c4_eff/6)q^2, not two separate terms.
  int    lr_quartic = 0;           // 0 = off (byte-identical); 1 = quartic/cubic on-site term active
  int    quartic_groupbit = 0;     // atoms the term applies to (e.g. water O cores)
  double quartic_c4 = 0.0;         // quartic coefficient c4 (the 1/24 c4 q^4 term)
  double quartic_c  = 0.0;         // optional cubic coefficient c (1/6 c q^3); 0 = pure quartic (the near-crit cure)
  int    quartic_niter = 20;       // max damped-Picard SCF iterations (the nonlinear diagonal)
  double quartic_mix = 0.5;        // SCF charge mixing alpha: q <- (1-a) q_old + a q_new
  // `fix_modify ID quartic_solver picard|newton`. Newton solves (A + diag D) qs = -b + D·qs_k - E'(q_k)
  // with D the tangent (floored), so its fixed point is the exact nonlinear stationary point for ANY D; Picard (default)
  // uses the secant D = E'(q)/q and no RHS shift. Only quartic_scf honours it (anh_newton_now is set there alone).
  int    quartic_newton = 0;
  int    anh_newton_now = 0;
  double *anh_rhs = nullptr; int anh_rhs_cap = 0;
  // ★ Wall fix:
  // `fix_modify ID quartic_prox <P> [<maxdbl> [<dmax>]]` -- the WALL-NEWTON bundle. OPT-IN: P = 0 (default) leaves every
  // branch below dormant, byte-identical. Requires lr_quartic + `quartic_solver newton`; host lr path (lr_ewald 1/2, CG) only.
  // REVISION:
  //
  //   (1) a DYNAMIC group the solve reads (wall/quartic, ...) is assigned BEFORE the setup solve
  //       (setup_assign_dynamic_groups: Modify::setup runs the GROUP fixes only AFTER setup_pre_force, so the step-0 solve
  //       of every run saw an EMPTY wall group -- no wall, no P). General samQEq defect, independent of the bundle.
  //   (2) the CG stopping test and the ASPC accept gate are referenced to the SHIFT-FREE RHS norm (cg_bnorm_ref) when the
  //       Newton shift is on the RHS: (T+P)x - E' is -2992 eV/e per Li on the NEGATIVE wall against a cell RHS of ~100-260,
  //       so |b| with the shift inflated the relative gate >= 10x. NEWTON-ONLY (anh_newton_now): the Picard q0 shift path
  //       (anh_q0shift alone, staircase decks) keeps its bnorm bit-for-bit; the reference is computed there for the
  //       DIAG printout (6) only.
  //   (3) wall-row consistency reject on the light path: D_i = [E'(q_c) - E'(q*)] - (T* + P)(x_c - x*) on every wall row
  //       (committed vs predictor; local, exact, one Allreduce). max|D| > dmax (quartic_prox_dmax, eV/e, default 1) rejects
  //       into the SCF fallback -- a damped step from a predictor INSIDE the wall overshoots INTO the stiff wall with a ZERO linear
  //       residual (toy: Li committed at -1.17 e, E_wall 480 eV), which no relative gate can see. Counted: nprox_rejwall.
  //   (4) maxdbl default 6 -> 3 (P <= 8 P0: crossing the flat interior takes 837 Newton+P iterations at P = 3200 against a
  //       40-iteration cap, so a cascade to 3200 defeats the SCF and commits an interior iterate as "did not converge").
  //   (6) SOLVER-DIAG / ASPC-DIAG print |b| (as passed, shift included) and |b|ref (shift-free), so the inflation is visible.
  // WHY. A one-sided wall (`quartic <grp> c4 ... qref`) is FLAT inside |q| < qref: anh_tangent_add AND anh_secant_add are
  // both exactly 0 there, so every linearisation taken from inside the wall is the BARE operator. When that operator is
  // indefinite on the wall rows (e.g. a Li row with param c4 = 0, eta 4.77 eV/e^2, conductor-joined to the Cu face at
  // 2.0-2.6 A) the inner linear solve is unbounded. The guards then fire BEFORE the wall's nonlinearity is ever reached:
  // the ridge escalation / |q|>50 MINRES / `rnd` freeze bound or hold the charges, quartic_scf reads a frozen inner solve
  // as "converged" (dq = 0) and pushes it into q_hist, and the ASPC light path commits anything under its rnd gate with
  // the wall absent. Measured: over-polarised 314-3530 e at step 0, Li committed at +-4 e, PotEng +1e8 eV,
  // ASPC acc/rej 0/191, 100-500-step freezes. With a small staircase (c4 12-25) the Newton warm-up is clean and the first
  // runaway is at step 6 = the first ASPC light-path steps (secant form): two defects, one per path.
  // quartic_scf under Newton: a PROXIMAL (Levenberg-Marquardt) term +P on the diagonal of every wall-group row
  //        with the matching +P x_k on the RHS (both through apply_quartic_eta's Newton pass, so the existing
  //        anh_rhs = D x_k - E'(q_k) carries it). The fixed point is unchanged for ANY P (the shift cancels at
  //        q_{k+1} = q_k); the step is damped, so the solve stays bounded while the iterate crosses the flat interior.
  //        If an inner solve still exceeds qeq_solve's QGUARD the iterate is DISCARDED (armed early return, no ridge
  //        escalation, no commit) and P is doubled for the rest of this SCF (maxdbl rounds), then reset.
  // ASPC light path: the corrector linearises in the NEWTON form (tangent + RHS shift + P) instead of the secant.
  //        On a stiff wall (c4 2e7) the secant at the solution is ~1e-3 of the tangent, so a secant corrector overshoots
  //        the wall by that factor and commits a charge whose true gradient is huge. The residual the accept gate reads
  //        is the true nonlinear gradient at the predictor in both forms.
  // a REJECTED corrector returns without a commit and pre_force runs quartic_scf (full Newton SCF; history
  //        restarted at depth 1, the semantics) instead of the single fixed-eta linear solve at the predictor's
  //        secant -- the path that wrote +-4 e under the rnd gate.
  // a freeze (`rnd`) inside quartic_scf is NOT convergence: the SCF exits, nothing is pushed to q_hist and the
  //        history restarts (a frozen sample would otherwise seed the predictor and self-lock the freeze).
  //        The NOT-converged reading (SCF exit, f_ID cap-hit count, f_ID dq = the tripping max|q-q0|, a WARNING)
  //        now applies WITHOUT the bundle too. So does the q_hist restart (unbundled runs used to
  //        push the held charges as a sample; now they restart and log one budgeted line).
  double quartic_prox = 0.0;       // P (deck energy units / e^2, like c4); 0 = off (byte-identical)
  int    quartic_prox_maxdbl = 3;  // max doublings of P inside one SCF (was 6; P <= 8 P0 keeps the SCF
                                   //      within its iteration cap -- 837 iterations at P = 3200, item (4) above)
  double quartic_prox_dmax = 1.0;  // wall-row consistency reject threshold on the light path, eV/e (x ev_scale at use):
                                   //      2-4 orders below the gate-blind overshoot (2e4 eV/e), above a good step (~0)
  double prox_cur = 0.0;           // P in force while apply_quartic_eta's Newton pass runs (set/cleared by the callers)
  int    prox_discard_armed = 0;   // qeq_solve: an over-polarised inner solve returns at once, uncommitted
  double solve_maxq = 0.0;         // max|q-q0| reported by that armed early return (0 when it did not fire)
  int    aspc_reject_scf = 0;      // set by qeq_solve's ASPC branch on a reject; pre_force then runs quartic_scf
  int    freeze_hit = 0;           // set by freeze_overpolarized whenever it freezes; cleared/read by quartic_scf
  double freeze_lastq = 0.0;       // max|q-q0| of the last frozen solve (quartic_scf reports it as the Picard dq)
  bigint nwarn_scffrozen = 0;      // rank-0 budget for the unbundled frozen-SCF warning (warn_budget 5, every 100th)
  bigint nwarn_aspcfrozen = 0;     // rank-0 budget for the unbundled frozen-SCF ASPC-restart log line
  bigint nwarn_aspcfbfrozen = 0;   // rank-0 budget for the frozen light-path-fallback restart line
  bigint nprox_esc = 0, nprox_rejscf = 0, nprox_frozen = 0;   // counters: P doublings, reject->SCF steps, frozen SCFs
  bigint nprox_rejwall = 0;        // light-path commits rejected by the wall-row consistency check (-> SCF fallback)
  bigint nwarn_prox = 0;           // rank-0 warning budget for the bundle's messages
  // the SHIFT-FREE reference norm of the RHS. anh_bref (grown with anh_rhs in anh_rhs_alloc; raw pointer, so
  // the Kokkos per-dispatch copy of this fix stays shallow) holds P(b - anh_rhs); cg_set_bnorm_ref fills it and sets
  // cg_bnorm_ref for the NEXT qeq_cg/qeq_minres call, which consumes it (reset to 0 -> a later call without a fresh fill
  // can never read a stale reference). cg_bref_use = 1 only under anh_newton_now (item (2) is NEWTON-ONLY): the q0-shift path
  // computes the reference for the DIAG printout and never uses it. cg_bnorm_raw / cg_bnorm_refl = |b| as passed and the
  // reference of the LAST call, for the SOLVER-DIAG / ASPC-DIAG lines (refl 0 = no anharmonic shift on that RHS).
  double *anh_bref = nullptr;
  double cg_bnorm_ref = 0.0;  int cg_bref_use = 0;
  int q0shift_bnorm_ref = 0;   // `fix_modify ID q0shift_bnorm ref|raw` -- ref also uses the shift-free |b|ref on the
                               // q0-shift (staircase) path; default raw = pre-249 byte-identical
  double cg_bnorm_raw = 0.0,  cg_bnorm_refl = 0.0;
  void   cg_set_bnorm_ref(double *b, int use);       // anh_bref = P(b - anh_rhs) on the in-group rows; one qeq_dot
  void   setup_assign_dynamic_groups(int vflag);     // run the GROUP fixes now if a group this fix reads is dynamic
  // Picard q0 SHIFT. The secant (dE/dq)/q on a raw-q anharmonic term (q0 reference off) with q0[t] != 0 sits on an
  // operator that acts on x = q − q0, so Picard's fixed point carried a gradient residual −E'(q)·q0/q (one probe: 0.36 e/core).
  // Fix: the RHS shift D·x_k − E'(q_k) on exactly those rows (D = the floored secant), so the fixed point is stationary. Set at
  // init (anh_q0shift_init); 0 => nothing runs, byte-identical. Rows with q0 = 0 are never shifted (byte-identical there too).
  void   setup_arm_operator_self();  // arm pppm/samqeq's solve self term at a solve-less setup
  int    opself_skip_warned = 0;
  int    xl_bare_diag = 0;         // etaloc_diag_of -> bare eta[t] for the XL charge-force matvec only
  int     anh_q0shift = 0;
  void   anh_rhs_alloc();
  void   anh_q0shift_init();
  inline bool anh_q0shift_row(int t, int m) const {   // a raw-q anharmonic row (type t, mask m) whose q0 is nonzero
    if (quartic_q0ref || !q0 || q0[t] == 0.0) return false;
    return (m & quartic_groupbit) || c3_type[t] != 0.0 || c4_type[t] != 0.0;
  }
  double quartic_scftol = 1.0e-5;  // Picard stop on max|dq| between iterates (was hard-coded); `fix_modify ID quartic_scftol <x>`
  // RESCUE of a Picard CHATTER stall. The rare "did not
  // converge in <cap> iterations (dq=1e-5..1e-4)" steps are the inner CG hopping between n and n+1
  // iterations as the Picard iterate moves: the CG output jumps by its own error (1e-5..1e-4 e at tol 1e-5 in a
  // near-critical liquid, ABOVE the Picard's 1e-5 criterion), the Picard residual sits at that jump for any cap and
  // any mix (measured: cap 16/64 identical, mix 0.5/0.25/0.125 all stall; tol x0.1 converges). The rescue continues
  // the same loop for +niter iterations with the inner `tolerance` x tolfac, up to `rounds` times, and only when the
  // cap is exhausted on a NON-DECAYING residual (max of the last 4 raw dq >= ratio^4 x max of the 4 before; an
  // ordinary mix-limited decay gives 0.5^4). Engaged only where today's loop warns and commits => byte-identical on
  // every step that converges today. `fix_modify <id> quarticrescue <rounds> [<ratio>] [<tolfac>]`; 0 = legacy.
  int    quartic_rescue = 2;       // rescue rounds (0 = legacy warn-and-commit)
  double quartic_rescue_ratio = 0.75; // per-iteration non-decay threshold (compared as ratio^4 over 4 iterations)
  double quartic_rescue_tolfac = 0.1; // inner CG tolerance factor per rescue round
  double quartic_etafloor = 2.0;   // clamp eta_eff >= floor (guard a negative solve diagonal). eV/e^2-
                                   // anchored internal default, NO fix_modify override exists -> re-set to
                                   // 2.0*ev_scale in the FixQEqSam ctor body (this in-class value is a
                                   // placeholder; ev_scale isn't safely usable in an in-class initializer).
  double quartic_fld0 = 0.0;       // FIELD GATE scale: c4_eff(i)=c4·φ0²/(φ0²+fld0²), φ0=|J·q0|_i (reference/ion field).
                                   // The quartic hardens ONLY where the field is strong (shell), not the bulk
                                   // equilibrium charge. 0 (default) ⇒ gate≡1 everywhere ⇒ byte-identical.
  int    quartic_q0ref = 0;        // 1 => the anharmonic wall acts on (q - q0[type]); constant 0 in this release; kept for numerical identity
                                   // instead of the raw solve charge. Default 0 = legacy, byte-identical.
  double quartic_qref = 0.0;       // CHARGE-OFFSET (one-sided wall): the c4 term acts on d=max(|q|-qref,0), i.e.
                                   // E_c4 = (1/24)c4·gate·d^4 — FLAT (no curvature) for |q|<qref, a stiffening wall
                                   // beyond. Keeps the physical range (|q|<qref) at the bare soft η (full
                                   // polarizability / gas→liquid response) and caps only the unphysical near-critical
                                   // runaway tail |q|>qref. 0 (default) ⇒ d=|q| ⇒ centered quartic ⇒ byte-identical.
  double *quartic_gate = nullptr;  // per-atom field gate G(i)∈[0,1] (geometry-only, computed once per step)
  void   compute_quartic_gate();   // fill quartic_gate from the unprojected reference-charge (q0/ion) Coulomb field
  void   apply_quartic_eta();      // fill eta_loc[i] = eta + 1/6 c4·gate·q^2 [+ 1/2 c q] for the quartic group (lagged q)
  void   quartic_scf();            // damped-Picard outer loop around qeq_solve for the charge-dependent diagonal

  // --- shield_gauss: the shielding-kernel MODE for the lr_ewald=2/3 solve (vs the default cbrt J_shield) ---
  // TRI-STATE (extended from the original 0/1 PQEq flag -- smallest safe diff vs a parallel member; every
  // call site below is an explicit `shield_gauss == SHIELD_*` check, not a bare truthiness test, EXCEPT the
  // two device (kokkos) guards that intentionally reject ANY nonzero mode -- see those sites):
  //   SHIELD_CBRT (0, default): J_shield = 1/∛(r³+1/γ³), γ = sqrt(gamma[ti] gamma[tj]) (param 4th col).
  //   SHIELD_GAUSSIAN (1): PQEq Gaussian-Gaussian overlap erf(α_ij r)/r, α_i = λ/(2 Rc_i²) with Rc = the
  //     per-type Gaussian core radius (param 4th col, reinterpreted), α_ij = sqrt(α_i α_j/(α_i+α_j)). Conditions
  //     the FQ operator the way PQEq does (stable at η_O=13.36 WITHOUT a depolarizing ridge), unlike cbrt.
  //   SHIELD_SLATER (2): Rick's EXACT Slater-orbital Coulomb-overlap integral J(r) (Rick, Stuart & Berne, JCP
  //     101, 6141 (1994)) -- the true kernel TIP4P-FQ's fluctuating charges (1s H, 2s O/M) actually interact
  //     through, valid at ALL r (not just the two rigid intramolecular distances a cbrt/gauss refit is pinned
  //     to). param 4th col REINTERPRETED as the Slater exponent zeta (1/Å, RAW -- zeta_bohr/0.529177, NO
  //     ev_scale: zeta is a length⁻¹, not an energy). Per-type 2s/1s selector: is2s (default 1s; `fix_modify
  //     <id> shield slater [2s <type> <type> ...]`, list runs to the end of that fix_modify invocation). Tables
  //     (slater_tabs, one per unique ti<=tj type pair) built once per init() from slater_jtable.h -- see
  //     build_slater_tables(). Reference: examples/tip4pfq_liquid/jrab.py (jrab_raw).
  // All three forms → 1/r at large r and are finite at r→0; the caller subtracts erf(g_ewald r)/r (the
  // reciprocal adds it back), so the NET off-diagonal = this kernel. shield_gauss=0 reproduces the previous
  // inline cbrt exactly (byte-id); shield_gauss=1 unchanged (byte-id) by this slater work.
  static constexpr int SHIELD_CBRT = 0, SHIELD_GAUSSIAN = 1, SHIELD_SLATER = 2;
  int    shield_gauss = 0;          // 0 = cbrt J_shield (default); 1 = PQEq Gaussian; 2 = Slater J(r) (see above)
  double shield_lambda = 0.462770;  // PQEq λ (Gaussian-overlap → effective-shielding conversion)
  // option A: per-TYPE-PAIR Gaussian radius override
  // for the PQEq kernel. Unset (0) reproduces the combination rule a_ij = sqrt(lambda/(2(Rc_i^2+Rc_j^2))), i.e.
  // R_ij,default = sqrt((Rc_i^2+Rc_j^2)/2); set, a_ij = sqrt(lambda)/(2 R_ij). `fix_modify <id> shieldpair ti tj R`.
  // The fix owns the table and PUSHES it into pair coul/shield/intra at init() (single source of truth; the
  // consistency check verifies). Not supported on the Kokkos device kernels (init() errors if set there).
  double **shield_rpair = nullptr;  // [ntypes+1][ntypes+1], symmetric, 0 = unset
  void   shield_rpair_ensure();     // lazy allocation
  void   push_shield_pairs();       // init(): copy the table into the pair style + log
  // --- gself: finite-width charge SELF-ENERGY on the on-site diagonal (opt-in) ---
  // The Gaussian (PQEq) charge of width w carries a self-energy E_self = K_e·sqrt(2α/π), α = 1/(2w²),
  // which is the i==j limit of the erf(α_ij r)/r pair kernel. H stores only i≠j, and the lr path subtracts
  // the grid self-term so the diagonal is EXACTLY η (fix_qeq_sam_lr.cpp:361) -- correct for a molecule,
  // whose fitted η already IS the full on-site curvature of a finite-width atom; WRONG for a metal lattice,
  // whose η is a bulk Thomas–Fermi quantity (η ≈ e²l_TF²d/ε0, Scalfi JCP 153,174704) with no width in it.
  // Without it a point-charge metal slab under Ewald carries a staggered Nyquist mode (layer charges
  // alternate at 1.8–2.5× the Gauss limit at physical η_Au, diverging as η→0); with it the slab screens
  // like a conductor and the η→0 limit is well-behaved -- Scalfi's electrode runs with exactly this term.
  // `fix_modify ID gself on [width <w_Angstrom>]` adds E_self(w) to η for every type, folded idempotently
  // from eta0 in init() so the solve diagonal (etaloc_diag_of) and the XL force see it, and compute_scalar /
  // the energy report include it through eself_diag_of (fix_qeq_sam_lr.cpp). (Earlier builds had those two
  // report eta0 / eta_scr, so pe was low by 1/2 E_self Sum s^2 over gself sites.) Default width = the type's PQEq Rc (param col 4)
  // divided by sqrt(shield_lambda) -- i.e. the SAME Gaussian the pair kernel uses -- unless `width`
  // overrides it (the PQEq Rc_Au = 1.62 Å gives a 2.4 Å cloud on a 2.4 Å lattice, too diffuse to
  // regularise; 0.5 Å does). `width` is the Gaussian's standard deviation w (kernel erf(r/2w)/r,
  // E_self = K_e/(w sqrt(pi))); Scalfi's width eta^-1 is w*sqrt(2), so w = 0.5 Å is eta^-1 = 0.71 Å
  // (Scalfi et al. used eta^-1 = 0.56 Å, i.e. w = 0.40 Å).
  // Measured on the 240-atom Au(111) slab, E = 0.5 V/Å, face charge / Gauss limit:
  //   no gself 2.2× (staggered) · gself, Rc width 1.5× · gself, 0.5 Å 1.09× (monotone, interior 0.1)
  // Off (default) => byte-identical.
  int    gself_flag  = 0;
  // OPTIONAL type restriction. The self-energy is the electrostatic cost of a charge having a
  // WIDTH, and it is the right regulariser for a metal LATTICE, where eta is a bulk Thomas-Fermi
  // quantity with no width in it. On a MOLECULAR site it is a DOUBLE COUNT: eta there was fit to the
  // IP/EA of a finite-width atom and already contains that width. Measured on a Cl-/H2O dimer with
  // gself global: the isolated water's charges collapse q_O -0.89 -> -0.29, q_H +0.45 -> +0.15 at the
  // default width (-0.22/+0.11 at w=0.5). A mixed metal+adsorbate cell therefore needs the term on
  // the metal types only. Empty list (the default) = every type, i.e. byte-identical to before.
  int   *gself_type  = nullptr;     // per-type 0/1; nullptr => all types (legacy behaviour)
  int    gself_ntype = 0;           // allocated length (ntypes+1) when the list is set
  double gself_width = 0.0;         // Å; <= 0 => per-type PQEq Gaussian width from gamma (Rc) and shield_lambda
  int   *is2s = nullptr;            // SLATER per-type 2s(O/M)-vs-1s(H) Slater form-factor flag (nt+1, default 0=1s)
  std::vector<SlaterJTable> slater_tabs;   // SLATER per-(ti<=tj)-type-pair table (see build_slater_tables())
  void   build_slater_tables();     // (re)build slater_tabs from is2s/gamma(=zeta)/swb; called from init() -- see
                                    // there for why an unconditional rebuild-every-init is the chosen "rebuild
                                    // if swb changes" policy (init() runs once per run-setup; swb is otherwise
                                    // const post-ctor, so this is cheap and trivially always-correct).
  double shielded_coulomb(int ti, int tj, double r);   // net shielded Coulomb kernel (cbrt, Gaussian, or Slater)
  double shielded_coulomb(int ti, int tj, double r, double &dJdr);   // the same kernel + its r-derivative (etaloc
                                  // force, `etaloc kernel match`); keep in lock-step with the energy-only form above

  // --- SHIELDING-KERNEL FORCE<->SOLVE CONSISTENCY ---
  // The pair style (forces/energy) and this fix (the solve) each select the shielding kernel INDEPENDENTLY,
  // and until nothing compared them: a deck could integrate forces from erf(αr)/r while equilibrating
  // charges against 1/∛(r³+1/γ³), silently, with plausible-looking output. That is the bug family
  // (5 Å pair cutoff vs 8 Å swb -> thermostat-off melt NVE to 12,400 K in 4.5 ps). check_shield_consistency()
  // asserts these channels at init():
  //   1 RANGE min(pair cutoff, swb) is where ONE side stops applying the correction while the other
  //             continues. Checked by MAGNITUDE, not equality: the residual qqrd2e·|J(r_trunc) − 1/r_trunc|
  //             (per unit charge pair, in eV) is what the two sides actually disagree by. Equality would be
  //             the wrong predicate — it flags every narrow-kernel deck in the project (whose residual is
  //             ~1e-4 eV, physically nil) to catch the wide-Gaussian ones (0.562 eV, 5 orders larger).
  //             cut == swb passes unconditionally: both sides truncate identically, so they cannot disagree.
  //   2 MODE cbrt/pqeq/slater must match exactly.
  //   3 LAMBDA PQEq λ must match (the pair gained a `lambda` keyword in so this is satisfiable at all).
  //   4 2S Slater per-type 2s/1s form-factor flags must match.
  //   5 SCOPE WHICH pairs each side corrects: the pair's `all` keyword (intra_only) against the solve's
  //             lr_ewald, which comes from the param-file header, not the deck. Equality, not magnitude:
  //             with lr_ewald=2 and no `all` every intermolecular pair is shielded in the charge matrix
  //             and bare in the forces at all separations, so there is no small-residual regime. Measured
  //             on in.tip4pfq_xl_slater: charges bit-identical (the pair scope never enters the solve),
  //             liquid dipole 2.4631(28) -> 2.3396(14) D over three seeds. Guarded to lr_ewald>=1.
  // No-ops when no coul/shield/intra pair exists (file-mode / legacy-gas decks) and on the plain-DSF path
  // (which never calls shielded_coulomb()). Adds only an error path => byte-identical for passing decks;
  // the 28-case regression suite is clean at the default tolerance.
  void   check_shield_consistency();
  int    shieldchk_on = 1;          // `fix_modify <id> shieldcheck off` disables (escape hatch, logs a warning)

  // check_drude_consistency() refuses a deck with `fix drude`: shells would be in the forces and absent from the solve.
  void   check_drude_consistency();
  // ionfield: the same guard class for plain FIXED-CHARGE atoms (ions) outside the solve group.
  // check_ionfield_consistency() hard-errors when fixed charged atoms sit outside the solve group and
  // ionfield_flag is not set, UNLESS the deck acknowledged the choice with `fix_modify <id> ionfield off`.
  // See the .cpp header note.
  void   check_ionfield_consistency();
  int    ionfield_ack = 0;          // set by `fix_modify <id> ionfield off` — "ion-blind solve is intended"
  int    ionfield_explicit = 0;     // the deck stated a choice either way; the fix_modify handler logged it,
                                    // so check_ionfield_consistency() stays quiet
  double shieldchk_tol = 0.02;      // channel-1 residual tolerance, eV per unit charge pair (see above).
                                    // Measured separation at this value: worst PASSING deck 0.0076 eV
                                    // (cbrt γ=1.0), nearest FAILING 0.0693 (cbrt γ=0.25), the
                                    // wide-Gaussian case 0.562 (pqeq Rc=1.856). Table in the .cpp.

  // --- iondamp: Tang-Toennies-DAMPED interionic off-diagonal ---
  // For DESIGNATED type pairs (fix_modify <id> iondamp <typeI> <typeJ> <b> [<n>]) the net kernel becomes
  // J_damp(r) = f_n(b_ij r)·J_shield(r), f_n = the TT function (samqeq_ttdamp.h). f→1 at large r (the Ewald
  // erf/reciprocal complement is untouched inside swb up to the 1−f(b·swb) residual, warned when >1e-3);
  // f→0 at contact, which quenches the mutual-field/charge-transfer coupling that drives the Zn–Cl contact
  // FQ sloshing (qZn→+4/qCl→−2) — the CT-mode curvature η_i+η_j−2 f·J stays positive.
  // Applied INSIDE shielded_coulomb() (covers compute_H lr_ewald=2/3 + the lr_nrecip taper + add_fixed_charge_field
  // + field_diag; q0field/quartic-gate/XL/ASPC inherit it through the H matrix) and in calc_Hval()
  // (legacy gas path). Pair-side consistency: pair coul/shield/intra's matching `iondamp` settings keyword
  // damps its energy/force identically (force↔solve, the slater precedent). SYMMETRIC per unordered type
  // pair (reversibility); off-diagonal-only ⇒ charge conservation/projector untouched. Guards: lr_ewald=1
  // (ion pairs are bare-1/r inter there) and plain DSF error out; kokkos fix rejects at parse (host-only,
  // device-fallback precedent). Default OFF (lr_iondamp=0) ⇒ byte-identical; b=0 pairs evaluate the exact
  // pre-existing expression trees. b is 1/Å (length⁻¹ family, NO ev_scale, same as the Slater zeta).
  int      lr_iondamp = 0;          // 0 = off (byte-identical); 1 = at least one type pair carries b>0
  double **iondamp_b = nullptr;     // per-type-pair TT exponent b_ij (1/Å); 0 ⇒ pair undamped ((nt+1)², symmetric)
  int    **iondamp_n = nullptr;     // per-type-pair TT order n (1..8; default 4 = the CL&Pol convention)

  double chi_b(int i) const;  // driving electronegativity: chi[type] (+ the frontier molecular shift under chilevels frontier)

  // --- LONG-RANGE Coulomb (Phase 1): damped-shifted-force (DSF/Wolf) in the charge solve ---
  // lr_alpha = 0 -> legacy shielded short-range compute_H (default; back-compat for all old decks)
  // lr_alpha > 0 -> H_ij = qqrd2e*(erfc(α r)/r − e_shift − r·f_shift) (== pair coul/dsf), + Wolf self-term
  //                  folded into the diagonal eta. Pair forces MUST use coul/dsf <α> <swb> for consistency.
  double lr_alpha;            // damping α (1/Å); 0 disables long-range (legacy). DSF: from param.
                              // Ewald: set = force->kspace->g_ewald in init().
  double e_shift, f_shift;    // DSF energy/force shift constants (set in init from α, swb)
  double *eta0;               // backup of param eta (idempotent self-term application across init() calls)

  // --- Route B: full Ewald long-range, RECIPROCAL IN THE MATVEC (single PD solve, no SCF/lag) ---
  // lr_ewald=1: compute_H gives plain erfc(g_ewald r)/r (real-space Ewald split); the reciprocal + Ewald
  // point-self are applied IMPLICITLY inside the matvec via the self-contained per-atom kspace
  // potential (PPPMSamqeq::compute_vector). Total operator (eta + erfc + recip + self) = full 1/r + eta
  // is positive-definite ⇒ one stable BiCGStab solve, exact (no outer-SCF, no lag, no DIIS, no reentrant
  // stock-PPPM compute). Pair MUST be lj/cut/coul/long + kspace_style pppm/samqeq. (6th param value.)
  int lr_ewald;
  // ★ lr_ewald is the EFFECTIVE
  // route; lr_ewald_hdr is the param-file header value, which never changes after the parse. A header-0 (gas route) deck run
  // with a kspace style used to solve with the TAPERED (0 -> swb) shielded H and no reciprocal while pe was the untapered
  // Ewald energy: the charges were not stationary for pe (FD 7.7e-3 eV/A, NVE 2.95e-2 eV / 375 fs on a gas-phase polysulfide-like cluster, the taper
  // ~97 % of it). lr0_ewald_remap() (fix_qeq_sam.cpp) now re-derives lr_ewald at EVERY init: header 0 + a kspace => solve
  // with the lr_ewald 3 operator (bitwise the header-3 deck), header 0 without kspace => the gas route, byte-identical.
  // Parse-time (fix_modify) refusals read lr_ewald_hdr so they do not depend on whether a run already remapped.
  int lr_ewald_hdr = 0;
  int lr0_remapped = 0;      // this init solved a header-0 deck with the lr_ewald 3 operator (kspace present)
  int lr0_remap_ss = 0;      // setup_force_solve was raised by the remap default (lowered again on un-remap)
  void lr0_ewald_remap();    // first statement of FixQEqSam::init() (the kk init calls that first)
  // ★ `run N pre no` calls neither init()
  // nor setup_pre_force() (LAMMPS run.cpp: `if (preflag || first_update == 0) {init; setup} else output->setup(0)`), so a
  // fix_modify issued between runs reached the next solve unchecked. Every FixQEqSam::modify_param call raises route_dirty;
  // route_guard() (first statement of pre_force / pre_exchange / end_of_step / initial_integrate, the per-step callbacks
  // that can solve or propagate charges) re-runs the route refusals when it is set, and refuses a kspace_style change
  // that no init saw. init() and setup_pre_force() clear it after their own refusal pass. Plain members (Kokkos-copyable).
  int route_dirty = 0;                  // a fix_modify ran since the last refusal pass
  int route_inited = 0;                 // init() ran at least once (route_kspace is meaningful)
  const void *route_kspace = nullptr;   // force->kspace as seen by the last init()
  long route_kspace_serial = 0;          // its SamqeqKspace serial (0 = none / not pppm/samqeq); catches address reuse
  void route_guard();             // fast path: two compares; error->all (rank-uniform deck state) on an illegal state
  // GAUSSIAN-SHIELDED TAPER-CUTOFF solve (PQEq-faithful). Default 0 = full Ewald (byte-identical). When 1, the
  // lr_ewald=2 Gaussian path builds H from the FULL shielded Coulomb TAPERED to 0 at swb (no erf Ewald split)
  // and SKIPS the reciprocal in qeq_matvec/add_fixed_charge_field -> a strictly short-ranged QEq operator (≤swb), like
  // native coul/pqeqgauss. Removes the long-wavelength (k=0) collective polarization mode that makes the
  // full-Ewald FQ operator near-critical. Forces are UNCHANGED (still Ewald) -> isolates the solve operator.
  // `fix_modify <id> cutoff on|off`.
  int lr_nrecip = 0;
  double taper_poly(double r);   // 7th-order Taper polynomial (Tap) -> 1 at swa, 0 at swb (for the cutoff kernel)
  // BOND-SOFTNESS ACKS2 (standard Verstraelen X-block) for water — gaps the FQ close-pair soft mode so the
  // intrinsically near-critical operator (η≈J_shield(0)) stays solvable at LOW η (target polarization), where
  // plain QEq is indefinite (λ_min≈−128). Routes pre_force to the FixACKS2Sam saddle with the BASE bcut X-block
  // (NOT the frontier gate) + Gaussian-shielded cutoff H (lr_nrecip, noise-free). Default off = byte-identical.
  // `fix_modify <id> bondsoft <kappa> <bcut>` (kappa=bond_softness scale, bcut=bond-softness cutoff Å).
  int    lr_bondsoft = 0;
  int    bs_saved = 0, bs_save_nrecip = 0, bs_save_minres = 0;   // the lr_nrecip / acks2_use_minres the first bondsoft found
  void   bs_parse_restore();       // `bondsoft off`: put them back
  void   bs_parse_legacy_save();   // `bondsoft <k> <b>`: remember them (once)
  double bcut_global = 0.0;       // single global ACKS2 bond cutoff (Å) used to fill bcut[i][j] when bondsoft
  void   setup_bondsoft_bcut();   // lazily allocate+fill bcut = bcut_global (replaces the skipped init_bondcut)
  class SamqeqKspace *eksp;   // force->kspace cross-cast to the SamqeqKspace per-atom-potential interface
                             // (pppm/samqeq CPU or pppm/samqeq/kk device — both implement it)
  double *qsave;              // scratch: save/restore atom->q while feeding probe charges to compute_vector
  double *prec;              // scratch: reciprocal per-atom potential of the probe vector (compute_vector out)
  void   add_reciprocal(double *x, double *b);  // b[i] += qqrd2e*(φ_recip,i(x) − 2g_ewald/√π·x[i])
  void   field_diag();                          // DEBUG (env SAMQEQ_FIELDDIAG): dump matvec field on tags 4/5
  // gated Ewald (lr_ewald=3): base augmented matvec, then add the reciprocal Coulomb to the s-block.
  void   sparse_matvec_acks2(sparse_matrix *, sparse_matrix *, double *, double *) override;

  // --- PLAIN-QEq long-range path (lr_ewald): SPD η+full-Coulomb solve, NO gated-X saddle ---
  // The gated ACKS2 saddle is symmetric-INDEFINITE and stagnates with dense long-range Coulomb. SPC-FQ
  // water is an insulator (no inter-molecular CT) ⇒ the band gate is unnecessary for the LR validation.
  // Plain QEq (Rick FQ): solve the SPD H = η + full 1/r Coulomb (erfc in compute_H + reciprocal in the
  // matvec) by CG (well-conditioned, diagonally dominant), then enforce PER-MOLECULE neutrality via the
  // two-solve trick: H·s = −χ, H·t = −1, q_i = s_i − (Σ_mol s / Σ_mol t)·t_i.
  // The UNCONSTRAINED H (η + full Coulomb over all atoms) is INDEFINITE — it has a charge-delocalization
  // mode (inter-molecular CT is Coulomb-favorable). So solve in the PER-MOLECULE-NEUTRAL subspace, where H
  // is PD: projected CG with à = P·H (P removes each molecule's mean), RHS = P(−χ), preconditioner P·D⁻¹.
  double *qs;                // CG solution (per-molecule neutral)
  double *qb;                // RHS (−χ, projected)
  double *q_r, *q_d, *q_p, *q_q;   // CG work vectors (N-dim)
  double *m_t, *m_w2;        // MINRES extra work vectors (matvec temp + w2 recurrence)

  // --- OpenMP threading --- the CSR matvec (qeq_matvec/coulomb_field share the
  // pattern) does out[i]+=H.val*x[j]; out[j]+=H.val*x[i] -- a race on out[j] when the ii-loop is partitioned
  // across threads (j is not co-partitioned with i). Fix: each thread accumulates into its OWN private
  // nall-length slice of mv_out_t, then a deterministic thread-ORDERED sweep (t=0..nthreads-1, fixed order --
  // NOT dependent on which physical core finishes first) folds all slices into the caller's out. Lazily
  // allocated on the first THREADED matvec call (comm->nthreads==1 never touches/allocates this -> zero extra
  // memory and byte-identical on the 24-case suite, which never issues `package omp`). Regrown whenever
  // nthreads changes or atom->nmax grows (ensure_mv_out, fix_qeq_sam_lr.cpp), mirroring how q_r/qb/etc. regrow
  // via reallocate_storage. Freed in the destructor (fix_qeq_sam.cpp).
  double *mv_out_t;          // nthreads * mv_out_cap scratch; thread t's slice = mv_out_t + t*mv_out_cap
  int     mv_out_nth;        // nthreads this buffer is currently sized for (0 = not yet allocated)
  int     mv_out_cap;        // per-thread slice length (>= atom->nmax) this buffer is currently sized for
  void    ensure_mv_out(int nth);   // lazily (re)allocate mv_out_t for nth*atom->nmax doubles

  // project_neutral's per-molecule accumulation (molsum[cmol[i]] += v[i]) is a SCATTER-reduction -- two
  // atoms of the SAME molecule landing in different threads' ii-chunks race on the same molsum[m] slot. Each
  // thread gets its own nmol_-length partial array (ps_molsum_t), then a deterministic thread-ordered sweep
  // folds the partials into molsum BEFORE the (unchanged) MPI_Allreduce. Lazily allocated/regrown on nmol_
  // or nthreads change (build_molinv rebuilds nmol_ every solve, so this is cheap: nthreads*nmol_ doubles,
  // typically nthreads*O(few hundred) = negligible vs mv_out_t).
  double *ps_molsum_t;       // nthreads * ps_molsum_cap scratch (thread t's slice = ps_molsum_t + t*ps_molsum_cap)
  int     ps_molsum_nth;     // nthreads this buffer is currently sized for (0 = not yet allocated)
  int     ps_molsum_cap;     // per-thread slice length (>= nmol_) this buffer is currently sized for
  void    ensure_ps_molsum(int nth);   // lazily (re)allocate ps_molsum_t for nth*nmol_ doubles

  // GRAIN THRESHOLD (post-build measurement): on a SMALL deck the threading is a net LOSS — np2xOMP4
  // vs np2xOMP1 on a 639-atom hydration probe measured Modify 29.9s -> 40.7s (36% SLOWER): dozens of
  // fork/join parallel regions per CG iteration x ~56 matvecs/step on ~320-atom-per-rank loops means the
  // per-region fork/join overhead exceeds the loop work. Below OMP_GRAIN iterations the threaded branch is
  // skipped and the ORIGINAL serial loop runs — the predicate only gets STRICTER than the plain nth>1 gate,
  // so the nthreads==1 byte-identity argument (suite 24/24) is unchanged. 4096 = atoms-per-rank scale at
  // which the loop-body work comfortably dominates the fork/join cost; the win-case is large cells —
  // small cells (<~4k atoms/rank) intentionally never thread.
  static constexpr int OMP_GRAIN = 4096;
  // uniform gate for EVERY threaded branch: thread only when >1 thread AND the loop is big enough.
  // n = the loop's actual trip count (nn / nall / atom->nmax / ninner / nlocal as appropriate per site).
  static bool omp_go(int nth, int n) { return nth > 1 && n >= OMP_GRAIN; }
  bool    use_minres;        // true ⇒ qeq_solve uses projected MINRES (symmetric, indefinite-safe); false
                             // (default) ⇒ CG (byte-identical). `fix_modify solver minres`. NOTE: the
                             // "close-pair indefinite operator" rationale for this path was REFUTED;
                             // see the correction note at FixQEqSam::qeq_minres.
  double  minres_qcap;       // optional MINRES truncation: stop the Krylov expansion once max|q|>this
                             // (iterative regularization ⇒ BOUNDED solution on near-singular frames). 0 = off.
  // AUTO-FALLBACK: if the (default) CG path diverges (|q|>50 even after the adaptive ridge), retry the SAME step
  // with the indefinite-safe MINRES instead of crashing. On by default; byte-identical (only fires on configs
  // that would otherwise error — CG keeps the well-conditioned cases). `fix_modify <id> solver cg nofallback`.
  int     lr_autofb = 1;
  // FREEZE-AND-RIDE-THROUGH: if the solve still over-polarizes (max|q| > lr_qfreeze) after the adaptive ridge AND
  // the MINRES auto-fallback, committing the distorted/runaway charge would INJECT ENERGY into the dynamics (a
  // documented 300 K T-spike). Instead keep the PREVIOUS step's charges in atom->q, do NOT
  // advance the ASPC history, and ride through the transient near-singular config (frozen-charge dynamics is
  // stable). Default 0 = OFF (byte-identical); enable with `fix_modify <id> rnd <qfreeze> [<maxconsec>]`
  // (rnd = "ride not die": ride through the near-critical config instead of committing a divergent solve).
  double  lr_qfreeze = 0.0;      // max|q| above which to freeze instead of commit (0 = off)
  int     freeze_max = 500;      // error out if frozen this many CONSECUTIVE steps (config genuinely stuck)
  bigint  freeze_nconsec = 0;    // running count of consecutive frozen steps (reset on any good commit)
  bool    freeze_overpolarized(double maxq);   // returns true (and freezes) if maxq > lr_qfreeze
  // CHARGE PREDICTOR (warm-start): seed the solve's deviation qs from the PREVIOUS converged charges
  // (qs_init = q − q0, already migrated with the atoms in atom->q) instead of cold-starting at 0. Cuts the
  // iteration count in BO dynamics (consecutive configs differ little). Default off ⇒ first/single-point solves
  // cold-start ⇒ byte-identical; opt-in via `fix_modify <id> solver warmstart on`. The seeded guess is
  // per-fragment-neutral (a previous projected solution), so it stays in the constraint subspace.
  int     warmstart = 0;
  bigint  q0field_step = -1;     // timestep q0field was last computed (same-step bit-identical reuse stamp)
  int     setup_resolve = 0;  // 1 only during a run-BOUNDARY setup (ntimestep>0: a 2nd+ run, restart, or
                              // NVT->NVE/heating/staged switch). Makes pre_force SKIP that re-solve and reuse the
                              // previous run's converged atom->q (preserved by init_storage) -> avoids both the
                              // "Out of range atoms" PPPM-before-kspace-setup error AND the cold-resolve
                              // over-polarization blow-up. Fresh first setup (ntimestep==0, incl. reset_timestep 0)
                              // -> setup_resolve=0 -> normal solve => byte-identical. Set in FixQEqSam::setup_pre_force.
  int     setup_skip_logged = 0;  // the skip's log line (lr.cpp pre_force): every `run 0`, once per fix otherwise
  // the fix must not spend LAMMPS' global 100-warning budget on per-step warnings (that
  // silences every later warning of the run). warn_budget emits the first `first`, then every `every`-th occurrence.
  bool   warn_budget(bigint &n, int first = 5, int every = 100) { ++n; return n <= first || (every > 0 && n % every == 0); }
  bigint nwarn_ridge = 0, nwarn_overpol = 0, nwarn_picard = 0;
  bigint nrescue_picard = 0;      // Picard chatter stalls rescued (rank-0 log budget, like nwarn_picard)
  bool   aspc_corr_call = false;  // qeq_cg is running as the ASPC capped corrector (imax = n_corr by design)
  bool   cg_quiet = false;        // qeq_cg/run_device_qcg is a SELF-CHECK solve on a synthetic RHS (kk device CG self-check):
                                  // cg_finish publishes nothing (no cg_relresid/cg_bnorm/cg_nonconv, warning, SOLVER-DIAG)
  bigint cg_nonconv = 0;          // genuine CG non-convergences (residual above tol at imax), warned 10x per run
  double cg_bnorm = 1.0;          // |b| of the last qeq_cg call (the resid/b denominator), for the ASPC committed residual
  double cg_rhs_raw = 0.0;        // |b| of the UNPROJECTED RHS of the running main solve (the zero-RHS guard's scale;
                                  //      0 = not a main-solve call => guard inert). Set/reset around the qeq_cg call only.
  bigint cg_zero_rhs = 0;         // main solves whose projected RHS was zero to round-off (CG skipped, q = q0)
  int    cg_zero_rhs_logged = 0;  // that NOTE prints at most 3x per fix instance
  bigint aspc_nabove = 0, aspc_nabove_run = 0;   // accepted ASPC steps whose corrector resid/b > tolerance (total, run)
  int    aspc_above_warned = 0;
  // position signature of the configuration the stored atom->q belongs to (recorded at post_run). A
  // run-boundary setup that SKIPS the solve compares it with the current positions and WARNS when they moved
  // (read_dump / displace_atoms / change_box between runs): the setup then reports forces on charges solved for a
  // different geometry, and under `run 0` nothing ever re-solves (frozen-snapshot frames: silently stale).
  // The warning was not enough -- a frozen-snapshot `read_dump` +
  // `run 0` loop reported the START charges as solved, and on the FIRST frame nothing fired at all (no post_run had
  // recorded a signature yet). Now: the reference is also recorded when the fix is DEFINED (the charges present then --
  // data/restart file, `set` -- are taken to belong to the positions present then), the check runs once per setup in
  // setup_pre_force (ahead of every route's own early return: nevery gate, gas path, legacy xl), and a moved geometry
  // under a setup that would SKIP the solve is an ERROR when the stale charges ARE the result (`run 0`, minimize,
  // rerun) and a loud WARNING for `run N > 0` (only the setup and the
  // first half-step are stale; step 1 re-solves). the setup-skip `allow` setting = WARNING everywhere.
  // The signature = {Sum w1 (xu + 1.7 yu + 2.3 zu), Sum w1 |xu|_1, Sum w2 |xu|^2, Sum w2 |xu|^2 scale} over the
  // UNWRAPPED coordinates (tag-hashed weights: permutation-sensitive, pbc re-wrap invariant) + natoms + the periodic
  // edge vectors of the box. Rank-0 decides and broadcasts => the verdict is rank-uniform by construction. post_run
  // re-records only after a REAL solve (qpos_solved), so kept-stale charges never become the reference.
  double  qpos_ref[4] = {0.0, 0.0, 0.0, 0.0};   // {sig1, scale1, sig2, scale2} of the configuration atom->q belongs to
  double  qpos_box[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};   // domain->h at that time (only periodic components compared)
  bigint  qpos_natoms = 0;
  int     qpos_valid = 0;
  int     qpos_origin = 0;     // 0 = recorded when the fix was defined (charges restored from the data/restart file or `set`,
                               //     not yet solved by this fix), 1 = post_run after a real solve
  int     qpos_solved = 0;     // a REAL solve happened since the last record_qpos (set in pre_force). post_run
                               // records only then, so `setup_skip allow` + `run 0` never advances the reference over
                               // charges it kept stale (a later `setup_skip error` would otherwise pass silently).
  int     qpos_nsetup = 0;     // setups since the last post_run (rerun: one per frame, no post_run in between)
  int     qpos_guard_done = 0; // kk: setup_skip_guard already ran ahead of the host-list aliasing (library-mode safety)
  int     qpos_allow_warned = 0;   // allow mode: one MOVED warning per post_run cycle (rerun: not one per frame)
  bigint  qpos_allow_quiet = 0;    // allow mode: further MOVED setups not warned in this cycle (reported at post_run)
  int     setup_skip_allow = 0;  // `fix_modify <id> setup_skip error|allow`: 0 (default) = ERROR on a moved
                                 // geometry at a solve-less run-boundary setup of `run 0` / minimize / rerun, loud
                                 // WARNING for `run N > 0`; 1 = WARN everywhere and keep the stored charges.
                                 // Deck state: not persisted in restarts.
  void    position_signature(double *sig);   // collective (MPI_Allreduce); fills sig[4] (see qpos_ref)
  void    record_qpos(int origin);           // collective: the reference := the current configuration
  void    setup_skip_guard();                // collective; ERROR (default) / WARN on a moved geometry at a skipping setup
  bool    setup_will_skip() const;           // rank-uniform: does THIS setup keep the stored atom->q without a solve?
  int     setup_stale_kind() const;          // rank-uniform: 0 run N>0 (WARN), 1 run 0, 2 minimize, 3 rerun (ERROR)
  int     setup_force_solve = 0; // run-boundary solve setting: at a run-BOUNDARY setup (setup_resolve) SOLVE the
                              // charges instead of keeping the stored atom->q -- the `reset_timestep 0` idiom without
                              // touching the step counter (cold CG from the stored q; pppm/samqeq self-heals its grid,
                              //). Ewald routes + legacy xl; on the gas path it only matters at an off-nevery step
                              // (it now bypasses the gas path's nevery gate there; at an on-step the gas
                              // path solves anyway). Default 0 => byte-identical.
                              // Deck state: not persisted in restarts.
  // a fix DEFINED at step > 0 (read_data -> read_dump/displace -> `fix qeq/sam` -> run)
  // took the positions present at its definition as the ones its charges belong to (record_qpos(0) in the ctor), so the
  // skip guard compared like with like and the skip kept the data-file charges SILENTLY (one run: pe
  // -361.57 vs -375.80 eV solved). Now the FIRST setup of a fix CREATED at step > 0 SOLVES (setup_force_solve raised for that setup,
  // late_first_solve) unless its own state was restored by read_restart (restart() / unpack_restart ran for this fix ID:
  // a genuine continuation stays warm) or the deck said setup-skip `allow` explicitly ("trust the present
  // charges", e.g. `read_dump ... q`). late_fix_first_setup() decides, collective.
  int     restart_restored = 0;  // this fix's global or per-atom restart state was unpacked (rank-local; MAX-reduced)
  int     first_setup_seen = 0;  // the fix's first setup_pre_force has been decided
  bigint  ctor_step = 0;         // update->ntimestep when the fix was CREATED (the rule applies only if > 0; a fix
                                 // created at step 0 keeps the skip-guard refusal for a later read_dump/displace + run 0)
  int     late_first_solve = 0;  // setup_force_solve raised by the rule for THIS setup (lowered at post_run or the next
                                 // setup, so a rerun solves its first frame only and later frames meet the skip guard)
  void    late_fix_first_setup();   // collective; the late-fix rule, called ahead of setup_skip_guard (host + kk)
  double *ridge_atom;       // LOCAL ridge (mode 3): per-atom Tikhonov hardness on the diagonal, nonzero
                             // only on runaway atoms (|q_i| above the onset). N-dim (local atoms).
  bool    ridge_local;       // true ⇒ matvec/Hdia use ridge_atom[i] (mode 3); false ⇒ scalar ridge_cur (modes
                             // 0/1/2 + Lanczos → byte-identical). Set only during the mode-3 solve.
  double *comm_v;            // array currently being forward/reverse-communicated (pack_flag 6, N-dim)
  double  lr_ridge;          // BASE Tikhonov diagonal hardness (eV/e², 7th hdr value, default 0). Floor for
                             // the adaptive ridge below; usually 0 so the dipole is unaffected.
  double  ridge_cur;         // ACTIVE ridge for the current solve (= lr_ridge, escalated only at near-critical
                             // configs to bound a runaway charge). It is NOT energy-free. The solve
                             // minimises W = U + 1/2 ridge_cur sum (q-q0)^2 on the constraint set while pe reports U,
                             // so F = -dU/dx|_q is the gradient of pe plus the ridge energy, not of pe (FD on a gas-phase cluster: pe alone
                             // misses by 3.7e-2 eV/A, pe plus the ridge energy closes to 1.0e-4); "force-safe"
                             // holds only BETWEEN changes of ridge_cur (dr/dx = 0 at a held r).
  double  ridge_qonset;      // SMOOTH ridge onset (e): ridge stays = lr_ridge below this max|q|. Default 4.0.
  double  ridge_gain;        // SMOOTH ridge stiffness (eV/e⁴): if >0, ridge = lr_ridge + ridge_gain·(max|q|−
                             // ridge_qonset)² (ramp, damped fixed point) ⇒ ridge & charges CONTINUOUS in
                             // config (cures the discrete-escalation bimodality). Default 0 = legacy discrete
                             // ×4 escalation (byte-identical). Set via `fix_modify <id> ridge <onset> <gain>`.
  int     ridge_mode;        // 0 = discrete ×4 escalation (default, byte-identical); 1 = smooth max|q| ramp (a);
                             // 3 = LOCAL per-atom smooth ridge: ridge_atom[i]=lr_ridge+ridge_gain·(|q_i|−
                             // ridge_qonset)² applied ONLY to runaway atoms ⇒ bounds runaway charges
                             // without globally over-hardening (preserves bulk dipole). `fix_modify ridge local <onset> <gain>`.
                             // 2 = Lanczos λ_min-driven (b): ridge = max(lr_ridge, lam_floor − λ_min) so the
                             // projected operator's smallest eigenvalue ≥ lam_floor. λ_min varies SMOOTHLY
                             // through criticality (unlike max|q|, which diverges) ⇒ ridge & charges continuous,
                             // and the matrix is PD ⇒ the projected CG converges even at indefinite configs.
  double  lam_floor;         // (b) target smallest eigenvalue of the projected operator (eV). Default 1.0.
  double  ridge_delta = 0.0;  // (b) Ritz-estimate error budget: target = lam_floor + ridge_delta, so lambda_min(A+ridge)
                              // >= lam_floor whenever the m-step estimate is within delta of the true lambda_min (an
                              // upper bound can only miss a negative mode). Default 0 => byte-identical.
  int     nlanczos;          // (b) MINIMUM Lanczos steps for the λ_min estimate. Default 24. The
                             // m-step Ritz value is an UPPER bound; m = 16 missed a -0.58 eV/e^2 mode and
                             // m = 24 reads +1.33 on a 3074-atom Li/Cu cell whose converged value is -1.18, so the
                             // recurrence now CONTINUES past nlanczos until the lowest Ritz pair is converged
                             // (lanczos_conv), capped at lanczos_mmax. The old exact-m estimate is reproduced bitwise
                             // whenever it was already converged at m (same m rows, same arithmetic).
  static constexpr int LANCZOS_HARD_CAP = 5000;   // absolute cap on nlanczos / lanczos_mmax (3 N-vectors + 2 mmax arrays)
  int     lanczos_conv;      // 1 (default) = converge: stop at the first step j >= nlanczos where the Ritz residual
                             // bound beta_j*|s_j| <= lanczos_tol AND the Ritz value moved <= lanczos_tol over the
                             // last 10 steps. 0 = legacy exact nlanczos steps (`ridge eig ... conv off`), bitwise earlier.
  double  lanczos_tol;       // convergence tolerance on λ_min, eV/e^2 (x ev_scale). Default 1e-6. Across np / atom
                             // order the converged estimate differs by at most this.
  int     lanczos_mmax;      // hard cap on the step count (default 1000; raised to nlanczos if smaller). Hitting it
                             // leaves an UNCONVERGED upper bound: warned (nwarn_lmin budget), never silent.
  int     lmin_steps = 0;    // diagnostics of the last estimate: steps taken, Ritz residual bound (-1 = not
  double  lmin_resid = -1.0; //   evaluated: legacy mode or invariant-subspace breakdown), converged flag
  int     lmin_conv = 0;
  bigint  nwarn_lmin = 0;    // warn_budget counter for "unconverged at lanczos_mmax"
  bigint  cg_runaway = 0;      // host CG solves stopped by the in-loop runaway exit (max|x| > CG_XRUN)
  int     lmin_logged = 0;   // estimate_lambda_min: first estimate + one unconverged warning are logged (item 3,
  bigint  lmin_ncalls = 0;     // estimate_lambda_min call count (diagnostic)
  // efficiency: cache the (slowly-varying) Lanczos λ_min across steps (the per-step estimate is nlanczos PPPM matvecs)
  int     ridge_every;       // (b) recompute λ_min every N steps (default 1 = every step => byte-identical)
  double  lmin_cache;        // (b) cached λ_min estimate
  bigint  lmin_step;         // (b) timestep of the last λ_min recompute (-1 = none)
                                     // the schedule predicate (rank-uniform); false on every deck that never had a ridge
  // COMPACT per-molecule projector reindexing. Raw molecule IDs can be arbitrarily sparse (e.g.
  // an ion tagged `mol 9001` on a 216-water box ⇒ raw max(mol)+1 = 9003 for ~219 actual fragments), so every
  // per-ITERATION allreduce/array that used to be raw-sized (molsum here; any per-fragment
  // sums) scaled with the MAX raw ID, not the fragment COUNT — ~40x wasted bandwidth on the hottest path in
  // the code (project_neutral, called every CG/MINRES iteration). Fix: build_molinv now compacts the ACTIVE
  // raw IDs (any in-group atom, on any rank) into a dense [0,nactive) index space, ONCE per solve (not per
  // iteration), deterministically (ascending raw-ID order ⇒ identical on every rank/np).
  int     nmol_;             // per-molecule projector slots = nactive (was raw max(mol)+1; now
                             // the compact fragment COUNT). Every reader below indexes by the compact slot,
                             // never by the raw atom->molecule[i] directly.
  // molsum is over-allocated by PN_TAIL_MAX extra slots so small serialized reductions
  // can ride the SAME MPI_Allreduce message as the per-molecule sums (project_neutral): [nmol_] an optional
  // fused dot partial; the other tail slots are spare. The reduced values in [0,nmol_) are untouched.
  static constexpr int PN_TAIL_MAX = 3;
  double *molinv, *molsum;   // per-molecule 1/count (cached) and sum scratch (for the projector P); COMPACT
                             // (length nmol_ = nactive) — index by the per-atom compact slot cmol[i] below.
  int     maxmol_;           // raw mol-ID space size (= max raw ID + 1); the length of mol2c.
  int    *mol2c;             // raw mol id -> compact index (length maxmol_), rebuilt every build_molinv;
                             // -1 = that raw ID currently has no in-group atom anywhere (compacted away).
  int    *c2mol;             // compact index -> raw mol id (length nmol_ = nactive), the inverse of
                             // mol2c — needed wherever a compact-space result must be
                             // reported by its RAW mol id (log messages: all user-facing
                             // state stays RAW, never compact).
  int    *cmol;              // per-LOCAL-atom compact index (nmax array; filled in build_molinv for
                             // ilist atoms only — project_neutral/qeq_solve never touch a
                             // ghost's cmol, so ghosts are neither filled nor read). The per-iteration
                             // replacement for atom->molecule[i] on every projector read.
                             // mol==nullptr ⇒ nmol_=1, cmol[i]=0 for every in-group atom (unchanged
                             // one-global-fragment fallback).
  // --- build_molinv cache. The compact projector state (mol2c/c2mol/nmol_/molinv/
  // molsum counts) is invariant under atom MIGRATION (it depends only on the global multiset of
  // raw mol ids of in-group atoms), so the O(max-raw-mol-ID) pass-1 Allreduce + alloc
  // (~3.6 MB/solve when a metal group carries a large molecule ID, e.g. `set group metal mol 900000`) is skipped between
  // invalidation events; only the LOCAL cmol fill is refreshed per call.
  // ★ molinv_valid is NOT rank-uniform (an earlier version of this comment claimed it was, and the
  // gate that trusted the claim deadlocked). Most clear sites ARE collective (ctor, init(), fix_modify,
  // restart()) — but deallocate_storage() also clears it, and
  // reallocate_storage() reaches deallocate_storage() from `atom->nmax > nmax`, a PER-RANK trigger:
  // whichever rank's atom arrays regrow at an exchange event drops the cache (and nulls molinv/mol2c)
  // alone. The old build_molinv gate then split — the regrown subset entered the collective rebuild while
  // the rest served the cache — a mismatched collective, permanent silent hang (np4 MD, first reneighbor-
  // with-growth). build_molinv now Allreduce(MIN)s
  // the per-rank verdict so the branch is unanimous BY CONSTRUCTION, and trips molinv_desync_note (one
  // warning) when verdicts diverged — loud and recovered instead of silent and hung. The forced rebuild on
  // a one-rank drop recomputes byte-identical values (counts are exact integer-valued FP; pass 1 is a
  // {0,1} MAX), so recovery changes nothing numeric.
  int     molinv_valid;      // 1 = cached compact projector state is current on THIS rank; 0 = rebuild.
                             // Rank-LOCAL — only the Allreduce(MIN)'d verdict in build_molinv may gate
                             // a collective; never branch a collective on this flag directly.
  bigint  molinv_natoms;     // global atom count at build time (atom insertion/deletion detector)
  int    *molinv_active;     // persistent pass-1 scratch (length molinv_active_cap), grown monotonically
  int     molinv_active_cap; // current capacity of molinv_active (>= maxmol_ after a build)
  double *qmix_w = nullptr;  // quartic_scf projected-mix scratch (nmax), by pointer (Kokkos copies the fix)
  int     qmix_w_cap = 0;
  bigint  qmix_nshift = 0;   // Picard mixes where q_old was off its fragment targets (projected mix applied)
  int     molinv_desync_note = 0;  // one-shot tripwire: set (on all ranks) the first time the cache-
  double etaloc_diag_of(int i);     // the lr solve-diagonal base at site i (screened eta_loc vs bare eta);
                                    // replaces the former inline ternary at 7 operator sites in _lr.cpp
  double eself_diag_of(int i, bool in_group);   // the HARMONIC part of that diagonal (no ridge, no quartic secant):
  int     lr_calibrated;     // measured the grid reciprocal self-term yet?
  int     lr_recip_probes = 16; // K deterministic probe pairs for the self-term calibration.
                                // DEFAULT 16 (was 0 = legacy single pair). The legacy
                                // draw wanders under NPT (census: 66/360 run dirs >2%, down to -7.6%);
                                // K=16 drifts 0.004% over the same segment. Clamped to the group size;
                                // floor >=2 atoms (the 4 was parser policy, not a limit of the
                                // probe construction); legacy fallback on a pair-window miss under the default K.
  int     lr_recip_probes_user = 0;   // 1 once `fix_modify recip_probes` was issued (log-only an explicit K with a
                                      // pair-window miss or a 1-atom group takes the lone-charge route)
  // The K the HELD scalar calibration (lr_self_meas while lr_calibrated) was measured
  // under -- K >= 0 when the configured route produced it (lr_recip_probes at that calibration), -1 = not a measured
  // route (never calibrated, a `recip_self <raw>` pin, or restored from a 1.0.x (tag -5) restart file), -2 = the legacy
  // FALLBACK under K > 0 (matches no explicit K, so an explicit re-issue re-arms and the error semantics stand).
  // `fix_modify recip_probes <K>` is a NO-OP on the calibration when K matches it (fix_qeq_sam_modify.cpp), and the restart
  // record (tag -110) carries K, so a restart deck that re-issues its K keeps the restored value. The CONFIGURED K is not persisted (deck
  // state, LAMMPS convention): a restart deck that omits the line runs on the default 16 as before. Rank-uniform.
  int     lr_calib_K = -1;
  // The route the LAST scalar calibration actually USED, as opposed to the configured
  // lr_recip_probes. Under the default K the probe route falls back to the legacy single pair on a pair-window miss
  // (sparse group: the Li+ 2-atom box, Li+ +32.6 meV) and the run-start banner used to name the CONFIGURED route.
  // Rank-uniform (set after collective decisions). Log-only state: nothing numerical reads it.
  // RS_ROUTE_SELFPROBES = K LONE-charge probes, c_k = prec[A_k | q=+1] - xi (+ the EW3DC
  // constant) = the exact per-atom grid self at the K lowest tags, averaged. Taken whenever the pair route's 2.5-spacing window
  // misses or the group has < 2 atoms (today's fallback conditions); the legacy FALLBACK no longer occurs under K > 0. The enum
  // value RS_ROUTE_FALLBACK stays for restart files written by older binaries (lr_calib_K -2) and their log strings.
  enum { RS_ROUTE_NONE = 0, RS_ROUTE_PROBES = 1, RS_ROUTE_LEGACY = 2, RS_ROUTE_FALLBACK = 3, RS_ROUTE_SELFPROBES = 4 };
  int     lr_route_used = RS_ROUTE_NONE;  // NONE = never calibrated in this process (or restored from a restart file)
  int     lr_route_nprobe = 0;            // probes averaged by the K route (K clamped to the group size)
  int     lr_route_logged = 0;            // ROUTE USED line printed in this run (reset at every run-start banner)
  int     lr_fb_why = 0;                  // pair-route miss of the last calibration: 0 none, 1 <2 group atoms, 2 window miss
  tagint  lr_fb_tag = 0;                  // window miss: the probe tag with no partner
  int     lr_fb_ngroup = 0;               // <2 atoms: group atoms found
  double  lr_fb_hmax = 0.0;               // window miss: the window's upper edge (2.5 grid spacings, Angstrom)
  // A route SWITCH at a re-calibration (pair <-> lone probes; a restored legacy-fallback
  // calibration recalibrated) is reported as a NOTE on the ROUTE USED line with the jump, instead of tripping.
  int     lr_switch_pending = 0;          // finish_recip_self recorded a switch; log_recip_route prints and clears it
  int     lr_switch_prev = RS_ROUTE_NONE; // the route switched FROM
  int     lr_switch_restored = 0;         // 1 = the previous value came from a restart file (Restart A)
  double  lr_switch_from = 0.0;           // its value (raw) and the alpha-scaled jump (%)
  double  lr_switch_pct = 0.0;
  // the Ewald image self-potential xi(Lx, Ly, Lz_ext, g) the lone probes subtract, cached per grid signature
  double  lr_xi_val = 0.0, lr_xi_prd[3] = {0.0, 0.0, 0.0}, lr_xi_gewald = 0.0, lr_xi_slab = 0.0;
  double  recip_image_xi();                   // samqeq_image_self_xi() of the current box (slab-extended z) and g_ewald
  std::string recip_route_str(int r) const;   // human-readable route name (fix_qeq_sam_lr.cpp)
  std::string recip_fallback_why() const;     // the pair-route miss condition, for the lone-route NOTE
  void    log_recip_route(bool at_run_start); // the per-run ROUTE USED line (+ the NOTE), rank 0
  std::string recip_route_str(int r, int nprobe) const;   // same, for a recorded (route, K) pair
  // The reciprocal operator a SETUP settled on -- PPPM mesh (after the re-size),
  // g_ewald, and the recip_self route -- recorded per setup so the NEXT setup of this fix (2nd+ run, rerun frame, minimize)
  // can WARN when the mesh or the route differs: an auto mesh is sized from the charges/positions present at each run
  // start, so the same configuration can land on a different operator (one FD run: 24x24x60 -> 25x24x60 flipped K=16 to the
  // legacy fallback, pe +0.079 eV at the SAME geometry). Process-local (not in the restart: a restarted run has no previous
  // setup to compare with). Rank-uniform PODs; log-only state: nothing numerical reads it.
  int     opchg_have = 0;                 // a previous setup was recorded
  int     opchg_pending = 0;              // this setup's mesh is recorded but its route is decided at a later calibration
  int     opchg_mesh[3] = {0, 0, 0};      // previous setup (or pending: this setup) mesh
  double  opchg_g = 0.0;                  // its g_ewald
  int     opchg_route = RS_ROUTE_NONE;    // its recip_self route (NONE = no scalar calibration: pinned/peratom/nrecip/unknown)
  int     opchg_nprobe = 0;               // its K (route PROBES)
  bigint  opchg_step = -1;                // its setup step
  int     opchg_cur_mesh[3] = {0, 0, 0};  // pending setup's mesh/g/step (compared when its route is known)
  double  opchg_cur_g = 0.0;
  bigint  opchg_cur_step = -1;
  void    note_setup_operator();          // end of setup_pre_force (fix_qeq_sam_lr.cpp)
  void    finish_setup_operator(int route, int nprobe);   // compare with the previous setup, WARN on a change, record
  // `fix_modify recip_self peratom` -- the EXACT per-atom grid self-coefficient from pppm/samqeq
  // (compute_self_peratom) replaces the calibrated scalar in add_reciprocal: no probes, no calibration
  // events, no drift; the sub-grid position dependence is carried per atom. Opt-in (byte-identical off).
  int     lr_self_peratom = 0;
  double *lr_self_atom = nullptr;     // per-atom c_i (raw), refreshed at every solve (positions move)
  int     lr_self_atom_nmax = 0;
  int     lr_self_atom_logged = 0;    // stats line once per run (reset in setup_pre_force)
  void    compute_self_peratom_now();  // fill lr_self_atom for this solve (+ stats line once per run)
  // lr_self_atom is indexed by LOCAL atom and does not travel with the atoms (no grow/copy/pack entry), but
  // pppm/samqeq's E_long reads it through set_operator_self on EVERY step. A step that does not solve (nevery > 1 skip,
  // legacy XL's pre_force, a solve-skipping run-boundary setup) after a reneighbor (exchange/sort reorder the locals)
  // paired c_i with the wrong atom. Stamp = neighbor->ncalls of the last fill (-1 = none this run; reset in
  // setup_pre_force, since ncalls restarts at 0 every run); have = filled at least once in this process (collective, so
  // rank-uniform). refresh_self_peratom_if_stale() refills + re-arms on those non-solve paths. Energy only (no force).
  bigint  lr_self_atom_ncalls = -1;
  int     lr_self_atom_have = 0;
  bigint  lr_self_atom_nrefresh = 0;   // non-solve refreshes (log/diagnostic only)
  void    refresh_self_peratom_if_stale();
                                // 0 = LEGACY single pair by local ilist order (decomposition- and
                                // atom-order-dependent; the defect). K>=1 selects the K lowest
                                // GLOBAL tags and averages, which is order-independent by construction.
                                // Defaults to 0 so the shipped behaviour is byte-identical until the
                                // new path is built and checked against.
  double  lr_self_sigma = 0.0;  // spread over the K probes (0 if K<2); disclosed in the calibration log
  // the FIRST calibration at the current mesh COUNTS plus a
  // running census, so a random walk of sub-2% re-calibration steps is caught against its ORIGIN, not its
  // predecessor (the cross-mesh continuity check compares against the previous value only and cannot see a drift). Reset when the counts change.
  double  lr_self_first = 0.0;                    // first calibration at this {nx,ny,nz} (raw)
  int     lr_first_nx = -1, lr_first_ny = -1, lr_first_nz = -1;
  bigint  lr_first_step = -1;                     // step of that first calibration
  double  lr_first_vol = 0.0;                     // box volume at that first calibration (drift message only)
  bigint  lr_self_step = -1;                      // step of the LAST calibration
  int     lr_ncalib = 0;                          // calibrations at this mesh
  int     lr_drift_band = 0;                      // last 0.5%-band of |rs-first|/first warned about (throttle)
  int     lr_self_pinned = 0;   // `fix_modify <id> recip_self <raw>` -- user-pinned self-term.
                                // Skips measurement entirely, so the operator is reproducible across
                                // rank counts, atom orderings and code versions. This is the path for
                                // reproducing a published run whose calibration is known.
  double  lr_self_meas;      // PPPM on-site reciprocal self-potential (raw, measured via a lone unit charge);
                             // subtracted from prec so the i=i grid self cancels -> QEq diagonal = eta (PD).
  class PPPM *lr_pppm;       // force->kspace cross-cast to PPPM (same object as eksp) — exposes the grid dims
  int     lr_nx, lr_ny, lr_nz;  // PPPM grid {nx,ny,nz}_pppm at the last calibration (-1 = never)
  double  lr_gewald;            // g_ewald at the last calibration
  double  lr_prd[3];            // box lengths at the last calibration: recip_self scales with the grid
                                // SPACING (box/counts), not just the counts -> NPT changes it at fixed counts
  tagint  lr_tagA, lr_tagB;     // STICKY probe pair: cached at the first calibration, re-measured (min-image)
                                // at every re-calibration so rs stays on one consistent measurement
  bigint  nwarn_rs_legacy = 0;  // rank-0 warn_budget(3, 100) counter for the legacy-pair configuration warning
                                // (per fix instance, NOT reset per run: `rerun` re-inits the fix at every frame). Log text only.
  int     lr_knote_done = 0;    // the K-route configuration NOTE is printed once per fix instance (rank 0). Log text only.
  // note_recip_self_quality() state. Plain ints (FixQEqSam is
  // copied per Kokkos dispatch: members stay trivially copyable). The mesh the two warnings were last armed for, a per-kind
  // "already warned at this mesh" flag, and per-kind warn_budget(4, 100) counters (per fix instance, not reset per run, so an
  // auto mesh alternating between two sizes over `rerun` frames cannot flood the log). Log text only: no numerics read them.
  int     meshwarn_nx = -1, meshwarn_ny = -1, meshwarn_nz = -1;
  int     meshwarn_dev_done = 0, meshwarn_h_done = 0;
  bigint  nwarn_mesh_dev = 0, nwarn_mesh_h = 0;
  bool   grid_changed();        // true if the PPPM grid signature differs from the last calibration -> recalibrate
  // optional FUSED dot -- when dot_out != nullptr, the local partial of the in-group dot
  // <dot_a,dot_b> (computed by qeq_dot_local, byte-identical accumulation to qeq_dot) is appended as a tail
  // slot of the molsum Allreduce and the reduced value returned in *dot_out, saving one 1-double Allreduce
  // latency. ONLY legal when dot_a/dot_b are NOT modified by this projection (the local partial is formed
  // BEFORE the reduce) -- e.g. qeq_cg's ||b|| alongside project_neutral(q_d). The per-CG-iteration dots
  // (q_d.q_q, q_r.q_p) read the PROJECTED vector and therefore CANNOT be fused byte-identically (they need
  // the reduced molsum first); they keep their own qeq_dot calls.
  void   project_neutral(double *v, double *dot_a = nullptr, double *dot_b = nullptr,
                         double *dot_out = nullptr);   // v -> v − per-molecule mean (enforce Σ_mol v = 0)
  void   calibrate_recip_self();                // grid reciprocal self-term measurement (re-run iff grid_changed)
  int    calibrate_recip_self_probes();         // deterministic K-probe route (lr_recip_probes>0). Returns the route
                                                //   it committed: RS_ROUTE_PROBES (every probe found a pair partner) or
                                                //   RS_ROUTE_SELFPROBES (a window miss / < 2 atoms -> lone probes)
  bool   measure_recip_probe(tagint tA, tagint &tB, double hmax, double &sk);
                                                // ONE co-residency-free pair measurement shared by both
                                                //   routes (A by global tag; B pinned or nearest-in-group;
                                                //   hmax>0 = pair window, <=0 = none). false = no partner.
  void   measure_recip_lone(tagint tA, double &c);  // c = prec[A | q_A=+1, all else 0] - xi (+ EW3DC const)
  void   calibrate_recip_self_lone(const std::vector<tagint> &ptag);   // mean of measure_recip_lone over ptag
  void   finish_recip_self(double rs, int nprobe, int route);  // shared guardrails + commit for every route
                                                //   (route-aware -- a switch re-origins and NOTEs)
  void   note_recip_self_quality(double rs, int nprobe, int route);  // WARN when the AUTO value is far from
                                                //   2g/sqrt(pi) or the mesh is coarse (log text only; once per mesh)
  void   build_molinv();                        // (re)build per-molecule 1/count for the projector
  void   setup_refresh_caches(bool etaloc_force_on);   // eta_scr at a run-boundary setup
                                                       // that skips the solve (fix_qeq_sam_lr.cpp)

  // --- ionfield: fixed (non-group) charges as an external field in the QEq RHS ---
  // Everything NOT in the solve group with a nonzero charge enters the QEq solve as a field on the group
  // atoms -- real-space shielded (J_shield − erf split, group→non-group pairs from the FULL list) + reciprocal
  // (compute_vector with invert_source=true = potential at the group atoms from the non-group charges).
  // Added to the RHS (NOT chi_b, which also feeds the gate).
  int     ionfield_flag;       // ionfield: 1 (default) = fixed non-group ION charges -> QEq RHS via
                               //   add_fixed_charge_field(); 0 = off. Necessary but NOT sufficient: it
                               //   supplies the ion's electrostatic field only (~56% of the QM dipole response
                               //   at contact in a dimer benchmark).
  double *fixed_field;         // per-atom field from the fixed (non-group) charges (real+recip), eV/e; sized nmax
  void   add_fixed_charge_field();   // (re)compute fixed_field[i] from the fixed non-group charges

  // ---- on-site self-energy REPORTING basis -------------------------------------------
  // The lr/base solves are variational in the SHIFTED variable qs = q - q0 (the q0 reference parabola
  // center): the model's on-site term is chi*q + 1/2 eta*qs^2, but
  // compute_scalar historically reports chi*q + 1/2 eta*q^2 (physical q). For q0 != 0 the
  // difference Sum_i eta_i*q0_i*q_i(t) (+const) RIDES ON the reported etotal. On a core-charge (q0)
  // partition (eta*q0 up to ~1265 kcal/mol/e on S) it fluctuates by tens of
  // kcal/mol and was misread as the "recip_self x dq/dr" NVE non-conservation: a gas-phase anion NVE
  // etotal band +-57 kcal/mol collapses to the FQ-control level when Sum eta*q0*q is removed
  // (corr 0.989, regression slope 1.04); an FD chemical-potential audit shows the reported-pe
  // within-fragment gradient gap == eta_i*q0_i - eta_j*q0_j to 5 decimals. `fix_modify <id>
  // eselfref qs` makes compute_scalar report 1/2 eta qs^2 instead (gradient chi + eta*qs = the
  // solve's stationarity condition), so the monitored etotal IS the conserved functional.
  // Reporting-only: no force, no
  // virial, trajectories byte-identical either way. Host+device agnostic (pure compute_scalar).
  int    eself_qs = 1;            // 0 = legacy chi q + 1/2 eta q^2 ; 1 = chi q + 1/2 eta (q-q0)^2
                                  // ★ DEFAULT 1 (the conserved functional; the basis whose gradient is the
                                  //   solve's stationarity condition). `fix_modify ID eselfref q` restores the legacy basis.
  int    eself_qs_explicit = 0;   // 1 once the deck said `eselfref qs|q` itself (init() then never overrides it)

  // ★ The ONE fragment-key accessor. The projector map (mol2c/c2mol, hence every c2mol and every
  // fragment map key) keys on atom->molecule; every site that compares an atom against a fragment map key
  // reads the key through FragKey. Pointers are fetched per call: re-fetch after any exchange/borders.
  struct FragKey {
    const tagint *mol;
    tagint operator[](int i) const { return mol[i]; }
  };
  FragKey frag_key();                         // the fragment key: atom->molecule

  // --- q0 REFERENCE-CHARGE FIELD (energy-conservation fix). The lr_ewald solve varies qs (qa = qs+q0); the
  // physical pair/PPPM forces use qa, so the energy the solve stationarizes must include the Coulomb field
  // from the FIXED q0 reference charges (cores carry q0=1.0 in the PQEq core/shell partition). Omitting it makes
  // ∂E_pe/∂qs ≠ const at the solve -> the Hellmann-Feynman force drops the [J·q0]·dq/dr term -> BO heating
  // (flexible core/shell models amplify dq/dr; q0=0 models are unaffected). The base ACKS2 path already adds this as
  // `reffield` (fix_qeq_sam.cpp); here we add the matching term to the lr RHS via q0field. has_q0ref gates it
  // (any q0≠0) so q0=0 models skip the extra matvec entirely -> byte-identical + no cost.
  double *q0field;             // per-core projected Coulomb field from the q0 reference charges, eV/e; sized nmax
  int     has_q0ref;          // 1 iff any type has q0≠0 (computed at param load); else q0field stays 0 (byte-id)
  virtual void coulomb_field(double *x, double *out, bool project = true);   // out = [P](full off-diagonal
                                // 1/r Coulomb · x); project=false ⇒ raw field (for the quartic gate).
                                // VIRTUAL so the kokkos fix can serve it from the device
                                // operator — it is the per-step q0-reference-field consumer of the CSR H.

  // --- optional block-ILUT saddle preconditioner (CENTRALIZED/replicated parallel) for the metal ---
  // Enable with `fix_modify <id> precond ilu` (default 0 = diagonal Jacobi). The gated metal saddle is
  // well-posed but ill-conditioned -> diagonal needs ~thousands of BiCGStab iters; ILUT -> ~tens. In
  // parallel every rank factors the FULL global saddle (see fix_qeq_sam_ilu.cpp); proc-stable to np=1.
  int     precond_mode;        // 0 = diagonal (default), 1 = block-ILUT saddle, 2 = molecular block-Jacobi
  /* ---- MOLECULAR BLOCK-JACOBI preconditioner (`fix_modify <id> precond mol`) ----
     A preconditioner cannot change the answer, only the iteration count, which makes this the one
     lever here that is numerically free. In a fluctuating-charge model the stiffest couplings by far
     are INTRAmolecular (bonded neighbours at ~1 Å, J ~ 10 eV against eta ~ 12-20), and diagonal
     Jacobi ignores every one of them. Each molecule's dense block (eta_i delta_ij + J_ij over its own
     atoms) is small — 3 atoms for water, tens for the anions — so a Cholesky factor per molecule is
     cheap to build (n_m^2 kernel evaluations, no neighbour list needed) and cheap to apply.
     MEASURED HEADROOM before writing it (29k, 30 steps): 3.87 matvecs/step with ASPC, 8.23 without.
     So in production, where ASPC already supplies a good predictor, the ceiling is ~0.9 matvec/step;
     the real target is the ASPC-off / near-critical / cold-start regime, which is where this solver
     has historically stalled. Off by default => byte-identical.*/
  int     precond_mol_ok = 0;  // 1 once the blocks are built for this solve
  std::vector<int>    mb_off, mb_n, mb_idx;   // per-molecule offset / size / member atom indices
  std::vector<double> mb_L;                   // packed lower-triangular Cholesky factors (n(n+1)/2 each)
  std::vector<char>   mb_ok;                  // 0 => that block fell back to Jacobi (not PD)
  void   build_mol_blocks();                  // factorize once per solve (positions fixed within it)
  void   apply_precond(double *r, double *z); // z = M^-1 r (Jacobi, or the molecular blocks)
  // GLOBAL BLOCK-CSR over atoms (2x2 blocks), replicated on every rank: row-ptr[n+1], block-col[nnz],
  // per-row diag-block slot[n], block values[4*nnz] (row-major a00,a01,a10,a11). Block-ILUT with 2x2
  // pivots is stable on the indefinite ACKS2 saddle (diagonal block [[eta,1],[1,X_diag]] is nonsingular).
  int    *ilu_rp, *ilu_ci, *ilu_dptr;
  double *ilu_lu;              // block-ILU factors (L blocks + D_i + U blocks)
  double *ilu_Dinv;            // inverted diagonal 2x2 pivots [4*n]
  int     ilu_valid = 0;       // cache: ILU factorization reused until the next reneighbor (a preconditioner
                               // only affects iteration count, not the solution, so a stale ILU between neighbor
                               // rebuilds is safe). Reset on parse/realloc/reneighbor. Single-point ⇒ 1 build ⇒ byte-id.
  int     ilu_n, ilu_nnz;      // ilu_n = N = global atom count (block rows); ilu_nnz = #blocks
  double  ilu_shift;           // Manteuffel diagonal shift; constant 0 in this release; kept for numerical identity
  double  ilu_droptol;         // ILUT relative drop tolerance for fill (default 1e-3; smaller = more fill)
  double *ilu_Y0, *ilu_Y1, *ilu_scr, *ilu_w;   // A^{-1} C columns + rhs/solve scratch (global block vec, 2*N)
  double  ilu_Sinv[4];         // 2x2 constraint Schur inverse
  // CENTRALIZED / REPLICATED parallel: every rank assembles + factors the FULL global
  // saddle (gather H/X couplings by global tag) and applies it to the globally-gathered residual.
  // Block-Jacobi Schwarz (with or without a per-proc-constant coarse correction) broke down on the
  // near-singular metal; the replicated solve is decomposition-independent -> proc-stable to np=1.
  void precond_apply(double *in, double *out) override;   // dispatch diagonal vs centralized ILU (fix_qeq_sam_ilu.cpp)
  void ilu_build();            // assemble+factor the GLOBAL block-ILUT (replicated on every rank)
  void ilu_solveM2(const double *rhs, double *sol);       // serial block-ILUT solve (global, 2*ilu_n)
  int  ilu_find(int i, int col);
  void ilu_free();

  // --- Extended-Lagrangian charge dynamics (true NVE: charges are dynamic DOF, never re-minimized) ---
  // fix_modify ID xl <q_mass> <q_tdamp> enables it. Velocity-Verlet propagate q with the electronegativity
  // force μ_i=χ_i+Σ_j J_ij q_j (per-molecule-projected so Σ_mol q is conserved); a weak friction (q_tdamp)
  // keeps the charge DOF cold/adiabatic. Avoids the per-step BO minimization that crashes near criticality.
  int     lr_xl;             // 1 = extended-Lagrangian charge dynamics
  double  q_mass, q_tdamp;   // fictitious charge mass (eV·ps²/e²) and charge-friction damping time (ps)
  double *qdot, *qddot;      // per-atom charge velocity / acceleration
  int     qdot_nalloc = 0;   // slots of qdot/qddot already zeroed by grow_arrays
  double *pchi;              // cached P(χ) (per-molecule-projected electronegativity offset)
  int     xl_started;        // qdot/qddot initialized?
  // XL SPIKE-GUARD: a soft one-sided restoring "force" on charges whose |q| exceeds xl_qspike, added to
  // qddot (and PROJECTED per-molecule so it can't leak charge between molecules). Bounds the rare
  // near-critical XL charge spikes that otherwise run away -> "Out of range atoms - cannot compute PPPM"
  // crash at ~50-60k steps. With xl_qspike above the physical |q| range it NEVER fires in normal dynamics
  // (byte-identical), so it does not over-harden the dipole/density the way a global base ridge does.
  double  xl_qspike;         // |q| threshold (e) above which the guard engages; <=0 disables. Default 2.0.
  double  xl_kspike;         // guard stiffness (eV/e²): restoring force = xl_kspike·(|q|−xl_qspike). Default 10.
  // FD-BALANCED Langevin charge thermostat: the pure friction
  // qdot*=exp(-dt/q_tdamp) is a one-sided drag with NO fluctuation-dissipation balance -> drains energy
  // (the NVE freeze) and can't reach the BO charge distribution (the +4.3% over-pol floor). Adding the FDT
  // noise qdot = c1*qdot + c2*gauss (c2=sqrt((1-c1^2) kB T_q / q_mass), projected per-molecule) restores
  // FD balance -> zero net drain + charges sampled at T_q. xl_Tq=0 -> c2=0 -> pure friction (byte-identical).
  double  xl_Tq;             // Langevin charge-thermostat target temperature (K); 0 = pure friction (default, byte-id)
  class RanMars *xl_random;  // FDT noise RNG for the Langevin charge thermostat (allocated iff xl_Tq>0)
  // MASS-WEIGHTED (per-type) charge mass — the Car-Parrinello cure for a WIDE eta spectrum.
  // A single scalar q_mass gives each type a fictitious charge
  // frequency ω_i=√(eta_i/q_mass); when the spread of eta across types is large (alkane: C eta 3.8 vs H 29,
  // ratio ~8), the SOFT types (C) drop into resonance with the nuclear band (C-H stretch) → non-adiabatic
  // pumping → localized over-polarization on the ion's first shell → corrupted transport D. Setting the mass
  // ∝ stiffness, m_i = m0·eta[type_i], makes EVERY mode oscillate at one frequency ω0=√(1/m0), chosen above
  // the nuclear band. When xl_masswt: the fix_modify `xl <q_mass>` value is reinterpreted as m0 and the
  // effective per-atom mass is q_mass·eta[type]. Default OFF → scalar q_mass → byte-identical.
  int     xl_masswt;         // 1 = per-type mass-weighted charge mass (m_i = q_mass·eta[type_i]); 0 = scalar (default)
  void   xl_chargeforce();   // qddot = −(P(χ) + qeq_matvec(q))/q_mass (per-molecule-neutral) + spike-guard
  int    setmask() override;
  void   initial_integrate(int) override;
  void   final_integrate() override;
  enum { PRELUDE_STORAGE = 1, PRELUDE_OPERATOR = 2 };
  void   lr_solve_prelude(int part);   // pre_force's Route-B setup (storage, operator)
  void   qeq_matvec(double *x, double *out);    // out = P(η·x + erfc-Coulomb·x + reciprocal·x)
  void   csr_matvec_add(double *x, double *out);   // out[i]+=H.val*x[j]; out[j]+=H.val*x[i]
                                                    // over ii in nn -- shared by qeq_matvec/coulomb_field
  double qeq_dot(double *a, double *b);         // MPI-reduced in-group dot over local atoms
  double qeq_dot_local(double *a, double *b);   // the LOCAL partial of qeq_dot (no MPI) -- shared by
                                                // qeq_dot and project_neutral's fused-dot tail slot so the
                                                // accumulation is byte-identical on both paths
  virtual int qeq_cg(double *b, double *x);     // projected Jacobi-preconditioned CG (PD on the subspace);
                                                // virtual so qeq/sam/kk routes the lr_ewald=2 corrector to the device CG
  // the projected solve operator A~ = P(eta + ridge + H + reciprocal) as the ENGAGED solver applies it.
  // Default = the host qeq_matvec. The Kokkos fix overrides it with the device matvec whenever the host H is not being
  // built (host_H_needed() false), so the H consumers OUTSIDE qeq_cg -- estimate_lambda_min (ridge eig) and the ASPC-DIAG
  // committed residual -- never multiply a stale host CSR under an engaged device solve. Host decks: the
  // default calls the very function the call sites called before, byte-identical.
  virtual void lanczos_matvec(double *x, double *out) { qeq_matvec(x, out); }
  // the CG epilogue shared by the host qeq_cg and the device run_device_qcg -- publishes
  // cg_relresid/cg_bnorm (the ASPC accept gate and the committed-residual report read them), the budgeted
  // non-convergence warning + cg_nonconv, and the periodic SOLVER-DIAG line. The host statements moved here verbatim
  // (same expressions, same order) so the host-printed lines stay byte-identical; bnorm_raw = |b| as passed.
  // a no-op under cg_quiet (the kk device-CG self-check's two solves).
  void   cg_finish(int it, double signew, double bnorm, double bnorm_raw, double bref_this, double tol_eff);
  // The projected-CG RUNAWAY exit, shared by the host qeq_cg and the device run_device_qcg.
  // Every CG_XRUN_EVERY iterations both take max|x| over the group (non-finite = 1e30) and stop once it exceeds CG_XRUN
  // (250x the caller's QGUARD of 4 e); the caller's QGUARD then discards/escalates as before. cg_runaway_report counts
  // into cg_runaway and prints the budgeted WARNING (silent under cg_quiet).
  static constexpr double CG_XRUN = 1.0e3;
  static constexpr int    CG_XRUN_EVERY = 25;
  void   cg_runaway_report(double xm, int it, double relres);
  int    qeq_minres(double *b, double *x, double bref = -1.0);   // projected MINRES (symmetric INDEFINITE-
                                                // safe). bref>0 = external reference norm for the relative
                                                // stopping criterion (the FULL-BO RHS norm when solving the
                                                // seeded DELTA system, so warm and cold solves stop at the SAME
                                                // absolute residual); bref<=0 = ||b|| (byte-identical default)
  void   qeq_solve_minres();                    // the MINRES solve path (primary when use_minres, or CG fallback)
  double estimate_lambda_min(int m);            // (b) Lanczos estimate of the projected operator's λ_min
  double eig_shift_preset(double lmin, double rbase);   // the `ridge eig` preset max(rbase, floor+delta-lmin)
  double tridiag_lambda_min(const double *d, const double *e, int n);  // smallest eig of a symmetric tridiagonal
  void   qeq_solve();                           // build P(−χ), projected CG -> atom->q (per-molecule neutral)
  void pre_force(int) override;   // Ewald: plain-QEq SPD CG solve (reciprocal in matvec); else base
  // The fix-owned position forces (etaloc,
  // ...) are SCHEDULED by pre_force and applied HERE, after pair->compute -- otherwise the pair's
  // virial_fdotr_compute double-counts them under `newton on` (wrong `press`/NPT; energies and forces unaffected).
  void post_force(int) override;
  void setup(int) override;
  void min_setup(int) override;
  void min_post_force(int) override;
  void post_force_respa(int, int, int) override;
  int  etaloc_pending = 0;
  bool etaloc_refresh_pending = false;   // the setup path refreshes the gradient cache (lists were rebuilt)
  // ---- The
  // gated saddle's u-block energy and its position force. The committed solve on the ACKS2-saddle routes (lr_ewald 0
  // and 3, not bondsoft) is the stationary point of L(q,u) = E_qeq(q) + u.(q - q0) + 1/2 u^T X_eff u with
  // X_eff = -L(W) - (xreg+ridge) I, W_ij(r) from calc_w. At the saddle u = -g (g = dE_qeq/dq) and the value is
  //     L* = pe + E_X, E_X = -1/2 u^T X_eff u = 1/2 sum_{i<j} W_ij (u_i-u_j)^2 + 1/2 (xreg+ridge) sum_i u_i^2 >= 0,
  // so Hellmann-Feynman at the saddle gives dL*/dx = dpe/dx|_q + 1/2 u^T (dX_eff/dx) u = dpe/dx|_q - dE_X/dx|_u, i.e.
  //     F = F_pair + dE_X/dx|_u (PLUS: the u-block has negative curvature; the opposite sign misses by 4.5 eV on a
  // fragment-pull test). Neither existed before: the pull balance dE - W was +2.38 eV over 6 A with the gate's
  // Gaussian bond term carrying it. The fix vector has size_vector = 4: f_ID[1] Picard iterations, f_ID[2] max|dq|,
  // f_ID[3] cap hits, f_ID[4] = E_X (compute_vector, fix_qeq_sam_modify.cpp). E_X is reported outside pe by
  // design.
  // An earlier version applied dW/dr at FIXED eta_loc / Huckel amplitudes (every calc_w branch) and only WARNED about the eta_loc(R)
  // chain term of the inter-fragment gate factor. Now (below) that chain term is applied too, through the
  // etaloc gradient cache; `gatechain off` restores the fixed-eta_loc force. Off (`gateforce off`) or on any other route =>
  // byte-identical.
  int    gate_force = 1;            // fix_modify <id> gateforce on|off (default on; off = earlier dynamics, E_X still reported)
  int    gate_pending = 0;          // scheduled by pre_force on the saddle routes (gate_route), consumed by post_force (zeroed with the others)
  double gate_ex = 0.0;             // E_X of the last post_force (allreduced; rank-uniform); f_ID[4]
  // ---- Fold E_X into the minimizer's energy: min_setup/min_post_force run post_force, so
  // under `minimize` the forces carry +dE_X/dx|_u while Min::energy_force read pe only (min.cpp:595, thermo_pe) -- a line-search
  // inconsistency on every gated deck. gate_ex_min = the E_X whose gradient THIS force evaluation applied: zeroed at the start
  // of every min_setup/min_post_force (host and kk wrappers, ahead of their early-outs), set from gate_ex by add_gate_forces
  // only when gate_force applied the force. compute_scalar adds it while update->whichflag == 2 and nowhere else, so the
  // minimizer's energy is pe + E_X exactly when its forces are -d(pe + E_X)/dx; MD / run 0 / rerun never read it (bitwise).
  double gate_ex_min = 0.0;
  double *gate_u = nullptr; int gate_u_nmax = 0;   // per-atom u: local from s_hist_X[i][0] (migrates; == s[NN+i] of the last
                                    // calculate_Q), ghosts by forward comm (pack_flag 6) -- valid on nevery/setup skip steps too
  int    gate_warn_chain = 0;       // once-per-run: the chain-term message printed (INFO when applied, WARNING under `gatechain off`)
  bigint gate_nchain = 0;           // last post_force's global count of inter-fragment gated pairs with d > 0 (diagnostic)
  // ---- The eta_loc(R) CHAIN TERM of the
  // inter-fragment gate force. For an inter pair W_ij = Omega(r) g(d_ij), d_ij = cross_gap(eta_loc_i, eta_loc_j), and eta_loc is
  // a cluster Schur complement of the positions, so dW_ij/dR has a second term Omega g'(d) [1/2 d eta_loc_i/dR + 1/2 d eta_loc_j/dR]
  // previously omitted (measured on a two-fragment probe: FD residual 2.70 eV/A, NVE drift -0.52 eV / 100 fs, press
  // 342 bar off -dE/dV). Per site s the GATE SUSCEPTIBILITY Lambda_s = dE_X/d eta_loc_s = -1/2 sum_j (u_s-u_j)^2 W_sj d_sj/(d_sj^2
  // + gamma^2) (atomic gate, dd/d eta = 1/2 where d > 0) is accumulated in the pair walk (ghost shares reverse-comm'd with pack_flag 6),
  // and the force F_k += sum_s Lambda_s d eta_loc_s/dR_k is the contraction with the gradient cache (etaloc_gbuf), which
  // compute_local_levels now also builds on gate-only decks (want_grad = (lr_etaloc && etaloc_force) || gate_chain_want()).
  // Same sign as the pair
  // force (+dE_X/dR|_u), same f_scr buffer => one fdotr virial. Values (charges, pe, E_X) at a fixed geometry do not move:
  // the gradient block adds no operation to the levels pass's value path. `etacache yes` is REFUSED with the chain on (a frozen
  // cache is the etacache heat sink); `r_loc > cutneighmax` is an ERROR with the chain on (truncated clusters jump with the list).
  int    gate_chain = 1;            // fix_modify <id> gatechain on|off (default on; off = the force at fixed eta_loc + the WARNING)
  double *gate_lam = nullptr; int gate_lam_nmax = 0;   // Lambda_s per atom (local+ghost); fix-owned, re-created on demand like gate_u
  bigint gate_nchain_sites = 0;     // last post_force's global count of local sites with Lambda != 0 (diagnostic; INFO line)
  bool   gate_chain_want() const { return gate_route() && gate_force && gate_chain; }   // the gradient cache is built for the gate
  bool   etaloc_cache_fresh(bool force_refresh) const;   // the cache belongs to this step's positions and this list build
  double cross_gap(int i, int j, double &ddi, double &ddj) const;   // cross_gap + dd/d eta_loc_i, dd/d eta_loc_j (0 or 1/2;
                                    // frontier: 0 for a width clamped at ELOC_MIN); the 2-arg form is a wrapper of this one
  double calc_dw(int i, int j, double r, double &w, double &dgap, double &ddi, double &ddj) const;
                                    // dW_ij/dr (+ W, + cross_gap or -1 intra, + the two dd/d eta_loc of the 4-arg cross_gap)
  void   add_gate_forces();         // post_force: E_X always; if gate_force, F_k += dE_X/dx_k|_u (pair term + chain term)
                                    // via f_scr + reverse comm (pack_flag 16) + fdotr virial
  bool   gate_route() const { return !lr_bondsoft && (lr_ewald == 0 || lr_ewald == 3); }   // the ACKS2-saddle routes with a gated X
  void setup_pre_force(int) override;   // warm-start the run-boundary re-solve (ntimestep>0) -> no blow-up

  void pertype_parameters(char *) override;
  int  modify_param(int, char **) override;   // fix_modify keywords (fix_qeq_sam_modify.cpp)
  // a FULL neighbor list (id 1) used ONLY by compute_local_levels so each atom's r_loc
  // cluster is COMPLETE + decomposition-independent (the base half list, id 0, is incomplete per
  // atom -> proc-unstable eta_loc). init_list routes both; the charge solve still uses the half list.
  class NeighList *list_full;
  int rloc_warned = 0;        // emit the "r_loc > neighbor cutoff" truncation warning only once
  void init_list(int, class NeighList *) override;
  void allocate_storage() override;       // + eta_loc
  void deallocate_storage() override;
  void init_storage() override;       // loop ilist over nn (local), not NN — file-mode ghost-safe
  void init_matvec() override;
  // the lr_ewald=3 branch of pre_force. One pass by default (byte-identical); under
  // lr_quartic a damped Picard that makes the on-site ANHARMONIC diagonal self-consistent with the
  // charge, which compute_gated_onsite() builds from the LAGGED atom->q and nothing on this path
  // iterated -- so on a single-point solve the wall was evaluated at q~0 and was identically zero.
  void gated_saddle_solve(int vflag);
  void calculate_Q() override;
  int  saddle_fallback(double *b, double *x) override;   // one ILU retry of a grossly unconverged saddle (fix_qeq_sam_ilu.cpp)
  // GATE-GUARD (the dense-liquid divergence mode of the gated route): diagnostics only, never
  // touches numerics. init: per-type-pair gate-resonance table; step 0: charged single-atom-fragment census
  // (chi/eta inert under lr_ewald<=2, live under the gate); printing steps: resonant inter-fragment edge count.
  void gateguard_init_table();       // fix_qeq_sam_levels.cpp
  void gateguard_census();           // fix_qeq_sam_levels.cpp (called after gated_saddle_solve)
  double gate_pair_gap(int ti, int tj) const;   // bare (unscreened) cross_gap between two TYPES, current gate mode

  // gating kernel (shadows ACKS2 compute_X; called from our init_matvec)
  void compute_H() override;   // off-diagonals: legacy shielded (lr_alpha=0) or DSF (lr_alpha>0)
  void compute_X();
  void compute_local_levels();              // fill eta_loc (per-atom local Schur hardness) + fwd comm
  void compute_huckel_amps();               // step 2: per-fragment Hückel frontier amplitudes -> c_homo/c_lumo
  double calc_w(int i, int j, double r);
  // route-0 gate NOTE (1.1.0): count inter-fragment X pairs on the first compute_X of a run; print once
  int    r0note_want = 0, r0note_arm = 0, r0note_done = 0;
  bigint r0note_n = 0;
  void   r0note_count(int i, int j);
  void   route0_gate_note();
  double gate(double delta) const;          // Lorentzian γ/(Δ²+γ²)
  double cross_gap(int i, int j) const;     // ½(η_loc,i+η_loc,j) − |Δχ|, min-clamped; frontier mode
                                            // uses molecular eHOMO/eLUMO ⇒ Mulliken CT energy IP_D−EA_A

  // small self-contained symmetric eigensolver (cyclic Jacobi) for the local clusters
  static void jacobi_sym(int n, double *a, double *w, double *v);

  // comm overrides: pack_flag==5 carries eta_loc; pack_flag==6 carries the N-dim comm_v (plain-QEq CG);
  // pack_flag==20 (reverse only) carries comm_v plus one more (2 doubles);
  // all other flags delegate to FixACKS2Sam.
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;

  // qdot/qddot are PERSISTENT per-atom XL state -> they must MIGRATE with atoms on reneighbor.
  // Extend the base per-atom GROW-callback machinery (s_hist/t_hist) to carry qdot,qddot too; without
  // this they stay at stale local indices after atom exchange -> per-molecule neutrality leaks -> blow-up.
  void grow_arrays(int) override;
  void copy_arrays(int, int, int) override;
  int  pack_exchange(int, double *) override;
  int  unpack_exchange(int, double *) override;

  // On EVERY deck the first charge solve of a
  // run takes ONE Lanczos lambda_min of the bare constrained operator (estimate_lambda_min on private scratch, its state and
  // the `ridge eig` settings restored, its output muted) and WARNS when it is negative (the solve is a saddle). Routes whose
  // solved operator is not qeq_matvec log one line instead. `fix_modify ID indefcheck on|off [maxsteps N] [every N]`
  // (default on, 1000, 10000). Diagnostic only: no charge, energy or force changes.
  static constexpr int INDEF_MAXSTEPS_DEF = 1000;   // Lanczos step cap of the check (the `ridge eig` mmax default)
  static constexpr bigint INDEF_EVERY_DEF = 10000;  // a run starting < this many steps after the last check skips it
  int    indefcheck_on = 1;           // `fix_modify ID indefcheck on|off`
  int    indef_maxsteps = INDEF_MAXSTEPS_DEF;
  bigint indef_every = INDEF_EVERY_DEF;
  bigint indef_last_step = -1;        // update->ntimestep of the last check (or route note); -1 = never
  int    indef_done = 0;              // the check ran (or was skipped) in this run; reset in init()
  int    lmin_quiet = 0;              // 1 while the indefiniteness check calls estimate_lambda_min: its log lines/warnings are muted
  bool   indef_due();                 // the hold test (sets indef_done; true = run the check / the route note now)
  void   indef_check();               // the check (fix_qeq_sam_lr.cpp, end of file)
  void   indef_route_note(const char *route);   // one log line where the estimator does not apply
  int    indefcheck_modify_param(int narg, char **arg);   // `indefcheck on|off [maxsteps N] [every N]` (fix_qeq_sam_modify.cpp, end)
};

}    // namespace LAMMPS_NS
#endif
#endif

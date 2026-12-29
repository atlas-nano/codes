// clang-format off
/* ----------------------------------------------------------------------
   samQEq — band-aligned charge equilibration.
   Inherits FixACKS2Sam (self-contained ACKS2 base in SAMQEQ; no REAXFF pkg):
   reuses the augmented (Δ,u) BiCGStab solver, sparse_matvec_acks2, all MPI comm,
   shielded-Coulomb compute_H, storage and vector ops UNCHANGED. Only the
   response-matrix gating, the reference-charge field, and q=q0+Δ differ.

   This translation unit holds the CORE methods: ctor/dtor, init, allocate,
   pertype_parameters, the gating kernel (compute_H/compute_X/gate/cross_gap/
   calc_w), init_storage/init_matvec/calculate_Q, and the comm/exchange callbacks.
   The rest of FixQEqSam is split across sibling TUs (same class):
     fix_qeq_sam_lr.cpp long-range Ewald projected-CG (pre_force, qeq_*)
     fix_qeq_sam_xl.cpp extended-Lagrangian dynamics (setmask, integrate)
     fix_qeq_sam_levels.cpp local frontier levels + Jacobi eigensolver
     fix_qeq_sam_modify.cpp fix_modify keywords, the fix vector + on-site self-energy (compute_scalar)
-------------------------------------------------------------------------*/

#include "fix_qeq_sam.h"

#include "atom.h"
#include "molecule.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "pair.h"
#include "group.h"
#include "memory.h"
#include "modify.h"   // check_drude_consistency() scans modify->fix for a `fix drude`
#include "neighbor.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "text_file_reader.h"
#include "tokenizer.h"
#include "input.h"       // Input::command names a `rerun` (baseline survives its per-frame init)
#include "update.h"
#include "kspace.h"
#include "pair_hybrid.h"              // channel 6: PairHybrid::check_ijtype (sub-style assignment)
#include "pair_coul_shield_intra.h"   // iondamp fix<->pair consistency cross-check (init())
#include "pppm_samqeq.h"   // self-contained per-atom kspace potential (compute_vector); no ELECTRODE pkg
#include "random_mars.h"   // RNG
#include "math_const.h"

#include <algorithm>  // std::sort (KMAX overflow ranking)
#include <cmath>
#include <cstring>
#include <exception>
#include <array>
#include <map>       // per-fragment sums keyed by flood label
#include <vector>
#include <set>            // tree-edge set
#include <unordered_map>  // Kruskal union-find keyed by tag
#include <functional>

using namespace LAMMPS_NS;
using namespace FixConst;      // INITIAL_INTEGRATE / FINAL_INTEGRATE / PRE_FORCE masks
using MathConst::MY_PIS;       // sqrt(pi), for the DSF self/shift terms

/* ----------------------------------------------------------------------
   The ACKS2-saddle route label and
   the route refusals, shared by FixQEqSam::init(), FixQEqSam::setup_pre_force() and the solve-entry guard
   route_guard(): `run N pre no` skips init() AND setup_pre_force() (LAMMPS run.cpp:169-172), so only the guard sees a
   fix_modify issued before such a run (setup_pre_force is not reached). File-static so that fix_qeq_sam.h stays untouched.
   Pure functions of deck state (rank-uniform): error->all is collective-safe.
-------------------------------------------------------------------------*/
static std::string route_label(int bondsoft, int remapped, int lr_ewald, double lr_alpha)
{
  if (bondsoft) return lr_ewald == 0 ? "bondsoft on the gas route" : fmt::format("bondsoft, lr_ewald {}", lr_ewald);
  if (remapped) return "gated Ewald: header lr_ewald 0 remapped under kspace";
  if (lr_ewald == 3) return "gated Ewald: lr_ewald 3";
  if (lr_alpha > 0.0) return "DSF: param header lr_alpha > 0, lr_ewald 0";
  return "gas: param header lr_ewald 0, no kspace";
}
static void xl_route_refusals(Error *error, const char *id, int lr_ewald, int lr_bondsoft, int lr_xl);
static void route_refusals(Error *error, const char *id, int lr_ewald,
                                int lr_bondsoft, int lr0_remapped, double lr_alpha)
{
  // header lr_ewald 1 + bondsoft. compute_H's lr_ewald 1 branch (Ewald-split real part, intra shielded / inter bare,
  // no taper) runs on the bondsoft saddle, which never adds the reciprocal (bondsoft sets lr_nrecip): the operator is neither
  // the pe's Ewald one nor the tapered shielded one the bondsoft field (add_fixed_charge_field, realonly) would use. No known
  // deck uses it (bondsoft decks use header 0 or 2); refuse rather than solve it.
  if (lr_bondsoft && lr_ewald == 1)
    error->all(FLERR, "samqeq: fix_modify {} bondsoft with param header lr_ewald 1: the bondsoft saddle runs without the "
                      "reciprocal, so the lr_ewald 1 real-space split (intra shielded, inter bare erfc) is truncated and matches "
                      "neither the pair's Ewald energy nor the tapered shielded fixed-charge field. Use header lr_ewald 2 (or 0, "
                      "the gas route) with bondsoft", id);
  // header lr_ewald 3 + bondsoft. FixQEqSam::pre_force takes the lr_ewald 3 branch (gated_saddle_solve) BEFORE the
  // bondsoft branch, so setup_bondsoft_bcut() never runs and FixACKS2Sam::compute_X dereferences bcut == nullptr (SIGSEGV at
  // the first solve, np 1 included). The combination is not a tested route either: with bondsoft's lr_nrecip the operator
  // would be the lr_ewald 2 bondsoft one, driven through the gated-saddle Picard loop and its gate bookkeeping. Refuse.
  if (lr_bondsoft && lr_ewald == 3)
    error->all(FLERR, "samqeq: fix_modify {} bondsoft with param header lr_ewald 3 (the gated Ewald saddle): bondsoft "
                      "replaces the gated X block with the bcut bond-softness block and is not implemented on this route. "
                      "Use header lr_ewald 2 (kspace_style pppm/samqeq) or 0 (the gas route, no kspace) with bondsoft, or "
                      "drop bondsoft to run the gated saddle", id);
}

/* ----------------------------------------------------------------------
   the solve-entry guard. `run N pre no` (and the later chunks of `run N every M "..."` with pre no) skip init()
   AND setup_pre_force() (LAMMPS run.cpp:169-172), so the refusals above never saw a fix_modify issued between runs (post-build
   without the guard `run 5 pre no` ran with the refused combination active and ignored). Called first in
   every per-step callback that can solve or propagate charges: pre_force and initial_integrate (XL). The kk fix
   reaches the same lines: its wrappers forward to these FixQEqSam methods, and its modify_param forwards to
   FixQEqSam::modify_param, which raises the flag.
   Deferred, not at fix_modify time: the predicate reads the COMBINED state, and a legal final state can pass through an
   illegal intermediate one (a refused combination that is undone by a later command), which a parse-time refusal
   would reject although init() accepts the final deck.
   kspace: `kspace_style` IS accepted between runs (input.cpp Input::kspace_style -> force->create_kspace deletes the old
   object), and under `pre no` nothing re-derives the route (lr0_ewald_remap, lr_alpha = g_ewald) or re-points eksp at the new
   object. Refused here: a changed force->kspace pointer OR a changed SamqeqKspace serial since the last init.
   Create_kspace deletes the old object and then allocates the new one, so a same-style re-issue gets the freed address back
   (measured: ctor/dtor/ctor at one address) and the pointer compare alone passed it; eksp/lr_pppm then
   drove the NEW, never-initialised pppm/samqeq: lr_solve_prelude -> calibrate_recip_self -> compute_vector -> start_compute ->
   PPPM::setup writes fkx == nullptr (allocate() runs only in PPPM::init) => SIGSEGV rc 139. The serial is stamped per
   object at construction (samqeq_kspace.h), so every re-issue of pppm/samqeq[/kk] is caught. A non-samqeq kspace (serial 0)
   keeps the pointer test only; the solve never reads one (eksp is a SamqeqKspace cast), and stock LAMMPS cannot run an
   uninitialised kspace under `pre no` either (stock pppm control: "Out of range atoms - cannot compute PPPM").
   Never initialised: a fix created or re-issued after a run and then driven by `run N pre no` reaches its
   callbacks with no init() at all (no route, no storage); refused. No legal path reaches a callback before init().
   Fast path on every legal deck: two compares, no state written => numerics untouched. Errors are error->all: every input
   rank executes the same fix_modify / kspace_style, so the flag and the pointer test are rank-uniform.
-------------------------------------------------------------------------*/
void FixQEqSam::route_guard()
{
  if (!route_inited)
    error->all(FLERR, "samqeq: fix {} reached a run callback without ever being initialised (it was created or "
                      "re-issued after a run, and the run used `pre no`, which skips init). Use `run ... pre yes`", id);
  const SamqeqKspace *cur_kspace = force->kspace ? dynamic_cast<const SamqeqKspace *>(force->kspace) : nullptr;
  const bool same_kspace = static_cast<const void *>(force->kspace) == route_kspace &&
                         (cur_kspace ? cur_kspace->samqeq_kspace_serial() : 0L) == route_kspace_serial;
  if (!route_dirty && same_kspace) return;
  if (!same_kspace)
    error->all(FLERR, "samqeq: kspace_style changed since fix {} was last initialised, and this run skipped init "
                      "(`run ... pre no`): the solve route (header lr_ewald 0 remap, lr_alpha = g_ewald, the reciprocal "
                      "pointer) would still be the old kspace's. Use `run ... pre yes` after changing kspace_style", id);
  route_refusals(error, id, lr_ewald, lr_bondsoft, lr0_remapped, lr_alpha); xl_route_refusals(error, id, lr_ewald, lr_bondsoft, lr_xl);
  route_dirty = 0;
}

/* ----------------------------------------------------------------------*/

FixQEqSam::FixQEqSam(LAMMPS *lmp, int narg, char **arg) : FixACKS2Sam(lmp, narg, arg)
{
  // Command mirrors acks2/reaxff: fix ID grp samqeq Nevery cutlo cuthi tol paramfile
  // (γ_align and κ_bond are read from the parameter-file header, not the command line,
  //  so the fix command is interchangeable with acks2/qeq.)
  q0 = ehomo = elumo = nullptr; chi_molshift = nullptr;
  eta_loc = nullptr;
  c_homo = c_lumo = nullptr;   // step 2 orbital gate (allocated only used when gate_overlap==2)
  eta0 = nullptr; lr_alpha = 0.0; e_shift = f_shift = 0.0;   // long-range off by default (legacy shielded)
  virial_global_flag = 1;   // the etaloc position force tallies an fdotr virial. Inert unless thermo_virial is set
                            // (raised only when the etaloc force is live) => every other deck's pressure is unchanged.
  lr_ewald = 0; eksp = nullptr; qsave = nullptr; prec = nullptr;   // Route B: plain-QEq long-range state
  lr_pppm = nullptr; lr_nx = lr_ny = lr_nz = -1; lr_gewald = -1.0;  // recip_self grid-signature cache (grid_changed)
  lr_prd[0] = lr_prd[1] = lr_prd[2] = -1.0;
  lr_tagA = lr_tagB = 0;
  qs = qb = q_r = q_d = q_p = q_q = nullptr; comm_v = nullptr;
  nmol_ = 0; molinv = molsum = nullptr; lr_calibrated = 0; lr_self_meas = 0.0;
  maxmol_ = 0; mol2c = nullptr; c2mol = nullptr; cmol = nullptr;   // compact per-molecule projector reindex
  molinv_valid = 0; molinv_natoms = -1;                            // molinv cache starts invalid
  molinv_active = nullptr; molinv_active_cap = 0;                  // persistent pass-1 scratch
  fixed_field = nullptr;   // ionfield: field of the fixed non-group charges
  ionfield_flag = 1;   // ionfield: fixed non-group ION charges -> QEq RHS. ON BY DEFAULT: the
                       // field of a fixed charge belongs in b, not nowhere, and it costs ~1% of wall time
                       // (13,216-atom Cu cell, 16-512 ranks). NOT byte-identical to the pre-default builds on
                       // any deck with fixed charges outside the solve group -- those goldens move, once.
                       // `fix_modify <id> ionfield off` restores the ion-blind solve and says so.
                       // the "~1%" did not hold on a 99k all-type deck under -sf kk (55 % of host time on
                       // the A100); add_fixed_charge_field now returns early when no non-group charged atom exists.
  q0field = nullptr; has_q0ref = 0;     // q0 reference-charge field (energy-conservation fix; off iff all q0=0)
  lr_xl = 0; q_mass = 5.0e-5; q_tdamp = 0.1; qdot = qddot = pchi = nullptr; xl_started = 0;
  xl_qspike = 2.0; xl_kspike = 10.0*ev_scale;   // XL spike-guard defaults (off only if xl_qspike<=0)
                                        // qspike is charge (e, invariant); kspike is eV/e^2-anchored ->
                                        // deck units (fix_modify spikeguard overwrites with native values)
  xl_Tq = 0.0; xl_random = nullptr;      // variant-1 Langevin charge thermostat OFF (pure friction) by default
  xl_masswt = 0;                         // per-type mass-weighted charge mass OFF (scalar q_mass) by default
  gamma_align = 0.0; kappa_bond = 0.0; r_ov = 0.0; r_loc = 0.0; lr_ridge = 0.0; ridge_cur = 0.0;
  ridge_qonset = 4.0; ridge_gain = 0.0;   // smooth-ridge: off by default (legacy discrete escalation)
  ridge_mode = 0; lam_floor = 1.0*ev_scale; nlanczos = 24;   // ridge mode 0=discrete (default); 1=smooth|q|; 2=Lanczos λ_min; 3=local
                                          // lam_floor default is eV-anchored (target λ_min) -> deck units;
                                          // `fix_modify ridge eig` overwrites with the user's native value (no double-scale)
  ridge_every = 1; lmin_cache = 0.0; lmin_step = -1;   // efficiency: Lanczos λ_min cache (recompute cadence)
  lanczos_conv = 1; lanczos_tol = 1.0e-6*ev_scale; lanczos_mmax = 1000;   // converge the Ritz value past nlanczos
                                          // (tol is eV/e^2-anchored -> deck units; `ridge eig ... tol` overwrites with the native value)
  ridge_atom = nullptr; ridge_local = false;        // local per-atom ridge (mode 3); off unless enabled
  m_t = nullptr; m_w2 = nullptr; use_minres = false; minres_qcap = 0.0;   // MINRES solver; off (=CG) unless enabled
  mv_out_t = nullptr; mv_out_nth = 0; mv_out_cap = 0;         // OMP: per-thread matvec accumulator (lazy)
  ps_molsum_t = nullptr; ps_molsum_nth = 0; ps_molsum_cap = 0;   // OMP: project_neutral thread scratch (lazy)
  r_bond = 2.6;   // legacy distance bond cutoff (superseded by the graph exclusion)
  graph_wedge = 0.8*ev_scale; pd_lam_min = 0.6*ev_scale; graph_hop_max = 3;   // graph-BFS exclusion + PD
                  // eigenvalue floor. Both are energy-family (W-edge = kappa_bond-scale; λ-floor = eV/e^2)
                  // eV-anchored defaults; the param-header parse overwrites with native values when present.
  xreg = 1.0e-6*ev_scale; // u-block regularization (small vs physical X scale ~O(1) eV-family;
                          // summed with the native-unit lr_ridge on X_diag -> shares its energy scale).
                          // deck-settable (fix_modify xreg); it leaks (xreg+ridge)·u_i onto closed-gate lone ions
  precond_mode = 0;       // diagonal preconditioner by default (ILU opt-in via fix_modify precond)
  ilu_rp = ilu_ci = ilu_dptr = nullptr; ilu_lu = nullptr;
  ilu_Dinv = nullptr;
  ilu_Y0 = ilu_Y1 = ilu_scr = ilu_w = nullptr; ilu_n = ilu_nnz = 0; ilu_droptol = 1.0e-3;
  ilu_shift = 0.0;        // eV/e^2 Manteuffel shift (no fix_modify setter; dead at 0.0 -- any future
                          // nonzero internal default MUST be written *ev_scale). droptol = relative fraction.
  // quartic_etafloor (header in-class default 2.0) is eV/e^2-anchored and has NO fix_modify override
  // (the `quartic` parser stops at qref) -> convert the internal default to deck units here, once.
  quartic_etafloor = 2.0*ev_scale;
  list_full = nullptr;    // FULL neighbor list for proc-stable local-level clusters
  reaxflag = 0;            // file-mode params (no reaxff pair coupling)

  // --- expose the on-site samQEq self-energy as the fix's global scalar (accessible as f_ID),
  //   and let it count toward the system PE/etotal when the user sets `fix_modify ID energy yes`.
  //   E_self = Σ_i(χ_i q_i + ½ η_i q_i²): the diagonal of the QEq functional. The OFF-diagonal Coulomb
  //   (½ Σ_{i≠j} J_ij q_i q_j) is already in pe via the coul/shield/intra + coul/long pairs + kspace, so
  //   pe + E_self = the complete samQEq energy. E_self depends only on charges (not positions) ⇒ zero force,
  //   zero virial ⇒ inclusion CANNOT change dynamics, density, or pressure (regression-safe).
  //   ★ DEFAULT ON:
  //   thermo pe/etotal INCLUDE E_self unless the deck says `fix_modify ID energy no`. History: with the default
  //   OFF, every wall target (E_QM - pe) and every pe-derived ΔH/ΔU silently omitted E_self (+4…+15
  //   kcal/mol toward a cation–anion contact; the code force is -d(pe + E_self)/dx to 1 %, -d(pe)/dx is 13 % off).
  //   Legacy decks therefore see pe shifted by EXACTLY f_ID (the fix scalar) — re-baseline with that identity.
  //   init() prints an unmissable banner either way, so the accounting is never silent again.
  scalar_flag = 1;
  extscalar = 1;            // extensive (Σ over atoms)
  vector_flag = 1;          // f_ID[1..4]: quartic Picard iterations, max|dq|, cap hits; E_X (see compute_vector)
  size_vector = 4;
  extvector = 0;            // intensive (densities/averages, not Σ over atoms)
  energy_global_flag = 1;   // may contribute to the global potential energy (gated by fix_modify energy yes|no)
  thermo_energy = 1;        // ★ E_self counts toward pe/etotal BY DEFAULT (see block above); `fix_modify ID energy no` opts out
  global_freq = 1;
  // expose the per-atom local hardness eta_loc as the fix's per-atom vector -> dumpable as f_ID.
  // Diagnostic for the gate: eta_loc == eta[type] signals the compute_local_levels Schur fallback
  // (indefinite cluster). Additive (does not touch the solve); vector_atom set in allocate_storage.
  peratom_flag = 1; size_peratom_cols = 0; peratom_freq = 1;
  // We skip init_bondcut (gate by levels, not bond cutoff), so bcut_acks2 is never allocated.
  // The base ctor null-inits bcut but NOT bcut_acks2; its dtor frees bcut_acks2 when reaxflag=0,
  // so null it here or shutdown segfaults on free(garbage).
  bcut = nullptr; bcut_acks2 = nullptr;
  // qdot/qddot are sized by grow_arrays, which FixACKS2Sam::post_constructor() already calls
  // (virtual dispatch -> our override) after construction — so no explicit ctor call is needed here.

  // --- restart persistence ---
  // GLOBAL: the recip_self calibration state (write_restart/restart). PER-ATOM: qdot/qddot
  // (pack_restart/unpack_restart below), riding the SAME GROW-callback machinery already registered
  // (grow_arrays/copy_arrays/pack_exchange/unpack_exchange) so they migrate AND now also restart-round-trip.
  restart_global = 1;
  restart_peratom = 1;
  atom->add_callback(Atom::RESTART);
  // exchange payload = the FixACKS2Sam block (2*nprev+6) + qdot/qddot — see pack_exchange.
  maxexchange = 2*nprev + 8;
  // The charges present now (data/restart file, `set`) are taken to belong to the positions present now, so a
  // first run at step > 0 after a later read_dump/displace_atoms (a frozen-snapshot loop's FIRST frame, which
  // the post_run-only signature never saw) is caught by setup_skip_guard. Collective, like the fix command itself.
  // that assumption is false for a fix defined AFTER the move (read_dump/displace -> fix -> run 0: the
  // reference IS the moved geometry, the guard stays silent) -- so a first setup at step > 0 now solves unless this
  // fix's restart state was restored or the deck opted out (late_fix_first_setup, fix_qeq_sam_lr.cpp).
  record_qpos(0);
  ctor_step = update->ntimestep;   // late_fix_first_setup applies only to a fix CREATED at step > 0 (kk inherits)
}

/* the parameter header (lr_ewald) is read in FixACKS2Sam::post_constructor -> pertype_parameters, so this is the
   first point where the route is known. `thermo_virial` must be up BEFORE the run's Modify::init(): compute pressure builds
   its list of contributing fixes in ITS init, and Modify::init runs the computes before the fixes (modify.cpp), so a flag
   raised in Fix::init() would reach `press` only from the second run on. raised it at fix_modify time for the keyed
   features; the gate force is keyed on the route, so it is raised here. With `bondsoft` / `gateforce off` nothing is
   tallied and the fix adds exact zeros to the pressure (v_init zeroes virial on every post_force).*/
void FixQEqSam::post_constructor()
{
  FixACKS2Sam::post_constructor();
  if (lr_ewald == 0 || lr_ewald == 3) thermo_virial = 1;
}

/* ----------------------------------------------------------------------*/

FixQEqSam::~FixQEqSam()
{
  if (copymode) return;
  atom->delete_callback(id, Atom::RESTART);   // unregister the per-atom qdot/qddot restart callback (added in the ctor)
  delete etaloc_gbuf; etaloc_gbuf = nullptr; delete etaloc_comp; etaloc_comp = nullptr;  // etaloc gradient cache + component state (owned here only; Kokkos copies skip via copymode)
  memory->destroy(etaloc_molres_n); etaloc_molres_n = nullptr;   // molcharge reservoir table
  memory->destroy(etaloc_molres_s); etaloc_molres_s = nullptr;
  memory->destroy(q0); memory->destroy(ehomo); memory->destroy(elumo); memory->destroy(eta0);
  memory->destroy(chi_molshift);
  memory->destroy(shield_rpair);   
  memory->destroy(lr_self_atom);   
  memory->destroy(c3_type); memory->destroy(c4_type);   // Phase B per-type staircase coeffs
  // gself_type is per-type CONFIG from `fix_modify ... gself types <...>`, not per-run storage.
  // It lived in deallocate_storage(), which runs BETWEEN RUNS, while gself_flag survived -- so on run 2
  // the exclusion test `gself_flag && gself_type && ...` fell through on the null pointer and the fold
  // went SILENTLY GLOBAL. Measured: a 2-run deck scoped to type 3 printed `3:4.979` in run 1 and
  // `1:4.979 ... 5:4.979` in run 2. Owned here now, beside the other per-type config.
  memory->destroy(gself_type);
  memory->destroy(is2s);   // shield slater per-type 2s/1s flag
  memory->destroy(iondamp_b); memory->destroy(iondamp_n);   // damped interionic kernel (fix_modify iondamp)
  memory->destroy(qsave); memory->destroy(prec);
  memory->destroy(qs); memory->destroy(qb);
  memory->destroy(q_r); memory->destroy(q_d); memory->destroy(q_p); memory->destroy(q_q);
  memory->destroy(ridge_atom);    // local ridge
  memory->destroy(m_t); memory->destroy(m_w2);   // MINRES work
  memory->destroy(mv_out_t);        // OMP: per-thread matvec accumulator
  memory->destroy(ps_molsum_t);     // OMP: project_neutral thread scratch
  memory->destroy(molinv); memory->destroy(molsum);
  memory->destroy(mol2c); memory->destroy(c2mol); memory->destroy(cmol);   // compact projector reindex
  memory->destroy(molinv_active);                                          // persistent pass-1 scratch
  memory->destroy(anh_rhs);   // Newton RHS shift
  memory->destroy(anh_bref);  // shift-free RHS reference (grown with anh_rhs)
  memory->destroy(qmix_w);                                                 // quartic mix scratch
  // drop the operator self term we pushed into pppm/samqeq. At LAMMPS teardown `force` is deleted and
  // nulled BEFORE `modify` (lammps.cpp destroy), so test it; the address check skips a kspace that was replaced.
  if (eksp && force && force->kspace && dynamic_cast<SamqeqKspace *>(force->kspace) == eksp) eksp->clear_operator_self();
  delete xl_random;               // variant-1 Langevin charge-thermostat RNG
  memory->destroy(fixed_field);
  memory->destroy(q0field);        // q0 reference-charge field
  memory->destroy(qdot); memory->destroy(qddot); memory->destroy(pchi);
  ilu_free();             // ILU CSR + Schur scratch
  // deallocate_storage() is virtual and NOT reached from here via base-class dtors (by the time
  // ~FixQEqBaseSam/~FixACKS2Sam run, the vtable no longer points at FixQEqSam::deallocate_storage) ->
  // free our allocate_storage() arrays explicitly. chi/eta/gamma freed by base; bcut/bcut_acks2 never
  // allocated (we skip init_bondcut) -> base destroy() on nullptr is safe.
  memory->destroy(eta_loc); memory->destroy(eta_scr); memory->destroy(quartic_gate);
  memory->destroy(mu_atom); memory->destroy(mu_spread); memory->destroy(mu_phi);  // frontier mu readout
  memory->destroy(c_homo); memory->destroy(c_lumo);
  // arrays that deallocate_storage() frees (and nulls) but this destructor did not -- a leak at exit.
  memory->destroy(eta_scr_lag); memory->destroy(deta_anh); memory->destroy(deta_scr); memory->destroy(onsite_sum);
  memory->destroy(f_scr); memory->destroy(b12); memory->destroy(nb12);
  memory->destroy(gate_u);
  memory->destroy(gate_lam);
}

/* ----------------------------------------------------------------------*/
// allocate eta_loc alongside the inherited ACKS2 (2N+2) storage.
void FixQEqSam::allocate_storage()
{
  FixACKS2Sam::allocate_storage();
  memory->create(eta_loc, atom->nmax, "samqeq:eta_loc");
  memory->create(eta_scr, atom->nmax, "samqeq:eta_scr");   // PHASE A: screened base for the merged diagonal
  memory->create(eta_scr_lag, atom->nmax, "samqeq:eta_scr_lag");  // envdiag=scr lag buffer
  vector_atom = eta_loc;     // per-atom output = eta_loc (re-point on every (re)alloc). Zeroed below. Nothing writes it with etaloc AND quartic off on the lr routes, and under quartic alone a run-boundary setup that skips the solve wrote nothing either (setup_refresh_caches now refills it there): f_<id> printed heap, and with `precond mol` + ASPC the first post-boundary build_mol_blocks read it
  memory->create(c_homo, atom->nmax, "samqeq:c_homo");   // orbital gate frontier amplitudes
  memory->create(c_lumo, atom->nmax, "samqeq:c_lumo");
  memory->create(deta_anh,   atom->nmax, "samqeq:deta_anh");    // gated on-site anharmonic diagonal
  memory->create(deta_scr,   atom->nmax, "samqeq:deta_scr");    // Neaton screening delta on the gated diagonal
  memory->create(onsite_sum, atom->nmax, "samqeq:onsite_sum");
  for (int _i = 0; _i < atom->nmax; _i++) { eta_loc[_i]=eta_scr[_i]=eta_scr_lag[_i]=deta_anh[_i]=deta_scr[_i]=onsite_sum[_i]=0.0; }  // matvec-safe before first use; eta_loc/eta_scr/eta_scr_lag = 0 until their first fill
  onsite_extra = nullptr;   // (re)point after realloc (compute_gated_onsite re-points on the gated path)
  for (int i = 0; i < atom->nmax; i++) c_homo[i] = c_lumo[i] = 0.0;
  memory->create(qsave, atom->nmax, "samqeq:qsave");
  memory->create(prec,  atom->nmax, "samqeq:prec");  for (int i = 0; i < atom->nmax; i++) qsave[i] = prec[i] = 0.0;   // defence in depth only -- every reader writes its own slots first
  memory->create(fixed_field, atom->nmax, "samqeq:fixed_field");   // ionfield: fixed-charge field on the solve group
  for (int i = 0; i < atom->nmax; i++) fixed_field[i] = 0.0;
  memory->create(q0field, atom->nmax, "samqeq:q0field");           // q0 reference-charge Coulomb field on cores
  for (int i = 0; i < atom->nmax; i++) q0field[i] = 0.0;           // stays 0 unless has_q0ref (=> byte-identical)
  memory->create(quartic_gate, atom->nmax, "samqeq:quartic_gate"); // per-atom field gate for the quartic
  for (int i = 0; i < atom->nmax; i++) quartic_gate[i] = 1.0;      // 1 ⇒ ungated ⇒ byte-identical (set <1 only when fld0>0)
  memory->create(cmol, atom->nmax, "samqeq:cmol");     // per-atom compact molecule slot (filled every
  for (int i = 0; i < atom->nmax; i++) cmol[i] = 0;    // build_molinv; harmless default before the first solve)
  int n = atom->nmax;                                 // plain-QEq vectors are N-dim (no augmented X/last-rows)
  memory->create(qs, n, "samqeq:qs");   memory->create(qb, n, "samqeq:qb");
  memory->create(q_r, n, "samqeq:q_r"); memory->create(q_d, n, "samqeq:q_d");
  memory->create(q_p, n, "samqeq:q_p"); memory->create(q_q, n, "samqeq:q_q");
  memory->create(pchi, n, "samqeq:pchi");
  memory->create(ridge_atom, n, "samqeq:ridge_atom");                   // local ridge
  for (int i = 0; i < n; i++) ridge_atom[i] = 0.0;
  memory->create(m_t, n, "samqeq:m_t");   memory->create(m_w2, n, "samqeq:m_w2");   // MINRES work
  // DEFENCE IN DEPTH. Every writer of these vectors is group-masked, so the slots of
  // atoms outside the fix group are never assigned and carry whatever the allocator returns. That
  // is only safe while nothing reads them; a missing column group test in compute_H used to read
  // exactly these slots and fed stale heap (values to O(10^3 e)) into the solve, which CG then
  // converged onto exactly and silently. The column test is the real fix; zeroing here makes the
  // whole class of such reads deterministic instead of heap-dependent, so a future unfiltered
  // consumer fails visibly and reproducibly rather than at random. Cannot change any result: with
  // the column test in place these slots are not read at all.
  for (int i = 0; i < n; i++) {
    qs[i] = qb[i] = q_r[i] = q_d[i] = q_p[i] = q_q[i] = 0.0;
    pchi[i] = m_t[i] = m_w2[i] = 0.0;
  }
  // NOTE: qdot/qddot are NOT created here — they are persistent per-atom XL state managed by the GROW
  // callback (grow_arrays) so they MIGRATE with atoms across procs. allocate_storage holds only
  // scratch/CG vectors that are recomputed every solve.
}
void FixQEqSam::deallocate_storage()
{
  memory->destroy(eta_loc); eta_loc = nullptr;
  memory->destroy(eta_scr); eta_scr = nullptr;             // PHASE A screened base
  etaloc_valid = 0;   // the cache lives in eta_loc/eta_scr, which are gone -- a stale 1 made compute_local_levels'
                      // etacache gate skip the refill after a run boundary / regrow (next solve aborted on a zero
                      // diagonal) and eself_diag_of read the fresh buffer on the setup row (setup_refresh_caches)
  memory->destroy(eta_scr_lag); eta_scr_lag = nullptr;     // envdiag lag
  memory->destroy(quartic_gate); quartic_gate = nullptr;
  memory->destroy(c_homo); c_homo = nullptr;
  memory->destroy(c_lumo); c_lumo = nullptr;
  onsite_extra = nullptr;
  memory->destroy(deta_anh); deta_anh = nullptr;   
  memory->destroy(deta_scr); deta_scr = nullptr;
  memory->destroy(f_scr); f_scr = nullptr; f_scr_nmax = 0;   // etaloc force buffer (re-created on demand)
  memory->destroy(gate_u); gate_u = nullptr; gate_u_nmax = 0;   // u buffer (re-created on demand)
  memory->destroy(gate_lam); gate_lam = nullptr; gate_lam_nmax = 0;   // Lambda buffer (re-created on demand)
  memory->destroy(b12); b12 = nullptr; memory->destroy(nb12); nb12 = nullptr; b12_nmax = 0; b12_lastcall = -1;   
  memory->destroy(onsite_sum); onsite_sum = nullptr;
  memory->destroy(qsave); qsave = nullptr;
  memory->destroy(prec); prec = nullptr;
  memory->destroy(fixed_field); fixed_field = nullptr;
  memory->destroy(q0field); q0field = nullptr;             // q0 reference-charge field
  memory->destroy(cmol); cmol = nullptr;                   // per-atom compact molecule slot
  memory->destroy(qs); memory->destroy(qb);
  memory->destroy(q_r); memory->destroy(q_d); memory->destroy(q_p); memory->destroy(q_q);
  memory->destroy(molinv); memory->destroy(molsum);
  memory->destroy(mol2c); memory->destroy(c2mol);          // compact projector reindex maps
  memory->destroy(pchi);
  memory->destroy(ridge_atom); ridge_atom = nullptr;   // local ridge
  memory->destroy(m_t); m_t = nullptr; memory->destroy(m_w2); m_w2 = nullptr;   // MINRES work
  // qdot/qddot are NOT freed here — they are GROW-callback per-atom arrays (freed in the destructor),
  // and must SURVIVE reallocate_storage() (= deallocate+allocate) so XL charge velocities persist.
  qs=qb=q_r=q_d=q_p=q_q=nullptr; molinv=molsum=nullptr; pchi=nullptr;
  mol2c=nullptr; c2mol=nullptr;
  nmol_ = 0; maxmol_ = 0;   // molinv/molsum just freed -> force build_molinv to re-create them (else
                 // a second run's setup_pre_force sees nmol==nmol_, skips create, derefs the null molinv);
                 // maxmol_=0 forces mol2c to rebuild too (same reasoning, now for the raw-ID map)
  molinv_valid = 0;   // cached projector state just freed -> force a full rebuild.
                      // ★ this clear is NOT always rank-symmetric (the previous comment claimed it
                      // was). reallocate_storage() reaches here from `atom->nmax > nmax` — a PER-RANK
                      // trigger: one rank regrows at an exchange event and drops the cache alone. The
                      // old build_molinv gate trusted the symmetry claim and deadlocked on exactly this
                      // path; the gate is now a collective Allreduce(MIN) that
                      // absorbs a one-rank clear as one forced, byte-identical rebuild on all ranks.
  FixACKS2Sam::deallocate_storage();
}

/* ----------------------------------------------------------------------
   init: do the FixQEqBaseSam setup (taper, shielding, neighbor request) but
   SKIP FixACKS2Sam::init_bondcut (we gate by frontier levels, not bcut).
   Note: FixQEqBaseSam::init() must tolerate no reaxff pair (file mode,
   as ACKS2 does). If it hard-requires a reaxff pair, replicate the needed
   taper/shielding/neighbor-request setup here instead.
-------------------------------------------------------------------------*/
/* warm-start the run-BOUNDARY re-solve. The base setup_pre_force re-inits storage and re-solves the charges at
   every `run`. On a fresh first run (ntimestep==0, incl. reset_timestep 0) that cold-solve from q0 is the validated
   behaviour (byte-identical bit-tests). But on a 2nd+ run / restart / NVT->NVE / heating switch (ntimestep>0) the
   charges in atom->q are already the previous run's CONVERGED values (init_storage zeros only the legacy s/t, NOT
   atom->q); cold-solving from q0 there can drop into the over-polarization catastrophe -> "Out of range atoms -
   cannot compute PPPM" blow-up. So at a boundary we SKIP this re-solve and reuse atom->q (pre_force returns early).
   Distinct from the recip_self/grid boundary fix (that was an unchanged-grid recalibration; this is the cold
   re-solve over-polarizing even on a same-box boundary).*/
/* A `group ... dynamic` is created with NO
   members: its FixGroup (style "GROUP", setmask() = 0) first assigns them in FixGroup::setup(), which Modify::setup
   (modify.cpp:317-318) runs AFTER Verlet::setup has already called modify->setup_pre_force -- i.e. after THIS fix's step-0
   solve. So on every first run and every `run 0`, a dynamic wall/quartic group (e.g. `group li dynamic all var isli`)
   was empty at the setup solve: no wall energy/force/tangent on any row, no proximal term (confirmed on a test run
   discriminator: dynamic group 314 e over-polarised at step 0, static group clean). Remedy, as in Modify::setup: when any
   group this fix reads is dynamic, run every GROUP fix's setup() now. FixGroup::set_group() is idempotent (Modify::setup
   runs it again moments later on unchanged positions), so a deck without a dynamic group, or whose dynamic groups are not
   read here, is untouched: the loop below never calls anything. Logged once per setup (rank 0). The same membership is
   what the XL force and a boundary re-solve read, so this runs on every setup, not only on a solving one.*/
void FixQEqSam::setup_assign_dynamic_groups(int vflag)
{
  const int readbits = groupbit | quartic_groupbit | etaloc_floor_xbit;
  std::string names;
  for (int g = 0; g < group->ngroup; g++)
    if (group->dynamic[g] && (group->bitmask[g] & readbits)) { if (!names.empty()) names += ","; names += group->names[g]; }
  if (names.empty()) return;
  int nrun = 0;
  for (int i = 0; i < modify->nfix; i++)
    if (strcmp(modify->fix[i]->style, "GROUP") == 0) { modify->fix[i]->setup(vflag); nrun++; }
  if (comm->me == 0)
    utils::logmesg(lmp, "samqeq: assigned dynamic group(s) {} before the setup solve at step {} ({} GROUP fix{} run; "
                        "Modify::setup would have assigned them only after this fix's step-0 solve)\n",
                   names, update->ntimestep, nrun, nrun == 1 ? "" : "es");
}


void FixQEqSam::setup_pre_force(int vflag)
{
  // a previous setup whose route was never decided (no calibration in its run) is closed mesh-only BEFORE
  // this setup's solve can calibrate, so that calibration is never attributed to the previous setup's record
  if (opchg_pending) finish_setup_operator(RS_ROUTE_NONE, 0);
  // The route refusals run here too (init() ran them already; repeating is idempotent). NOTE:
  // `run N pre no` reaches NEITHER init() nor this setup (run.cpp:169-172); that path is covered by route_guard().
  route_refusals(error, id, lr_ewald, lr_bondsoft, lr0_remapped, lr_alpha); xl_route_refusals(error, id, lr_ewald, lr_bondsoft, lr_xl);
  route_dirty = 0;   // this pass covered every fix_modify issued so far
  // Neighbor::init() restarts neighbor->ncalls at 0 for every run, so stamps keyed on it are only meaningful
  // within one run. The CSR H (stale-H tripwire, csr_matvec_add) and the per-atom recip_self fill (refresh_self_peratom_if_
  // stale) are re-stamped by this setup's own build: compute_H on a solving setup, before any consumer; the fill by the
  // setup solve's prelude or, on a non-solving setup, by refresh_self_peratom_if_stale. The kk fix reaches this too.
  h_build_ncalls = -1; h_build_step = -1;
  lr_self_atom_ncalls = -1;
  setup_resolve = (update->ntimestep > 0) ? 1 : 0;     // boundary/restart -> skip re-solve; fresh first setup -> solve
  // a skip on a MOVED geometry is an ERROR (run 0 / minimize / rerun) or a WARNING (run N > 0, or under
  // `setup_skip allow`). The Kokkos fix runs the guard itself ahead of its host-list aliasing (qpos_guard_done), so a
  // refusal caught in library/Python mode never leaves the lists aliased.
  // a fix DEFINED at step > 0 solves at its first setup (late_fix_first_setup) -- decided ahead of the guard,
  // so the guard sees the forced solve (setup_will_skip false). The Kokkos fix runs both itself (qpos_guard_done).
  if (!qpos_guard_done) { late_fix_first_setup(); setup_skip_guard(); }
  qpos_guard_done = 0;
  const bool resize_mesh = eksp && !lr_nrecip && !lr_xl && (!setup_resolve || setup_force_solve);   // XL: no setup solve
  // ---- disclose the ACTIVE self-term at every run start (one
  // line, so a carried-over outlier is visible without parsing hundreds of calibration lines), and warn ONCE
  // per run when the LEGACY single-pair route is about to be re-drawn under a changing box. ------------------
  lr_self_atom_logged = 0;                              // per-atom stats line once per run
  lr_route_logged = 0;                                  // ROUTE USED line (+ fallback WARNING) once per run
  if (lr_ewald >= 2 && !lr_nrecip && lr_self_peratom && comm->me == 0)
    utils::logmesg(lmp, "samqeq: recip_self ACTIVE at run start (step {}): EXACT PER-ATOM grid self-coefficient "
                        "(stats follow at the first solve)\n", update->ntimestep);
  if (lr_ewald >= 2 && !lr_nrecip && !lr_self_peratom && comm->me == 0) {
    const double f = force->qqrd2e/ev_scale;
    const std::string route = lr_recip_probes ? fmt::format("K={} deterministic-probe", lr_recip_probes)
                                              : std::string("LEGACY single-pair");
    // once a calibration exists, name the route it USED (it may be a fallback from the configured one)
    const std::string used = (lr_route_used != RS_ROUTE_NONE) ? recip_route_str(lr_route_used) : route;
    if (lr_self_pinned)
      utils::logmesg(lmp, "samqeq: recip_self ACTIVE at run start (step {}): {:.5f} raw = {:.4f} eV/e, PINNED "
                          "(fix_modify recip_self)\n", update->ntimestep, lr_self_meas, lr_self_meas*f);
    else if (!lr_calibrated)
      utils::logmesg(lmp, "samqeq: recip_self ACTIVE at run start (step {}): not yet calibrated -- measured at "
                          "the first solve; configured route {} (the route USED follows on the `recip_self ROUTE USED` "
                          "line)\n", update->ntimestep, route);
    else if (lr_ncalib == 0)     // calibrated but never measured in THIS run series: restored from a restart file
      utils::logmesg(lmp, "samqeq: recip_self ACTIVE at run start (step {}): {:.5f} raw = {:.4f} eV/e, RESTORED from "
                          "the restart file ({}); {}\n",
                     update->ntimestep, lr_self_meas, lr_self_meas*f,
                     lr_calib_K >= 0 ? fmt::format("measured under recip_probes {}", lr_calib_K)
                     : lr_calib_K == -2 ? std::string("measured by the legacy FALLBACK under K > 0, older binary")
                                        : std::string("the writing run's route is not recorded"),
                     (lr_calib_K == -2 && lr_recip_probes > 0) ? "SUPERSEDED: that fallback route no longer "
                     "exists, so it is recalibrated at the first solve on the K lone-charge route (NOTE follows; pin "
                     "`recip_self <raw>` to keep it; `recip_probes 0` re-measures it with the legacy pair, reproducing the older value)" : "kept until the grid changes");
    else
      utils::logmesg(lmp, "samqeq: recip_self ACTIVE at run start (step {}): {:.5f} raw = {:.4f} eV/e, {} route, "
                          "calibration #{} at step {} on the {}x{}x{} mesh; first at this mesh {:.5f} (step {}), "
                          "drift {:+.3f}%{}\n", update->ntimestep, lr_self_meas, lr_self_meas*f, used, lr_ncalib,
                     lr_self_step, lr_nx, lr_ny, lr_nz, lr_self_first, lr_first_step,
                     lr_self_first != 0.0 ? 100.0*(lr_self_meas - lr_self_first)/lr_self_first : 0.0, "");
    if (!lr_self_pinned && lr_recip_probes == 0 && domain->box_change_size)
      error->warning(FLERR, "samqeq: this run changes the box (NPT/deform) with the LEGACY single-pair recip_self "
                            "calibration: every >0.1% box-length change re-draws the self-term from ONE probe pair, "
                            "which is not deterministic across draws (measured on a 3959-atom ionic-liquid box: 4-45% of draws land "
                            "low, down to -5.5% = -0.27 eV/e, and -7.6% in a 600k-step production segment). Use `fix_modify {} recip_probes "
                            "16` (deterministic multi-probe), or pin the fixed-box value with `fix_modify {} "
                            "recip_self <raw>` for a reproduction control. The drift guard aborts this run at "
                            "2% from the first calibration.", id, id);
  }
  // the banner above named the route the carried calibration USED; mark it stated for this run and WARN
  // there if it is a fallback (a re-calibration in this run that keeps the route then stays quiet; one that changes it
  // prints its own ROUTE USED line). All ranks run this so lr_route_logged stays rank-uniform; only rank 0 prints.
  if (lr_ewald >= 2 && !lr_nrecip && !lr_self_peratom && !lr_self_pinned && lr_calibrated && lr_ncalib > 0)
    log_recip_route(true);
  setup_assign_dynamic_groups(vflag);  // a dynamic wall/quartic group must have its members BEFORE the solve
  // PPPM sized its mesh at init() from the charges present at `run` start; a cold (q≈0) start gets a
  // coarse grid and a low recip_self for the whole run. After a setup solve that actually ran, re-size if the mesh misses
  // the kspace accuracy for the solved charges (g_ewald held -- see samqeq_kspace.h) and repeat the solve from the SAME
  // starting state (atom->q, ASPC q_hist, the s/t/X/KKT-row warm-start histories restored -- the
  // gated saddle's initial guess extrapolates s_hist*, gate): the result equals a run with that mesh AND
  // that g_ewald pinned (`kspace_modify mesh .. gewald ..`; pinning the mesh alone lets adjust_gewald() move g_ewald).
  std::vector<double> q_start, qh_start, sh_start, th_start, sx_start, sl_start;
  const int have_start = aspc_have, build_start = aspc_build, nh = (q_hist ? aspc_nhist : 0);
  auto save2d = [](std::vector<double> &v, double **a, int n, int w) {
    v.clear(); if (a) for (int i = 0; i < n; i++) v.insert(v.end(), a[i], a[i] + w); };
  auto load2d = [](const std::vector<double> &v, double **a, int n, int w) {
    if (a && !v.empty()) for (int i = 0; i < n; i++) std::copy(&v[(size_t) i*w], &v[(size_t) i*w] + w, a[i]); };
  if (resize_mesh) {
    const int nlocal = atom->nlocal;
    q_start.assign(atom->q, atom->q + nlocal);
    save2d(qh_start, q_hist, nlocal, nh);
    save2d(sh_start, s_hist, nlocal, nprev);
    save2d(th_start, t_hist, nlocal, nprev);
    save2d(sx_start, s_hist_X, nlocal, nprev);
    save2d(sl_start, s_hist_last, 2, nprev);
  }
  FixQEqBaseSam::setup_pre_force(vflag);                // -> init_storage + pre_force (skips the re-solve if setup_resolve)
  for (int pass = 0; resize_mesh && pass < 3; pass++) {
    int od[3], nd[3];
    if (!eksp->resize_mesh_from_charges(od, nd)) break;
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: PPPM mesh {}x{}x{} was sized from the run-start charges and misses the kspace "
                          "accuracy for the solved charges -- re-sized to {}x{}x{} at the held g_ewald {:.17g}, setup solve "
                          "repeated from the same start (to compare readouts across runs/restarts pin BOTH: "
                          "`kspace_modify mesh {} {} {} gewald {:.17g}`)\n",
                     od[0], od[1], od[2], nd[0], nd[1], nd[2], force->kspace->g_ewald, nd[0], nd[1], nd[2],
                     force->kspace->g_ewald);
    const int nlocal = atom->nlocal;
    std::copy(q_start.begin(), q_start.end(), atom->q);
    load2d(qh_start, q_hist, nlocal, nh);
    load2d(sh_start, s_hist, nlocal, nprev);
    load2d(th_start, t_hist, nlocal, nprev);
    load2d(sx_start, s_hist_X, nlocal, nprev);
    load2d(sl_start, s_hist_last, 2, nprev);
    aspc_have = have_start; aspc_build = build_start;
    lmin_step = -1; q0field_step = -1;   // λ_min / q0field were built on the old operator
    // the repeat re-calibrates recip_self on the NEW mesh. With lr_calibrated still set from the coarse pass,
    // finish_recip_self's cross-mesh continuity check compared the two and WARNED above 2 % -- on exactly the cold-start
    // decks this re-size exists for (the coarse value is the one being discarded). The repeat is a fresh measurement, so
    // un-mark it; the drift origin re-seeds by itself (the mesh counts changed). A pinned value is kept (lr_self_pinned
    // never re-measures); per-atom and cutoff modes have no scalar calibration. Values are untouched: the continuity check only warns here.
    if (!lr_self_pinned && !lr_self_peratom && !lr_nrecip) lr_calibrated = 0;
    comm_v = atom->q; pack_flag = 6; comm->forward_comm(this);   // ghosts back to the start charges
    FixQEqBaseSam::setup_pre_force(vflag);
  }
  note_setup_operator();                                 // WARN if mesh/route differ from the previous setup
  setup_resolve = 0;
}

/* ----------------------------------------------------------------------
   ★ The gas route
   (param header lr_ewald 0, lr_alpha 0) solves with the legacy TAPERED shielded H, T(r)·qqrd2e/∛(r³+γ⁻³) with the 7th-order
   taper over 0 -> swb (fix_qeq_base_sam.cpp calculate_H, via compute_H's lr_alpha <= 0 branch) and NO reciprocal, while a
   kspace deck's pe is the UNtapered shielded Coulomb + Ewald images (T = 0.93 at 3 A, 0.69 at 5 A). The charges were
   stationary for a functional pe does not report, so the force missed the charge-response term: FD 7.709e-3 eV/A and NVE
   2.95e-2 eV / 375 fs (dt-independent) on a gas test cluster, the taper ~97 % of it.
   Design decisions:
     1 REMAP: header 0 + a kspace style => solve with the lr_ewald 3 operator (J_shield - erf(g r)/r + reciprocal in the
       matvec, i.e. exactly the pe of coul/long + coul/shield/intra <swb-eps> all + pppm/samqeq). lr0 and lr3 already share
       the saddle solver, the X/gate block, the gate force and the kk eligibility, so this is the header-3 route, bitwise --
       no third code path. The banner below is printed on EVERY init (rank 0).
     2 REFUSE header 0 + kspace with `bondsoft` (no tested Ewald-consistent bondsoft saddle on this route; gate_route()
       excludes it) or with the DSF form (lr_alpha > 0: the solve is erfc/r shifted == pair coul/dsf, never an Ewald pe).
     3 a remapped fix defaults to solving at run-boundary setups, so run-boundary setups keep solving as the gas route did (`run 0` loops
       such as pull decks).
   The route is RE-DERIVED here at every init from the header and the CURRENT kspace: a later run without a kspace returns
   to the gas operator (lr_ewald, lr_alpha, the kspace pointers and the run-boundary solve default restored). Decks with header 1-3,
   and header-0 decks without a kspace, never enter either branch => byte-identical. Called first in init(), before every
   lr_ewald read there; FixQEqSamKokkos::init() calls FixQEqSam::init() first, so the device path sees the remapped value.
   Rank-uniform (header + deck state), no collective.
-------------------------------------------------------------------------*/
void FixQEqSam::lr0_ewald_remap()
{
  if (lr0_remapped) {   // undo the previous init's remap; restored to the header-0 values the remap required
    lr_ewald = 0; lr_alpha = 0.0; e_shift = f_shift = 0.0;
    eksp = nullptr; lr_pppm = nullptr;                      // the kspace these pointed at may be gone (kspace_style none)
    lr_nx = lr_ny = lr_nz = -1; lr_gewald = -1.0;           // recip_self grid-signature cache: recalibrate on a re-remap
    lr_prd[0] = lr_prd[1] = lr_prd[2] = -1.0;
    lr0_remapped = 0;
  }
  if (lr0_remap_ss) { setup_force_solve = 0; lr0_remap_ss = 0; }
  if (lr_ewald_hdr != 0 || !force->kspace) return;

  const std::string ksty = force->kspace_style ? force->kspace_style : "?";
  if (lr_bondsoft)
    error->all(FLERR, "samqeq: `fix_modify {} bondsoft` on the gas route (param header lr_ewald 0) with kspace_style "
                      "{}: pe is an Ewald energy and the gas-route bondsoft saddle is not solved with the Ewald operator "
                      "(no tested Ewald-consistent bondsoft path on this route). Cure: set the param header's 6th field "
                      "(lr_ewald) to 2 (the Ewald bondsoft saddle; pair coul/long + coul/shield/intra {:.10g} all + "
                      "pppm/samqeq; NOT 3, where bondsoft is refused), or drop "
                      "the kspace style (and coul/long) to keep the gas route", id, ksty, swb - 1.0e-7);
  if (lr_alpha > 0.0)
    error->all(FLERR, "samqeq: the param header selects the DSF gas route (lr_alpha {:.4g} > 0, lr_ewald 0), whose "
                      "solve H is the shifted erfc(a r)/r of pair coul/dsf, but kspace_style {} is defined, so pe is an "
                      "Ewald energy the charges do not minimise. Cure: drop the kspace style and use the matching pair "
                      "`coul/dsf {:.4g} {:.4g}`, or set the param header's 6th field (lr_ewald) to 3 (gated Ewald; pair "
                      "coul/long + coul/shield/intra {:.10g} all + pppm/samqeq)", lr_alpha, ksty, lr_alpha, swb, swb - 1.0e-7);
  if (!dynamic_cast<SamqeqKspace *>(force->kspace))
    error->all(FLERR, "samqeq: param header lr_ewald 0 with kspace_style {}: under a kspace the gas route is solved "
                      "with the gated-Ewald operator, whose reciprocal needs kspace_style pppm/samqeq[/kk] "
                      "(compute_vector). Cure: kspace_style pppm/samqeq, or drop the kspace style (and coul/long) to keep "
                      "the gas route", ksty);
  lr_ewald = 3; lr0_remapped = 1;
  if (!setup_force_solve) { setup_force_solve = 1; lr0_remap_ss = 1; }
  if (comm->me == 0)
    utils::logmesg(lmp, "samqeq: param header lr_ewald 0 (gas route) + kspace_style {} -> fix {} solves with the "
                        "GATED-EWALD operator (== header lr_ewald 3: J_shield - erf(g r)/r + reciprocal in the matvec), so "
                        "the charges minimise the Ewald pe this deck reports. The gas route's tapered (0 -> swb {:.4g}) "
                        "shielded H is NOT used under a kspace: it is not the pe operator (FD 7.7e-3 eV/A, NVE 2.95e-2 eV / "
                        "375 fs on a gas test cluster with the old operator), and charges differ from older runs of this deck "
                        "(0.026 e on a gas test cluster). Needs pair coul/shield/intra {:.10g} all (shieldcheck SCOPE). A run-boundary setup "
                        "solves on this route, as the gas route did.\n",
                   ksty, id, swb, swb - 1.0e-7);
}

void FixQEqSam::init()
{
  lr0_ewald_remap(); indef_done = 0;   /* once-per-run diagnostics re-arm*/   // ★ FIRST -- every lr_ewald read below (and in the kk init) sees the effective route
  // ★ The fix-owned position forces now land in POST_FORCE, and fix
  // post_force hooks run in DEFINITION order -- so a constraint fix defined BEFORE this one would apply its
  // constraint to a force field that does not yet include them (silently, with no wrong number to notice). Refuse
  // the deck instead. Only enforced when such a force is actually live, so existing shake + qeq/sam decks without
  // etaloc forces are unaffected. The gate force is applied in post_force
  // too, so a gated deck (gate_route, gateforce on) joins the check.
  if ((lr_etaloc && etaloc_force) || (gate_route() && gate_force)) {
    int myidx = -1;
    for (int i = 0; i < modify->nfix; i++) if (modify->fix[i] == this) { myidx = i; break; }
    for (int i = 0; i < modify->nfix && i < myidx; i++) {
      const char *st = modify->fix[i]->style;
      if (strcmp(st, "shake") == 0 || strcmp(st, "rattle") == 0)
        error->all(FLERR, "fix {} ({}) is defined BEFORE fix {} (qeq/sam), whose position forces (etaloc, and the gate "
                          "force of the lr_ewald 0/3 saddle routes) are applied in post_force: the constraint would not "
                          "see them. Define fix {} AFTER fix {}, or turn the force off "
                          "(`fix_modify {} etaloc force off`; `fix_modify {} gateforce off` for the gate force)",
                          modify->fix[i]->id, st, id, modify->fix[i]->id, id, id, id);
    }
  }
  // `etacache yes` early-returns
  // compute_local_levels() on every non-rebuild step, so eta_loc/eta_scr AND the gradient cache stay at the last
  // rebuild's positions while add_etaloc_forces() keeps applying -1/2 s^2 g(R_rebuild). The energy has no R-dependence
  // on those steps, so that force is not its gradient: NVE on a liquid electrolyte (2 ps, skin 2.0, r_loc 2.5) lost
  // 25 eV/ps (291 -> 225 K) vs -0.004 eV/ps with the cache off, for a 6 % speed-up. Checked here, not at parse time,
  // because the three keywords can come in any order; decks without all three are byte-identical.
  if (lr_etaloc && etaloc_force && etaloc_cache)
    error->all(FLERR, "samqeq: `fix_modify {} etacache yes` cannot be combined with the etaloc position force (`etaloc "
                      "force on`, the default): the cache freezes eta_scr and its gradient between neighbor rebuilds, so "
                      "the integrated force is not the gradient of the energy (measured -25 eV/ps in NVE). Use `fix_modify "
                      "{} etacache no` (the cache saves ~6 %), or `fix_modify {} etaloc force off` (the earlier "
                      "non-conservative dynamics)", id, id, id);
  // the gate's eta_loc chain term contracts the SAME gradient cache, which `etacache yes`
  // freezes between rebuilds together with eta_loc itself -- E_X then has no R-dependence through eta_loc on those steps and
  // a chain force from the frozen cache is exactly the etacache heat sink. Refused on every gated route with the chain on
  // (gate_route() reads the remapped lr_ewald); `gatechain off` or `etacache no` are the ways out.
  if (gate_chain_want() && etaloc_cache)
    error->all(FLERR, "samqeq: `fix_modify {} etacache yes` cannot be combined with the gate chain force (`gatechain on`, "
                      "the default): the cache freezes eta_loc and its gradient between neighbor rebuilds, so "
                      "the eta_loc(R) chain term of the gate force would not be the gradient of E_X (the etacache heat "
                      "sink). Use `fix_modify {} etacache no`, or `fix_modify {} gatechain off` (the force at fixed "
                      "eta_loc, non-conservative on near-resonant inter-fragment gates)", id, id, id);
  // ★ E_self accounting banner — printed on EVERY init so the energy that thermo reports is
  //   never ambiguous again. E_self = Σ_i(χ_i q_i + ½ η_i qs_i²) is the on-site (diagonal) term of the samQEq
  //   functional; pe + E_self is the energy the forces integrate (zero force / zero virial ⇒ dynamics identical).
  if (comm->me == 0) {
    if (thermo_energy)
      utils::logmesg(lmp, "samqeq: E_self = sum(chi q + 1/2 eta qs^2) INCLUDED in pe/etotal (fix_modify {} energy yes; "
                          "eselfref {}) -- pe + E_self is the energy the forces integrate\n",
                     id, eself_qs ? "qs = q - q0" : "q (legacy physical-q basis)");
    else
      error->warning(FLERR, "samqeq: E_self EXCLUDED from pe/etotal (fix_modify {} energy no): thermo pe is NOT the energy "
                            "the forces integrate; wall targets, dH and dU derived from pe are incomplete by exactly f_{}",
                     id, id);
    if (thermo_energy && !eself_qs)
      error->warning(FLERR, "samqeq: eselfref q (legacy physical-q basis): reported etotal carries sum(eta*q0*q(t)), which is "
                            "not constant when q0 != 0 -- use `fix_modify {} eselfref qs` for the conserved functional", id);
    // Minimize::command sets whichflag = 2 BEFORE lmp->init() (minimize.cpp:52-57), so this fires once per minimize
    // and never for run/rerun. compute_scalar carries the folding (see its note for the hook choice).
    if (update->whichflag == 2 && gate_route() && gate_force) {
      if (thermo_energy)
        utils::logmesg(lmp, "samqeq minimize: E_X (the gated saddle's u-block energy, f_{}[{}]) is FOLDED into the fix scalar "
                            "and thus into pe and the minimizer's energy for this minimize: its forces carry "
                            "dE_X/dx (gateforce on), so the line search now sees pe + E_X. Thermo pe / f_{} printed during "
                            "the minimize = the MD-convention value + E_X; after it returns (and in MD) pe excludes E_X\n",
                       id, 4, id);   // E_X is f_id[4] (compute_vector)
      else
        error->warning(FLERR, "samqeq minimize: `fix_modify {} energy no` with the gate force on: the minimizer's energy "
                              "omits E_self AND E_X while its forces carry their gradients, so line searches are "
                              "inconsistent. Use `energy yes` (default) or `fix_modify {} gateforce off`", id, id);
    }
  }
  // gself: (re)fold the finite-width charge self-energy into eta from the eta0 backup.
  // Idempotent across run boundaries by construction -- eta is ALWAYS rebuilt from eta0 here, so toggling
  // gself off restores the bare param exactly and a second `run` never double-adds. Done before anything
  // below reads eta, so the solve diagonal (etaloc_diag_of) and the XL force see it, and compute_scalar /
  // the energy report include it through eself_diag_of (fix_qeq_sam_lr.cpp) -- earlier builds read
  // eta0 and pe missed 1/2 E_self Sum s^2. Off => eta == eta0 == the param, byte-identical.
  // Newton is wired into quartic_scf only (the plain lr BO path). The gated
  // saddle, the ACKS2 route and bondsoft run their own Picard loops, where the setting would be silently ignored.
  if (quartic_newton) {
    if (!lr_quartic)
      error->all(FLERR, "samqeq: `quartic_solver newton` needs the on-site quartic (fix_modify {} quartic ...)", id);
    if (lr_xl)   // XL propagates charges in initial/final_integrate and never reaches quartic_scf
      error->all(FLERR, "samqeq: `quartic_solver newton` does not apply under XL charge dynamics (fix_modify {} xl): XL never "
                        "runs the quartic solve", id);
    if (lr_ewald == 0 || lr_ewald == 3 || lr_bondsoft)
      error->all(FLERR, "samqeq: `quartic_solver newton` is implemented for the plain long-range path only; the gated "
                        "(lr_ewald 3), ACKS2 (lr_ewald 0) and bondsoft solves run their own Picard loop");
    if (aspc_on && !(quartic_prox > 0.0) && comm->me == 0)   // (the wall-Newton bundle below lifts this)
      error->warning(FLERR, "samqeq: `quartic_solver newton` with ASPC on applies only to the warm-up/full quartic solves; "
                            "steps on the ASPC-quartic light path keep its predictor+corrector");
  }
  // Wall fix (fix_qeq_sam.h at quartic_prox): the bundle needs Newton (its proximal term and the Newton-form
  // corrector ride on apply_quartic_eta's Newton pass) and is meant for a one-sided wall; every other combination is
  // either refused or warned so it can never be silently inert.
  if (quartic_prox > 0.0) {
    if (!lr_quartic)
      error->all(FLERR, "samqeq: `quartic_prox` needs the on-site quartic (fix_modify {} quartic ...)", id);
    if (!quartic_newton)
      error->all(FLERR, "samqeq: `quartic_prox` needs `fix_modify {} quartic_solver newton` (the proximal term and the "
                        "Newton-form ASPC corrector live on the Newton pass)", id);
    if (use_minres && comm->me == 0)
      error->warning(FLERR, "samqeq: `quartic_prox` with `solver minres`: the over-polarisation discard guard lives in the CG "
                            "path only; the proximal term still applies");
    if (quartic_qref <= 0.0 && comm->me == 0)
      error->warning(FLERR, "samqeq: `quartic_prox` is meant for a one-sided wall (`quartic ... qref > 0`, flat inside "
                            "|q| < qref); this deck's quartic is centred and already has curvature everywhere");
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: wall-Newton bundle ACTIVE: P={:.4g} per e^2 on the quartic-group rows (fixed point "
                          "unchanged, up to {} doublings), Newton-form ASPC corrector on the shift-free residual scale{}, "
                          "wall-row consistency reject at max|D| > {:.3g} eV/e, corrector reject -> quartic_scf, freeze != "
                          "converged\n",
                     quartic_prox, quartic_prox_maxdbl, aspc_on ? "" : " (aspc off: warm-up/full solves only)", quartic_prox_dmax);
  } else if (lr_quartic && quartic_qref > 0.0 && aspc_on && comm->me == 0)
    error->warning(FLERR, "samqeq: one-sided quartic wall + ASPC without `quartic_prox`: inside |q| < qref the wall has no "
                          "curvature, a rejected corrector commits a single linear solve with the wall absent, and a frozen "
                          "inner solve reads as converged. If the wall rows are soft, use "
                          "`quartic_solver newton` + `fix_modify {} quartic_prox <P>`", id);
  anh_q0shift_init();   // Picard q0 shift (needs lr_quartic, the q0 reference, q0, lr_xl settled)
  // ASPC is first-order
  // DISSIPATIVE in a metal cell -- the metal's near-singular slosh mode leaves the capped corrector far from the BO
  // charges and the fallback BO solves bleed energy (Li(100) econserve -1.04 eV/ps vs +0.02 with aspc off; Ag/NaF
  // -4065 K/ns at k=2). Say so at init; the deck stays the user's call.
  // etaloc sub-options are read only where cluster levels are built -- `etaloc diagonal on`, or the
  // gas / gated / bondsoft solves (the same test as etaloc_resolve_edges' notice). Elsewhere they are silently inert.
  if (!etaloc_subopts.empty() && !(lr_etaloc || lr_ewald == 0 || lr_ewald == 3 || lr_bondsoft == 1) && comm->me == 0)
    error->warning(FLERR, "samqeq: etaloc sub-option(s){} set, but `etaloc diagonal` is off and this solve path builds "
                          "no cluster levels -- they have NO EFFECT and the solve uses the bare eta[type] diagonal. Add "
                          "`fix_modify {} etaloc diagonal on` if the screened diagonal is intended", etaloc_subopts, id);
  etaloc_resolve_edges();   // graph-edge criterion (distance | topology), with the user notice
  // The topology-edge ghost pack (pack_flag 17) ships NB12+1 doubles
  // per atom and the etaloc force reverse (pack_flag 16) ships 3, but the fix declares comm_forward = comm_reverse = 2
  // (fix_acks2_sam.cpp), and Comm sizes its buffers from these. Both relied on slack (BUFFACTOR 1.5 over size_border;
  // size_reverse 3). Declare the real sizes; modify->init() runs before comm->init(). Buffer sizes only, messages unchanged.
  if (etaloc_edges_eff == 1 || etaloc_gself_rule_on()) comm_forward = MAX(comm_forward, NB12 + 1);   // the unbonded test reads nb12 on ghosts
  if (lr_etaloc && etaloc_force) comm_reverse = MAX(comm_reverse, 3);
  // add_gate_forces ships its ghost forces through the same pack_flag-16 reverse (3 doubles); the buffer size
  // follows the route, not a fix_modify keyword (thermo_virial is raised in post_constructor -- compute init precedes
  // fix init). Inert on every other route (gate_route() false => byte-identical). The ghost gate susceptibility
  // Lambda goes back through the pack_flag-6 reverse, 1 double per ghost, inside this declared 3 (no new comm size, no
  // new forward comm -- the lesson).
  if (gate_route() && gate_force) comm_reverse = MAX(comm_reverse, 3);
  gate_warn_chain = 0;      // the eta_loc chain-term message (INFO applied / WARNING omitted) is once per run
  // per-run warning budgets and ASPC accuracy counters restart with every run
  nwarn_ridge = nwarn_overpol = nwarn_picard = 0; cg_nonconv = 0;
  aspc_nabove = aspc_nabove_run = 0; aspc_above_warned = 0;
  // the etaloc floor's per-run tallies and census
  nwarn_floor = 0; floor_passes = floor_site_band = floor_site_plat = 0; floor_census_done = 0; etaloc_cap_reset_run();   // cap census per run
  floor_band_run.clear(); floor_plat_run.clear(); r0note_want = 1;
  if (lr_etaloc && etaloc_floor > 0.0 && comm->me == 0)
    utils::logmesg(lmp, "samqeq: etaloc floor {:.3f} eta0 (band {:.3f}) active{}; "
                        "single-atom fragments: {} (`fix_modify {} etaloc floor off` restores "
                        "the raw Schur hardness)\n",
                   etaloc_floor, etaloc_fband, etaloc_floor_xbit ? " outside the excluded group" : "",
                   etaloc_floor_ions ? "floored (`ions on`)"
                   : (atom->molecule == nullptr)
                       ? "exemption INACTIVE (no molecule IDs; use `exclude <group>` for ions)" : "exempt",
                   id);
  if (eta0) {
    const int nt = atom->ntypes;
    for (int t = 1; t <= nt; t++) {
      eta[t] = eta0[t];
      // skip types excluded by `gself ... types <...>` (see the header note: the self-energy is
      // a lattice regulariser and a double count on a molecular site).
      if (gself_flag && gself_type && t < gself_ntype && !gself_type[t]) continue;
      if (gself_flag) {
        // width: explicit, else the type's own PQEq Gaussian (gamma is Rc under shield pqeq;
        // alpha = lambda/(2 Rc^2) => width = Rc/sqrt(lambda)). E_self = K_e*sqrt(2 alpha/pi), in eV/e^2,
        // converted to native deck energy with ev_scale (eta is native-unit).
        double w = gself_width > 0.0 ? gself_width : gamma[t]/sqrt(shield_lambda);
        if (w <= 0.0) error->all(FLERR, "samqeq gself: non-positive Gaussian width for type {} (gamma={})", t, gamma[t]);
        const double alpha = 0.5/(w*w);
        eta[t] += 14.399645*sqrt(2.0*alpha/MathConst::MY_PI)*ev_scale;
      }
    }
    if (gself_flag && comm->me == 0) {   // logmesg writes screen AND log; `&& screen` hid it under -screen none
      std::string line = "samqeq: gself on-site self-energy per type (eV/e^2, added to eta; 0.000 = excluded):";
      for (int t = 1; t <= nt; t++) line += fmt::format(" {}:{:.3f}", t, (eta[t]-eta0[t])/ev_scale);
      utils::logmesg(lmp, line + "\n");
    }
  }
  FixQEqBaseSam::init();

  // invalidate the build_molinv cache at every run start (init() runs on all ranks at each `run`) —
  // covers deck-level changes between runs that no in-code hook can see (`set ... mol`, group edits,
  // delete_atoms/create_atoms). Cost: one full (uncached) rebuild on the first solve of each run.
  molinv_valid = 0;
  etaloc_molres_valid = 0;   // the molcharge reservoir table follows the same per-run contract

  // recip_self (lr_self_meas) is purely a function of the PPPM grid {nx,ny,nz}_pppm + g_ewald. It is
  // (re)calibrated lazily in pre_force ONLY when that signature changes (grid_changed()) -- NOT blanket-reset
  // every run. The old blanket per-run reset forced a recip_self recalibration inside setup_pre_force,
  // whose compute_vector/particle_map runs BEFORE kspace->setup() (verlet.cpp ordering) on a not-yet-finalized
  // grid + stale end-of-run atom positions -> "Out of range atoms - cannot compute PPPM" on an in-memory 2nd
  // run, and (latent) measured the OLD grid on an NPT resize. Signature-gating fixes both. See grid_changed().

  // Local-level clusters (compute_local_levels) need each atom's COMPLETE neighborhood within
  // r_loc. The base charge-solve list is HALF (REQ_NEWTON_OFF): atom i carries only the pairs
  // ASSIGNED to it, so its cluster is incomplete AND decomposition-dependent (different on each
  // proc layout) -> proc-unstable eta_loc / gate. Request a separate FULL list (id 1) used ONLY by
  // compute_local_levels; the half list (id 0) still drives compute_H/compute_X (the matvec
  // symmetrizes, so half is correct there). r_loc must be <= the neighbor cutoff for completeness.
  neighbor->add_request(this, NeighConst::REQ_FULL)->set_id(1);

  // Molecule-optional solve: without molecule IDs (atom_style charge) build_molinv/project_neutral
  // treat every in-group atom as fragment 0 -> ONE global fragment -> the projector enforces GLOBAL
  // charge neutrality (the standard QEq constraint for a bare solid). The Huckel frontier amplitudes
  // (per-fragment diagonalization) genuinely need per-fragment structure and stay fenced.
  if (lr_ewald && !atom->molecule_flag) {
    if (gate_overlap == 2)
      error->all(FLERR, "fix_modify gateoverlap orbital (Huckel amplitudes) requires molecule IDs; "
                        "use a molecular atom_style");
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: no molecule IDs -> one global fragment "
                          "(global charge-neutrality constraint)\n");
  }


  // shield slater: (re)build the per-type-pair J(r) tables. Unconditional on every init() while active (see
  // build_slater_tables()'s header comment for why that IS the "rebuild if swb changes" policy). Placed before
  // the lr_ewald/DSF branch below only so the guard there can assume the tables (if needed) already exist.
  if (shield_gauss == SHIELD_SLATER) build_slater_tables();

  // iondamp path guards (mirror the slater DSF guard: error on silent-no-op combinations).
  // lr_ewald=1 treats INTER pairs (which is what ion-ion pairs are) as bare 1/r without ever calling
  // shielded_coulomb() for them; plain DSF (lr_ewald=0, lr_alpha>0) computes erfc/r-shift directly and never
  // calls shielded_coulomb()/calc_Hval() at all -- in both, iondamp would be silently inert. Supported paths:
  // lr_ewald>=2 (full/gated Ewald + `fix_modify cutoff on` taper) and the legacy gas path (lr_ewald=0,lr_alpha=0).
  if (lr_iondamp) {
    if (lr_ewald == 1)
      error->all(FLERR, "samqeq: fix_modify iondamp is not supported with lr_ewald=1 (inter-molecular -- i.e. "
                        "ion-ion -- pairs are BARE 1/r there, never shielded); use lr_ewald>=2");
    if (!lr_ewald && lr_alpha > 0.0)
      error->all(FLERR, "samqeq: fix_modify iondamp is not supported with plain DSF (lr_alpha>0, lr_ewald=0) -- "
                        "that branch never calls the shielded kernel; supported paths are lr_ewald>=2 and the "
                        "legacy gas path (lr_ewald=0, lr_alpha=0)");
    // a fix/pair iondamp SPLIT is silent otherwise -- the
    // solve equilibrates on the damped kernel while the forces/energy ride the undamped one (or vice versa).
    // Cross-check this fix's table against the coul/shield/intra pair's settings and WARN on any mismatch
    // (warning, not error: legacy-gas / taper decks may legitimately carry force consistency elsewhere).
    if (comm->me == 0) {
      // exact=0, NOT 1. `-sf kk` stores the style name WITH its suffix ("coul/shield/intra/kk"),
      // which an exact match misses -> pair_match returns nullptr -> this whole check silently no-opped
      // on every device deck. (iondamp itself is host-only, so this mainly fixes the "no pair found"
      // arm.)
      auto *csp = dynamic_cast<PairCoulShieldIntra *>(force->pair_match("coul/shield/intra", 0));
      if (!csp)
        error->warning(FLERR, "iondamp: no pair coul/shield/intra found -- the pair FORCES/ENERGY are not "
                              "damped (solve<->force inconsistency) unless another route provides them");
      else {
        int nbad = 0;
        for (int i = 1; i <= atom->ntypes; i++)
          for (int j = i; j <= atom->ntypes; j++)
            if (iondamp_b[i][j] != csp->iondamp_bget(i, j) ||
                (iondamp_b[i][j] > 0.0 && iondamp_n[i][j] != csp->iondamp_nget(i, j))) nbad++;
        if (!csp->iondamp_active() || nbad)
          error->warning(FLERR, "iondamp: fix_modify and pair coul/shield/intra iondamp settings DISAGREE for "
                                "{} type pair(s) (pair iondamp {}) -- solve and forces see different ion-ion "
                                "kernels; make both carry the same `iondamp <I> <J> <b> [<n>]`",
                                nbad, csp->iondamp_active() ? "on" : "OFF");
      }
    }
  }


  // assert the pair<->fix shielding-kernel channels (range/mode/lambda/2s), plus SCOPE.
  // Placed AFTER build_slater_tables() above — the range residual evaluates shielded_coulomb(), which
  // reads slater_tabs when the Slater kernel is active.
  push_shield_pairs();          // per-pair shielding radii -> pair style (before the consistency check)
  check_shield_consistency();

  // refuse `fix drude` (see the header note). Placed beside the shielding check because it is the same
  // class of pair<->fix inconsistency — there the two sides integrate different kernels, here the solve
  // and the forces would see different CHARGE SETS.
  check_drude_consistency();

  // The same guard, generalized to plain fixed-charge ions outside the solve group
  // (no `fix drude` involved). See the function's header note for the evidence and the escape hatches.
  check_ionfield_consistency();

  // --- long-range (DSF) setup: off-diagonal shift constants (f_shift, e_shift) matching pair coul/dsf ---
  // NOTE: the Wolf SELF-term (qqrd2e*(e_shift+2α/√π), ~3.3 eV) is intentionally NOT folded into eta:
  //   it over-softens water's tight intramolecular hardness -> the charge-transfer mode goes negative
  //   (indefinite) -> solve diverges. It is position-independent (zero force, zero virial) so it does
  //   NOT affect density/pressure. We keep the BARE eta diagonal (stiff, PD) + DSF off-diagonals, exactly
  //   as the working coul/shield path (which also has no self-term). Pair forces: coul/dsf (e_self there
  //   is a per-atom energy offset with no force; harmless for dynamics/pressure). [Energy conservation of
  //   the absolute NVE energy may need NVT or a self-term-free DSF pair; revisit for entropy if it drifts.]
  if (lr_ewald) {
    // Route B: full Ewald, reciprocal IN the matvec. Real-space = plain erfc(g_ewald r)/r in compute_H;
    // reciprocal applied each matvec via PPPMSamqeq::compute_vector, with the MEASURED grid self
    // (calibrate_recip_self) subtracted so the diagonal stays = eta (NOT the analytic 2g_ewald/√π, which is
    // wrong on the finite PPPM grid). See add_reciprocal. The bare-eta diagonal (Ewald/Wolf self deliberately
    // omitted, see the DSF block above) is what keeps the operator PD — necessary but NOT
    // sufficient: the near-critical soft mode is the OFF-diagonal collective k=0 reciprocal coupling, which only
    // a real-space cutoff (`fix_modify chg cutoff on`) or ACKS2 (lr_ewald=3) removes/gaps.
    if (!force->kspace)
      error->all(FLERR, "samqeq lr_ewald requires kspace_style pppm/samqeq + an lj/cut/coul/long pair");
    eksp = dynamic_cast<SamqeqKspace *>(force->kspace);   // CPU pppm/samqeq OR device pppm/samqeq/kk
    if (!eksp)
      error->all(FLERR, "samqeq lr_ewald requires kspace_style pppm/samqeq[/kk] (provides compute_vector)");
    lr_pppm = dynamic_cast<PPPM *>(force->kspace);   // SAME object; PPPM base exposes the grid dims for grid_changed()
    lr_alpha = force->kspace->g_ewald;      // erfc damping == the kspace Ewald split
    e_shift = f_shift = 0.0;                 // no DSF shift in Ewald mode (reciprocal completes 1/r)
    if (comm->me == 0 && screen)
      utils::logmesg(lmp, "samqeq: long-range EWALD (reciprocal-in-matvec) on (alpha=g_ewald={:.4f}, "
                          "swb={:.2f}); pair MUST be lj/cut/coul/long + kspace pppm/samqeq\n", lr_alpha, swb);
    if (lr_ewald == 3 && gateguard) gateguard_init_table();   // GATE-GUARD: per-type-pair resonance table (rank 0)
    // the solve truncates its real-space erfc(g r)/r at swb, while the pair's coul/long keeps it to its own
    // cutoff. A shorter swb drops erfc(g swb)/swb per pair from the operator, which the forces/energy still carry: the charges
    // then minimise a different functional than pe (a double-layer cell: swb 8 vs coul/long 10 at g 0.30, ~1.2e-3 eV/e^2 per pair
    // -- beyond the shieldcheck RANGE tolerance, which watches coul/shield/intra only). Looked up by sub-style (partial
    // match, so /kk counts) -- never through the hybrid's own extract, which aborts when sub-style cutoffs differ.
    if (comm->me == 0) {
      int dim = 0; double *pc = nullptr;
      if (Pair *pl = force->pair_match("coul/long", 0)) pc = static_cast<double *>(pl->extract("cut_coul", dim));
      if (pc && dim == 0 && fabs(*pc - swb) > 1.0e-6) {
        const double rt = MIN(*pc, swb);
        const double drop = force->qqrd2e*erfc(lr_alpha*rt)/rt;   // kernel the shorter side omits at its truncation radius
        error->warning(FLERR, "samqeq: solve cutoff swb ({:.4g}) != pair coul/long cutoff ({:.4g}) under kspace: the real-space "
                              "Ewald kernel erfc(g r)/r is {:.3g} energy/e^2 per pair at r = {:.4g} (g_ewald {:.4f}), kept by one "
                              "side and dropped by the other, so the charges do not minimise the reported energy. Set the "
                              "coul/long cutoff equal to swb", swb, *pc, drop, rt, lr_alpha);
      }
    }
  } else if (lr_alpha > 0.0) {
    // shield slater is untested combined with plain DSF: compute_H's DSF branch (below) computes
    // erfc(αr)/r-e_shift-r*f_shift directly and NEVER calls shielded_coulomb() at all, so `shield slater` would
    // silently have ZERO effect here (confusing, and this combination was never validated) -- error instead.
    if (shield_gauss == SHIELD_SLATER)
      error->all(FLERR, "samqeq: fix_modify shield slater is not supported with plain DSF (lr_alpha>0, "
                        "lr_ewald=0) -- supported paths are lr_ewald>=2 (full/gated Ewald), `fix_modify cutoff "
                        "on` (taper-cutoff), and the legacy gas path (lr_ewald=0, lr_alpha=0)");
    double a = lr_alpha, rc = swb;
    double erfcc = erfc(a*rc), erfcd = exp(-a*a*rc*rc);
    f_shift = -(erfcc/(rc*rc) + 2.0*a/MY_PIS*erfcd/rc);
    e_shift = erfcc/rc - f_shift*rc;
    if (comm->me == 0 && screen)
      utils::logmesg(lmp, "samqeq: long-range DSF on (alpha={:.3f}, swb={:.2f}); bare eta diagonal "
                          "(no self-term); pair MUST be coul/dsf {:.3f} {:.2f}\n", a, rc, a, rc);
  }

  // ★ Placed here,
  // after lr0_ewald_remap() (first line of init) and after the long-range block above, so lr_ewald is the effective route and
  // lr_alpha is final (g_ewald on every kspace route). Error/log text only: no number moves through this block.
  {
    const bool gas_route = (lr_ewald == 0 && lr_alpha <= 0.0);       // gas route: header lr_ewald 0, no kspace (calc_Hval H)
    const bool dsf_route = (lr_ewald == 0 && lr_alpha > 0.0);         // DSF: header lr_alpha > 0 (also the ACKS2 saddle)
    const std::string route_name = route_label(lr_bondsoft, lr0_remapped, lr_ewald, lr_alpha);
    // the route refusals (route_refusals, top of this file). Also called from setup_pre_force;
    // `run N pre no` reaches neither, and is covered by route_guard().
    route_refusals(error, id, lr_ewald, lr_bondsoft, lr0_remapped, lr_alpha); xl_route_refusals(error, id, lr_ewald, lr_bondsoft, lr_xl);
    route_dirty = 0; route_inited = 1; route_kspace = force->kspace;   // the route this init derived
    {  // the object's serial too (a re-issued same-style kspace reuses the address)
      const SamqeqKspace *sk = force->kspace ? dynamic_cast<const SamqeqKspace *>(force->kspace) : nullptr;
      route_kspace_serial = sk ? sk->samqeq_kspace_serial() : 0L;
    }
    saddle_pins_step = -1;   // each run prints its own step-0 SADDLE-PINS line
    if (comm->me == 0) {
      // the gas route's operator, stated every init (logmesg, not a warning: run-0 loops hit the cap).
      if (gas_route) {
        const char *kern = shield_gauss == SHIELD_SLATER ? "Slater" : (shield_gauss == SHIELD_GAUSSIAN ? "Gaussian" : "cbrt");
        utils::logmesg(lmp, "samqeq: fix {} is on the GAS route (param header lr_ewald 0, no kspace): the solve H and "
                            "the fixed-charge field are the {} kernel tapered 0 -> swb ({:.4g}); the pair styles are not tapered, "
                            "so the charges do not exactly minimise pe (taper {:.3f} at 3 A). Not equivalent to the periodic "
                            "Hamiltonian; converge it with a larger fix cutoff.\n", id, kern, swb, taper_poly(3.0));
      }
      // soft pins, on every route that actually solves the saddle (XL propagates charges instead).
      if (!lr_xl && (lr_ewald == 0 || lr_ewald == 3 || lr_bondsoft == 1)) {
        const char *fld = !ionfield_flag ? "off (no ionfield)"
                          : dsf_route ? "none (DSF: not built)"
                          : (lr_nrecip || gas_route) ? "real-space, tapered" : "real + reciprocal";
        const std::string mid = lr_bondsoft
          ? std::string("the bondsoft X block has no fragments: only the total charge is constrained")
          : fmt::format("fragment (molecule) nets are SOFT, held by the closed gate and xreg ({:.3g}), not by a constraint: "
                        "net = sum q0 + charge through open channels + (xreg+ridge)*sum u", xreg);
        utils::logmesg(lmp, "samqeq: fix {} solves on the ACKS2 saddle ({}): {}. Exact pins exist on lr_ewald 1|2 only. "
                            "Fixed-charge field: {}.\n", id, route_name, mid, fld);
      }
    }
  }

}

/* ----------------------------------------------------------------------
   check_shield_consistency(). Assert that the pair style (which owns forces/energy) and
   this fix (which owns the charge solve) agree on the shielding kernel. The two select it INDEPENDENTLY
   and, before this check, nothing compared them: a deck could integrate forces from erf(α_ij r)/r while
   equilibrating charges against 1/∛(r³+1/γ³), or truncate the correction at 5 Å on one side and 8 Å on
   the other — silently, with plausible-looking output. The latter IS the bug (thermostat-off melt
   NVE -> 12,400 K in 4.5 ps). See the declaration
   banner in fix_qeq_sam.h for the channels.

   ★ WHY THE RANGE CHANNEL IS A MAGNITUDE TEST, NOT `cut == swb`. A cutoff difference only matters to the
   extent the correction (J − 1/r) is still nonzero where one side stops applying it. That depends entirely
   on the kernel and the col-4 parameters, and it spans FIVE orders of magnitude across this project:

     deck family kernel, col4 cut/swb residual at r_trunc
     TIP4P-FQ liquid (Rick zetas) slater z 3.08 5 / 10 0.00001 eV/e² physically nil
     Gaussian-kernel water pqeq Rc 0.5 5 / 8 0.0001 eV/e² nil
     SPC-FQ water cbrt γ 1.11 5 / 10 0.0056 eV/e² nil
     gated-Ewald CT complex cbrt γ 1.0 5 / 10 0.0076 eV/e² nil <- worst PASS
     ---------------------------------------------------------- tol 0.02 -------
     cbrt-kernel electrolyte cbrt γ 0.25 8 / 12 0.0693 eV/e² <- nearest FAIL
     ether electrolyte cbrt γ 0.2171 8 / 12 0.1018 eV/e²
     ionic melts (wide Gaussians) pqeq Rc 1.856 5 / 8 0.5616 eV/e² melt runaway

   Exact equality would reject nearly every deck -- every example and the whole Kokkos test set -- to catch
   the family that is genuinely broken. The residual test instead leaves a 7.4x gap between the worst
   passing deck (0.0076) and the nearest failing one (0.0693), with the default tolerance roughly
   geometrically between them, and 74x to the ionic-melt case; the regression suite is untouched. cut == swb passes unconditionally (both sides truncate
   identically => they cannot disagree; a large SHARED discontinuity there is an energy-conservation
   matter for `taper`, not a force<->solve inconsistency).
-------------------------------------------------------------------------*/

void FixQEqSam::check_shield_consistency()
{
  // exact=0: under `-sf kk` the style name carries a /kk suffix ("coul/shield/intra/kk"), which an exact
  // match misses -- that is why the older iondamp/shield-taper cross-checks silently no-op on device decks.
  auto *csp = dynamic_cast<PairCoulShieldIntra *>(force->pair_match("coul/shield/intra", 0));

  if (!shieldchk_on) return;
  // plain DSF (lr_alpha>0, lr_ewald=0) computes erfc(αr)/r − shift inline in compute_H and never calls
  // shielded_coulomb() at all, so this fix carries no shielding kernel to disagree about. (Reached BEFORE
  // the lr_ewald block below overwrites lr_alpha with g_ewald, so this reads the fix_modify-set DSF alpha.)
  if (!lr_ewald && lr_alpha > 0.0) return;

  if (!csp) return;   // file-mode / legacy-gas decks carry no pair-side correction: nothing to compare

  const char *kname[3] = {"cbrt", "gaussian", "slater"};   // was "pqeq"
  const int pmode = csp->shield_mode_get();
  std::string bad;

  // --- channel 2: kernel MODE ---
  if (pmode != shield_gauss)
    bad += fmt::format("\n  MODE   pair `{}` vs fix `{}`", kname[pmode], kname[shield_gauss]);

  // --- channel 3: PQEq lambda. Previously the pair had NO lambda keyword, so any deck that retuned it on
  // the fix was guaranteed inconsistent with no legal way to fix it; `pair_style ... lambda <val>` now exists.
  if (pmode == shield_gauss && shield_gauss == SHIELD_GAUSSIAN &&
      fabs(csp->shield_lambda_get() - shield_lambda) > 1.0e-12)
    bad += fmt::format("\n  LAMBDA pair {:.6f} vs fix {:.6f}", csp->shield_lambda_get(), shield_lambda);
  if (pmode == shield_gauss && shield_gauss == SHIELD_GAUSSIAN) {   // channel 5: per-pair radius table
    std::string t;
    for (int i = 1; i <= atom->ntypes; i++)
      for (int j = i; j <= atom->ntypes; j++) {
        const double rf = shield_rpair ? shield_rpair[i][j] : 0.0, rp = csp->shield_rpair_get(i, j);
        if (fabs(rf - rp) > 1.0e-12) t += fmt::format(" ({},{}) pair {:.4f}/fix {:.4f}", i, j, rp, rf);
      }
    if (!t.empty()) bad += "\n  RPAIR " + t;
  }

  // --- channel 4: Slater per-type 2s/1s form-factor flags ---
  if (pmode == shield_gauss && shield_gauss == SHIELD_SLATER && is2s) {
    std::string t;
    for (int i = 1; i <= atom->ntypes; i++)
      if ((csp->shield_is2s_get(i) != 0) != (is2s[i] != 0))
        t += fmt::format(" {}(pair {}/fix {})", i, csp->shield_is2s_get(i) ? "2s" : "1s",
                         is2s[i] ? "2s" : "1s");
    if (!t.empty()) bad += "\n  2S     type" + t;
  }

  // --- channel 1: RANGE, by residual magnitude (see the banner above) ---
  const double pcut = csp->shield_cut_get();
  if (pmode == shield_gauss && fabs(pcut - swb) > 1.0e-9) {
    const double rt = MIN(pcut, swb);       // truncation radius: beyond it ONE side keeps correcting
    double worst = 0.0;
    int wi = 0, wj = 0;
    for (int i = 1; i <= atom->ntypes; i++) {
      if (gamma[i] <= 0.0) continue;        // types absent from the param file (col 4 is a radius/exponent:
      for (int j = i; j <= atom->ntypes; j++) {          // 0 is "not parameterised", and would divide by 0)
        if (gamma[j] <= 0.0) continue;
        const double d = fabs(shielded_coulomb(i, j, rt) - 1.0/rt);
        if (d > worst) { worst = d; wi = i; wj = j; }
      }
    }
    // -> eV per unit charge pair: qqrd2e is in native deck units, ev_scale converts real->eV (metal: 1.0),
    // so the tolerance means the same physical thing in both unit styles.
    worst *= force->qqrd2e / ev_scale;
    if (worst > shieldchk_tol)
      bad += fmt::format("\n  RANGE  pair cutoff {:.4g} vs fix swb {:.4g} -- the shielding correction is "
                         "still {:.4g} eV/e^2 at r = {:.4g} (tol {:.4g}; worst type pair {}-{}, col4 "
                         "{:.4g}/{:.4g})", pcut, swb, worst, rt, shieldchk_tol, wi, wj, gamma[wi], gamma[wj]);
    // Below the tolerance the split is still real (one slab test: 0.0056 eV/e^2 left E_H - pe
    // ~ 0.043 eV), so a residual PASS now says so. Warning, not error: most canonical decks run csi 5 / swb 10-12.
    // 1e-6 A admits the swb - 1e-7 convention.
    else if (fabs(pcut - swb) > 1.0e-6 && comm->me == 0)
      error->warning(FLERR, "samqeq: shieldcheck RANGE: pair coul/shield/intra cutoff {:.10g} != fix {} swb {:.10g}; "
                     "residual {:.3g} eV/e^2 at r = {:.4g} is under tol {:.4g}, but forces are not the exact gradient "
                     "of the solved energy -- set the pair cutoff to {:.10g}",
                     pcut, id, swb, worst, rt, shieldchk_tol, swb - 1.0e-7);
  }

  // --- channel 5: SCOPE, i.e. WHICH pairs each side corrects. The pair style corrects the
  //   set selected by its `all` keyword (intra_only=0 -> every pair in cutoff; 1 -> same-molecule
  //   only). The solve's set is fixed by lr_ewald, which comes from the param-file header and NOT
  //   from the deck: lr_ewald>=2 shields every pair in the H-block, lr_ewald==1 shields only
  //   same-molecule pairs and leaves inter bare (compute_H, the lr_ewald==2||3 branch vs the
  //   lr_ewald==1 branch). The two are configured in different files and nothing compared them.
  //
  //   ★ WHY THIS ONE IS AN EQUALITY TEST WHERE `RANGE` IS A MAGNITUDE TEST. Range asks how much
  //   correction is left where one side stops applying it, and that is a genuine matter of degree
  //   (five orders of magnitude across this repo). Scope is not: with lr_ewald=2 and no `all`,
  //   EVERY intermolecular pair carries the correction in the charge matrix and none of it in the
  //   forces, at all separations including contact. There is no small-residual regime to tolerate.
  //
  //   Measured cost of the mismatch on examples/tip4pfq_liquid/in.tip4pfq_xl_slater (lr_ewald=2,
  //   no `all`): the solved charges are bit-identical either way -- the pair scope never enters the
  //   solve -- while pe moves and the LIQUID dipole moves 2.4631 +/- 0.0028 -> 2.3396 +/- 0.0014 D
  //   over three seeds, a 5% shift in a reported observable with no diagnostic anywhere. That is
  //   the same "converged residual on a neutral charge set proves nothing" signature as the other
  //   channels, reached from the deck rather than from the source.
  //
  //   Guarded to the Ewald paths (lr_ewald>=1). The legacy gas path (lr_ewald=0, lr_alpha=0)
  //   assembles its H-block through the base class and is not audited here; DSF already returned
  //   above. Override with `fix_modify <id> shieldcheck off`, as for every other channel.
  if (lr_ewald >= 1) {
    const int pair_all  = !csp->shield_intra_only();
    const int solve_all = (lr_ewald >= 2);
    if (pair_all != solve_all)
      bad += fmt::format("\n  SCOPE  pair corrects {} pairs, solve (lr_ewald={}{}) shields {} -- {}",
                         pair_all ? "ALL" : "INTRA-molecular", lr_ewald,
                         lr0_remapped ? ", remapped from the param header's 0 under kspace" : "",
                         solve_all ? "ALL pairs" : "INTRA-molecular pairs only",
                         lr0_remapped ? "add the `all` keyword to pair_style coul/shield/intra (a header-0 "
                                        "deck under a kspace solves with the lr_ewald 3 operator, which shields every "
                                        "pair, as the gas route's H always did; cutoff just below swb, e.g. 11.9999999 "
                                        "for swb 12; on a single-molecule gas deck `all` alone does not change pe)"
                         : solve_all ? "add the `all` keyword to pair_style coul/shield/intra, or set "
                                       "the param-file header's 6th field (lr_ewald) to 1"
                                     : "drop the `all` keyword from pair_style coul/shield/intra, or "
                                       "set the param-file header's 6th field (lr_ewald) to 2");
  }

  // --- channel 6: per-type-pair GAMMA + ASSIGNMENT. The pair takes its kernel
  //   parameter from its own pair_coeff lines; the solve takes it from param col 4. Nothing compared them:
  //   one canonical include shipped `pair_coeff * * coul/shield/intra 0.5` against glyme γ 0.25 for two
  //   months, so the solved charges were not stationary for pe (within-molecule ∂pe/∂q spread 0.75 eV/e rms;
  //   largest |ΔE| over 1 ps NVE on a 232-atom box 1.5 eV, 0.12 once matched).
  //   (a) ASSIGNMENT, every kernel: under hybrid/overlay an off-diagonal never given a coul/shield/intra
  //       pair_coeff is NOT assigned to this sub-style (the `* *` lines of the other sub-styles already mark it
  //       set, so no mixing happens) and carries BARE Coulomb while the solve shields it. Refused when the solve
  //       shields every pair (lr_ewald >= 2). Under intra scope (lr_ewald = 1) a type pair that never shares a
  //       molecule is bare on BOTH sides, which this check cannot see, so there it only warns.
  //   (b) cbrt γ_ij: the solve uses √(γ_i γ_j) (shielded_coulomb), no per-pair override. The kernel difference
  //       is largest at r = 0, where it equals |Δγ| (J(0) = γ), so a pair is refused when
  //       |Δγ|·qqrd2e/ev_scale > shieldchk_tol (eV per unit charge pair, as channel 1). A 4-digit `0.3536` for
  //       0.353553 (6.7e-4 eV/e²) passes; `* * 0.5` against glyme 0.25 (3.6 eV/e²) does not.
  //   (c) gaussian/slater: the pair's per-type diagonal (Rc resp. ζ) must equal the param col 4 to 1e-4
  //       relative; per-pair radius overrides are channel 5 (RPAIR).
  //   Types absent from the param file (γ ≤ 0) are skipped as in channel 1. `fix_modify <id> shieldcheck off`
  //   disables it, as every other channel.
  {
    auto *hyb = dynamic_cast<PairHybrid *>(force->pair);
    char kw[]  = "coul/shield/intra";
    char kwk[] = "coul/shield/intra/kk";
    const double toev = force->qqrd2e / ev_scale;
    int nwrong = 0, nunset = 0, ndiag = 0;
    std::string t, tu, td;
    for (int i = 1; i <= atom->ntypes; i++) {
      if (gamma[i] <= 0.0) continue;
      if (pmode == shield_gauss && pmode != SHIELD_CBRT) {
        const double gp = csp->shield_gamma_get(i, i);
        if (fabs(gp - gamma[i]) > 1.0e-4 * gamma[i]) {
          if (ndiag < 8) td += fmt::format(" type {} pair {:.6g}/param {:.6g}", i, gp, gamma[i]);
          ndiag++;
        }
      }
      for (int j = i; j <= atom->ntypes; j++) {
        if (gamma[j] <= 0.0) continue;
        const bool assigned = !hyb || hyb->check_ijtype(i, j, kw) || hyb->check_ijtype(i, j, kwk);
        if (!assigned) {
          if (nunset < 8) tu += fmt::format(" ({},{})", i, j);
          nunset++;
          continue;
        }
        if (pmode == SHIELD_CBRT && shield_gauss == SHIELD_CBRT) {
          const double gs = sqrt(gamma[i] * gamma[j]), gp = csp->shield_gamma_get(i, j);
          if (fabs(gp - gs) * toev > shieldchk_tol) {
            if (nwrong < 8) t += fmt::format(" ({},{}) pair {:.6g}/solve {:.6g}", i, j, gp, gs);
            nwrong++;
          }
        }
      }
    }
    if (nwrong > 0)
      bad += fmt::format("\n  GAMMA  {} type pair(s) with pair γ != solve √(γiγj) by more than tol {:.4g} eV/e^2:{}{}"
                         " -- give every type pair an explicit `pair_coeff i j coul/shield/intra √(γiγj)` from the "
                         "param col 4 (a single `* *` value is right only if every type has the same γ)",
                         nwrong, shieldchk_tol, t, nwrong > 8 ? " ..." : "");
    if (ndiag > 0)
      bad += fmt::format("\n  DIAG   {} type(s) whose pair {} parameter != param col 4:{}{}", ndiag,
                         kname[pmode], td, ndiag > 8 ? " ..." : "");
    if (nunset > 0) {
      const std::string m = fmt::format("{} type pair(s) have no coul/shield/intra pair_coeff, so the pair "
                                        "carries BARE Coulomb for them (UNASSIGNED=bare 1/r):{}{} -- give each an "
                                        "explicit pair_coeff", nunset, tu, nunset > 8 ? " ..." : "");
      if (lr_ewald >= 2) bad += "\n  UNSET  " + m;
      else if (comm->me == 0)
        error->warning(FLERR, "samqeq: {} (intra scope: harmless only if those types never share a molecule)", m);
    }
  }

  if (bad.empty()) return;

  error->all(FLERR, "samqeq: shielding-kernel MISMATCH between pair coul/shield/intra and fix {} -- the "
                    "pair FORCES/ENERGY and the charge SOLVE would use different kernels:{}\n"
                    "  fix  {}: swb {:.4g}, kernel {}\n"
                    "  pair coul/shield/intra: cutoff {:.4g}, scope {}, kernel {}\n"
                    "  Fix: make both sides agree -- match the pair cutoff to swb, and select the same "
                    "SET of pairs on both sides (pair `all` <-> param-file lr_ewald>=2). "
                    "Override with `fix_modify {} shieldcheck <tol>` "
                    "or `... shieldcheck off`.",
             id, bad, id, swb, kname[shield_gauss],
             pcut, csp->shield_intra_only() ? "intra" : "all", kname[pmode], id);
}

/* ----------------------------------------------------------------------
   check_drude_consistency(): refuse a deck with Drude shells. fix qeq/sam does not couple `fix drude` shells into
   the charge solve, so their charges would be present in the forces and absent from the solve.
-------------------------------------------------------------------------*/

void FixQEqSam::check_drude_consistency()
{
  for (int ifix = 0; ifix < modify->nfix; ifix++)
    if (strcmp(modify->fix[ifix]->style, "drude") == 0)
      error->all(FLERR, "fix qeq/sam does not support Drude shells (`fix drude`): the shell charges would be in the "
                        "forces and absent from the charge solve");
}


/* ----------------------------------------------------------------------
   check_ionfield_consistency() — the check_drude_consistency() guard, generalized to
   plain FIXED-CHARGE atoms (ions) outside the solve group.

   compute_H correctly skips non-group columns, so the Coulomb field of a fixed non-group charge
   reaches the solved charges ONLY through the RHS channel (add_fixed_charge_field), which is gated
   behind ionfield_flag. A deck whose solve group excludes a charged species therefore
   runs an inconsistent Hamiltonian: the ions are in the FORCES and the dynamics and ABSENT from the
   charge solve. Measured consequence (on a test system): moving Cl⁻ from 10.0 to 2.6 Å moved
   q_H by exactly 0.000000 e. 90 of 373 `fix qeq/sam` instances in one project were in this state,
   silently; detection from outside the code costs two runs.

   Escapes: `fix_modify <id> ionfield on` (couple the field) or `... ionfield off` (acknowledged
   ion-blind control).

   Error path only ⇒ byte-identical for every deck that passes. SEVERITY is a one-line change: to
   ship this as a warning instead of a hard error, replace the error->all(...) below with
   `if (comm->me == 0) error->warning(FLERR, ...)` (same message).
-------------------------------------------------------------------------*/

void FixQEqSam::check_ionfield_consistency()
{
  if (ionfield_explicit) return;                // the deck stated a choice and the fix_modify handler logged it

  bigint nout_local = 0;                        // fixed charged atoms OUTSIDE the solve group — exactly the
  int *mask = atom->mask;                       //   sources add_fixed_charge_field would use
  double *q = atom->q;
  for (int i = 0; i < atom->nlocal; i++)
    if (!(mask[i] & groupbit) && q[i] != 0.0) nout_local++;
  bigint nout = nout_local;
  MPI_Allreduce(&nout_local, &nout, 1, MPI_LMP_BIGINT, MPI_SUM, world);
  if (nout == 0) return;                        // no fixed charges outside the solve group -> nothing to say

  // ionfield is ON by default. Couple the field -- but never silently: a default that changes the solved
  // charges relative to older builds has to announce itself, or it is the same reading error this guard
  // exists to prevent. One line, rank 0, setup only.
  if (ionfield_flag) {
    if (comm->me == 0)
      error->warning(FLERR,
        "samqeq: {} fixed charged atom(s) lie outside the charge-solve group; their shielded field is coupled "
        "into the QEq right-hand side (ionfield ON by default). This supplies the ions' electrostatic field "
        "only -- necessary but NOT sufficient (~56% of the QM dipole response at contact). "
        "`fix_modify {} ionfield off` restores the ion-blind solve.", nout, id);
    return;
  }

  // Unreachable through fix_modify (`off` sets ionfield_explicit), kept as a backstop: if any future path
  // clears the flag without a stated choice, the old hard error still fires rather than going quiet.
  error->all(FLERR,
    "fix qeq/sam: {} fixed charged atom(s) lie OUTSIDE the charge-solve group, and their Coulomb field is\n"
    "  NOT in the QEq right-hand side. They are present in the FORCES and the dynamics and ABSENT from the\n"
    "  charge solve -- an inconsistent Hamiltonian: the solved charges cannot respond to them at all\n"
    "  (measured: moving Cl- 10.0 -> 2.6 A moved q_H by exactly 0.000000 e).\n"
    "  Previously this was silent by construction.\n"
    "  FIX:      fix_modify {} ionfield on     (fixed non-group charges' shielded field -> QEq RHS)\n"
    "  CONTROL:  fix_modify {} ionfield off    (run ion-blind ON PURPOSE; silences this error, logs the choice)\n"
    "  VERIFY either way: move or recharge a non-group ion and confirm the solved charges move.",
    nout, id, id);
}

/* ----------------------------------------------------------------------
   route the two neighbor lists: id 0 = the base HALF list (charge solve, member `list`);
   id 1 = the FULL list requested in init() (local-level clusters, member `list_full`).
-------------------------------------------------------------------------*/
void FixQEqSam::init_list(int id, NeighList *ptr)
{
  if (id == 0) list = ptr;
  else         list_full = ptr;
}

/* ----------------------------------------------------------------------
   parameter file:
     line 1 (header): gamma_align kappa_bond
     then one line per atom type: type chi eta gamma q0 eHOMO eLUMO
   (chi,eta,gamma are the usual qeq params: gamma = Coulomb shielding.
    eHOMO/eLUMO are the per-type MOLECULAR frontier levels (eV): eHOMO=−IP, eLUMO=−EA.
    By DEFAULT they are IGNORED (the gate derives the centre from per-type chi and the
    width from per-atom eta_loc) — supply placeholders (e.g. -7 3) and they stay inert.
    ★ `fix_modify ID gatelevels frontier` switches the gate to CONSUME them, so the
    gate centre = the Mulliken CT energy IP_donor−EA_acceptor (χ_gate=−(eHOMO+eLUMO)/2,
    η_gate=eLUMO−eHOMO). Only then must they be real molecular levels with eLUMO>eHOMO.)
-------------------------------------------------------------------------*/
void FixQEqSam::pertype_parameters(char *arg)
{
  reaxflag = 0;
  const int nt = atom->ntypes;
  memory->create(chi,   nt+1, "samqeq:chi");
  memory->create(eta,   nt+1, "samqeq:eta");
  memory->create(gamma, nt+1, "samqeq:gamma");
  memory->create(q0,    nt+1, "samqeq:q0");
  memory->create(c3_type, nt+1, "samqeq:c3_type");   // Phase B: per-type IP-staircase cubic on-site coeff
  memory->create(c4_type, nt+1, "samqeq:c4_type");   // Phase B: per-type IP-staircase quartic on-site coeff
  memory->create(ehomo, nt+1, "samqeq:ehomo");
  memory->create(chi_molshift, nt+1, "samqeq:chi_molshift");
  for (int i = 0; i <= nt; i++) chi_molshift[i] = 0.0;
  memory->create(elumo, nt+1, "samqeq:elumo");
  memory->create(is2s,  nt+1, "samqeq:is2s");   // shield slater per-type 2s/1s flag; default 0 (1s) below,
                                                // overridden by `fix_modify shield slater 2s <type>...`
  for (int i = 0; i <= nt; i++) is2s[i] = 0;

  if (comm->me == 0) {
    int *set = new int[nt+1];
    for (int i = 0; i <= nt; i++) { set[i]=0; chi[i]=eta[i]=gamma[i]=q0[i]=ehomo[i]=elumo[i]=0.0; c3_type[i]=c4_type[i]=0.0; }
    try {
      TextFileReader reader(arg, "samqeq parameters");
      // header line: gamma_align kappa_bond r_ov [r_loc] (r_loc optional, back-compat)
      char *hdr = reader.next_line();
      if (!hdr) throw TokenizerException("samqeq: missing header (gamma_align kappa_bond r_ov [r_loc])", "");
      ValueTokenizer hv(hdr);
      if (hv.count() < 3) throw TokenizerException("samqeq: header needs >=3 values", hdr);
      gamma_align = hv.next_double();
      kappa_bond  = hv.next_double();
      r_ov        = hv.next_double();
      r_loc       = hv.has_next() ? hv.next_double() : 2.5;   // default local-cluster radius (Ang)
      lr_alpha    = hv.has_next() ? hv.next_double() : 0.0;   // DSF damping (0 = legacy shielded long-range off)
      lr_ewald    = hv.has_next() ? (int)(hv.next_double()+0.5) : 0;  // 1 = full Ewald (erfc+reciprocal SCF)
      lr_ridge    = hv.has_next() ? hv.next_double() : 0.0;   // Tikhonov diagonal hardness (eV/e²): lifts the
                                                             // near-catastrophe soft mode so the solve stays
                                                             // bounded under wide (NVE) sampling (0 = off)
      r_bond      = hv.has_next() ? hv.next_double() : 2.6;   // LEGACY (distance bond cutoff; superseded by
                                                             // the graph exclusion below — kept for back-compat).
      // eta_loc conditioning: graph-BFS exclusion + PD eigenvalue floor (header values 9-11).
      // header-SUPPLIED values are native deck units; the omitted-value fallbacks are
      // eV-anchored internal defaults -> *ev_scale (energy-family: W-edge/eigenvalue-floor scales).
      graph_wedge   = hv.has_next() ? hv.next_double() : 0.8*ev_scale; // W-edge threshold (metallic ~0.25 vs covalent ~1.2 eV-scale)
      pd_lam_min    = hv.has_next() ? hv.next_double() : 0.6*ev_scale; // He_eff eigenvalue floor (perfect-screening limit)
      graph_hop_explicit = hv.has_next() ? 1 : 0; graph_hop_max = hv.has_next() ? (int)(hv.next_double()+0.5) : 3;  // drop 1-2/1-3/1-4 (hops 1..3); 0 = off. : explicit => `etaloc exclude hops` unless the keyword is set
      // per-type lines
      char *line;
      while ((line = reader.next_line(7))) {
        ValueTokenizer v(line);
        int it = v.next_int();
        if (it < 1 || it > nt) throw TokenizerException("samqeq: bad type", std::to_string(it));
        chi[it]=v.next_double(); eta[it]=v.next_double(); gamma[it]=v.next_double();
        q0[it]=v.next_double();
        ehomo[it]=v.next_double(); elumo[it]=v.next_double();   // molecular frontier levels; live only if gatelevels frontier
        // Phase B: optional columns 8/9 = IP-staircase cubic/quartic on-site coeffs (default 0 ⇒ plain
        // parabola ⇒ byte-identical for every existing 7-column param). next_line(7) still admits 7-col lines.
        c3_type[it] = v.has_next() ? v.next_double() : 0.0;
        c4_type[it] = v.has_next() ? v.next_double() : 0.0;
        set[it]=1;
      }
    } catch (EOFException &) {
    } catch (std::exception &e) { error->one(FLERR, e.what()); }
    for (int i = 1; i <= nt; i++) if (!set[i]) error->one(FLERR,"samqeq: missing params type {}",i);
    delete[] set;
  }
  MPI_Bcast(&gamma_align,1,MPI_DOUBLE,0,world); MPI_Bcast(&kappa_bond,1,MPI_DOUBLE,0,world);
  MPI_Bcast(&r_ov,1,MPI_DOUBLE,0,world);   MPI_Bcast(&r_loc,1,MPI_DOUBLE,0,world);
  MPI_Bcast(&lr_alpha,1,MPI_DOUBLE,0,world); MPI_Bcast(&lr_ewald,1,MPI_INT,0,world);
  lr_ewald_hdr = lr_ewald;   // the header route, kept for parse-time checks (lr_ewald may be remapped at init)
  MPI_Bcast(&lr_ridge,1,MPI_DOUBLE,0,world); MPI_Bcast(&r_bond,1,MPI_DOUBLE,0,world);
  MPI_Bcast(&graph_wedge,1,MPI_DOUBLE,0,world); MPI_Bcast(&pd_lam_min,1,MPI_DOUBLE,0,world);
  MPI_Bcast(&graph_hop_max,1,MPI_INT,0,world); MPI_Bcast(&graph_hop_explicit,1,MPI_INT,0,world);
  MPI_Bcast(chi,nt+1,MPI_DOUBLE,0,world);  MPI_Bcast(eta,nt+1,MPI_DOUBLE,0,world);
  MPI_Bcast(gamma,nt+1,MPI_DOUBLE,0,world);MPI_Bcast(q0,nt+1,MPI_DOUBLE,0,world);
  MPI_Bcast(ehomo,nt+1,MPI_DOUBLE,0,world);MPI_Bcast(elumo,nt+1,MPI_DOUBLE,0,world);
  MPI_Bcast(c3_type,nt+1,MPI_DOUBLE,0,world); MPI_Bcast(c4_type,nt+1,MPI_DOUBLE,0,world);  // Phase B

  if (gamma_align <= 0.0) error->all(FLERR,"samqeq: gamma_align must be > 0");
  if (r_ov <= 0.0)        error->all(FLERR,"samqeq: r_ov must be > 0");
  if (r_loc <= 0.0)       error->all(FLERR,"samqeq: r_loc must be > 0");
  if (lr_alpha < 0.0)     error->all(FLERR,"samqeq: lr_alpha must be >= 0");
  for (int itype = 1; itype <= nt; itype++)
    if (eta[itype] <= 0.0) error->all(FLERR,"samqeq: eta must be > 0 for type {}", itype);

  // backup the param eta so the DSF self-term can be (re)applied idempotently in init()
  memory->create(eta0, nt+1, "samqeq:eta0");
  for (int i = 0; i <= nt; i++) eta0[i] = eta[i];

  // q0 reference-charge field: needed only when some type carries a nonzero q0 (e.g. a PQEq core/shell
  // core q0=1.0). For q0=0 models (SPC-FQ, TIP4P-FQ, metals) the omitted field is identically zero -> skip it
  // entirely so those runs are byte-identical and pay no extra matvec. (See the lr RHS q0field term.)
  has_q0ref = 0;
  for (int i = 1; i <= nt; i++) if (q0[i] != 0.0) has_q0ref = 1;

  // Phase B: enable the charge-dependent (Picard) diagonal whenever any type carries IP-staircase coeffs,
  // so the solve routes through quartic_scf / ASPC-quartic even with no `fix_modify quartic` group. Every
  // existing param has c3/c4 = 0 ⇒ lr_quartic untouched ⇒ byte-identical. (A later fix_modify quartic still
  // works — it only ever turns lr_quartic ON.)
  for (int i = 1; i <= nt; i++) if (c3_type[i] != 0.0 || c4_type[i] != 0.0) {
    lr_quartic = 1;
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: IP-STAIRCASE on-site anharmonicity active (Phase B) — per-type c3/c4 give a "
                          "charge-dependent hardness eta_eff(q)=eta+1/2 c3 q+1/6 c4 q^2 via the Picard/ASPC-quartic "
                          "solve; oxidation state floats with q0+field from ONE element param set\n");
    break;
  }
}

/* ----------------------------------------------------------------------
   shielded_coulomb(ti,tj,r): the NET short-range Coulomb kernel for the lr_ewald=2/3 solve (and the
   fixed-charge field). Three forms, selected by shield_gauss (SHIELD_CBRT/PQEQ/SLATER, fix_qeq_sam.h):
     0 cbrt (default): J_shield = 1/∛(r³ + 1/γ³), γ = sqrt(gamma[ti] gamma[tj]) (param 4th col).
     1 PQEq: Gaussian-Gaussian overlap erf(α_ij r)/r, α_i = λ/(2 Rc_i²) (Rc = param 4th col
                         reinterpreted as the Gaussian core radius), α_ij = sqrt(α_i α_j/(α_i+α_j)).
     2 Slater: Rick's exact Slater-orbital Coulomb-overlap integral J(r) (JCP 101, 6141), read from
                         the per-(ti,tj) table built by build_slater_tables() (param 4th col reinterpreted as
                         the Slater exponent zeta, 1/Å; is2s selects the 1s/2s form factor per type).
   All three → 1/r at large r and are finite at r→0; the caller subtracts erf(g_ewald r)/r (the reciprocal adds
   it back), so the NET off-diagonal = this kernel. shield_gauss=0/1 reproduce the previous cbrt/Gaussian exactly
   (byte-id -- this function's cbrt/PQEq branches are untouched by the slater addition).
   iondamp: DESIGNATED type pairs (fix_modify iondamp; iondamp_b[ti][tj]>0) get the Tang-Toennies-damped
   kernel J_damp = f_n(b r)·J on top of whichever branch is active — applied HERE so every fix-side consumer
   (compute_H Ewald + taper, add_fixed_charge_field, field_diag, and through the H matrix: q0field/quartic-gate/XL/
   ASPC) sees the identical damped operator. lr_iondamp=0 (default) skips it ⇒ byte-identical; the
   three kernel branches themselves are untouched (identical expression trees for undamped pairs).
-------------------------------------------------------------------------*/
/* ----------------------------------------------------------------------
   ★ frontier-level accessor (compute samqeq/frontier). Returns the SAME shielded
   off-diagonal that compute_H assembles (J_shield x qqrd2e), in native energy units, so a
   per-fragment hardness matrix built from it is the solver's own operator rather than a
   re-derivation. Read-only, never called on a solve path => byte-identical.
-------------------------------------------------------------------------*/
/* ---- where the HOST-side per-step time goes when the solve runs on device.
   Enabled by SAMQEQ_HOST_TIME=1; the kokkos fix's own post_run chains to this. ----*/
void FixQEqSam::post_run()
{
  // The configuration the stored atom->q belongs to -- recorded only after a REAL solve in
  // this run: a `run 0` / rerun that kept stale charges (setup_skip allow) must not make the moved
  // geometry the reference, or a later `setup_skip error` would pass on charges nobody solved.
  if (qpos_solved) record_qpos(1);
  if (late_first_solve) { setup_force_solve = 0; late_first_solve = 0; }   // the forced first-setup solve ends here
  if (qpos_allow_quiet > 0 && comm->me == 0)
    error->warning(FLERR, "samqeq: {} further run-boundary setup(s) in this run/rerun kept STALE charges on a moved "
                          "geometry under `fix_modify {} setup_skip allow` (warned once above)", qpos_allow_quiet, id);
  qpos_nsetup = 0; qpos_allow_warned = 0; qpos_allow_quiet = 0;
  etaloc_cap_report_run();   // cap census run totals (collective, rank-uniform guard); etaloc floor run totals (global counts, accumulated after each levels pass's Allreduce)
  if (lr_etaloc && etaloc_floor > 0.0 && floor_passes > 0 && comm->me == 0) {
    std::string pb, pp;
    for (int k = 1; k < (int) floor_band_run.size(); k++) {
      if (floor_band_run[k] > 0) pb += fmt::format(" {}:{}", k, floor_band_run[k]);
      if (floor_plat_run[k] > 0) pp += fmt::format(" {}:{}", k, floor_plat_run[k]);
    }
    utils::logmesg(lmp, "samqeq: etaloc floor over {} levels passes: {} site-passes in the band (per type:{}), {} on "
                        "the plateau (per type:{})\n", floor_passes, floor_site_band, pb.empty() ? " -" : pb,
                   floor_site_plat, pp.empty() ? " -" : pp);
  }
  if (th_on != 1 || comm->me != 0 || th_steps == 0) return;
  const double other = th_solve - th_molinv - th_q0field - th_proj - th_cg;
  utils::logmesg(lmp, "samqeq HOST TIMING over {} solves\n"
                      "   qeq_solve total                {:8.3f} s\n"
                      "     build_molinv                 {:8.3f} s  {:5.1f}%\n"
                      "     q0 reference field           {:8.3f} s  {:5.1f}%\n"
                      "     project_neutral ({} calls)   {:8.3f} s  {:5.1f}%\n"
                      "     CG (device when engaged)     {:8.3f} s  {:5.1f}%\n"
                      "     everything else (RHS fill, calculate_Q, ASPC bookkeeping) {:8.3f} s  {:5.1f}%\n",
                 th_steps, th_solve,
                 th_molinv, 100*th_molinv/th_solve, th_q0field, 100*th_q0field/th_solve,
                 th_projcalls, th_proj, 100*th_proj/th_solve, th_cg, 100*th_cg/th_solve,
                 other, 100*other/th_solve);
}

double FixQEqSam::frontier_Jij(int ti, int tj, double r)
{
  return force->qqrd2e * shielded_coulomb(ti, tj, r);
}

double FixQEqSam::shielded_coulomb(int ti, int tj, double r)
{
  double J;
  if (shield_gauss == SHIELD_SLATER) {
    double dJdr;   // unused here (energy-only caller); compute_H/add_fixed_charge_field don't need the force form
                   // (the on-site quadratic solve has no r-dependent force term from this kernel by itself --
                   // the pair force consistency is carried entirely by pair_coul_shield_intra's OWN table eval)
    int idx = slater_tri_index(ti, tj, atom->ntypes);
    J = slater_tabs[idx].eval(r, dJdr);
  } else if (shield_gauss == SHIELD_GAUSSIAN) {
    double aij;
    if (shield_rpair && shield_rpair[ti][tj] > 0.0) {        // option A: per-pair radius override
      aij = sqrt(shield_lambda)/(2.0*shield_rpair[ti][tj]);
    } else {
      double ai = shield_lambda*0.5/(gamma[ti]*gamma[ti]);   // gamma reinterpreted as Rc when Gaussian
      double aj = shield_lambda*0.5/(gamma[tj]*gamma[tj]);
      aij = sqrt(ai*aj/(ai+aj));
    }
    J = erf(aij*r)/r;
  } else {
    double g = sqrt(gamma[ti]*gamma[tj]);
    J = 1.0/cbrt(r*r*r + 1.0/(g*g*g));
  }
  if (lr_iondamp) {
    const double b = iondamp_b[ti][tj];
    if (b > 0.0) { double dfdx; J *= samqeq_tt_damp(b*r, iondamp_n[ti][tj], dfdx); }
  }
  return J;
}

/* ----------------------------------------------------------------------
   shielded_coulomb(ti, tj, r, dJdr): the SAME kernel as the energy-only form above, plus dJ/dr, for the etaloc
   position force (`etaloc kernel match`). Branch-for-branch mirror of the function above -- base kernel
   (slater table / pqeq erf / cbrt), then the Tang-Toennies iondamp factor applied LAST -- with the derivative
   forms of pair_coul_shield_intra.cpp (table eval, erf/r, -r^2 J^4, samqeq_tt_damp's dfdx). Keep all three in lock-step: a change to one kernel form must reach the other two.
-------------------------------------------------------------------------*/
double FixQEqSam::shielded_coulomb(int ti, int tj, double r, double &dJdr)
{
  double J;
  if (shield_gauss == SHIELD_SLATER) {
    int idx = slater_tri_index(ti, tj, atom->ntypes);
    J = slater_tabs[idx].eval(r, dJdr);
  } else if (shield_gauss == SHIELD_GAUSSIAN) {
    double aij;
    if (shield_rpair && shield_rpair[ti][tj] > 0.0) {
      aij = sqrt(shield_lambda)/(2.0*shield_rpair[ti][tj]);
    } else {
      double ai = shield_lambda*0.5/(gamma[ti]*gamma[ti]);
      double aj = shield_lambda*0.5/(gamma[tj]*gamma[tj]);
      aij = sqrt(ai*aj/(ai+aj));
    }
    J = erf(aij*r)/r;
    dJdr = (2.0*aij/MY_PIS)*exp(-aij*aij*r*r)/r - J/r;
  } else {
    double g = sqrt(gamma[ti]*gamma[tj]);
    J = 1.0/cbrt(r*r*r + 1.0/(g*g*g));
    dJdr = -r*r*J*J*J*J;
  }
  if (lr_iondamp) {
    const double b = iondamp_b[ti][tj];
    if (b > 0.0) {
      double dfdx; const double fd = samqeq_tt_damp(b*r, iondamp_n[ti][tj], dfdx);
      dJdr = fd*dJdr + b*dfdx*J;
      J *= fd;
    }
  }
  return J;
}

/* ----------------------------------------------------------------------
   build_slater_tables(): (re)build the per-(ti<=tj)-type-pair Slater J(r) tables from is2s/gamma
   (reinterpreted as zeta when shield_gauss==SHIELD_SLATER) and swb (the fix's cutoff). Called from init()
   -- LAZILY in the sense that it only runs when shield_gauss==SHIELD_SLATER, but UNCONDITIONALLY on every
   init() call while active (init() runs once per run-setup, not per step/matvec) -- the simplest correct
   policy for "rebuild if swb changes": swb is const after the fix's ctor, and is2s/gamma can only change via
   fix_modify between runs, so a full rebuild at every init() is always up to date and cheap (see
   slater_jtable.h for the O(nint) cost -- nint=1000 quadrature points * npts=2000 table nodes, ONCE per
   unique type pair, never per force/solve call).
-------------------------------------------------------------------------*/
void FixQEqSam::build_slater_tables()
{
  const int nt = atom->ntypes;
  const int npairs = nt * (nt + 1) / 2;
  slater_tabs.assign(npairs, SlaterJTable());
  for (int ti = 1; ti <= nt; ti++)
    for (int tj = ti; tj <= nt; tj++) {
      int idx = slater_tri_index(ti, tj, nt);
      // gamma is REINTERPRETED as the Slater exponent zeta (1/Å) when shield_gauss==SHIELD_SLATER (same
      // "reuse the 4th param column" convention as the pqeq Rc reinterpretation above).
      slater_tabs[idx].build(is2s[ti] != 0, is2s[tj] != 0, gamma[ti], gamma[tj], swb);
    }
  if (comm->me == 0)
    utils::logmesg(lmp, "samqeq: Slater-overlap J(r) tables built ({} unique type pairs, {} pts each, "
                        "r in [{:.3g},{:.3g}])\n", npairs, slater_tabs.empty() ? 0 : slater_tabs[0].npts,
                        slater_tabs.empty() ? 0.0 : slater_tabs[0].rmin, swb);
}

/* ----------------------------------------------------------------------
   calc_Hval(r,ti,tj): legacy/gas-path (lr_ewald=0, lr_alpha=0) H.val hook, called from the INHERITED
   FixQEqBaseSam::compute_H (audit finding: that function re-inlines cbrt via shld/calculate_H and is
   NOT reachable from shielded_coulomb() at all -- the two live in different classes/paths). Slater mode
   routes through the SAME per-type-pair table shielded_coulomb() uses; cbrt delegates to the base
   (byte-identical -- this is the "explicit branch calling a small helper" the spec asked for, not a
   rewrite of the base's Taper/shld machinery).
   ★ Under `shield gaussian` this hook used
   to delegate to the base too, i.e. the gas route solved with the cbrt form while gamma held the Gaussian radius Rc
   (A read as 1/A; FSI- N -2.45 vs the gas limit -0.44). It now returns the PQEq Gaussian of shielded_coulomb() with the
   same 7th-order 0 -> swb Taper as cbrt/Slater. shielded_coulomb() already applies shield_rpair and iondamp,
   so that branch returns BEFORE the iondamp block below (iondamp applied once). cbrt and Slater: unchanged bytes.
-------------------------------------------------------------------------*/
double FixQEqSam::calc_Hval(double r, int ti, int tj)
{
  if (shield_gauss == SHIELD_GAUSSIAN)   // the pair's Gaussian kernel (incl. rpair/iondamp/taper), tapered
    return taper_poly(r) * force->qqrd2e * shielded_coulomb(ti, tj, r);
  double v;
  if (shield_gauss != SHIELD_SLATER) v = FixQEqBaseSam::calc_Hval(r, ti, tj);   // cbrt: byte-identical
  else {
    double dJdr;
    int idx = slater_tri_index(ti, tj, atom->ntypes);
    double J = slater_tabs[idx].eval(r, dJdr);
    // Same 7th-order Taper (Tap, via taper_poly()) as calculate_H's cbrt, so slater's cutoff-at-swb behavior
    // matches the cbrt/pqeq legacy path exactly (a smooth taper to 0, not a hard truncation of the table).
    v = taper_poly(r) * force->qqrd2e * J;
  }
  // iondamp on the legacy/gas path: the TT factor rides ON TOP of the base value (Taper·qqrd2e·J is linear
  // in J, so multiplying the result by f_n(b r) IS the damped kernel) — keeps gas-phase ion-cluster scans
  // (the FQ-census DFT calibration) usable with iondamp. lr_iondamp=0 / b=0 ⇒ byte-identical.
  if (lr_iondamp) {
    const double b = iondamp_b[ti][tj];
    if (b > 0.0) { double dfdx; v *= samqeq_tt_damp(b*r, iondamp_n[ti][tj], dfdx); }
  }
  return v;
}

/* ----------------------------------------------------------------------
   compute_H: off-diagonal Coulomb hardness for the charge solve.
     lr_alpha = 0 -> legacy shielded short-range (inherited FixQEqBaseSam::compute_H).
     lr_alpha > 0 -> damped-shifted-force (DSF): H_ij = qqrd2e*(erfc(α r)/r − e_shift − r·f_shift),
                     IDENTICAL to pair coul/dsf <α> <swb>. The Wolf self-term is folded into the
                     diagonal eta in init(). This captures the long-range Coulomb (the truncated
                     shielded form under-binds polar liquids -> wrong density/pressure).
   Same CSR assembly + half-dedup as the inherited compute_H; only the per-pair value differs.
-------------------------------------------------------------------------*/
/* 7th-order Taper polynomial (Tap from init_taper): 1 at swa, smoothly -> 0 at swb. Used by the
   Gaussian-shielded taper-cutoff solve (lr_nrecip) to truncate the full shielded Coulomb at swb.*/
double FixQEqSam::taper_poly(double r)
{
  double T = Tap[7];
  for (int n = 6; n >= 0; --n) T = T * r + Tap[n];
  return T;
}

void FixQEqSam::compute_H()
{
  // both branches stamp the CSR H with the neighbor build and the step it was assembled for
  // (fix_qeq_sam.h at h_build_ncalls); csr_matvec_add trips on a consumer the stamp does not cover.
  if (lr_alpha <= 0.0) { FixQEqBaseSam::compute_H(); h_build_ncalls = neighbor->ncalls; h_build_step = update->ntimestep; return; }
  ensure_matrix_capacity();

  int *mask = atom->mask, *type = atom->type;
  tagint *tag = atom->tag; double **x = atom->x;
  constexpr double EPS = 1e-4;
  double a = lr_alpha;

  m_fill = 0;
  for (int ii = 0; ii < nn; ii++) {
    int i = ilist[ii];
    if (!(mask[i] & groupbit)) continue;
    int *jlist = firstneigh[i]; int jnum = numneigh[i];
    H.firstnbr[i] = m_fill;
    for (int jj = 0; jj < jnum; jj++) {
      int j = jlist[jj] & NEIGHMASK;
      // COLUMN group test. H multiplies the SOLVE VECTOR, so a column for an atom
      // that is not a solve variable is never meaningful: the matvec reads x[j], which for a
      // non-group atom is either never-written workspace (uninitialized -> silent garbage) or
      // zero (the atom's real fixed charge silently absent). Neither is the physics. The Coulomb
      // field of fixed non-group charges belongs in the RHS, where add_fixed_charge_field() already puts
      // it using their ACTUAL charges q[j] -- that is the correct channel.
      // Without this test, a group-restricted solve (e.g. `group WCORES type 7 8` with charged
      // atoms outside the group) assembled ~51% of H as core->non-group entries;
      // qeq_cg's initial matvec x0 folded that stale memory into r0, and CG then converged
      // exactly and honestly onto the WRONG system -- "converged" charges of O(10 e) that no
      // residual test can flag, non-deterministically across runs (heap-history dependent).
      // Whole-system solves (every atom in the group) are unaffected => byte-identical.
      if (!(mask[j] & groupbit)) continue;
      double dx=x[j][0]-x[i][0], dy=x[j][1]-x[i][1], dz=x[j][2]-x[i][2];
      double rsq = dx*dx+dy*dy+dz*dz;
      if (rsq > swb*swb) continue;
      int flag = 0;                              // full-list -> half dedup (qeq/reaxff convention)
      if (j < atom->nlocal) flag = 1;
      else if (tag[i] < tag[j]) flag = 1;
      else if (tag[i] == tag[j]) {
        if (dz > EPS) flag = 1;
        else if (fabs(dz) < EPS) { if (dy > EPS) flag = 1;
          else if (fabs(dy) < EPS && dx > EPS) flag = 1; }
      }
      if (!flag) continue;
      double r = sqrt(rsq);
      if (m_fill >= H.m)
        error->one(FLERR, "samqeq: H matrix overflow at atom {} (m_fill {} >= {})", i, m_fill, H.m);
      H.jlist[m_fill] = j;
      if (lr_ewald == 2 || lr_ewald == 3) {
        // lr_ewald=2 (plain) and lr_ewald=3 (GATED-Ewald) share the H-block real-space:
        // FULLY-SHIELDED Ewald (Rick electrostatics). ALL pairs use J_shield(r)=1/∛(r³+1/γ³),
        // →1/r at long range. Real-space = J_shield(r) − erf(αr)/r; the reciprocal (compute_vector) adds
        // erf(αr)/r back ⇒ net off-diagonal = J_shield for every pair. Shielding the INTER pairs too keeps
        // the model OFF the bare-1/r polarization catastrophe and is consistent with the shielded form the
        // SPC-FQ params were fit to → stable, experiment-tunable via γ (param-file knob).
        double shielded = shielded_coulomb(type[i], type[j], r);             // cbrt J_shield or PQEq Gaussian
        if (lr_nrecip)
          // GAUSSIAN-SHIELDED TAPER CUTOFF (PQEq-faithful): full shielded Coulomb tapered to 0 at swb, NO Ewald
          // split, NO reciprocal -> strictly short-ranged operator (no k=0 collective soft mode). Forces unchanged.
          H.val[m_fill] = force->qqrd2e * shielded * taper_poly(r);
        else
          H.val[m_fill] = force->qqrd2e * (shielded - (1.0 - erfc(a*r))/r);   // net = shielded (all pairs, via Ewald)
      } else if (lr_ewald) {
        // lr_ewald=1: INTRA-molecular shielding only; INTER = bare 1/r (force-consistent with stock coul/long).
        // Intra (rigid) net J_shield tames the ~1Å O–H over-softening; inter net bare 1/r (3.01 D, near-critical).
        // ★ μ-gap finding: intra-shield + BARE-inter is EXACTLY Rick's TIP4P-FQ structure (mdtpn.f applies
        // the Slater J only to the fixed intramolecular pairs; ALL inter pairs are bare erfc+recip) — lr_ewald=2's
        // all-pair shielding under-polarizes the liquid ~7%. This branch
        // now honors `fix_modify shield pqeq|slater` for the INTRA kernel (was: cbrt inlined, audit path gap);
        // default cbrt stays inlined byte-identically.
        tagint *mol = atom->molecule;
        if (mol && mol[i] != 0 && mol[i] == mol[j]) {
          double shielded;
          if (shield_gauss != SHIELD_CBRT) shielded = shielded_coulomb(type[i], type[j], r);
          else { double g = sqrt(gamma[type[i]]*gamma[type[j]]); shielded = 1.0/cbrt(r*r*r + 1.0/(g*g*g)); }
          H.val[m_fill] = force->qqrd2e * (shielded - (1.0 - erfc(a*r))/r);   // intra: net J_shield
        } else {
          H.val[m_fill] = force->qqrd2e * (erfc(a*r)/r);                       // inter: net bare 1/r
        }
      } else {
        H.val[m_fill] = force->qqrd2e * (erfc(a*r)/r - e_shift - r*f_shift);  // DSF (== pair coul/dsf)
      }
      m_fill++;
    }
    H.numnbrs[i] = m_fill - H.firstnbr[i];
  }
  if (m_fill >= H.m) error->all(FLERR,"samqeq: H overflow (lr) m_fill={} H.m={}", m_fill, H.m);
  h_build_ncalls = neighbor->ncalls; h_build_step = update->ntimestep;   // build stamp
}

/* ====================== GATING KERNEL (the new physics) =============*/

double FixQEqSam::gate(double delta) const
{
  // Lorentzian: peaks 1/gamma_align at resonance, falls 1/delta^2.
  return gamma_align / (delta*delta + gamma_align*gamma_align);
}

double FixQEqSam::cross_gap(int i, int j) const
{
  // the solve's form is a wrapper of the derivative form below -- ONE body, the same operations in the same order,
  // so the value the force path differentiates is bitwise the value the solve used (the "keep in lock-step" rule).
  double ddi, ddj;
  return cross_gap(i, j, ddi, ddj);
}

/* cross_gap(i, j, ddi, ddj): the resonance offset d AND its derivatives with respect to the two local hardnesses,
   dd/d eta_loc_i and dd/d eta_loc_j: 1/2 where the raw d > 0 (and, frontier gate, where that site's width w is not clamped at
   ELOC_MIN), 0 otherwise. The only position dependence of d is through eta_loc (chi at fixed potentials and the
   eHOMO/eLUMO levels are constants); the clamps are flat on their plateau and the force is C^1 through the d = 0 seam because
   g'(0) = 0 (fix_qeq_sam.h at gate_chain).*/
double FixQEqSam::cross_gap(int i, int j, double &ddi, double &ddj) const
{
  ddi = ddj = 0.0;
  // WIDTH from per-atom LOCAL hardness η_loc (size-stable; computed in compute_local_levels);
  //     CENTER from per-type χ (the electronegativity difference is the driving force).
  //     Δ_ij = max(0, (η_loc,i + η_loc,j) − |χ_i − χ_j|). Gate closes when the combined local
  //     gap exceeds the driving Δχ (insulator); opens when levels resonate (metal).
  // FRONTIER-LEVEL gate (opt-in, `fix_modify ID gatelevels frontier`): use the per-type MOLECULAR
  // frontier levels (eHOMO/eLUMO) instead of atomic χ + eta_loc. χ_gate=−(eHOMO+eLUMO)/2=(IP+EA)/2 (Mulliken
  // EN), η_gate=eLUMO−eHOMO=IP−EA (HOMO–LUMO gap). Then ½(η_gate,i+η_gate,j) − |Δχ_gate| ≡ IP_donor−EA_acceptor
  // EXACTLY (the Mulliken CT energy). The environment screening (Neaton gap renorm) is preserved by
  // transferring eta_loc's gap-collapse (eta[type]−eta_loc) off the molecular-gap base. This decouples the
  // gate WIDTH from the per-atom QEq self-hardness used in the solve (which keeps the atomic η for correct
  // intramolecular response).
  if (gate_frontier) {
    const double ELOC_MIN = 1.0e-3*ev_scale;   // perfect-screening floor, eV-anchored -> deck units
                                               // (matches compute_local_levels' clamp)
    int ti = atom->type[i], tj = atom->type[j];
    double cgi = -0.5 * (ehomo[ti] + elumo[ti]);   // molecular Mulliken EN of i's fragment
    double cgj = -0.5 * (ehomo[tj] + elumo[tj]);
    // ★ The environment screening is
    // (chemical hardness − Schur complement) = eta0 − eta_loc. It was eta − eta_loc, and eta carries the
    // gself finite-width self-energy (+16.2 eV/e² on every type at w = 0.5 Å) ⇒ "screening" = 19.4 eV > the
    // 10.4 eV benzene gap ⇒ every molecular width clamped to ELOC_MIN and the gate sat at exact resonance at
    // every distance (ΔQ(z) slope −0.14 vs DFT −1.4…−1.8). Same defect family as the earlier eta_loc-from-
    // eta0 fix and the plain-path etaloc_diag_of fix. gself off ⇒ eta == eta0 ⇒ byte-identical.
    const double *eh = eta0 ? eta0 : eta;
    double wi = (elumo[ti] - ehomo[ti]) - (eh[ti] - eta_loc[i]);   // molecular gap − env screening
    double wj = (elumo[tj] - ehomo[tj]) - (eh[tj] - eta_loc[j]);
    const bool ci = (wi < ELOC_MIN), cj = (wj < ELOC_MIN);   // a width clamped at ELOC_MIN is flat in eta_loc
    if (ci) wi = ELOC_MIN;
    if (cj) wj = ELOC_MIN;
    double d = 0.5 * (wi + wj) - fabs(cgi - cgj);
    if (!(d > 0.0)) return 0.0;
    if (!ci) ddi = 0.5;
    if (!cj) ddj = 0.5;
    return d;
  }
  double dchi = fabs(chi_b(i) - chi_b(j));
  // d-axis: the gate is a Newns–Anderson resonance (γ/(d²+γ²) is the chemisorption Lorentzian,
  // gamma_align = Γ = π|V|²ρ the level broadening). d must be the CT-RESONANCE OFFSET = the frontier-level
  // gap (η_loc,i+η_loc,j)/2 − Δχ (AVERAGE half-gap minus drive) — for a true metal (η_loc→0) this reduces
  // to the molecule's half-gap − drive = the physical E_F−ε offset. (Was the SUM, ~2× stretched.)
  //
  // ★ UNITS, and a correction. `gamma_align` is header field 1 and is read RAW (~line 939):
  // it is in NATIVE DECK UNITS — kcal/mol under `units real`, eV under `metal` — per the rule stated at
  // that read site. To use a literature Γ quoted in eV you must multiply by ev_scale (23.060549 in real,
  // 1.0 in metal). An earlier version of this note claimed the illustrative gamma_align=0.30 was "~10× the
  // physical Γ≈0.03–0.05 eV"; that compared 0.30 against Γ as if 0.30 were already in eV. In a real-units
  // deck 0.30 kcal/mol = 0.0130 eV, which is 2.3–3.8× BELOW that Γ, not above it. The /2 above stands on
  // its own physics (the average half-gap is the right offset for a two-fragment pair); only the
  // arithmetic in the old note was wrong.
  //
  // ⚠ And Γ is still NOT 1:1 transferable: d here
  // is the COMBINED renormalized gap (~12 eV even after the /2), not the Newns–Anderson E_F−ε offset
  // (~few eV). The literature Γ pins the SCALE (tens of meV) and the exp(−2κz) trend, not the value.
  // Measured on the Na–anion dimer: γ ≪ d by 2–3 orders, so the Lorentzian sits in its
  // linear tail and the CT is linear in γ (≈ +0.040 e per kcal/mol) — and raising γ to the literature Γ
  // moves q_Na AWAY from the DFT range (1.0173 → 1.0431 against a target of +0.85…0.95). A width cannot
  // fix a sign; the gate CENTRE is the knob that sets direction, which is what `gatelevels frontier` is for.
  double d = 0.5 * (eta_loc[i] + eta_loc[j]) - dchi;
  if (!(d > 0.0)) return 0.0;
  ddi = ddj = 0.5;                                 // dd/d eta_loc = 1/2 on both sites of an open pair
  return d;
}

double FixQEqSam::calc_w(int i, int j, double r)
{
  // Overlap prefactor on the BOND/contact scale r_ov (distinct from the long Coulomb cutoff swb).
  // Gaussian, peak 1 at contact, matches the validated NumPy prototype. (ACKS2's d^3(1-d)^6 needs a
  // short per-type bcut + large amplitude; here r_ov sets the scale and kappa/gate set amplitude.)
  tagint *mol = atom->molecule;
  int intra = (mol && mol[i] != 0 && mol[i] == mol[j]);
  if (intra) return kappa_bond * exp(-(r*r) / (r_ov*r_ov));               // INTRA: Gaussian bond softness (unchanged)
  // INTER: alignment-gated CT. Default overlap = Gaussian. step 1: opt-in SLATER-type p_z decay
  // exp(-r/r_ov_slater) — gentler than the Gaussian, which over-responds at close π-stacking contact.
  // step 2 (gate_overlap==2, ORBITAL): weight the Slater overlap by the UNSIGNED frontier-orbital
  // amplitude product (HOMO_i·LUMO_j + LUMO_i·HOMO_j) so CT flows through the frontier-orbital lobes, NOT
  // every atom — this removes the spurious molecule-SIZE scaling (isotropic per-atom sum). No signed
  // interference (prototype: hypersensitive/MD-fragile; orientation is out of reach for a classical gate).
  double Omega;
  if (gate_overlap == 2) {
    double amp = c_homo[i]*c_lumo[j] + c_lumo[i]*c_homo[j];   // symmetric: both transfer directions
    Omega = amp * exp(-r / r_ov_slater);
  } else if (gate_overlap == 1) {
    Omega = exp(-r / r_ov_slater);
  } else {
    Omega = exp(-(r*r) / (r_ov*r_ov));
  }
  return Omega * gate(cross_gap(i, j));
}

/* dW_ij/dr for every calc_w branch, with W itself (same expressions, same evaluation order, so the energy
   add_gate_forces reports uses the W the solve used) and the resonance offset (dgap = cross_gap for an inter pair,
   -1 intra). Derivation:
     intra W = k exp(-r^2/r_ov^2) dW/dr = W * (-2 r / r_ov^2)
     inter W = Omega(r) * gate(d), d = cross_gap(i,j) from eta_loc / levels (r-independent at FIXED eta_loc):
             Omega = exp(-r^2/r_ov^2) dOmega/dr = Omega * (-2 r / r_ov^2) (gate_overlap 0)
             Omega = exp(-r/r_ov_slater) dOmega/dr = -Omega / r_ov_slater (gate_overlap 1)
             Omega = amp * exp(-r/r_ov_slater) dOmega/dr = -Omega / r_ov_slater (gate_overlap 2; amp = the
                     Huckel frontier amplitudes, piecewise constant in R (RBOND topology) => no chain term off a seam)
     and dW/dr = dOmega/dr * gate(d) -- the r-derivative at FIXED eta_loc. The chain term through d(eta_loc)/dR,
     Omega g'(d) [ddi d eta_loc_i/dR + ddj d eta_loc_j/dR], is NOT part of this return value: eta_loc is a cluster Schur
     complement whose gradient lives in the gradient cache (compute_local_levels, etaloc_gbuf). This routine returns
     the two dd/d eta_loc factors (ddi, ddj in {0, 1/2}, from the 4-arg cross_gap; 0 intra) and add_gate_forces applies
     the chain term as Lambda_s = sum_j 1/2 du^2 W_sj (-2 d_sj/(d_sj^2+gamma^2)) dd_sj/d eta_s contracted with the cache.*/
double FixQEqSam::calc_dw(int i, int j, double r, double &w, double &dgap, double &ddi, double &ddj) const
{
  tagint *mol = atom->molecule;
  const int intra = (mol && mol[i] != 0 && mol[i] == mol[j]);
  if (intra) {
    dgap = -1.0; ddi = ddj = 0.0;
    w = kappa_bond * exp(-(r*r) / (r_ov*r_ov));
    return w * (-2.0*r / (r_ov*r_ov));
  }
  double Omega, dOmega;
  if (gate_overlap == 2) {
    double amp = c_homo[i]*c_lumo[j] + c_lumo[i]*c_homo[j];
    Omega = amp * exp(-r / r_ov_slater); dOmega = -Omega / r_ov_slater;
  } else if (gate_overlap == 1) {
    Omega = exp(-r / r_ov_slater); dOmega = -Omega / r_ov_slater;
  } else {
    Omega = exp(-(r*r) / (r_ov*r_ov)); dOmega = Omega * (-2.0*r / (r_ov*r_ov));
  }
  dgap = cross_gap(i, j, ddi, ddj);
  const double g = gate(dgap);
  w = Omega * g;
  return dOmega * g;
}

/* gated response X = -L(W). Same CSR assembly / dedup as ACKS2 compute_X,
   only the per-pair weight calc_w(i,j,r) differs. (Shadows base compute_X;
   invoked from our init_matvec below.)*/
/* fill bcut[i][j] = bcut_global for the bond-softness ACKS2 mode (samQEq normally SKIPS init_bondcut). Lazy:
   allocate on first use; bond_softness (the kappa scale) is set by fix_modify bondsoft.*/
void FixQEqSam::setup_bondsoft_bcut()
{
  int nt = atom->ntypes;
  if (bcut == nullptr) memory->create(bcut, nt+1, nt+1, "samqeq:bondsoft_bcut");
  for (int i = 1; i <= nt; ++i)
    for (int j = 1; j <= nt; ++j) bcut[i][j] = bcut_global;
}

void FixQEqSam::compute_X()
{
  if (lr_bondsoft == 1) { FixACKS2Sam::compute_X(); return; }   // standard Verstraelen bcut bond-softness (not the gate)
  tagint *tag = atom->tag; double **x = atom->x; int *mask = atom->mask; r0note_arm = (lr_ewald == 0 && r0note_want && !r0note_done); r0note_n = 0;
  constexpr double SMALL = 1e-4;
  memset(X_diag, 0, atom->nmax*sizeof(double));
  m_fill = 0;
  for (int ii = 0; ii < nn; ii++) {
    int i = ilist[ii];
    if (!(mask[i] & groupbit)) continue;
    int *jl = firstneigh[i]; int jnum = numneigh[i];
    X.firstnbr[i] = m_fill;
    for (int jj = 0; jj < jnum; jj++) {
      int j = jl[jj] & NEIGHMASK;
      if (!(mask[j] & groupbit)) continue;       // skip non-group atoms (e.g. uncharged TIP4P O):
                                                 // they carry no charge variable, so they must not
                                                 // enter the response graph. Including them welds the
                                                 // 0.15 A M-O pair (kappa_bond) and opens spurious
                                                 // gated inter-molecular channels through O (eta_loc=0,
                                                 // chi=0 -> cross_gap clamps to 0 -> gate wide open).
      double dx=x[j][0]-x[i][0], dy=x[j][1]-x[i][1], dz=x[j][2]-x[i][2];
      double rsq = dx*dx+dy*dy+dz*dz;
      if (rsq > swb*swb) continue;
      int flag = 0;                              // full-list -> half dedup (ACKS2 convention)
      if (j < atom->nlocal) flag = 1;
      else if (tag[i] < tag[j]) flag = 1;
      else if (tag[i] == tag[j]) {
        if (dz > SMALL) flag = 1;
        else if (fabs(dz) < SMALL) { if (dy > SMALL) flag = 1;
          else if (fabs(dy) < SMALL && dx > SMALL) flag = 1; }
      }
      if (!flag) continue;
      double w = calc_w(i, j, sqrt(rsq));
      if (w == 0.0) continue; if (r0note_arm) r0note_count(i, j);
      if (gate_count_now) {                      // GATE-GUARD tally (printing steps only; numerics untouched)
        tagint *molg = atom->molecule;
        if (!(molg && molg[i] != 0 && molg[i] == molg[j])) {
          gate_ninter++;
          if (cross_gap(i, j) <= gamma_align) {
            gate_nres++; gate_wres += w;
            int ti = atom->type[i], tj = atom->type[j]; if (ti > tj) { int t = ti; ti = tj; tj = t; }
            gate_nres_tt[(size_t)ti*(atom->ntypes+1) + tj]++;
          }
        }
      }
      if (m_fill >= X.m)
        error->one(FLERR, "samqeq: X matrix overflow at atom {} (m_fill {} >= {})", i, m_fill, X.m);
      X.jlist[m_fill] = j; X.val[m_fill] = w;
      X_diag[i] -= w; X_diag[j] -= w;            // X_ii = -Σ w => X = -graph Laplacian (NSD)
      m_fill++;
    }
    X.numnbrs[i] = m_fill - X.firstnbr[i];
  }
  if (m_fill >= X.m) error->all(FLERR,"samqeq: X overflow m_fill={} X.m={}",m_fill,X.m); if (r0note_arm) route0_gate_note();
}

/* ----------------------------------------------------------------------
   init_storage: ghost-safe override of FixACKS2Sam::init_storage.
   The base loops ii < NN (= nlocal+nghost) and dereferences ilist[ii]; that is
   only valid when the neighbor list spans ghost centers (reaxff mode). In file
   mode our list is QEq's REQ_NEWTON_OFF half list with ilist of length nn = inum
   = nlocal, so the base loop reads past ilist for any periodic system with ghosts
   (gas nghost=0 was accidentally safe; the liquid segfaulted). Loop over nn only;
   ghost b_s/s entries are filled by forward_comm, and init_matvec rebuilds b_s/s
   every step regardless.
-------------------------------------------------------------------------*/
void FixQEqSam::init_storage()
{
  if (efield) get_chi_field();
  for (int ii = 0; ii < nn; ii++) {
    int i = ilist[ii];
    if (atom->mask[i] & groupbit) {
      b_s[i] = -chi[atom->type[i]];
      if (efield) b_s[i] -= chi_field[i];
      b_s[NN + i] = 0.0;
      s[i] = 0.0;
      s[NN + i] = 0.0;
    }
  }
  for (int i = 0; i < 2; i++) { b_s[2*NN + i] = 0.0; s[2*NN + i] = 0.0; }   // last rows (match base: all procs)
}

/* ----------------------------------------------------------------------
   init_matvec: mirrors FixACKS2Sam::init_matvec, but
     (1) calls OUR gated compute_X, and
     (2) folds the reference-charge Coulomb field into b_s:
         b_s[i] = -(chi[type] + Σ_j J_ij q0[type_j]) [+ chi_field if efield].
   The q0 field is obtained convention-safely by applying the H block of the
   augmented matvec to the vector Δ=q0 (so it matches compute_H exactly):
   field_i = (M·[q0,0,..])_i - eta_i*q0_i. Scratch reuses d (overwritten in BiCGStab).
-------------------------------------------------------------------------*/
void FixQEqSam::init_matvec()
{
  h_ridge = lr_ridge;                // Tikhonov ridge on the H-block diagonal (metal-limit regularization);
                                     // applied consistently to the matvec, preconditioner, ref-field below.
  compute_H();                       // inherited shielded-Coulomb
  compute_local_levels();            // per-atom eta_loc (local Schur hardness) + fwd comm
  if (gate_overlap == 2) compute_huckel_amps();   // step 2: per-fragment frontier amplitudes -> c_homo/c_lumo (local+ghost)
  gate_count_now = (gateguard && lr_ewald == 3 &&
                    (update->ntimestep == 0 || update->ntimestep % 200 == 0)) ? 1 : 0;   // GATE-GUARD tally steps
  gate_nres = gate_ninter = 0; gate_wres = 0.0;
  if (gate_count_now) gate_nres_tt.assign((size_t)(atom->ntypes+1)*(atom->ntypes+1), 0);
  compute_X();                       // OUR gated response (cross_gap reads eta_loc; calc_w reads c_homo/c_lumo if orbital)
  compute_gated_onsite();            // staircase c3/c4 + quartic wall -> onsite_extra (was silently inert here)
  pack_flag = 4; comm->reverse_comm(this);     // collect X_diag from ghosts (ACKS2)

  if (efield) get_chi_field();

  // ionfield on the saddle routes: fill fixed_field = shielded Coulomb field from the FIXED
  // non-group (ion) charges. Computed HERE, in the function that consumes it: reallocate_storage()
  // destroys/recreates fixed_field and FixACKS2Sam::pre_force re-runs the realloc checks, so computing it any
  // earlier opens a clobber window. Route B does the same in its prelude (fix_qeq_sam_lr.cpp, PRELUDE_OPERATOR).
  // fld_ok admits every route whose field builder needs neither lr_alpha nor eksp: lr_ewald 3 (Ewald split +
  // reciprocal), lr_nrecip (every bondsoft route sets it; real-space tapered), and the gas route (lr_ewald 0 with
  // lr_alpha <= 0; add_fixed_charge_field's `realonly` branch, the same tapered operator compute_H uses there).
  // DSF (lr_ewald 0, lr_alpha > 0) stays OUT, with or without `cutoff on`/bondsoft: its H is the erfc-shifted kernel
  // and a matching field is not written. Hence `lr_ewald != 0` on the lr_nrecip term.
  const bool fld_ok = (lr_ewald == 3) || (lr_ewald != 0 && lr_nrecip) || (lr_ewald == 0 && lr_alpha <= 0.0);
  if (ionfield_flag && fld_ok) add_fixed_charge_field();

  int *type = atom->type, *mask = atom->mask;

  // --- reference-charge field via matvec on Δ=q0 (into p; result d) ---
  for (int i = 0; i < NN; i++) { p[i] = q0[type[i]]; p[NN+i] = 0.0; }   // q0 known on ghosts (per-type)
  p[2*NN] = 0.0; p[2*NN+1] = 0.0;   // ON EVERY RANK -- sparse_matvec_acks2 adds x[2NN] / x[2NN+1] into every
                                    // owned row (fix_acks2_sam.cpp:980/984) and this probe is not broadcast first, so
                                    // the old last_rows_flag guard left them uninitialised on every other rank: a
                                    // per-rank chi shift at np >= 2 whenever the heap gave nonzero bytes.
  sparse_matvec_acks2(&H, &X, p, d);
  pack_flag = 1; comm->reverse_comm(this); more_reverse_comm(d);        // gather ghost contributions to d
  // field_i = d[i] - eta_i*q0_i (subtract the on-site eta diagonal the matvec added)

  for (int ii = 0; ii < nn; ii++) {
    int i = ilist[ii];
    if (!(mask[i] & groupbit)) continue;
    Hdia_inv[i] = 1.0 / (eta[type[i]] + (onsite_extra ? onsite_extra[i] : 0.0) + lr_ridge);   // precond matches the ridged matvec
    X_diag[i] -= (xreg + lr_ridge);     // X→X−(xreg+ridge)·I: lift per-fragment null modes + metal-limit ridge
    Xdia_inv[i] = (X_diag[i] != 0.0) ? 1.0/X_diag[i] : 1.0;
    double reffield = d[i] - (eta[type[i]] + (onsite_extra ? onsite_extra[i] : 0.0) + lr_ridge) * q0[type[i]];   // subtract the ridged on-site diagonal
    b_s[i]    = -(chi_b(i) + reffield);
    if (lr_quartic && anh_q0shift) b_s[i] += anh_rhs[i];   // Picard q0 shift (compute_gated_onsite above)
    if (ionfield_flag) b_s[i] -= fixed_field[i];   // ionfield: fixed-charge field -> RHS only (sources not
                                                   //   in the operator: add_reciprocal sources group charges, compute_H
                                                   //   is core-core) => counted exactly once. Same sign/guard as
                                                   //   Route B's qb[i] = -(chi_b + fixed_field + q0field), with
                                                   //   reffield playing q0field's role. Charge rows only (a potential
                                                   //   on cores), so the augmented X/last rows need nothing.
    if (efield) b_s[i] -= chi_field[i];            // (Ewald reciprocal is in the matvec operator, not b_s)
    b_s[NN+i] = 0.0;
    s[i]    = 4*(s_hist[i][0]+s_hist[i][2]) - (6*s_hist[i][1]+s_hist[i][3]);
    s[NN+i] = 4*(s_hist_X[i][0]+s_hist_X[i][2]) - (6*s_hist_X[i][1]+s_hist_X[i][3]);
  }
  if (last_rows_flag) for (int i=0;i<2;i++){ b_s[2*NN+i] = 0.0;
    s[2*NN+i]=4*(s_hist_last[i][0]+s_hist_last[i][2])-(6*s_hist_last[i][1]+s_hist_last[i][3]); }

  pack_flag = 2; comm->forward_comm(this); more_forward_comm(s);

  if (precond_mode == 1) {              // (re)factor the ILU saddle preconditioner — but only on a reneighbor
    // step (the saddle structure changes most then); reuse the cached factor otherwise. A preconditioner only
    // sets the iteration count, not the solution, so a stale ILU between rebuilds is safe (BiCGStab still
    // converges to the same answer). Single-point/run-0 ⇒ one build ⇒ byte-identical.
    if (!ilu_valid || neighbor->lastcall == update->ntimestep) { ilu_build(); ilu_valid = 1; }
  }
}

/* q = q0 + Δ (SQE+Q0 references). Otherwise identical to ACKS2 calculate_Q.*/
void FixQEqSam::calculate_Q()
{
  double *qa = atom->q; int *type = atom->type, *mask = atom->mask;
  pack_flag = 2; comm->forward_comm(this);

  // robustness: detect a diverged solve (non-finite or runaway charge) and stop cleanly here,
  // BEFORE the blown-up charges reach the force/neighbor code (which otherwise segfaults as atoms
  // fly apart and the matrix overflows). A diverged solve means the system is under-constrained —
  // e.g. truncated real-space Coulomb under-stiffening a dense polar phase.
  constexpr double QMAX = 50.0;     // far beyond any physical equilibration charge (e)
  int bad = 0;
  for (int i = 0; i < atom->nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    double qi = s[i];                 // divergence metric = DEVIATION from q0 (formal-charge ions legal)
    if (!std::isfinite(qi) || fabs(qi) > QMAX) { bad = 1; break; }
  }
  int badall = 0; MPI_Allreduce(&bad, &badall, 1, MPI_INT, MPI_MAX, world);
  if (badall)
    error->all(FLERR, "samqeq: charge solve diverged (non-finite or |q-q0|>{} e) at step {} — system "
                      "under-constrained (e.g. truncated Coulomb in a dense polar phase); check "
                      "params / cutoff / kspace", QMAX, update->ntimestep);

  for (int i = 0; i < NN; i++) {
    if (!(mask[i] & groupbit)) continue;
    qa[i] = q0[type[i]] + s[i];                       // <-- + q0 (vs ACKS2: qa[i]=s[i])
    if (i < atom->nlocal) {
      for (int k = nprev-1; k > 0; k--) { s_hist[i][k]=s_hist[i][k-1]; s_hist_X[i][k]=s_hist_X[i][k-1]; }
      s_hist[i][0]=s[i]; s_hist_X[i][0]=s[NN+i];
    }
  }
  if (last_rows_flag) for (int i=0;i<2;i++){
    for (int k=nprev-1;k>0;k--) s_hist_last[i][k]=s_hist_last[i][k-1];
    s_hist_last[i][0]=s[2*NN+i]; }
}

/* ----------------------------------------------------------------------*/
// pack_flag==5: eta_loc (forward). pack_flag==6: comm_v, the current N-dim plain-QEq vector
// (forward = distribute x to ghosts; reverse = sum ghost matvec contributions to owners). Else -> base.
int FixQEqSam::pack_forward_comm(int n, int *lst, double *buf, int pbc_flag, int *pbc)
{ if (pack_flag == 21) return etaloc_comp_pack(n, lst, buf);   // components (same line: line numbers kept)
  if (pack_flag == 17) { int m=0; for (int i=0;i<n;i++) { const int j=lst[i]; buf[m++]=nb12[j];      // 1-2 tags
                           for (int k=0;k<NB12;k++) buf[m++]=(double) b12[j][k]; } return m; }
  if (pack_flag == 5) { for (int i=0;i<n;i++) buf[i]=eta_loc[lst[i]]; return n; }
  if (pack_flag == 6) { for (int i=0;i<n;i++) buf[i]=comm_v[lst[i]]; return n; }
  if (pack_flag == 12) { for (int i=0;i<n;i++) buf[i]=eta_scr_lag[lst[i]]; return n; } // envdiag scr lag
  return FixACKS2Sam::pack_forward_comm(n, lst, buf, pbc_flag, pbc);
}
void FixQEqSam::unpack_forward_comm(int n, int first, double *buf)
{ if (pack_flag == 21) { etaloc_comp_unpack(n, first, buf); return; }   // components
  if (pack_flag == 17) { int m=0; for (int i=first;i<first+n;i++) { nb12[i]=(int) buf[m++];         // 1-2 tags
                           for (int k=0;k<NB12;k++) b12[i][k]=(tagint) buf[m++]; } return; }
  if (pack_flag == 5) { int m=0; for (int i=first;i<first+n;i++) eta_loc[i]=buf[m++]; return; }
  if (pack_flag == 6) { int m=0; for (int i=first;i<first+n;i++) comm_v[i]=buf[m++]; return; }
  if (pack_flag == 12) { int m=0; for (int i=first;i<first+n;i++) eta_scr_lag[i]=buf[m++]; return; } 
  FixACKS2Sam::unpack_forward_comm(n, first, buf);
}
int FixQEqSam::pack_reverse_comm(int n, int first, double *buf)
{
  if (pack_flag == 16) { int m=0; for (int i=first;i<first+n;i++) { buf[m++]=f_scr[i][0]; buf[m++]=f_scr[i][1];
                                                                     buf[m++]=f_scr[i][2]; } return m; }   // etaloc force
  if (pack_flag == 6) { int m=0; for (int i=first;i<first+n;i++) buf[m++]=comm_v[i]; return m; }
  return FixACKS2Sam::pack_reverse_comm(n, first, buf);
}
void FixQEqSam::unpack_reverse_comm(int n, int *lst, double *buf)
{
  if (pack_flag == 16) { int m=0; for (int i=0;i<n;i++) { const int j=lst[i]; f_scr[j][0]+=buf[m++];
                                                          f_scr[j][1]+=buf[m++]; f_scr[j][2]+=buf[m++]; } return; }
  if (pack_flag == 6) { int m=0; for (int i=0;i<n;i++) comm_v[lst[i]] += buf[m++]; return; }
  FixACKS2Sam::unpack_reverse_comm(n, lst, buf);
}

/* ----------------------------------------------------------------------
   per-atom XL state migration. Extend the base GROW-callback arrays (s_hist/t_hist) so the
   persistent charge velocity/acceleration travel WITH the atoms on reneighbor/exchange. Without this,
   qdot/qddot stay at stale local indices after an atom swaps procs -> wrong per-atom association ->
   per-molecule charge-sum drifts off zero -> net charge -> long-range blow-up (the XL over-polarization).
-------------------------------------------------------------------------*/
// NOTE: chain to the IMMEDIATE base FixACKS2Sam (which manages s_hist + s_hist_X, NOT t_hist) — its
// post_constructor() calls grow_arrays() and then zeroes s_hist_X, so skipping it (e.g. via FixQEqBaseSam)
// leaves s_hist_X unallocated -> segfault.
void FixQEqSam::grow_arrays(int nmax)
{
  FixACKS2Sam::grow_arrays(nmax);               // s_hist, s_hist_X (ACKS2 augmented history)
  memory->grow(qdot,  nmax, "samqeq:qdot");
  memory->grow(qddot, nmax, "samqeq:qddot");
  // zero the NEW slots. Non-XL decks never write qdot/qddot, yet pack_restart writes them, so restart files
  // carried heap garbage (harmless: XL zeroes them when it starts). Byte-identical for every result.
  for (int i = qdot_nalloc; i < nmax; i++) { qdot[i] = 0.0; qddot[i] = 0.0; }
  if (nmax > qdot_nalloc) qdot_nalloc = nmax;
}
void FixQEqSam::copy_arrays(int i, int j, int delflag)
{
  FixACKS2Sam::copy_arrays(i, j, delflag);
  qdot[j] = qdot[i]; qddot[j] = qddot[i];
}
int FixQEqSam::pack_exchange(int i, double *buf)
{
  int n = FixACKS2Sam::pack_exchange(i, buf);
  buf[n++] = qdot[i]; buf[n++] = qddot[i];
  return n;
}
int FixQEqSam::unpack_exchange(int nlocal, double *buf)
{
  int n = FixACKS2Sam::unpack_exchange(nlocal, buf);
  qdot[nlocal] = buf[n++]; qddot[nlocal] = buf[n++];
  return n;
}

/* ----------------------------------------------------------------------
   write_restart / restart: the recip_self calibration state (the sticky probe-pair tags, the measured value,
   the grid signature it was measured on and the probe count K of the calibration), so a restarted run keeps
   the calibration its parameters were tuned against. The grid-signature check is deferred to the first
   long-range pre_force (the new run's PPPM grid does not exist at fix-definition time): a matching signature
   keeps the restored value, a mismatch recalibrates.
   Layout: [format tag -110] + 11 fields + K. The 1.0.x layout ([format tag -5] + the same 11 fields, no K) is
   read with K = -1 (unknown). A restart file in any other layout carries fields this build does not read, so
   it is ignored with a warning and the fix recalibrates (the restart itself still counts: the first setup
   keeps the restored charges). write_restart runs on every rank; rank 0 writes (the members are rank-uniform
   by construction).
-------------------------------------------------------------------------*/
void FixQEqSam::write_restart(FILE *fp)
{
  double list[13];
  int m = 0;
  list[m++] = ubuf((bigint) -110).d;   // format tag
  list[m++] = ubuf((bigint) lr_tagA).d;
  list[m++] = ubuf((bigint) lr_tagB).d;
  list[m++] = lr_self_meas;
  list[m++] = ubuf((bigint) lr_calibrated).d;
  list[m++] = ubuf((bigint) lr_nx).d;
  list[m++] = ubuf((bigint) lr_ny).d;
  list[m++] = ubuf((bigint) lr_nz).d;
  list[m++] = lr_gewald;
  list[m++] = lr_prd[0];
  list[m++] = lr_prd[1];
  list[m++] = lr_prd[2];
  list[m++] = ubuf((bigint) lr_calib_K).d;
  if (comm->me == 0) {
    int size = m * sizeof(double);
    fwrite(&size, sizeof(int), 1, fp);
    fwrite(list, sizeof(double), m, fp);
  }
}

void FixQEqSam::restart(char *buf)
{
  auto *list = (double *) buf;
  int m = 0;
  restart_restored = 1;   // Modify::add_fix found this fix's ID+style in the restart file (every rank)
  const bigint fmt = (bigint) ubuf(list[m++]).i;
  if (fmt != -5 && fmt != -110) {
    if (comm->me == 0)
      error->warning(FLERR, "fix {}: restart data in an unrecognised layout; ignored (recip_self is recalibrated)", id);
    return;
  }
  lr_tagA       = (tagint) ubuf(list[m++]).i;
  lr_tagB       = (tagint) ubuf(list[m++]).i;
  lr_self_meas  = list[m++];
  lr_calibrated = (int) ubuf(list[m++]).i;
  lr_nx         = (int) ubuf(list[m++]).i;
  lr_ny         = (int) ubuf(list[m++]).i;
  lr_nz         = (int) ubuf(list[m++]).i;
  lr_gewald     = list[m++];
  lr_prd[0]     = list[m++];
  lr_prd[1]     = list[m++];
  lr_prd[2]     = list[m++];
  lr_calib_K    = (fmt == -110) ? (int) ubuf(list[m++]).i : -1;
  molinv_valid = 0;
}

/* ----------------------------------------------------------------------
   per-atom RESTART persistence for the XL charge-dynamics state qdot/qddot -- the same two values
   already migrates across procs (grow_arrays/copy_arrays/pack_exchange/unpack_exchange above), now also
   round-tripped through a restart file. Without this, resuming `fix_modify xl` after a restart replayed a
   discontinuous charge-velocity kick (qdot/qddot silently reset to whatever uninitialized memory grow_arrays
   left behind). q_hist (ASPC) is deliberately NOT persisted here: it is a short predictor history that
   re-warms benignly over a few steps (the code falls back to the exact within-step Picard/CG solve while it
   refills -- quartic_scf / qeq_solve), unlike qdot/qddot, which are true integrated dynamical variables whose
   loss is a hard discontinuity, not a benign re-warm.
   Mirrors the standard LAMMPS per-atom-restart pattern (e.g. fix_move.cpp pack_restart/unpack_restart):
   buf[0] is reserved for THIS block's own size (so a later fix's restart blob on the same atom can skip past
   it); maxsize_restart()==size_restart()==3 (1 header + qdot + qddot, constant per atom).
   CONTINUITY NOTE: unpack_restart is only invoked (by Modify::add_fix, once per local atom) when the restart
   file actually carries a matching fix-ID+style block, i.e. only on a genuine restart round-trip -- so it is
   the right (and only) place to also mark xl_started=1: `initial_integrate` would otherwise see the FRESH
   fix's default xl_started==0 on the very first post-restart step and re-zero the just-restored qdot/qddot
   before they are ever used (xl_started itself is NOT restart_global state -- see the header note in
   fix_qeq_sam.h). Harmless no-op for decks that never enable `fix_modify xl` (lr_xl gates initial_integrate
   first) and for restart files without this block (unpack_restart is then simply never called).
-------------------------------------------------------------------------*/
int FixQEqSam::pack_restart(int i, double *buf)
{
  int n = 1;
  buf[n++] = qdot[i];
  buf[n++] = qddot[i];
  buf[0] = n;
  return n;
}

void FixQEqSam::unpack_restart(int nlocal, int nth)
{
  double **extra = atom->extra;
  int m = 0;
  for (int i = 0; i < nth; i++) m += static_cast<int>(extra[nlocal][m]);
  m++;                    // this block's own size (3 here; a larger block written by another build: the extra values are ignored)
  qdot[nlocal]  = extra[nlocal][m++];
  qddot[nlocal] = extra[nlocal][m++];
  restart_restored = 1;   // a genuine restart of THIS fix -> its first setup at step > 0 stays warm
  xl_started = 1;   // the restored qdot/qddot ARE a valid continuation state; do not let the next
                    // initial_integrate() re-zero them (see the CONTINUITY NOTE above).
}

int FixQEqSam::maxsize_restart()
{
  return 3;
}

int FixQEqSam::size_restart(int /*nlocal*/)
{
  return 3;
}

/* ----------------------------------------------------------------------
   on-site anharmonic diagonal for the GATED saddle. Mirrors apply_quartic_eta()
   (fix_qeq_sam_levels.cpp:509) term-for-term -- same anh_secant_add(), same lagged atom->q,
   same quartic_etafloor clamp -- but as an ADDEND to eta[type] (through onsite_extra) rather
   than a replacement of eta_loc, which on this path is the gate-width Schur hardness.
   The floor is applied to the TOTAL (eta + addend), as the standard path applies it to eta_loc.
-------------------------------------------------------------------------*/
void FixQEqSam::compute_gated_onsite()
{
  // --- Neaton screening on the GATED diagonal ---
  // `fix_modify etaloc diagonal on` (lr_etaloc) puts the environment-screened hardness eta_scr on the
  // solve diagonal of the STANDARD path (etaloc_diag_of, fix_qeq_sam_lr.cpp:48). The gated saddle
  // (lr_ewald=3) never read it: its diagonal was bare eta[type] (+onsite_extra), so under the gate the
  // Neaton image screening reached the gate WIDTH (cross_gap) and nothing else -- the same "silently
  // inert under the gate" class as the anharmonic fix this function was written for. Measured:
  // `etaloc diagonal on` was byte-identical to off on a gated field series. Route the screening
  // through the same additive hook as a per-atom DELTA, deta_scr = eta_scr - eta[type] (<= 0 when the
  // environment softens; eta_scr is built from eta0 so gself's folded self-energy never enters it),
  // as etaloc_diag_of does.
  // lr_etaloc off => deta_scr identically 0 => byte-identical.
  const bool scr_on = (lr_etaloc != 0);
  int *type = atom->type; int *mask = atom->mask; double *qa = atom->q;
  const int nlocal = atom->nlocal;
  if (scr_on) {
    for (int i = 0; i < nlocal; i++) {
      deta_scr[i] = 0.0;
      if (!(mask[i] & groupbit)) continue;
      // The delta is taken against the CHEMICAL hardness eta0, not the gself-folded eta: the Schur
      // screening softens the site's own curvature (eta0 -> eta_scr) and must leave the finite-width
      // self-energy that gself folded on top of it untouched. Taking it against eta collapsed the
      // molecule's diagonal to eta_scr alone (benzene C at -0.46 e each, measured) -- the self-energy
      // was being subtracted back out by the screening delta. eta0 == eta when gself is off.
      deta_scr[i] = eta_scr[i] - (eta0 ? eta0[type[i]] : eta[type[i]]);
    }
  }
  if (!lr_quartic) {
    // nothing anharmonic: the screening delta if on, else nullptr (byte-identical).
    onsite_extra = scr_on ? deta_scr : nullptr; return;
  }
  compute_quartic_gate();            // per-atom field gate for the wall (no-op gate=1 when fld0<=0); the
                                     // standard path runs this at fix_qeq_sam_lr.cpp:190, which the gated
                                     // branch returns before reaching
  for (int i = 0; i < nlocal; i++) {
    deta_anh[i] = 0.0;
    if (!(mask[i] & groupbit)) continue;
    const int t = type[i];
    double e = 0.0;                                    // accumulate ONLY the anharmonic secant
    const bool anh = anh_secant_add(e, qa[i], t, mask[i] & quartic_groupbit, quartic_gate[i]);
    if (!anh) continue;
    const double base = eta[t] + (scr_on ? deta_scr[i] : 0.0);
    if (base + e < quartic_etafloor) e = quartic_etafloor - base;   // floor on the TOTAL diagonal
    deta_anh[i] = e;
  }
  // Picard q0 shift on the gated/ACKS2 route. The saddle's charge rows act on x = q − q0 (reffield removes the
  // full on-site diagonal times q0, onsite_extra included), so a raw-q secant on a q0 != 0 row needs the same D·x_k − E'(q_k)
  // shift as the plain path (D = deta_anh, floored). Added to b_s below. anh_q0shift == 0 => nothing runs.
  if (anh_q0shift) {
    anh_rhs_alloc();
    for (int i = 0; i < nlocal; i++) {
      anh_rhs[i] = 0.0;
      if (!(mask[i] & groupbit) || !anh_q0shift_row(type[i], mask[i])) continue;
      const int t = type[i];
      double f = 0.0; anh_force_add(f, qa[i], t, mask[i] & quartic_groupbit, quartic_gate[i]);   // f = −E'(q_k)
      anh_rhs[i] = deta_anh[i]*(qa[i] - q0[t]) + f;
    }
  }
  if (scr_on) {
    for (int i = 0; i < nlocal; i++) onsite_sum[i] = deta_scr[i] + deta_anh[i];
    onsite_extra = onsite_sum;
  } else onsite_extra = deta_anh;
}

/* ----------------------------------------------------------------------
   post_force(): apply every FIX-OWNED position force here,
   AFTER pair->compute, which is LAMMPS's contract for a force-adding fix (cf. fix_efield). Applying them in pre_force
   let `Pair::virial_fdotr_compute` -- which sums x (x) f over the WHOLE accumulated atom->f under `newton on`, the
   host default -- pick them up a second time as the wrong-image local sum Sum_local x.F: `press` was wrong by +642 bar
   on a test frame (12-15 % of P) while pe, forces and charges were exact, and the error vanished under
   `newton off` / the Kokkos package defaults. Verified against -dE/dV by box scaling: the single count reproduces
   -4565.26 bar to 0.05 bar, the double count misses by ~300-700 bar.
   The tally itself is unchanged (add_etaloc_forces tallies W over local+ghost with ghost images, before the reverse
   comm); only WHERE the force lands in the step moved. v_init(vflag) therefore also moved here -- it must run in the
   hook that tallies. Cheap early-out first: nothing is pending on any deck without these features.
-------------------------------------------------------------------------*/
void FixQEqSam::post_force(int vflag)
{
  // v_init FIRST, before the early-out. compute pressure sums virial on every step
  // thermo_virial is raised, pending or not, and Fix::Fix never initialises virial[6]. `etaloc diagonal on` raises
  // thermo_virial; with `etaloc force off` nothing is pending, so press read stale heap doubles (frontier: 4.6e+204 bar).
  v_init(vflag);                       // zeroes virial and sets vflag_global iff thermo_virial was raised
  if (!etaloc_pending && !gate_pending) return;
  if (etaloc_pending)  { add_etaloc_forces(etaloc_refresh_pending); etaloc_pending = 0; etaloc_refresh_pending = false; }
  if (gate_pending)    { add_gate_forces();    gate_pending = 0; }   // E_X + dE_X/dx|_u (no q-response: HF at the saddle)
}

void FixQEqSam::setup(int vflag) { post_force(vflag); }          // the run-boundary force evaluation
// a minimizer force evaluation starts with no E_X folded; add_gate_forces sets gate_ex_min iff it applies the force.
// (FixQEqSamKokkos's wrappers zero it too, before their early-out, then reach these bodies.)
void FixQEqSam::min_setup(int vflag) { gate_ex_min = 0.0; post_force(vflag); }
void FixQEqSam::min_post_force(int vflag) { gate_ex_min = 0.0; post_force(vflag); }
void FixQEqSam::post_force_respa(int vflag, int ilevel, int /*iloop*/)
{
  if (ilevel == nlevels_respa-1) post_force(vflag);              // mirrors FixQEqBaseSam::pre_force_respa
}


/* ----------------------------------------------------------------------
   add_etaloc_forces(): the Hellmann-Feynman force of the screened hardness under `etaloc diagonal on`,
       F_k = -1/2 sum_i s_i^2 d eta_scr_i / dR_k, s_i = q_i - q0[type_i] (the on-site deviation; not a shifted centre),
   with the per-site gradients cached by compute_local_levels (etaloc_gbuf). The energy needs no new term:
   compute_scalar already reports 1/2 eself_diag_of s^2 = 1/2 (eta_scr + gself delta) s^2. Clusters contain ghosts
   whose owners never see site i's cluster, so the force goes into a fix-owned local+ghost buffer and a reverse comm
   (pack_flag 16) -- independent of newton_pair. Every term is a central pair force inside a cluster with zero net
   sum, so the fdotr virial over local+ghost BEFORE the reverse comm is the pair-decomposed virial. Clamped
   sites carry no gradient (their energy is flat in eta_scr).
-------------------------------------------------------------------------*/
/* the gradient-cache freshness test, shared by its two consumers (add_etaloc_forces, add_gate_forces). The
   cache is valid for the positions of the step it was built on and for the atom indices of the neighbor build it was built
   after; `etaloc cache` reuses it across non-reneighbor steps by design (refused at init with
   either force on, so that branch is reached only with both forces off).*/
bool FixQEqSam::etaloc_cache_fresh(bool force_refresh) const
{
  return !force_refresh && etaloc_gbuf_step >= 0 && etaloc_gbuf_lastcall == neighbor->lastcall &&
         (etaloc_gbuf_step == update->ntimestep || (etaloc_cache && etaloc_valid));
}

void FixQEqSam::add_etaloc_forces(bool force_refresh)
{
  if (!etaloc_cache_fresh(force_refresh)) etaloc_refresh_levels();
  const int nlocal = atom->nlocal, nall = nlocal + atom->nghost;
  if (nall > f_scr_nmax || !f_scr) {
    memory->destroy(f_scr);
    f_scr_nmax = atom->nmax > nall ? atom->nmax : nall;
    memory->create(f_scr, f_scr_nmax, 3, "samqeq:f_scr");
  }
  for (int k = 0; k < nall; k++) f_scr[k][0] = f_scr[k][1] = f_scr[k][2] = 0.0;
  const double *q = atom->q; const int *type = atom->type; const int *mask = atom->mask;
  if (etaloc_gbuf)
  for (size_t t = 0; t < etaloc_gbuf->size(); t++)                // fixed thread order => deterministic sum
    for (const EtalocGrad &e : (*etaloc_gbuf)[t]) {
      const double s = q[e.site] - q0[type[e.site]];      // centre q0 (dn is a constraint, not a centre)
      const double c = -0.5*s*s;
      f_scr[e.k][0] += c*e.g[0]; f_scr[e.k][1] += c*e.g[1]; f_scr[e.k][2] += c*e.g[2];
    }
  if (vflag_global) {                                             // fdotr over local+ghost, before the reverse comm
    double **x = atom->x;
    for (int k = 0; k < nall; k++) {
      virial[0] += x[k][0]*f_scr[k][0]; virial[1] += x[k][1]*f_scr[k][1]; virial[2] += x[k][2]*f_scr[k][2];
      virial[3] += x[k][0]*f_scr[k][1]; virial[4] += x[k][0]*f_scr[k][2]; virial[5] += x[k][1]*f_scr[k][2];
    }
  }
  pack_flag = 16; comm->reverse_comm(this, 3);                    // ghost contributions -> owners
  double **f = atom->f;
  for (int k = 0; k < nlocal; k++) { f[k][0] += f_scr[k][0]; f[k][1] += f_scr[k][1]; f[k][2] += f_scr[k][2]; }
  host_f_dirty = 1;
}

/* ----------------------------------------------------------------------
   add_gate_forces() (fix_qeq_sam.h at gate_force for the derivation): the gated saddle's u-block energy
       E_X = 1/2 sum_{pairs} W_ij (u_i - u_j)^2 + 1/2 (xreg + lr_ridge) sum_i u_i^2 = -1/2 u^T X_eff u
   and its position force F_k += +dE_X/dx_k|_u = sum_j 1/2 (u_k - u_j)^2 dW_kj/dr r^_kj (the PLUS sign is the saddle's:
   L* = pe + E_X but the explicit R-dependence enters L as +1/2 u^T X u = -E_X; no dq/dR, du/dR terms -- the saddle is
   stationary in both). u is the potential block of the last committed solve: s_hist_X[i][0] = s[NN+i] at calculate_Q
   (fix_qeq_sam.cpp), which MIGRATES with the atom (ACKS2 copy_arrays), so a nevery-skip or setup-skip step (no solve,
   lists rebuilt, s itself stale) still sees the right u per atom; ghosts get it by forward comm (pack_flag 6).
   Pair set = exactly compute_X's: the fix's half list (REQ_NEWTON_OFF, id 0), group mask both ends, r <= swb, the same
   full->half tag/image dedup, W == 0 skipped. Each physical pair is therefore counted once across all ranks: E_X is a
   plain Allreduce and the pair force lands on i and j (j may be a ghost) in the fix-owned f_scr buffer, reverse-comm'd
   with pack_flag 16 (comm_reverse >= 3 raised in init) -- newton-independent, the etaloc pattern. Virial: fdotr
   over local+ghost BEFORE the reverse comm (central pair forces with zero net sum => the pair-decomposed virial), and the
   force is applied in post_force, after Pair::virial_fdotr_compute, so `newton on` cannot count it twice.
   Chain term through eta_loc(R) in the inter gate factor (fix_qeq_sam.h at gate_chain): the pair walk also
   accumulates the per-site gate susceptibility Lambda_s = dE_X/d eta_loc_s (local + ghost shares, reverse-comm'd with
   pack_flag 6), and F_k += sum_s Lambda_s d eta_loc_s/dR_k is the contraction with the gradient cache (etaloc_gbuf,
   built by compute_local_levels at the solve, or refreshed here on a nevery/setup skip step), into the SAME f_scr before
   the fdotr. `gatechain off` (gate_chain 0) restores the fixed-eta_loc force and its once-per-run WARNING; with the chain on the
   d > 0 inter pairs and the Lambda != 0 sites are reported once per run as an INFO line instead.
-------------------------------------------------------------------------*/
void FixQEqSam::add_gate_forces()
{
  // (0) the chain term contracts the gradient cache, which must belong to the eta_loc the pair walk below reads
  //     (cross_gap). On a solved step init_matvec's compute_local_levels built both at this R and list build; on a nevery /
  //     setup skip step (no solve) eta_loc is the last solve's, so refresh levels + cache at the current R first -- this also
  //     moves the Omega'(r) g(d) term to the current eta_loc on those steps. Rank-uniform test.
  const bool chain = gate_chain_want();
  if (chain && !etaloc_cache_fresh(false)) etaloc_refresh_levels();
  const int nlocal = atom->nlocal, nall = nlocal + atom->nghost;
  int *mask = atom->mask; tagint *tag = atom->tag; double **x = atom->x;
  // (1) u per atom: local from the migrating history, ghosts by forward comm
  if (nall > gate_u_nmax || !gate_u) {
    memory->destroy(gate_u);
    gate_u_nmax = atom->nmax > nall ? atom->nmax : nall;
    memory->create(gate_u, gate_u_nmax, "samqeq:gate_u");
  }
  for (int i = 0; i < nlocal; i++) gate_u[i] = ((mask[i] & groupbit) && s_hist_X) ? s_hist_X[i][0] : 0.0;
  for (int i = nlocal; i < nall; i++) gate_u[i] = 0.0;
  comm_v = gate_u; pack_flag = 6; comm->forward_comm(this);
  // (2) the fix-owned local+ghost force buffer (shared with the etaloc force; both run inside this post_force).
  //     `gateforce off` (gate_force 0): E_X and the chain count only -- no buffer, no force, no virial, no reverse comm.
  if (gate_force) {
    if (nall > f_scr_nmax || !f_scr) {
      memory->destroy(f_scr);
      f_scr_nmax = atom->nmax > nall ? atom->nmax : nall;
      memory->create(f_scr, f_scr_nmax, 3, "samqeq:f_scr");
    }
    for (int k = 0; k < nall; k++) f_scr[k][0] = f_scr[k][1] = f_scr[k][2] = 0.0;
    if (chain) {                   // Lambda_s over local+ghost (a ghost's share goes back to its owner below)
      if (nall > gate_lam_nmax || !gate_lam) {
        memory->destroy(gate_lam);
        gate_lam_nmax = atom->nmax > nall ? atom->nmax : nall;
        memory->create(gate_lam, gate_lam_nmax, "samqeq:gate_lam");
      }
      for (int k = 0; k < nall; k++) gate_lam[k] = 0.0;
    }
  }
  // (3) the pair walk (compute_X's list, cutoff, mask and dedup)
  constexpr double SMALL = 1e-4;
  const double swb2 = swb*swb;
  const double gam2 = gamma_align*gamma_align;
  const int inum = list->inum; int *il = list->ilist, *nnb = list->numneigh, **fnb = list->firstneigh;
  double ex = 0.0; bigint nchain = 0;
  for (int ii = 0; ii < inum; ii++) {
    const int i = il[ii];
    if (!(mask[i] & groupbit)) continue;
    int *jl = fnb[i]; const int jnum = nnb[i];
    for (int jj = 0; jj < jnum; jj++) {
      const int j = jl[jj] & NEIGHMASK;
      if (!(mask[j] & groupbit)) continue;
      const double dx = x[j][0]-x[i][0], dy = x[j][1]-x[i][1], dz = x[j][2]-x[i][2];
      const double rsq = dx*dx+dy*dy+dz*dz;
      if (rsq > swb2) continue;
      int flag = 0;
      if (j < nlocal) flag = 1;
      else if (tag[i] < tag[j]) flag = 1;
      else if (tag[i] == tag[j]) {
        if (dz > SMALL) flag = 1;
        else if (fabs(dz) < SMALL) { if (dy > SMALL) flag = 1;
          else if (fabs(dy) < SMALL && dx > SMALL) flag = 1; }
      }
      if (!flag) continue;
      const double r = sqrt(rsq);
      double w, dgap, ddi, ddj;
      const double dw = calc_dw(i, j, r, w, dgap, ddi, ddj);
      if (w == 0.0) continue;
      const double du = gate_u[i] - gate_u[j];
      ex += 0.5*w*du*du;
      if (dgap > 0.0) nchain++;
      if (!gate_force) continue;
      // F_i = +dE_X/dx_i = 1/2 du^2 W'(r) (x_i - x_j)/r = -c (dx,dy,dz); F_j = +c (dx,dy,dz)
      const double c = 0.5*du*du*dw / r;
      f_scr[i][0] -= c*dx; f_scr[i][1] -= c*dy; f_scr[i][2] -= c*dz;
      f_scr[j][0] += c*dx; f_scr[j][1] += c*dy; f_scr[j][2] += c*dz;
      // the pair's share of the gate susceptibility, Lambda_s += 1/2 du^2 dW/dd dd/d eta_s with
      // dW/dd = Omega g'(d) = W (-2 d/(d^2+gamma^2)); ddi/ddj are 1/2 (open, unclamped) or 0. Inter pairs only
      // (dgap > 0; intra returns -1 and 0/0). Same PLUS sign as the pair term above.
      if (chain && dgap > 0.0) {
        const double clam = -du*du*w*dgap / (dgap*dgap + gam2);
        gate_lam[i] += clam*ddi; gate_lam[j] += clam*ddj;
      }
    }
  }
  // (4) the regularisation part of -1/2 u^T X_eff u: X_diag -= (xreg + lr_ridge) on every group row (init_matvec);
  //     R-independent => energy only. 1e-6 eV at the default xreg; exactly 0 under `xreg 0` with no ridge.
  const double reg = xreg + lr_ridge;
  if (reg != 0.0) for (int i = 0; i < nlocal; i++) if (mask[i] & groupbit) ex += 0.5*reg*gate_u[i]*gate_u[i];
  MPI_Allreduce(&ex, &gate_ex, 1, MPI_DOUBLE, MPI_SUM, world);
  MPI_Allreduce(&nchain, &gate_nchain, 1, MPI_LMP_BIGINT, MPI_SUM, world);
  if (gate_force) {
    if (chain) {
      // (3b) ghost shares of Lambda -> owners. Each physical pair entered the walk once globally (the half-list
      //      dedup above), so after this reverse every LOCAL gate_lam[s] is the complete sum over s's pairs. comm_v was
      //      gate_u for the forward comm in (1): it is re-pointed here on purpose (pack_flag 6 packs comm_v, 1 double).
      comm_v = gate_lam; pack_flag = 6; comm->reverse_comm(this, 1);
      // (3c) the chain force: F_k += sum_s Lambda_s d eta_loc_s/dR_k over the cache (sites are LOCAL: compute_local_levels
      //      walks the full list's ilist; k is local or ghost in the SAME index space as this walk -- reneighboring
      //      happens before pre_force and nothing re-indexes between pre_force and post_force; a skip step refreshed the
      //      cache at the current index space in (0)). Fixed thread order => deterministic; into the same f_scr as the
      //      pair term, BEFORE the fdotr below, so one virial tally covers both (every cache entry set is a zero-sum set of
      //      central pair forces inside one cluster, exactly the add_etaloc_forces argument).
      bigint nsites = 0;
      if (etaloc_gbuf)
      for (size_t t = 0; t < etaloc_gbuf->size(); t++)
        for (const EtalocGrad &e : (*etaloc_gbuf)[t]) {
          const double L = gate_lam[e.site];
          if (L == 0.0) continue;
          f_scr[e.k][0] += L*e.g[0]; f_scr[e.k][1] += L*e.g[1]; f_scr[e.k][2] += L*e.g[2];
        }
      for (int i = 0; i < nlocal; i++) if (gate_lam[i] != 0.0) nsites++;
      MPI_Allreduce(&nsites, &gate_nchain_sites, 1, MPI_LMP_BIGINT, MPI_SUM, world);   // chain is deck state: rank-uniform
    } else gate_nchain_sites = 0;
    if (vflag_global) {                                           // fdotr over local+ghost, before the reverse comm
      for (int k = 0; k < nall; k++) {
        virial[0] += x[k][0]*f_scr[k][0]; virial[1] += x[k][1]*f_scr[k][1]; virial[2] += x[k][2]*f_scr[k][2];
        virial[3] += x[k][0]*f_scr[k][1]; virial[4] += x[k][0]*f_scr[k][2]; virial[5] += x[k][1]*f_scr[k][2];
      }
    }
    pack_flag = 16; comm->reverse_comm(this, 3);                  // ghost contributions -> owners
    double **f = atom->f;
    for (int k = 0; k < nlocal; k++) { f[k][0] += f_scr[k][0]; f[k][1] += f_scr[k][1]; f[k][2] += f_scr[k][2]; }
    host_f_dirty = 1;
    gate_ex_min = gate_ex;          // the E_X whose gradient was just applied (allreduced => rank-uniform); read by
                                    // compute_scalar only under minimize (whichflag 2), so MD is untouched
  }
  if (gate_force && gate_nchain > 0 && !gate_warn_chain) {         // rank-uniform (allreduced counts, per-run flag)
    gate_warn_chain = 1;
    if (comm->me == 0) {
      if (chain)   // the default -- say so once (INFO), the WARNING below is the `gatechain off` path only
        utils::logmesg(lmp, "samqeq gateforce: step {}: eta_loc chain term applied on {} inter-fragment gated pair(s) with "
                            "an open resonance offset (d > 0) ({} site(s) with a non-zero gate susceptibility Lambda = "
                            "dE_X/d eta_loc; `fix_modify {} gatechain off` restores the force at fixed "
                            "eta_loc)\n", update->ntimestep, gate_nchain, gate_nchain_sites, id);
      else
        error->warning(FLERR, "samqeq gateforce: step {}: {} inter-fragment gated pair(s) with an open resonance offset "
                              "(d > 0) under `fix_modify {} gatechain off`: the gate force applies dOmega/dr * gate(d) at "
                              "FIXED eta_loc and the eta_loc(R) chain term of gate(d) is NOT applied ("
                              "non-conservative near resonance: 2.7 eV/A FD residual and -0.52 eV/100 fs NVE drift on the "
                              "two-fragment probe). `gatechain on` (the default) applies it "
                              "(warned once per run)",
                       update->ntimestep, gate_nchain, id);
    }
  }
}

/* ----------------------------------------------------------------------
   Topology graph edges. `etaloc edges auto` uses the bond topology whenever the
   system carries bonds; `distance` (the default again since, see fix_qeq_sam.h) keeps the kappa exp(-r^2/r_ov^2) >
   graph_wedge test, the design feature for bond-free MLIP / reactive systems. Only the hop pruning reads the edge set; the Laplacian weights and therefore the
   etaloc force are unchanged.
-------------------------------------------------------------------------*/
void FixQEqSam::etaloc_resolve_edges()
{
  const bool molecular = (atom->molecular != Atom::ATOMIC);
  const bool has_bonds = molecular && atom->nbonds > 0;
  int eff = 0;
  if (etaloc_edges == 1) {
    if (!has_bonds)
      error->all(FLERR, "samqeq: `fix_modify {} etaloc edges topology` needs a bond topology and this system has none "
                        "(use `etaloc edges auto`, the default, or `distance`)", id);
    eff = 1;
  } else if (etaloc_edges == 2 && has_bonds) eff = 1;
  if (eff == 1 && atom->molecular == Atom::MOLECULAR) {       // a ghost carries at most NB12 partner tags
    int over = 0, anyover = 0;
    if (atom->nspecial) for (int i = 0; i < atom->nlocal; i++) if (atom->nspecial[i][0] > NB12) { over = 1; break; }
    MPI_Allreduce(&over, &anyover, 1, MPI_INT, MPI_MAX, world);
    if (anyover) {
      if (etaloc_edges == 1)
        error->all(FLERR, "samqeq: `etaloc edges topology`: an atom has more than {} bonded partners (NB12); use "
                          "`etaloc edges distance`", (int) NB12);
      eff = 0;
      if (comm->me == 0)
        error->warning(FLERR, "samqeq: etaloc edges auto -> DISTANCE: an atom has more than {} bonded partners (NB12), "
                              "so the topology cannot be carried to ghosts", (int) NB12);
    }
  }
  if (eff == 1 && atom->molecular == Atom::TEMPLATE) {        // template special lists are the edge source
    int ok = 1;
    for (int k = 0; k < atom->nmolecule; k++)
      if (atom->molecules[k]->bondflag && !atom->molecules[k]->specialflag) ok = 0;
    if (!ok) {
      if (etaloc_edges == 1)
        error->all(FLERR, "samqeq: `etaloc edges topology`: a molecule template has bonds but no special lists");
      eff = 0;
      if (comm->me == 0)
        error->warning(FLERR, "samqeq: etaloc edges auto -> DISTANCE: a molecule template has bonds but no special lists");
    }
  }
  if (eff != etaloc_edges_eff) { b12_lastcall = -1; edges_logged = 0; etaloc_valid = 0; }   etaloc_comp_noted = 0; if (etaloc_comp) etaloc_comp->valid = 0; if (molecular && etaloc_comp_mode()) comm_forward = MAX(comm_forward, 5);   // one exclusion NOTE per run, relabel at the first pass; pack_flag 21 ships label + u[3] + ext (Comm sizes its buffers from comm_forward)
  etaloc_edges_eff = eff;
  // Tell the user whenever the cluster levels are built with molecules and hop pruning (every gas / gated / bondsoft
  // solve builds them for the gate widths, and `etaloc diagonal on` for the diagonal).
  const bool levels_used = (lr_etaloc || lr_ewald == 0 || lr_ewald == 3 || lr_bondsoft == 1);
  if (comm->me == 0 && levels_used && molecular && graph_hop_max > 0) {
    const double rstar = (kappa_bond > graph_wedge && graph_wedge > 0.0) ? r_ov*sqrt(log(kappa_bond/graph_wedge)) : 0.0;
    if (eff == 1)
      utils::logmesg(lmp, "samqeq: NOTE etaloc graph edges = TOPOLOGY ({} bonds; 1-2 partners from the {}), {} -- "
                          "hops 1..{} pruned from each local cluster, graph_wedge {:.3f} NOT used. `fix_modify {} etaloc "
                          "edges distance` restores the distance criterion (edge iff r < {:.3f} A). Pruning a small molecule's "
                          "own atoms lowers eta_scr; the `etaloc floor` bounds it\n",
                     atom->nbonds, atom->molecular == Atom::TEMPLATE ? "molecule templates" : "special lists",
                     etaloc_edges == 2 ? "switched on automatically because the system carries bonds" : "requested",
                     graph_hop_max, graph_wedge, id, rstar);
    else if (etaloc_edges == 0 && has_bonds)
      utils::logmesg(lmp, "samqeq: NOTE etaloc graph edges are DISTANCE-based (requested; edge iff r < {:.3f} A) "
                          "although this system carries {} bonds -- `fix_modify {} etaloc edges auto` (the default) prunes "
                          "by the bond topology instead\n",
                     rstar, atom->nbonds, id);
  }
}

/* 1-2 partner tags for local atoms (from special) shipped to ghosts, so a (ghost, ghost) cluster pair can be
   tested. Rebuilt once per neighbor build (atoms only migrate then). MOLECULAR systems only.*/
void FixQEqSam::etaloc_build_b12()
{
  if (atom->nmax > b12_nmax || !b12) {
    memory->destroy(b12); memory->destroy(nb12);
    b12_nmax = atom->nmax;
    memory->create(b12, b12_nmax, NB12, "samqeq:b12");
    memory->create(nb12, b12_nmax, "samqeq:nb12");
  }
  const int nlocal = atom->nlocal;
  for (int i = 0; i < nlocal; i++) {
    const int n = atom->nspecial ? atom->nspecial[i][0] : 0;
    nb12[i] = n < NB12 ? n : NB12;                     // resolve_edges refused n > NB12 in topology mode
    for (int k = 0; k < NB12; k++) b12[i][k] = (k < nb12[i]) ? atom->special[i][k] : 0;
  }
  pack_flag = 17; comm->forward_comm(this, NB12 + 1);
  b12_lastcall = neighbor->lastcall;
}

bool FixQEqSam::etaloc_edge12(int ia, int ib) const
{
  if (atom->molecular == Atom::TEMPLATE) {
    const int mi = atom->molindex[ia];
    if (mi < 0 || mi != atom->molindex[ib]) return false;
    const Molecule *tm = atom->molecules[mi];
    const int ka = atom->molatom[ia]; const tagint kb = atom->molatom[ib] + 1;   // template lists are 1-based
    for (int s = 0; s < tm->nspecial[ka][0]; s++) if (tm->special[ka][s] == kb) return true;
    return false;
  }
  const tagint tb = atom->tag[ib];
  for (int s = 0; s < nb12[ia]; s++) if (b12[ia][s] == tb) return true;
  return false;
}

/* the skip paths (nevery, run-boundary setup) return before the solve refreshes its list pointers and grows
   its storage; the levels pass needs both. Same three steps the solve path takes, in the same order.*/
void FixQEqSam::etaloc_refresh_levels()
{
  NN = atom->nlocal + atom->nghost;
  nn = list->inum; ilist = list->ilist; numneigh = list->numneigh; firstneigh = list->firstneigh;
  if (atom->nmax > nmax) reallocate_storage();
  compute_local_levels();
}

/* an NPT deck must see the etaloc force's virial without a separate `fix_modify virial yes`. Called when
   `etaloc diagonal on` or `etaloc force on` is issued; `etaloc force off` leaves thermo_virial to the deck.*/
void FixQEqSam::etaloc_virial_flags()
{
  if (lr_etaloc && etaloc_force) thermo_virial = 1;
}

/* ----------------------------------------------------------------------
   option A: per-type-pair PQEq Gaussian radius overrides (`fix_modify shieldpair`). The fix owns the
   table; init() pushes it into pair coul/shield/intra so forces and the solve use ONE kernel, and
   check_shield_consistency() (channel 5) verifies the copy. Kokkos device kernels (pair /kk and the fix's
   device solve) carry only the per-type Rc, so an override there is refused rather than silently ignored.
-------------------------------------------------------------------------*/
void FixQEqSam::shield_rpair_ensure()
{
  if (shield_rpair) return;
  const int np1 = atom->ntypes + 1;
  memory->create(shield_rpair, np1, np1, "samqeq:shield_rpair");
  for (int i = 0; i < np1; i++) for (int j = 0; j < np1; j++) shield_rpair[i][j] = 0.0;
}

void FixQEqSam::push_shield_pairs()
{
  if (!shield_rpair) return;
  int nset = 0;
  for (int i = 1; i <= atom->ntypes; i++) for (int j = i; j <= atom->ntypes; j++) if (shield_rpair[i][j] > 0.0) nset++;
  if (nset == 0) return;
  if (shield_gauss != SHIELD_GAUSSIAN)
    error->all(FLERR, "samqeq: fix_modify shieldpair is defined for the PQEq Gaussian kernel only (`fix_modify {} shield gaussian`)", id);
  if (strstr(style, "/kk") || force->pair_match("coul/shield/intra/kk", 1))
    error->all(FLERR, "samqeq: fix_modify shieldpair is not supported on the Kokkos kernels (fix {} / pair coul/shield/intra/kk carry per-type Rc only)", style);
  auto *csp = dynamic_cast<PairCoulShieldIntra *>(force->pair_match("coul/shield/intra", 0));
  std::string msg;
  for (int i = 1; i <= atom->ntypes; i++)
    for (int j = i; j <= atom->ntypes; j++)
      if (shield_rpair[i][j] > 0.0) {
        if (csp) csp->shield_rpair_set(i, j, shield_rpair[i][j]);
        msg += fmt::format(" ({},{}) R={:.4f} [rule {:.4f}]", i, j, shield_rpair[i][j],
                           sqrt(0.5*(gamma[i]*gamma[i] + gamma[j]*gamma[j])));
      }
  if (comm->me == 0)
    utils::logmesg(lmp, "samqeq: shieldpair overrides{} -> {}\n", msg,
                   csp ? "pushed to pair coul/shield/intra (forces + solve share the kernel)"
                       : "fix-side only (no pair coul/shield/intra in this deck)");
}

/* ----------------------------------------------------------------------
   Route-0 gate NOTE (1.1.0). In 1.0.x calc_w returned 0 for every inter-fragment pair, so lr_ewald 0 had no
   inter-fragment coupling; 1.1.0 applies the alignment gate there. compute_X counts, on its first call of a
   run while armed, the inter-fragment pairs that enter X with a nonzero weight (r0note_count), and this
   routine reduces the count and prints the NOTE once per fix if any exist. Log text only: no value, no
   WARNING count changes. Called on every rank (compute_X runs inside the collective solve).
-------------------------------------------------------------------------*/
void FixQEqSam::r0note_count(int i, int j)
{
  const tagint *mol = atom->molecule;
  if (!(mol && mol[i] != 0 && mol[i] == mol[j])) r0note_n++;
}

void FixQEqSam::route0_gate_note()
{
  r0note_arm = 0; r0note_want = 0;
  bigint n = 0;
  MPI_Allreduce(&r0note_n, &n, 1, MPI_LMP_BIGINT, MPI_SUM, world);
  r0note_n = 0;
  if (n == 0) return;
  r0note_done = 1;
  if (comm->me == 0)
    utils::logmesg(lmp, "samqeq: NOTE lr_ewald 0 gate: {} inter-fragment pair(s) are coupled by the alignment gate "
                        "at step {}. samQEq 1.1.0 applies the inter-fragment gate on route 0; 1.0.x did not (its route-0 "
                        "response coupled atoms of the same molecule only), so a deck with several fragments, atoms with "
                        "molecule ID 0, or no molecule IDs gives different charges and energies than under 1.0.x. No "
                        "keyword restores the 1.0.x route 0 (gamma_align must be > 0); for strictly neutral fragments "
                        "use lr_ewald 1 or 2.\n", n, update->ntimestep);
}

/* xl on the gated saddle or on the bondsoft saddle (called after route_refusals at its three sites: route_guard,
   setup_pre_force, init). pre_force returns in its xl branch before the lr_ewald 3 and the bondsoft branches, so the
   propagator would run the plain long-range operator while the route is logged as gated / bondsoft. Appended at the end
   of the file so that no FLERR line moves.*/
static void xl_route_refusals(Error *error, const char *id, int lr_ewald, int lr_bondsoft, int lr_xl)
{
  if (lr_xl && lr_ewald == 3)
    error->all(FLERR, "samqeq: fix_modify {} xl with param header lr_ewald 3 (the gated Ewald saddle): the "
                      "extended-Lagrangian propagator uses the plain long-range operator (per-fragment projection), so the "
                      "gate (the X block) would be absent in the dynamics while the route is logged as gated. Use param "
                      "header lr_ewald 2 (kspace_style pppm/samqeq) with xl, or drop xl to run the gated saddle "
                      "(Born-Oppenheimer)", id);
  if (lr_xl && lr_bondsoft == 1)
    error->all(FLERR, "samqeq: fix_modify {} xl with bondsoft (the bcut ACKS2 saddle): the extended-Lagrangian propagator "
                      "uses the plain long-range operator, so the bond-softness (X) block would be absent in the dynamics "
                      "while the route is logged as bondsoft. Drop xl to run the bondsoft saddle (Born-Oppenheimer), or "
                      "drop bondsoft to run xl on the plain long-range path", id);
}

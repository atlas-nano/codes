// clang-format off
/* ----------------------------------------------------------------------
   samQEq (fix qeq/sam): long-range Ewald (reciprocal-in-matvec) projected-CG plain-QEq path.
   Split out of fix_qeq_sam.cpp; all routines are members of class FixQEqSam
   (declared in fix_qeq_sam.h) -- a separate translation unit, not a new class.
-------------------------------------------------------------------------*/

#include "fix_qeq_sam.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "platform.h"   // host phase timers
#include "force.h"
#include "group.h"
#include "neighbor.h"   // ASPC: neighbor->ncalls (rebuild detector for q_hist reset)
#include "memory.h"
#include "neigh_list.h"
#include "update.h"
#include "kspace.h"
#include "pppm_samqeq.h"
#include "math_const.h"
#include "modify.h"
#include "input.h"       // Input::command names a `rerun` in the legacy-pair calibration warning (log text only)

#include <cmath>
#include <cstring>
#if defined(_OPENMP)
#include <omp.h>
#include <vector>
#include <limits>
#include <climits>
#endif
#include <vector>          // needed with or without OpenMP
#include <unordered_map>
#include <algorithm>
#include <string>
#include <utility>
#include <climits>         // SADDLE-PINS: INT_MAX, with or without OpenMP
#include <map>             // SADDLE-PINS: per-rank molecule tally

using namespace LAMMPS_NS;
using namespace FixConst;

/* ----------------------------------------------------------------------
   the lr solve-diagonal BASE at site i: the screened eta_loc delta under `etaloc diagonal on` / the quartic
   secant, else the bare per-type eta. All operator and preconditioner sites route here, so they stay consistent.
-------------------------------------------------------------------------*/
double FixQEqSam::etaloc_diag_of(int i)
{
  const int t = atom->type[i];
  // the XL charge-force matvec takes the BARE harmonic diagonal (== eself_diag_of under XL, where etaloc is
  // refused); the anharmonic gradient enters exactly once, through anh_force_add. The secant on eta_loc stays for the XL
  // mass weighting, which reads eta_loc directly.
  if (xl_bare_diag) return eta[t];
  if (lr_etaloc || lr_quartic) {
    // gself: eta_loc is the Schur complement of the CHEMICAL hardness eta0 (levels.cpp reads
    // eta0 so the folded finite-width self-energy never enters the screening). The solve diagonal is
    // therefore the folded eta plus the screening DELTA (eta_loc - eta0) -- NOT eta_loc alone, which
    // would silently drop gself on every site (measured: benzene C at -3.26 e on the plain
    // path vs -0.13 on the gated path, same params, once levels.cpp switched to eta0). Identical to the
    // old `return eta_loc[i]` whenever gself is off (eta == eta0) => byte-identical default.
    // Under lr_quartic-only, eta_loc is seeded from eta0 too (levels.cpp apply_quartic_eta), so this same
    // expression yields eta[t] + secant (seeding it from eta[t] would count E_self twice).
    return eta[t] + (eta_loc[i] - (eta0 ? eta0[t] : eta[t]));
  }
  return eta[t];
}

/* ----------------------------------------------------------------------
   eself_diag_of: the HARMONIC on-site curvature the solve places on row i -- the part of etaloc_diag_of
   that multiplies s = q - q0 in the energy 1/2 D s^2 -- EXCLUDING the ridge (a regulariser: excluded from pe,
   but NOT energy-free -- its 1/2 r s^2 is reported on f_id[14] and its refresh work conserved with f_id[15],
   the ridge energy) and the anharmonic secant (anh_energy_add reports that energy exactly). This is the only
   curvature compute_scalar may report; anything else makes pe a
   functional the charges do not minimise, so the forces do not integrate it (FD check:
   plain gself 1.7e-2 -> 2.9e-4 eV/A).
     plain path eta[t] (the gself-folded param)
     etaloc diagonal on, in-group eta_scr[i] + (eta[t] - eta0[t]) (screened CHEMICAL eta + the gself delta,
                                                                          == etaloc_diag_of minus the quartic secant)
     not in the fix group (rep-B frozen solute), or before the first solve: eta[t]
   MUST mirror etaloc_diag_of's branch structure; change them together.
   gself off => eta[t] == eta0[t] bitwise and the delta is exactly 0.0 => byte-identical to the pre-fix report on
   every branch.
   The form eta_scr + (eta - eta0) rather than eta + (eta_scr - eta0) is deliberate: it adds an exact 0.0 when
   gself is off, where the other form is x + (y - x), which is not bitwise y.
-------------------------------------------------------------------------*/
double FixQEqSam::eself_diag_of(int i, bool in_group)
{
  const int t = atom->type[i];
  if (lr_etaloc && etaloc_valid && in_group) {
    return eta_scr[i] + (eta0 ? eta[t] - eta0[t] : 0.0);
  }
  return eta[t];
}
using MathConst::MY_PIS;

#if defined(_OPENMP)
namespace {
/* ----------------------------------------------------------------------
   OpenMP threading -- deterministic thread-ordered reduction helper.
   Partitions ii in [0,n) across `nth` OpenMP threads with schedule(static) -- a FIXED, contiguous
   chunking that depends only on (n,nth), never on runtime scheduling/timing -- each thread folds its
   own chunk into a private accumulator via `combine(acc, body(ii))`, then the nth per-thread partials
   are folded together in FIXED thread-index order 0..nth-1 (a plain serial loop, NOT
   `#pragma omp reduction`, whose pairwise/tree combine order is unspecified by the OpenMP standard and
   can vary between runs/compilers/thread counts). Net effect: bit-identical results run-to-run at a
   FIXED nth (the SPEC's determinism requirement) -- though NOT bit-identical to the nth==1 serial
   accumulation (FP reorder; same accepted standing policy as `-sf opt`, never for bit-tests). Only
   ever called from an `if (omp_go(nth, n))` branch (nth>1 AND n>=OMP_GRAIN, fix_qeq_sam.h) -- the
   gate-fails branch always takes the ORIGINAL untouched serial loop instead (see call sites below), so
   this template is never exercised by the 24-case suite (no `package omp`) NOR on small per-rank loops
   (< OMP_GRAIN iterations), where the fork/join overhead exceeds the work (measured: 639-atom cell,
   OMP4 36% slower without the grain gate).
   `combine` must be associative+commutative (sum or max); non-finite guards fold naturally into a max
   (returning a saturating sentinel, e.g. 1e30, from `body` for a non-finite element).
-------------------------------------------------------------------------*/
template <typename Body, typename Combine>
inline double omp_reduce(int n, int nth, double init, Combine combine, Body body)
{
  std::vector<double> parts(nth, init);
#pragma omp parallel num_threads(nth)
  {
    int tid = omp_get_thread_num();
    double local = init;
#pragma omp for schedule(static)
    for (int ii = 0; ii < n; ii++) local = combine(local, body(ii));
    parts[tid] = local;
  }
  double acc = init;
  for (int t = 0; t < nth; t++) acc = combine(acc, parts[t]);   // deterministic thread-ORDERED combine
  return acc;
}
static inline double omp_max(double a, double b) { return a > b ? a : b; }
static inline double omp_sum(double a, double b) { return a + b; }
}
#endif

/* ----------------------------------------------------------------------
   Route B: PLAIN-QEq long-range solve (no gated-X saddle). compute_H supplies the erfc(g_ewald r)/r
   real-space split; qeq_solve does two SPD CG solves of H = η + full 1/r Coulomb (reciprocal + Ewald self
   added in qeq_matvec via the reliable pppm/samqeq compute_vector) and enforces per-molecule neutrality.
   The SPD operator is well-conditioned (diagonally dominant, η≈16) ⇒ CG converges fast where the gated
   saddle stagnated. lr_ewald=0 -> delegate to the base (gated/legacy/DSF) path unchanged.
-------------------------------------------------------------------------*/
void FixQEqSam::pre_force(int vflag)
{
  route_guard();   // a fix_modify between runs under `run N pre no` is checked here (no init/setup ran)
  // ★ The fix-owned position forces are SCHEDULED here and
  // applied in post_force(), never here. Adding them to atom->f before pair->compute let `Pair::virial_fdotr_compute`
  // (newton on, the host default) sweep them into the pair virial a SECOND time, as the wrong-image local sum
  // Sum_local x.F -- a +642 bar error on a test frame, absent under `newton off` and under the Kokkos package
  // defaults, which is why host and kk disagreed on `press` while every energy, force and charge matched. Zeroed
  // ahead of every early return below so a stale schedule can never be consumed.
  etaloc_pending = gate_pending = 0;
  etaloc_refresh_pending = false;
  // Does this call give charges that belong to the CURRENT geometry? (post_run records the reference
  // only then.) Setup: unless setup_skip_guard's skip predicate holds. In-loop: xl propagates every step; the gas and
  // Ewald routes solve on their nevery grid.
  if (update->setupflag ? !setup_will_skip() : (lr_xl || (update->ntimestep % nevery) == 0))
    qpos_solved = 1;
  if (lr_xl) {                                         // XL mode: charges propagated in initial/final_integrate
    if (update->setupflag && setup_resolve) {
      // Legacy xl never solved at a setup, so the run-boundary solve request was silently IGNORED there (a
      // gas-reference `run 0` read liquid-phase XL charges either way). Now it means what it says: one full BO
      // solve at the run-boundary setup (lr_xl off for the call), then the integrator
      // restarts from those charges (xl_started 0 -> qdot/qddot re-seeded at the next initial_integrate).
      // the moved-geometry check for the skip branch now runs in setup_pre_force (setup_skip_guard).
      if (setup_force_solve) { lr_xl = 0; pre_force(vflag); lr_xl = 1; xl_started = 0; }
    }
    if (!indef_done && !update->setupflag) indef_route_note("xl: charges propagated, no BO solve at the first step of the run");
    refresh_self_peratom_if_stale();                   // XL refilled c_i in final_integrate, before this step's
                                                       // reneighbor; E_long reads it next (no-op without peratom)
    return; }                                          // reneighbor); the legacy xl paths stay in final_integrate.
  const bool etaloc_f = (lr_etaloc && etaloc_force);   // etaloc position force on this call
  // the gated saddle's dW/dr force + E_X readout, on the ACKS2-saddle routes only (lr_ewald 0 / 3, not bondsoft,
  // not Route B). Scheduled on the skip paths too (nevery / setup): add_gate_forces reads the MIGRATING u history, so the
  // force follows the atoms between solves.
  const bool gate_f = gate_route();      // E_X is reported on the route even under `gateforce off` (the force is the switch)
  // ★ The ACKS2 saddle has no
  // per-fragment charge rows, so fragment (molecule) nets are SOFT -- closed gate + xreg. Print the measured size at the
  // SOLVER-DIAG cadence, after a COMMITTED saddle solve: max_m |sum_{i in m} (q_i - q0_i)| over the molecule IDs m > 0
  // of the solve group (the X block's own key, calc_w: raw atom->molecule; a molecule-ID-0 atom is a one-atom fragment
  // there and is not tallied). Called at the three saddle returns below, only on steps that solved (never on an
  // nevery-skipped / setup-skipped step). Collective: every gate term is rank-uniform deck/step
  // state (bondsoft, molecule_flag, ntimestep, the latch, the allgathered ID count).
  // Deliberately NOT build_molinv(): it fills nmol_/molinv, and the Kokkos self-checks
  // (validate_project_neutral / validate_qeq_matvec) key on `nmol_ > 0 && molinv` -- they would start running on the
  // saddle routes, where they never ran (lr_ewald 0 has no reciprocal for the host reference of the matvec self-check). This tally touches no
  // solver state. The buffers are sized by the number of DISTINCT molecule IDs, not by the largest ID (the
  // `set group metal mol 900000` convention): local map -> Allgatherv of the local IDs -> sorted unique global list ->
  // one Allreduce of 2 x n_unique doubles. Rank-0 print. Charges unchanged.
  auto saddle_pins_line = [&]() {
    const bigint st = update->ntimestep;
    if (lr_bondsoft || !atom->molecule_flag) return;
    if ((st != 0 && st % 200 != 0) || saddle_pins_step == st) return;
    saddle_pins_step = st;
    const tagint *mol = atom->molecule; const double *qa = atom->q;
    const int *ty = atom->type, *mk = atom->mask; const int nloc = atom->nlocal;
    std::map<tagint, std::pair<double, double>> loc;   // raw molecule ID -> (sum (q - q0), in-group atom count), this rank
    for (int i = 0; i < nloc; i++)
      if ((mk[i] & groupbit) && mol[i] > 0) { auto &e = loc[mol[i]]; e.first += qa[i] - q0[ty[i]]; e.second += 1.0; }
    std::vector<tagint> lid; lid.reserve(loc.size());
    for (const auto &kv : loc) lid.push_back(kv.first);
    const int nl = (int) lid.size(), np = comm->nprocs;
    std::vector<int> cnt(np, 0), disp(np, 0);
    MPI_Allgather(&nl, 1, MPI_INT, cnt.data(), 1, MPI_INT, world);
    bigint tot = 0;
    for (int p = 0; p < np; p++) { disp[p] = (int) MIN(tot, (bigint) INT_MAX); tot += cnt[p]; }
    if (tot < 1) return;                                // every in-group atom has molecule ID 0: no fragment to tally
    if (tot > (bigint) INT_MAX) {                       // rank-uniform (allgathered counts)
      if (comm->me == 0)
        utils::logmesg(lmp, "samqeq SADDLE-PINS step {}: not measured ({} local fragment entries > INT_MAX)\n", st, tot);
      return;
    }
    std::vector<tagint> gid((size_t) tot);
    MPI_Allgatherv(lid.data(), nl, MPI_LMP_TAGINT, gid.data(), cnt.data(), disp.data(), MPI_LMP_TAGINT, world);
    std::sort(gid.begin(), gid.end());
    gid.erase(std::unique(gid.begin(), gid.end()), gid.end());
    const int ng = (int) gid.size();                    // number of distinct in-group molecule IDs (rank-uniform)
    std::vector<double> acc(2 * (size_t) ng, 0.0);     // [k] = sum (q - q0); [ng + k] = in-group atom count
    for (const auto &kv : loc) {
      const int k = (int) (std::lower_bound(gid.begin(), gid.end(), kv.first) - gid.begin());
      acc[k] += kv.second.first; acc[ng + k] += kv.second.second;
    }
    MPI_Allreduce(MPI_IN_PLACE, acc.data(), 2 * ng, MPI_DOUBLE, MPI_SUM, world);
    double dmax = 0.0;
    for (int k = 0; k < ng; k++) dmax = MAX(dmax, fabs(acc[k]));
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq SADDLE-PINS step {}: max |fragment net - sum q0| = {:.3e} e over {} fragments "
                          "(soft: gate + xreg)\n", st, dmax, ng);
  };

  if (!lr_ewald) {
    // BONDSOFT ON THE GAS PATH. compute_X dispatches to
    // FixACKS2Sam::compute_X when lr_bondsoft is set, and that reads bcut[i][j].
    // The lazy allocation below (line ~163) sits BELOW this early return, so a
    // gas-path deck (lr_ewald=0) with `fix_modify <id> bondsoft <kappa> <bcut>`
    // reached compute_X with bcut == nullptr and segfaulted before printing
    // anything. Allocate here too. Guarded by lr_bondsoft, which is off by
    // default, so every other deck is byte-identical.
    if (lr_bondsoft && bcut == nullptr) setup_bondsoft_bcut();
    // The gas path solves at a run-boundary setup unless the step is off its nevery grid (FixACKS2Sam::
    // pre_force's own gate) -- the run-boundary solve setting now bypasses that gate there too, so the cure the setup_skip_guard
    // error names works on every route. Default (off) / nevery 1 / on-grid step: unchanged.
    // RAII restore: an error thrown inside the solve (library/Python mode) must not leave nevery == 1.
    struct NeveryRestore { int &ref; const int saved; ~NeveryRestore() { ref = saved; } } ne_gas{nevery, nevery};
    if (setup_resolve && setup_force_solve) nevery = 1;
    if (!indef_done) indef_route_note("lr_ewald 0: the gas ACKS2 saddle"); FixACKS2Sam::pre_force(vflag);
    if ((update->ntimestep % nevery) == 0) saddle_pins_line();   // only when the gas saddle solved (its own gate)
                   gate_pending = gate_f;
                   etaloc_pending = etaloc_f; return; }

  // Run-boundary solve setting: solve at a run-boundary setup. It must bypass the nevery gate
  // too (a restart at step 500001 with nevery 2 would otherwise still not solve). Default off => setup_force false.
  const bool setup_force = (setup_resolve && setup_force_solve);
  if (!setup_force && (update->ntimestep % nevery)) {
                                    refresh_self_peratom_if_stale();   // c_i follows a reneighbor on a skip step
                                    gate_pending = gate_f;                  // migrating u
                                    etaloc_pending = etaloc_f; return; }   // etaloc force EVERY step
                                                       // (fresh geometry + last solved q; solve itself is nevery-gated)

  // SKIP the re-solve at a run-BOUNDARY setup (ntimestep>0: 2nd+ run, restart, NVT->NVE, heating). The original
  // reason -- verlet.cpp runs fix setup_pre_force BEFORE kspace->setup(), so PPPM's grid was not finalized ("Out of
  // range atoms") -- is stale since: pppm/samqeq (and /kk) re-arm compute_step at init and call setup() from
  // start_compute, which is exactly the path the `reset_timestep 0` idiom has always taken. What remains is that a
  // cold re-solve can over-polarize a state the previous run held. The previous run's CONVERGED charges in
  // atom->q are kept (init_storage preserves them): refresh ghost q for the setup force eval; the first pre_force
  // in the run loop re-solves. A fresh first setup has ntimestep==0 -> setup_resolve=0 -> normal solve.
  // The run-boundary solve setting turns the skip into a solve (cold CG from the stored q, as `reset_timestep 0`).
  // The skip is silent, and a `run 0` after read_restart (or after a
  // model change between runs) then reports forces on the STORED charges with no solve at all -- two users
  // single points looked like results with max|q_solve - q_raw| = 0. Say so: always for `run 0` (nothing will ever
  // re-solve), once per fix otherwise (the first in-loop pre_force re-solves; loop decks must not flood the log).
  // The skip is a genuine hazard only when the positions moved since the stored charges
  // were solved. That check (ERROR by default, WARNING under `setup_skip allow`) now runs once per setup in
  // FixQEqSam::setup_pre_force (setup_skip_guard), ahead of the nevery gate above and of the gas / xl branches.
  if (setup_force) {
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: setup solve FORCED at run-boundary step {} ({}): charges "
                          "re-solved from the stored atom->q; model changes since they were stored (gself, params, "
                          "...) ARE reflected in this setup\n", update->ntimestep,
                     late_first_solve ? "first setup of a fix defined at step > 0" : "the remapped route's default");
  } else if (setup_resolve && comm->me == 0 && (update->nsteps == 0 || !setup_skip_logged)) {
    utils::logmesg(lmp, "samqeq: setup solve SKIPPED at run-boundary step {} (2nd+ run / restart): the setup forces "
                        "use the STORED atom->q{}{} -- use `reset_timestep 0` before the run to "
                        "force a solve\n",
                   update->ntimestep,
                   qpos_origin == 0 ? " (the charges the fix was DEFINED with -- restored from the data/restart file "
                                      "or `set`, not yet solved by this fix)" : "",
                   update->nsteps == 0 ? "; this `run 0` performs NO charge solve, so model changes since the "
                                         "charges were stored (gself, params, ...) are NOT reflected"
                                       : " (the first in-loop step re-solves)");
    if (update->nsteps != 0) setup_skip_logged = 1;
  }
  if (setup_resolve && !setup_force) { comm_v = atom->q; pack_flag = 6; comm->forward_comm(this);
                       setup_refresh_caches(etaloc_f);   // eta_scr for the setup energy + forces
                       setup_arm_operator_self();        // E_long self term without a solve
                       gate_pending = gate_f;              // migrating u; no solve at this setup
                       etaloc_pending = etaloc_f; etaloc_refresh_pending = true; return; }   // setup rebuilt the lists: always refresh

  lr_solve_prelude(PRELUDE_STORAGE);
  if (lr_ewald == 3) {            // GATED Ewald: run the gated ACKS2 saddle (init_matvec builds the X
    if (!indef_done) indef_route_note("lr_ewald 3: the gated ACKS2 saddle"); gated_saddle_solve(vflag);    // gate; BiCGStab's matvec adds the reciprocal via our override) -> atom->q
    if (gateguard) gateguard_census();   // GATE-GUARD: step-0 charged-monatomic census + resonant-edge tally
    saddle_pins_line();           // measured soft-pin size (log only; SOLVER-DIAG cadence)
                                  // ONE pass unless lr_quartic, then a damped Picard (see below)
    gate_pending = gate_f;
    etaloc_pending = etaloc_f;
    return;                       // allows inter-molecular CT through open channels under full Ewald.
  }
  if (lr_bondsoft == 1) {         // STANDARD bond-softness ACKS2: run the saddle with the BASE bcut X-block
    if (bcut == nullptr) setup_bondsoft_bcut();   // (compute_X dispatches to FixACKS2Sam::compute_X)
    if (!indef_done) indef_route_note("bondsoft 1: the ACKS2 bond-softness saddle"); FixACKS2Sam::pre_force(vflag);// init_matvec -> Gaussian cutoff H (lr_nrecip) + bcut X-block -> gaps the soft
    saddle_pins_line();           // returns at once under bondsoft (no fragments); kept for symmetry
    gate_pending = gate_f;        // 0 here (bondsoft's bcut W has no force)
    etaloc_pending = etaloc_f;
    return;                       // mode so the η≈J_shield(0) operator stays solvable at LOW η (target polarization)
  }
  lr_solve_prelude(PRELUDE_OPERATOR);
  // gate(x) is position-dependent but carries NO dgate/dx
  // force/virial. Measured cost (216-water Zn2+ cell, 4 ps NVE, fld0=8 vs 0): NVE drift +4.0 -> +6.9
  // kcal/mol/ps system-wide (~+70% over the endemic BO-FQ baseline; <~1 K across a 4 ps xPT window;
  // fully absorbed by any thermostat). DECISION: documented approximation — the analytic force needs
  // per-pair dJ/dr + a reciprocal gradient, unjustified at this cost. If fld0>0 NVE runs ever need
  // >few-ps conservation, revisit.
  // PHASE A MERGE: the Neaton-screened base η_bare·F_screen[env] is now saved directly into eta_scr
  // INSIDE compute_local_levels() (right after the screening computation, before apply_quartic_eta ever
  // touches eta_loc) -- including on `etaloc_cache` hit steps, where compute_local_levels() early-returns
  // and eta_scr simply keeps the last REAL screened value instead of being re-derived from a post-quartic
  // eta_loc (that re-derivation used to compound the quartic stiffening every cached step).
  if (lr_quartic) {
    // ASPC-quartic: once history is built, run the LIGHT path (eta_eff at the predictor + the regular capped-CG
    // ASPC corrector, inside qeq_solve) — the inner "regular CG" is ASPC-accelerated, ~2 matvecs/step vs the
    // ~128 of the full Picard SCF. Warmup and aspc-off use the full Picard SCF (quartic_scf); a corrector
    // reject does NOT re-run quartic_scf -- it falls through, INSIDE qeq_solve, to a single fixed-eta_loc
    // adaptive-ridge CG solve at the rejected predictor's eta_eff (see qeq_solve's ASPC branch below).
    if (aspc_on && aspc_have >= aspc_nhist) {
      qeq_solve();
      if (aspc_reject_scf) {          // Wall fix (fix_qeq_sam.h at quartic_prox): the corrector was rejected
        aspc_reject_scf = 0;          // and qeq_solve returned WITHOUT a commit (atom->q = the previous step's charges).
        aspc_have = 0;                // Full Newton SCF instead of the single fixed-eta linear solve; quartic_scf pushes
        nprox_rejscf++;               // its converged sample and leaves the history at depth 1 (the restart).
        quartic_scf();
      }
    }
    else quartic_scf();
    if (quartic_prox > 0.0 && comm->me == 0 && (update->ntimestep == 0 || update->ntimestep % 200 == 0))
      utils::logmesg(lmp, "samqeq WALL-NEWTON step {}: reject->SCF {}, prox doublings {}, frozen SCFs {}, wall-rejects {} "
                          "(P={:.4g}, maxdbl {}, dmax={:.3g} eV/e)\n",   // wall-rejects appended (score regex prefix kept)
                     update->ntimestep, nprox_rejscf, nprox_esc, nprox_frozen, nprox_rejwall, quartic_prox,
                     quartic_prox_maxdbl, quartic_prox_dmax);
  }
  else {
  { if (th_on < 0) { const char *e = getenv("SAMQEQ_HOST_TIME"); th_on = (e && atoi(e)) ? 1 : 0; }
    const double t0 = (th_on == 1) ? platform::walltime() : 0.0;
    qeq_solve();                  // projected CG (η+full Coulomb, per-molecule-neutral subspace) -> atom->q
    if (th_on == 1) { th_solve += platform::walltime() - t0; th_steps++; } }
  }
  etaloc_pending = etaloc_f;        // -1/2 s^2 d eta_scr/dR with the SOLVED s (after the levels pass)
  gate_pending = gate_f;            // 0 on Route B (no u-block); kept for the uniform schedule
}

/* ----------------------------------------------------------------------
   The Route-B pre-solve prelude, moved VERBATIM out of pre_force. PRELUDE_STORAGE: list aliases, NN,
   storage/matrix capacity, efield chi_field, the recip self term (per-atom refresh or grid-change recalibration).
   PRELUDE_OPERATOR: H, local levels, ionfield field, quartic gate. pre_force calls the two
   parts where the code used to stand (the gated / bondsoft branches return in between), so it is byte-identical.
   Collective exactly where the inlined code was.
-------------------------------------------------------------------------*/
void FixQEqSam::lr_solve_prelude(int part)
{
  if (part & PRELUDE_STORAGE) {
    lr_alpha = force->kspace->g_ewald;   // authoritative (g_ewald is set in kspace->setup, after fix init)
    NN = atom->nlocal + atom->nghost;
    nn = list->inum; ilist = list->ilist; numneigh = list->numneigh; firstneigh = list->firstneigh;
    if (atom->nmax > nmax) reallocate_storage();
    if (atom->nlocal > n_cap*0.90 || m_fill > m_cap*0.90) reallocate_matrix();   // 0.90 = reaxff DANGER_ZONE
    if (efield) get_chi_field();

    if (imax < 500) imax = 500;     // headroom for the long-range projected CG

    if (lr_self_peratom) { if (!lr_nrecip) compute_self_peratom_now(); }                       // exact per-atom self, every solve
    else if (!lr_nrecip && !lr_self_pinned && (!lr_calibrated || grid_changed())) calibrate_recip_self();   // (re)measure recip_self iff the PPPM grid changed (skip in taper-cutoff mode: no reciprocal)
  }
  if (part & PRELUDE_OPERATOR) {
    if (host_H_needed())            // skipped when the solve will run entirely on device
      compute_H();                  // SPD H off-diagonals = erfc(g_ewald r)/r (Ewald real-space split)
    if (lr_etaloc) compute_local_levels();   // fill the environment-renormalized eta_loc for the solve diagonal
    if (ionfield_flag) add_fixed_charge_field();   // ionfield: fixed non-group ION charges -> field
    if (lr_quartic) compute_quartic_gate();   // (B') field gate for the quartic (geometry-only; no-op gate=1 when fld0<=0)
  }
}

/* ----------------------------------------------------------------------
   (B) QUARTIC near-crit cure: damped-Picard SCF. The on-site quartic makes the solve diagonal eta_eff(q)
   charge-dependent, so iterate { fill eta_loc(q) -> qeq_solve -> damp-mix -> converge }. ASPC is disabled
   inside (it predicts ACROSS MD steps; this SCF is WITHIN one step). qeq_solve warm-starts from atom->q, so
   the mixed charge seeds the next iteration (Picard). Converged when the in-group max |q_new - q_old| < tol.
   qsave is free scratch here (only used by calibrate_recip_self, which does not run during a solve).
-------------------------------------------------------------------------*/
void FixQEqSam::quartic_scf()
{
  int *type = atom->type, *mask = atom->mask; double *qa = atom->q;
  const double scf_tol = quartic_scftol;         // charge-change convergence (Picard); `quartic_scftol`, default 1e-5
  // FULL cold-Picard SCF — the warmup (build q_hist) and ASPC-OFF path. Once aspc_have>=nhist the ASPC-quartic
  // LIGHT path (eta_eff at the predictor + the regular capped-CG corrector) runs inside qeq_solve instead
  // (pre_force dispatches there); see qeq_solve's ASPC branch, which ALSO owns the corrector-reject fallback
  // itself (a single fixed-eta_loc CG solve, NOT a re-entry into this Picard loop). So this exact SCF only
  // runs while history fills or when aspc is off. aspc_on=0 ⇒ byte-identical original.
  if (aspc_on && (aspc_nhist != aspc_korder + 2 || ngroup_fq <= 0)) aspc_setup();   // ensure coeffs/count for q_hist
  int as = aspc_on; aspc_on = 0;                 // no cross-step predictor inside the within-step SCF
  // Newton mode (shift D·x_k − E'(q_k) added in BOTH the CG and MINRES RHS fills). Each solve is seeded from the current iterate (its initial residual is then the
  // nonlinear gradient, so the converged step's check costs ~1 matvec); flags restored on exit.
  const int ws_save = warmstart;
  if (quartic_newton) { anh_newton_now = 1; warmstart = 1; }
  // Wall fix (fix_qeq_sam.h at quartic_prox). bundle == 0 (the default) leaves this SCF byte-identical.
  const int bundle = (quartic_prox > 0.0 && quartic_newton) ? 1 : 0;
  int prox_rounds = 0, frozen = 0;
  if (bundle) prox_cur = quartic_prox;
  int it = 0, tot_mv = 0;
  double dq = 0.0;
  // CHATTER RESCUE.
  // The loop body is untouched until the cap is exhausted; `cap`/`tolerance` only change inside a rescue round, so a
  // step that converges today runs the identical arithmetic. tolerance is restored after the loop.
  double dq_win[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};   // ring of the last 8 raw residuals (the trigger)
  const double tol_save = tolerance;
  int cap = quartic_niter, rounds = 0;
  for (; it < cap; it++) {
    apply_quartic_eta();                          // eta_loc <- eta_eff(LAGGED q)
    for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) qsave[i]=qa[i]; }   // q_old
    // arm the discard guard while doublings remain: an inner solve past QGUARD then returns from qeq_solve at
    // once, uncommitted (atom->q still == q_old, ghosts untouched), with solve_maxq set; freeze_hit is cleared so a
    // freeze inside THIS solve is attributable. Both stay 0 unless the bundle is on.
    prox_discard_armed = (bundle && prox_rounds < quartic_prox_maxdbl) ? 1 : 0;
    solve_maxq = 0.0; freeze_hit = 0;
  { if (th_on < 0) { const char *e = getenv("SAMQEQ_HOST_TIME"); th_on = (e && atoi(e)) ? 1 : 0; }
    const double t0 = (th_on == 1) ? platform::walltime() : 0.0;
    qeq_solve();                                  // linear solve at fixed eta_loc -> new qa (warm-started)
    if (th_on == 1) { th_solve += platform::walltime() - t0; th_steps++; } }
    prox_discard_armed = 0;
    tot_mv += matvecs;
    if (bundle && solve_maxq > 0.0) {             // the armed guard fired: iterate discarded, double P, retry
      prox_cur *= 2.0; prox_rounds++; nprox_esc++;
      if (comm->me == 0 && warn_budget(nwarn_prox))
        error->warning(FLERR, "samqeq wall-Newton: inner solve ran past the guard (max|q-q0| = {:.4g} e) at step {} "
                              "iteration {} -- iterate DISCARDED, prox {:.4g} -> {:.4g} (round {}/{}) [{} so far]",
                       solve_maxq, update->ntimestep, it, 0.5*prox_cur, prox_cur, prox_rounds, quartic_prox_maxdbl,
                       nwarn_prox);
      dq = solve_maxq;                            // a cap reached by discards must read as NOT converged
      continue;                                   // counts against the cap; dq_win untouched
    }
    // rnd froze this round: NOT converged (handled below). Ungated from the bundle. Without the bundle the
    // frozen solve left qa == qsave exactly, so the old path computed dq = 0, mixed nothing (qmix_w = 0 => no shift),
    // re-sent identical ghosts and broke as CONVERGED; breaking here commits the same charges and reports the truth.
    if (freeze_hit) { frozen = 1; break; }
    dq = 0.0;
    for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
      double d = fabs(qa[i]-qsave[i]); if (d>dq) dq=d; }
    // The solve returns qa with every fragment total exact (pins, molcharge, net-charge
    // offsets, global neutrality), but q_old need not carry them (a retargeted pin, a seed off its target), so the
    // plain mix left Q_frag = target + (1-mix)^(n+1)*dQ on exit. Mix the per-fragment-NEUTRAL part of q_old - qa
    // instead (project_neutral: the solve's own constraint projector), which is exactly "shift q_old of each
    // fragment uniformly onto its target, then mix". Applied only when that shift exceeds rounding, so decks
    // whose q_old already sits on its targets are byte-identical.
    // Newton takes FULL steps -- quartic_mix is Picard damping. Damping a Newton step makes it linear
    // (one slab test: mix 0.5 -> 13 iterations; full step -> 4, where undamped Picard diverges).
    if (quartic_mix != 1.0 && !quartic_newton) {   // != keeps over-relaxation (mix > 1) on the mixing path
      if (atom->nmax > qmix_w_cap) { memory->destroy(qmix_w); memory->create(qmix_w, atom->nmax, "samqeq:qmix_w");
        qmix_w_cap = atom->nmax; }
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; qmix_w[i] = (mask[i]&groupbit) ? qsave[i]-qa[i] : 0.0; }
      project_neutral(qmix_w, nullptr, nullptr, nullptr);   // qsave untouched: the fallback below stays bit-exact
      double sh = 0.0;
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
        const double d = fabs(qmix_w[i]-(qsave[i]-qa[i])); if (d>sh) sh=d; }
      MPI_Allreduce(MPI_IN_PLACE,&sh,1,MPI_DOUBLE,MPI_MAX,world);
      const int use_p = (sh > 1.0e-14) ? 1 : 0;   // rank-uniform (Allreduced)
      if (use_p) qmix_nshift++;
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
        qa[i] = use_p ? qa[i] + (1.0-quartic_mix)*qmix_w[i]                  // projected mix
                      : quartic_mix*qa[i] + (1.0-quartic_mix)*qsave[i]; }    // damped mix, unchanged
    }
    MPI_Allreduce(MPI_IN_PLACE,&dq,1,MPI_DOUBLE,MPI_MAX,world);
    comm_v=qa; pack_flag=6; comm->forward_comm(this);             // sync mixed q to ghosts for the next iter
    if (dq < scf_tol) break;
    dq_win[it & 7] = dq;
    if (it + 1 == cap && rounds < quartic_rescue && it >= 7) {   // cap exhausted (needs >= 8 iterations stored)
      double m1 = 0.0, m0 = 0.0;                   // max raw residual over the last 4 iterations / the 4 before
      for (int k = 0; k < 4; k++) { const double a = dq_win[(it - k) & 7], b = dq_win[(it - 4 - k) & 7];
        if (a > m1) m1 = a; if (b > m0) m0 = b; }
      const double r4 = quartic_rescue_ratio*quartic_rescue_ratio*quartic_rescue_ratio*quartic_rescue_ratio;
      if (m1 >= r4*m0) {                           // non-decaying (chatter: ~1; a decay at the mix rate: 0.5^4)
        rounds++; cap += quartic_niter; tolerance *= quartic_rescue_tolfac;   // identical on every rank (dq Allreduced)
      }
    }
  }
  tolerance = tol_save;                          // the tightened inner tolerance lives only inside the rescue
  if (quartic_newton) { anh_newton_now = 0; warmstart = ws_save; }
  if (bundle) prox_cur = 0.0;                    // never leaks into a non-bundle caller
  if (frozen) {                                  // the committed charges are the last iterate, HELD by rnd (not a
    nprox_frozen++; picard_caphits += 1.0;       //   converged sample); counted with the cap hits for the last f_ID entry
    if (bundle) {
      if (comm->me == 0 && warn_budget(nwarn_prox))
        error->warning(FLERR, "samqeq wall-Newton: inner solve FROZEN by rnd at step {} after {} prox doubling(s) -- the "
                              "quartic SCF is NOT converged; charges held at the last iterate, ASPC history restarted "
                              "[{} so far]", update->ntimestep, prox_rounds, nwarn_prox);
    } else if (comm->me == 0 && warn_budget(nwarn_scffrozen))   // the unbundled SCF used to log this as converged
      error->warning(FLERR, "samqeq: quartic SCF NOT converged at step {}: the inner solve of {} iteration {} over-polarized "
                            "(max|q-q0|={:.3g} > rnd qfreeze={:.3g}) and the charges are FROZEN at the previous iterate "
                            "(kept, not solved at this geometry) [{} so far]", update->ntimestep,
                     quartic_newton ? "Newton" : "Picard", it, freeze_lastq, lr_qfreeze, nwarn_scffrozen);
  }
  picard_last_it = (it < cap) ? it + 1 : it;    // a converged break leaves it < cap; exhaustion leaves it == cap
  // a frozen SCF reports the over-polarized max|q-q0| that tripped rnd (> qfreeze), never the dq = 0 of the held
  // charges, so a reader testing "last dq < tolerance" cannot take a frozen step for a converged one.
  picard_last_dq = frozen ? freeze_lastq : dq; if (it >= cap && dq >= scf_tol) picard_caphits += 1.0;
  if (it >= cap && dq >= scf_tol && comm->me == 0 && warn_budget(nwarn_picard))   // budgeted
    error->warning(FLERR, "samqeq: quartic Picard SCF did not converge in {} iterations (dq={:.3e}) at step {} "
                          "[{} so far]{}", cap, dq, update->ntimestep, nwarn_picard,
                   rounds ? fmt::format(" -- after {} rescue round(s) at inner tol {:.1e}", rounds,
                                        tol_save*pow(quartic_rescue_tolfac, rounds)) : std::string());
  else if (rounds && !frozen && dq < scf_tol && comm->me == 0 && warn_budget(nrescue_picard))   // budgeted; !frozen
    utils::logmesg(lmp, "samqeq: quartic Picard chatter stall RESCUED at step {}: converged after {} rescue round(s) "
                        "(inner tol {:.1e}, {} iterations total) [{} so far]\n", update->ntimestep, rounds,
                   tol_save*pow(quartic_rescue_tolfac, rounds), it + 1, nrescue_picard);
  aspc_on = as;

  // store the CONVERGED quartic charge in q_hist so the ASPC-quartic predictor can extrapolate it next step
  // (neutral perturbation qs = qa - q0, minus any per-fragment offset). Done on EVERY quartic_scf call (warmup + aspc-off); the
  // corrector-reject fallback runs inside qeq_solve instead and deliberately does NOT push q_hist there
  // (aspc_reject) -- it is an SCF-inconsistent single solve, not a converged Picard sample.
  // a held iterate is no predictor sample: restart the history. Now with OR without
  // the bundle. Before, an unbundled frozen SCF pushed the held charges (the previous step's, or a mid-SCF Picard iterate)
  // into q_hist as if converged at this geometry; the next light-path predictor then extrapolated from them and could
  // re-freeze from that sample. Restart, not skip-the-push: ASPC's coefficients assume samples one step apart, so skipping
  // leaves a gapped history the extrapolation silently mis-weights; restart is the bundle's rule.
  // Steps that never freeze take the push branch exactly as before (byte-identical).
  if (aspc_on && frozen) {
    aspc_have = 0;
    if (!bundle && comm->me == 0 && warn_budget(nwarn_aspcfrozen))
      utils::logmesg(lmp, "samqeq: ASPC history RESTARTED at step {}: the quartic SCF was frozen by rnd, so the held charges "
                          "are not pushed as a predictor sample [{} so far]\n", update->ntimestep,
                     nwarn_aspcfrozen);
  }
  else if (aspc_on) {
    for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
      double qsi = qa[i] - q0[type[i]];
      for (int j=aspc_nhist-1;j>0;j--) q_hist[i][j]=q_hist[i][j-1];
      q_hist[i][0]=qsi; }
    if (aspc_have < aspc_nhist) aspc_have++;
  }

  matvecs = tot_mv;
  if (comm->me == 0 && (update->ntimestep == 0 || update->ntimestep % 200 == 0))
    utils::logmesg(lmp, "samqeq QUARTIC-SCF step {}: {} Picard iters, {} matvecs (c4={:.4g} c={:.4g}) [full]{}{}\n",
                   update->ntimestep, it, tot_mv, quartic_c4, quartic_c,
                   qmix_nshift ? fmt::format(" projected-mix {} (q_old off its fragment targets)", qmix_nshift)
                               : std::string(),
                   frozen ? " -- FROZEN by rnd at this iteration: NOT converged" : "");
}

/* ----------------------------------------------------------------------
   the GATED saddle, made self-consistent in the on-site ANHARMONIC diagonal.

   compute_gated_onsite() (called from our init_matvec) already builds the anharmonic addend
   deta_anh. But it builds it from the LAGGED atom->q, and the gated branch
   of pre_force returns before the `if (lr_quartic)` dispatch at ~l.209 that would iterate it. So on
   this path the term was evaluated once at whatever charge happened to be in atom->q:

     * on a single-point `run 0` that is the SEED charge (~0), so c4*q^2 is IDENTICALLY ZERO and the
       whole anharmonic wall is inert -- measured: byte-identical results with c4 up to 5000 eV/e^4,
       and byte-identical again through the per-type staircase route;
     * in dynamics it is one step stale, i.e. the diagonal never matches the charge it is solved for.

   ⚠ This is NOT "the term is unwired" (an earlier reading, retracted):
   seeding a nonzero charge shows it is live and strong -- on triphenylene/Au it pulls the carbons
   from -25.54 e to -0.99 e. What was missing is the SELF-CONSISTENCY, not the wiring.

   The cure is the exact analogue of quartic_scf() on the plain path: iterate the solve, letting
   init_matvec rebuild deta_anh from the charge the previous pass produced, with the same damped
   mixing (quartic_mix), the same iteration cap (quartic_niter) and the same 1e-5 charge tolerance.
   ASPC is disabled for the duration (no cross-step predictor inside a within-step SCF), exactly as
   quartic_scf does. lr_quartic off => a single pass => BYTE-IDENTICAL to the previous behaviour, and
   no golden combines lr_ewald=3 with quartic.
-------------------------------------------------------------------------*/
void FixQEqSam::gated_saddle_solve(int vflag)
{
  if (!lr_quartic) { FixACKS2Sam::pre_force(vflag); return; }   // default path, byte-identical

  const double scf_tol = quartic_scftol;         // charge-change convergence, as quartic_scf (knob)
  const int as = aspc_on; aspc_on = 0;           // no cross-step predictor inside the within-step SCF
  int tot_mv = 0, it = 0;
  double dq = 0.0;
  double dq_win[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};   // chatter rescue, the exact analogue of
  const double tol_save = tolerance;                             //   quartic_scf's (cap-triggered, non-decaying only)
  int cap = quartic_niter, rounds = 0;

  FixACKS2Sam::pre_force(vflag);                 // pass 1 (also (re)sets nn/ilist and any realloc)
  tot_mv += matvecs;

  for (it = 1; it < cap; it++) {
    double *qa = atom->q; int *mask = atom->mask;
    for (int ii = 0; ii < nn; ii++) { int i = ilist[ii]; if (mask[i] & groupbit) qsave[i] = qa[i]; }

    FixACKS2Sam::pre_force(vflag);               // init_matvec -> compute_gated_onsite rebuilds
    tot_mv += matvecs;                           // deta_anh from the q the previous pass produced

    qa = atom->q; mask = atom->mask;             // re-read: pre_force may have reallocated
    dq = 0.0;
    for (int ii = 0; ii < nn; ii++) {
      int i = ilist[ii];
      if (!(mask[i] & groupbit)) continue;
      const double d = fabs(qa[i] - qsave[i]);
      if (d > dq) dq = d;
      qa[i] = quartic_mix*qa[i] + (1.0 - quartic_mix)*qsave[i];   // damped mix
    }
    MPI_Allreduce(MPI_IN_PLACE, &dq, 1, MPI_DOUBLE, MPI_MAX, world);
    comm_v = atom->q; pack_flag = 6; comm->forward_comm(this);    // sync mixed q to ghosts
    if (dq < scf_tol) break;
    dq_win[it & 7] = dq;
    if (it + 1 == cap && rounds < quartic_rescue && it >= 8) {   // cap exhausted (passes 1..8 stored)
      double m1 = 0.0, m0 = 0.0;                   // max raw residual over the last 4 iterations / the 4 before
      for (int k = 0; k < 4; k++) { const double a = dq_win[(it - k) & 7], b = dq_win[(it - 4 - k) & 7];
        if (a > m1) m1 = a; if (b > m0) m0 = b; }
      const double r4 = quartic_rescue_ratio*quartic_rescue_ratio*quartic_rescue_ratio*quartic_rescue_ratio;
      if (m1 >= r4*m0) {                           // non-decaying (chatter: ~1; a decay at the mix rate: 0.5^4)
        rounds++; cap += quartic_niter; tolerance *= quartic_rescue_tolfac;   // identical on every rank (dq Allreduced)
      }
    }
  }
  tolerance = tol_save;                          // restore the inner tolerance
  picard_last_it = (it < cap) ? it + 1 : it;    // a converged break leaves it < cap; exhaustion leaves it == cap
  picard_last_dq = dq; if (it >= cap && dq >= scf_tol) picard_caphits += 1.0;

  if (it >= cap && dq >= scf_tol && comm->me == 0 && warn_budget(nwarn_picard))   // budgeted
    error->warning(FLERR, "samqeq: GATED quartic Picard did not converge in {} iterations (dq={:.3e}) "
                          "at step {} -- the on-site anharmonic diagonal and the charge disagree [{} so far]{}",
                   cap, dq, update->ntimestep, nwarn_picard,
                   rounds ? fmt::format(" -- after {} rescue round(s) at inner tol {:.1e}", rounds,
                                        tol_save*pow(quartic_rescue_tolfac, rounds)) : std::string());
  else if (rounds && dq < scf_tol && comm->me == 0 && warn_budget(nrescue_picard))   // budgeted
    utils::logmesg(lmp, "samqeq: GATED quartic Picard chatter stall RESCUED at step {}: converged after {} rescue "
                        "round(s) (inner tol {:.1e}, {} passes total) [{} so far]\n", update->ntimestep, rounds,
                   tol_save*pow(quartic_rescue_tolfac, rounds), it + 1, nrescue_picard);
  aspc_on = as;
  matvecs = tot_mv;
  if (comm->me == 0 && (update->ntimestep == 0 || update->ntimestep % 200 == 0))
    utils::logmesg(lmp, "samqeq GATED-QUARTIC step {}: {} Picard iters, {} matvecs (c4={:.4g} c={:.4g})\n",
                   update->ntimestep, it, tot_mv, quartic_c4, quartic_c);
}

/* ----------------------------------------------------------------------
   one-time calibration of the PPPM grid reciprocal self-term recip_self (= prec's i=i coefficient).
   Measure with a NEUTRAL +1/−1 pair (A,B) so there is NO tinfoil background contamination; the A–B cross
   term is the analytic reciprocal complement erf(αR)/R, so recip_self = prec[A] + erf(α R_AB)/R_AB.
   Subtracting recip_self cancels prec's i=i grid self -> QEq diagonal = eta (PD, force-consistent i≠j).
   Requires nn/ilist set and force->kspace->g_ewald valid (call after kspace setup).
   APPROXIMATION: the grid self is measured at ONE position (atom A) and applied to ALL atoms. PPPM's i=i
   coefficient has a small sub-grid-spacing position dependence (the grid breaks exact translational
   invariance below one spacing); at standard density/order (accuracy 1e-4, order 5) this spread is ≪ the
   self itself, so a single homogeneous value keeps the diagonal ≈ eta. A per-atom recip_self would be more
   rigorous (TODO; would change q* slightly ⇒ not byte-identical, needs golden regen). ---------------------*/
/* ----------------------------------------------------------------------
   shared commit path for BOTH calibration routes -- guardrails, then store.
   Keeping this in one place means a future third route cannot skip the checks.
-------------------------------------------------------------------------*/
void FixQEqSam::finish_recip_self(double rs, int nprobe, int route)
{
  // ---- GUARDRAILS on the calibration itself -----------------------------------------------
  // CROSS-MESH CONTINUITY. A re-calibration at unchanged grid COUNTS must not move the self-term much: the
  // only legitimate driver there is the analytic dalpha response, measured at ~0.34% for a 0.34%
  // g_ewald move. A larger jump means a different probe pair was drawn, which silently re-tunes the
  // model (measured: 0.23 eV/e -> the liquid dipole falls 2.4655 -> 2.1513 D and stays there). This
  // is the check that would have caught the field failure at the boundary instead of letting it
  // produce 100 ps of depolarized liquid with a converged residual at every step.
  // two holes closed. (i) The comparison is now alpha-SCALED: rs follows g_ewald (-> 2g/sqrt(pi) + C_bar on a
  // converged mesh for the PAIR estimators, C_bar = the probe pairs' periodic-image curvature, -2.2e-3 raw for an in-plane
  // 2.83 A pair in a 20 A cell; -> 2g/sqrt(pi) for the lone-charge and peratom routes), so the reference is
  // lr_self_meas * g_now/g_prev -- the legitimate dalpha response no
  // longer eats the budget (recalib_grid_gated WARNED "moved 0.73 % at an unchanged grid" on the host for a pure
  // alpha retune). (ii) A re-calibration across a mesh-COUNT change used to be exempt, and the origin also
  // resets there, so nothing looked: the kk second-run defect (device weight table zeroed, recip_self 17 % low on
  // gself_cluster_energy, whose second init() re-derived the mesh 36^3 -> 40^3 from the solved charges' q2) was
  // ACCEPTED silently, while the same defect at unchanged counts (recip_self 3.95 % low) was refused. Across a count
  // change the jump now WARNS above 2 % -- not an abort, because a legitimate count change on a COARSE mesh can move
  // the grid self by more than a fine mesh's 0.003 % (0.33830 -> 0.33829 here) and an abort would be a new hard stop
  // for NPT/auto-mesh production decks; the empty-operator tripwire in measure_recip_probe() is what refuses the
  // defect itself. lr_gewald is still the PREVIOUS calibration's alpha here (updated below).
  // The continuity check and the drift guard are ROUTE-AWARE. The pair estimators carry the probe pairs'
  // periodic-image curvature C_bar (-2.2e-3 raw on one slab test, +3.4 % for a 10 A pair in a 30 A box) and the lone/peratom
  // value does not, so a PROBES <-> SELFPROBES switch at a re-calibration (the 2.5-spacing window crossing under a box
  // change at pinned counts, a g_ewald retune while a probe's NN crosses it) jumps by the full C_bar: a route change, not
  // a calibration defect. On a switch the continuity check is skipped ONCE, the drift origin restarts here and the jump is reported as a
  // NOTE on the ROUTE USED line (log_recip_route). Same-route thresholds are unchanged. The previous route is the one the
  // last calibration in this process used; a value restored from a restart file is the legacy FALLBACK when lr_calib_K is
  // -2 (recalibrated at the first solve, see grid_changed) and the configured-K route when lr_calib_K >= 0 --
  // the file does not say whether that was pair or lone probes, so such a restored value is guarded as the same route.
  int prev_route = RS_ROUTE_NONE;
  if (lr_calibrated && lr_self_meas != 0.0) {
    if (lr_ncalib > 0) prev_route = lr_route_used;
    else if (lr_calib_K == -2) prev_route = RS_ROUTE_FALLBACK;
    else if (lr_calib_K == 0) prev_route = RS_ROUTE_LEGACY;
  }
  const bool route_switch = (prev_route != RS_ROUTE_NONE && route != RS_ROUTE_NONE && prev_route != route);
  if (route_switch && lr_calibrated && lr_pppm && lr_self_meas != 0.0) {
    const double gnow = force->kspace ? force->kspace->g_ewald : lr_alpha;
    const double ascale = (lr_gewald > 0.0 && gnow > 0.0) ? gnow/lr_gewald : 1.0;
    const double ref = ascale*lr_self_meas;
    lr_switch_pending = 1; lr_switch_prev = prev_route; lr_switch_restored = (lr_ncalib == 0) ? 1 : 0;
    lr_switch_from = lr_self_meas; lr_switch_pct = 100.0*(rs - ref)/fabs(ref);
    lr_self_first = 0.0;                                   // the switch starts a new drift origin (set below)
  } else if (lr_calibrated && lr_pppm && lr_self_meas != 0.0) {
    const double gnow = force->kspace ? force->kspace->g_ewald : lr_alpha;
    const double ascale = (lr_gewald > 0.0 && gnow > 0.0) ? gnow/lr_gewald : 1.0;
    const double ref = ascale*lr_self_meas;
    const double rel = fabs(rs - ref)/fabs(ref);
    const bool samecounts = (lr_nx == lr_pppm->nx_pppm && lr_ny == lr_pppm->ny_pppm && lr_nz == lr_pppm->nz_pppm);
    if (samecounts && rel > 0.02)
      error->all(FLERR, "samqeq: grid reciprocal self-term jumped {:.2f}% on re-calibration at an "
                        "UNCHANGED grid ({:.5f} -> {:.5f} raw; g_ewald x{:.5f} divided out). This silently "
                        "re-tunes the model: the self-term is subtracted from the solve diagonal, so a low value "
                        "over-stiffens it and de-polarizes the charges. Pin the calibration with "
                        "`fix_modify {} recip_self {:.6f}` to reproduce the previous operator, or investigate the "
                        "probe-pair selection / the kspace backend state.",
                 100.0*rel, lr_self_meas, rs, ascale, id, lr_self_meas);
    else if (samecounts && rel > 0.005 && comm->me == 0)
      error->warning(FLERR, "samqeq: grid reciprocal self-term moved {:.2f}% on re-calibration at an "
                            "unchanged grid ({:.5f} -> {:.5f} raw; g_ewald x{:.5f} divided out); treat results "
                            "either side as different models until checked", 100.0*rel, lr_self_meas, rs, ascale);
    else if (!samecounts && rel > 0.02 && comm->me == 0)
      error->warning(FLERR, "samqeq: grid reciprocal self-term moved {:.2f}% on re-calibration across a mesh "
                            "change {}x{}x{} -> {}x{}x{} ({:.5f} -> {:.5f} raw; g_ewald x{:.5f} divided out). A "
                            "mesh-count change alone moves it far less on a converged mesh -- check the kspace "
                            "state; treat results either side as different models until checked",
                     100.0*rel, lr_nx, lr_ny, lr_nz, lr_pppm->nx_pppm, lr_pppm->ny_pppm, lr_pppm->nz_pppm,
                     lr_self_meas, rs, ascale);
  }
  // CROSS-RANK CONSENSUS. rs is Bcast above, so every rank must hold bit-identical values. This is
  // a permanent tripwire against reintroducing rank-local logic into the calibration path -- the exact
  // defect class this guard exists for (measured: recip_self 0.35516/0.35516/0.35311/0.33655 at
  // np 1/2/4/8 on ONE configuration, moving the liquid dipole 2.4377 -> 2.1055 D).
  {
    double rmin = rs, rmax = rs;
    MPI_Allreduce(MPI_IN_PLACE, &rmin, 1, MPI_DOUBLE, MPI_MIN, world);
    MPI_Allreduce(MPI_IN_PLACE, &rmax, 1, MPI_DOUBLE, MPI_MAX, world);
    if (rmin != rmax)
      error->all(FLERR, "samqeq: recip_self disagrees across ranks ({:.10g} vs {:.10g}) -- the "
                        "calibration must be a collective, decomposition-independent measurement", rmin, rmax);
  }

  lr_self_meas = rs; lr_calibrated = 1;
  if (lr_pppm) { lr_nx = lr_pppm->nx_pppm; lr_ny = lr_pppm->ny_pppm; lr_nz = lr_pppm->nz_pppm; }
  // ---- DRIFT GUARD: against the FIRST calibration at this mesh ---------
  // The continuity check above compares against the PREVIOUS calibration only, so a random walk of <2% steps passes it:
  // measured: 2 of 3 surviving replicas walked to -2.2% alive and one carried -2.17%
  // through a 2M-step NVT production (<q_min> 0.0036 e less negative than its clean twin). Under NPT the box
  // test re-arms this calibration on every >0.1% box-length change (300-3700 per segment); each LEGACY
  // single-pair re-draw lands anywhere in the per-atom spread (a census: 66 of 360 run dirs wandered
  // >2%, down to -7.6% in production). The legitimate spacing response at fixed counts is <~0.03% (519
  // re-calibrations over one NPT segment), so the same 2% abort / 0.5% warn thresholds apply against the
  // ORIGIN. The origin resets only when the grid COUNTS change (a genuinely different mesh) -- and, at a
  // route switch (lr_self_first zeroed above: the pair and lone estimators differ by C_bar, not by a walk).
  {
    const int nx = lr_pppm ? lr_pppm->nx_pppm : -1, ny = lr_pppm ? lr_pppm->ny_pppm : -1,
              nz = lr_pppm ? lr_pppm->nz_pppm : -1;
    if (lr_self_first == 0.0 || lr_first_nx != nx || lr_first_ny != ny || lr_first_nz != nz) {
      lr_self_first = rs; lr_first_nx = nx; lr_first_ny = ny; lr_first_nz = nz;
      lr_first_step = update->ntimestep; lr_ncalib = 1; lr_drift_band = 0;
      lr_first_vol = domain->xprd*domain->yprd*domain->zprd;
    } else {
      lr_ncalib++;
      const double drift = fabs(rs - lr_self_first)/fabs(lr_self_first);
      // The origin is keyed on mesh COUNTS only, so a box that
      // genuinely changed size under a pinned `kspace_modify mesh` (an NPT arm that evaporated, V/V0 = 16-18)
      // trips this guard too. Stopping is still right -- the operator changed -- but the diagnosis must say so.
      const double vr = lr_first_vol > 0.0 ? domain->xprd*domain->yprd*domain->zprd/lr_first_vol : 1.0;
      const bool boxmoved = fabs(vr - 1.0) > 0.05;
      if (drift > 0.02) {
        if (boxmoved)
          error->all(FLERR, "samqeq: grid reciprocal self-term DRIFTED {:.2f}% from the FIRST calibration at this "
                            "{}x{}x{} mesh ({:.5f} raw at step {} -> {:.5f} now, calibration #{}; box volume x{:.3f} "
                            "since then) -- the BOX changed at fixed mesh counts, so the grid spacing and the operator "
                            "changed with it (a phase change, or a pinned `kspace_modify mesh` under NPT); this is not "
                            "a calibration random walk. If the volume change is intended, let the mesh follow the box "
                            "(drop the pinned mesh) or re-origin with `fix_modify {} recip_self <value>`.",
                     100.0*drift, nx, ny, nz, lr_self_first, lr_first_step, rs, lr_ncalib, vr, id);
        error->all(FLERR, "samqeq: grid reciprocal self-term DRIFTED {:.2f}% from the FIRST calibration at this "
                          "{}x{}x{} mesh ({:.5f} raw at step {} -> {:.5f} now, calibration #{}; box volume x{:.3f} "
                          "since then) -- a random walk of "
                          "sub-2% steps that the previous-value check cannot see; the operator is no longer the "
                          "one this run started with. Use `fix_modify {} recip_probes 16` (deterministic "
                          "multi-probe) or pin the origin with `fix_modify {} recip_self {:.6f}`.",
                   100.0*drift, nx, ny, nz, lr_self_first, lr_first_step, rs, lr_ncalib, vr, id, id, lr_self_first);
      }
      const int band = (int)(drift/0.005);
      if (band > lr_drift_band) {              // warn once per 0.5% band, not at every re-calibration
        lr_drift_band = band;
        if (comm->me == 0)
          error->warning(FLERR, "samqeq: grid reciprocal self-term has drifted {:.2f}% from the FIRST calibration "
                                "at this mesh ({:.5f} raw at step {} -> {:.5f}, calibration #{}; box volume x{:.3f} "
                                "since then{}); treat results either side as different models until checked",
                         100.0*drift, lr_self_first, lr_first_step, rs, lr_ncalib, vr,
                         boxmoved ? " -- the box changed at fixed mesh counts" : "");
      }
    }
    lr_self_step = update->ntimestep;
  }
  lr_gewald = force->kspace ? force->kspace->g_ewald : lr_alpha;
  lr_prd[0] = domain->xprd; lr_prd[1] = domain->yprd; lr_prd[2] = domain->zprd;
  if (comm->me==0) {
    // disclose the spread. A wide spread means the homogeneous-scalar model is strained
    // on this grid and the single subtracted value is a poorer approximation for every atom.
    if (nprobe > 1)
      utils::logmesg(lmp, "samqeq: calibrated grid reciprocal self-term recip_self={:.5f} +/- {:.5f} (raw, "
                          "K={} deterministic probes) = {:.4f} eV/e (subtracted so the QEq diagonal stays = eta)\n",
                     lr_self_meas, lr_self_sigma, nprobe, lr_self_meas*force->qqrd2e/ev_scale);
    else
      utils::logmesg(lmp, "samqeq: calibrated grid reciprocal self-term recip_self={:.5f} (raw) "
                          "= {:.4f} eV/e (subtracted so the QEq diagonal stays = eta)\n",
                     lr_self_meas, lr_self_meas*force->qqrd2e/ev_scale);
    // Full-precision value on a stable line, for pinning a solve-less balance deck to this
    // run's operator (`fix_modify <id> recip_self <c>`). Format fixed: "samqeq: recip_self_full <c %.17g> step <n>".
    utils::logmesg(lmp, "samqeq: recip_self_full {:.17g} step {}\n", lr_self_meas, update->ntimestep);
    // the K route is deterministic in tags but not exactly configuration-independent -- softer than the legacy
    // pair's WARNING (calibrate_recip_self). Once per process, rank 0, log text only.
    if (!lr_knote_done && (route == RS_ROUTE_PROBES || route == RS_ROUTE_SELFPROBES)) {
      lr_knote_done = 1;
      utils::logmesg(lmp, "samqeq: recip_self NOTE: the K-probe value is deterministic in tags but measured on "
                          "this frame (sub-grid probe positions, ~5e-8 raw between frames on a test slab; the pair "
                          "partners and the pair/lone-charge choice follow the 2.5-spacing window here) -- to compare an MD "
                          "with a `rerun`/setup re-solve/second process exactly, pin `fix_modify {} recip_self <recip_self_full>`\n",
                     id);
    }
    if (nprobe > 1 && lr_self_sigma*force->qqrd2e/ev_scale > 0.35)
      error->warning(FLERR, "samqeq: recip_self spread over probes is {:.3f} eV/e -- the homogeneous "
                            "self-term is a poor approximation on this grid; consider a finer mesh",
                     lr_self_sigma*force->qqrd2e/ev_scale);
  }  note_recip_self_quality(rs, nprobe, route);   // (log text only; kept on this line so no FLERR below moves)
}

/* ----------------------------------------------------------------------
   DETERMINISTIC multi-probe calibration of the grid reciprocal self-term.

   WHY. The legacy path below picks its probe pair as "the first two group atoms in ilist order,
   on the lowest rank owning two". ilist order depends on the domain decomposition and on the atom
   ordering of the data file, and the measured self-term carries a per-atom spread this file already
   documents at ~0.3-0.5 eV/e. So the SAME system runs a different Hamiltonian at different -np.
   Measured on a 256-molecule TIP4P-FQ liquid (one configuration, `run 0`, only -np varied):

       np 1 2 4 8
       rs 0.35516 0.35516 0.35311 0.33655 -> liquid dipole 2.4377/2.4377/2.3960/2.1055 D

   and permuting the atom order of the data file alone, at fixed np=8, moves rs 0.33655 -> 0.34339
   (dipole 2.1055 -> 2.2166 D). Sensitivity is ~1.24 D per eV/e of diagonal error.

   HOW. Probe k is the k-th LOWEST GLOBAL TAG in the fix group -- a property of the system, not of
   the decomposition. Its partner is the globally nearest owned group atom by minimum image, tie-broken
   by lower tag. A and B need NOT be co-resident: each owner sets its own charge, PPPM sums over all
   ranks' owned atoms, and only prec[A] is read on A's owner. That removes the co-residency
   requirement and with it the migration fallback that re-opened this bug at run boundaries.
   Averaging over K probes also centres the estimate in the per-atom spread instead of sampling one
   arbitrary point of it; the spread itself is reported so a strained homogeneous model is visible.

   STATUS: The DEFAULT route (K=16, clamped to the group size). Validated (NPT
   drift 0.004% vs legacy 0.6-7.6%). `fix_modify <id> recip_probes 0` restores the legacy single pair (the older
   goldens were regenerated at the flip). Floor 4 -> 2 atoms; a pair-window miss under the default K
   used to fall back to the legacy pair, which is tag-keyed and decomposition-independent (measure_recip_probe).
   NO fallback any more. When a probe finds no partner inside the 2.5-spacing
   window, or the group has < 2 atoms, the SAME K lowest tags are measured as LONE charges: c_k = prec[A_k | q=+1] - xi
   (+ pi L_slab^2/(3 V_slab) under EW3DC), i.e. the exact per-atom grid self (`recip_self peratom`'s K_ii - xi) at the
   probes, averaged (route RS_ROUTE_SELFPROBES, a NOTE, not a WARNING). WHY: the pair estimator's erf(ad)/d complement
   omits the periodic-IMAGE curvature of the pair term, C(d) ~ d^2/L_xy^3 in a slab cell (-2.2e-3 raw = -0.032 eV/e^2 for
   the in-plane 2.83 A pair of one slab cell; the fallback regime is exactly where the window's 2.5 h < NN, so the
   partner is far in grid units and that bias is THE error there), while the lone probe has no partner and no complement.
   Decks whose K probes all find a partner never reach the lone branch and are bit-identical; `recip_probes 0` keeps the
   legacy pair bit for bit. 
   The K lowest tags sample where they sit (one plane of a lattice slab: metal_slab_gself's 16 probes are 2.2e-4 raw
   below the group mean, spread 8.1e-4 on its 2.25 A z spacing), so the scalar is exact AT THE PROBES; the spread line
   reports their sd, and `recip_self peratom` remains the exact-everywhere host route.
-------------------------------------------------------------------------*/
/* ----------------------------------------------------------------------
   ONE co-residency-free pair measurement, shared by both routes.
   A = the group atom with global tag tA. B = tB when tB > 0 on entry (the STICKY pair on a re-calibration),
   else the nearest owned group atom to A by minimum image, tie-broken by LOWER TAG. hmax > 0 restricts the
   partner to the window [0.1, hmax] (probe route); hmax <= 0 = no window (legacy route: the historical
   pair never had one). Each owner sets its own charge, PPPM sums over all ranks, only prec[A] is read on
   A's owner and B's owner publishes the raw dz_AB (EW3DC), so A and B may live on different ranks.
   Returns false when A has no admissible partner (charges are the caller's to restore); on success tB
   carries the partner and sk = prec[A] + erf(aR)/R - phi_slab(A). The body is the /probe loop,
   moved here unchanged, so the probe route is byte-identical.
   WHY (measured on spcfq_gas_ewald with the orientation pinned by `rotate`): the legacy route
   picked "first two group atoms in ilist order on the lowest rank owning two" -- ilist order is the
   setup-sort BIN order and the owner is the decomposition -- so ONE configuration measured rs 0.32565
   (np 1, 2: an O-H pair) and 0.32548 (np 4, 1x2x2 grid: the H-H pair), q_O moving 7.0e-4 e, and
   REFUSED ("no rank owning two fix-group atoms") once the three atoms landed on three ranks. With
   recip_self pinned, np 1/2/4 were bit-identical: the self-term was the whole np-dependence. On the
   375-atom shield_special00 liquid (a miss, hence legacy) `atom_modify sort 0` alone moved q by 0.056 e.
   
-------------------------------------------------------------------------*/
bool FixQEqSam::measure_recip_probe(tagint tA, tagint &tB, double hmax, double &sk)
{
  int *mask = atom->mask; double *qa = atom->q; double **x = atom->x;
  tagint *tag = atom->tag;
  const int nall = atom->nlocal + atom->nghost;
  for (int i=0;i<nall;i++) qa[i]=0.0;

  // locate A and publish its position
  int A=-1; for (int ii=0;ii<nn;ii++){ int i=ilist[ii]; if((mask[i]&groupbit)&&tag[i]==tA){A=i;break;} }
  int ownA_in = (A>=0 && A<atom->nlocal) ? comm->me : comm->nprocs, ownA;
  MPI_Allreduce(&ownA_in,&ownA,1,MPI_INT,MPI_MIN,world);
  if (ownA == comm->nprocs) error->all(FLERR, "samqeq: recip_self probe tag {} is owned by no rank", tA);
  double xA[3] = {0,0,0};
  if (comm->me==ownA) { xA[0]=x[A][0]; xA[1]=x[A][1]; xA[2]=x[A][2]; }
  MPI_Bcast(xA,3,MPI_DOUBLE,ownA,world);

  // partner: the pinned tag, or the nearest owned group atom to A, min-image, tie-broken by LOWER TAG.
  // a TIE is now any distance within dtie of the nearest, not bit-exact equality. In SHAKE'd water the two
  // O-H distances agree to ~1e-15 A, so trajectory jitter of a few 1e-15 A (kk atomics; any np/build change) flipped the
  // partner between runs and moved recip_self by ~3e-6 raw (2.4e-5 e charges, restart_roundtrip kk bimodal). Two
  // rank-consistent reductions: (1) the global nearest distance; (2) the lowest tag among candidates within dtie of it.
  const double dtie = 1.0e-6;                                   // Angstrom-scale in every unit set used here
  double dloc = 1.0e300;
  for (int pass = 0; pass < 2; pass++) {
    double dmin = 0.0;
    if (pass == 1) MPI_Allreduce(&dloc,&dmin,1,MPI_DOUBLE,MPI_MIN,world);
    if (pass == 1 && dmin > 1.0e299) return false;
    int tloc = INT_MAX;
    for (int i=0;i<atom->nlocal;i++) {
      if (!(mask[i]&groupbit) || tag[i]==tA || (tB > 0 && tag[i]!=tB)) continue;
      double dx=x[i][0]-xA[0], dy=x[i][1]-xA[1], dz=x[i][2]-xA[2];
      domain->minimum_image(FLERR,dx,dy,dz);
      double d = sqrt(dx*dx+dy*dy+dz*dz);
      if (hmax > 0.0 && (d < 0.1 || d > hmax)) continue;       // probe-validity window (probe route only)
      if (pass == 0) { if (d < dloc) dloc = d; }
      else if (d <= dmin + dtie && (int)tag[i] < tloc) tloc = (int)tag[i];
    }
    if (pass == 1) { int tbest = INT_MAX; MPI_Allreduce(&tloc,&tbest,1,MPI_INT,MPI_MIN,world); tB = (tagint)tbest; }
  }
  // the chosen partner's OWN distance (it enters erf(alpha d)/d below), from its owner
  struct { double d; int t; } best;
  best.t = (int)tB;
  double dsel = 1.0e300;
  for (int i=0;i<atom->nlocal;i++) {
    if (!(mask[i]&groupbit) || (int)tag[i] != best.t) continue;
    double dx=x[i][0]-xA[0], dy=x[i][1]-xA[1], dz=x[i][2]-xA[2];
    domain->minimum_image(FLERR,dx,dy,dz);
    dsel = sqrt(dx*dx+dy*dy+dz*dz);
  }
  MPI_Allreduce(&dsel,&best.d,1,MPI_DOUBLE,MPI_MIN,world);

  // both owners set their own charge; PPPM sums over all ranks' owned atoms, so A and B may live
  // on different ranks. This is what removes the legacy co-residency requirement.
  if (comm->me==ownA) qa[A] = 1.0;
  // the partner's owner also publishes the pair's z-separation (raw, no z-wrap: slab PPPM requires a
  // non-periodic z) for the EXACT Yeh-Berkowitz removal below. Previously this route used the full distance
  // d^2 ("conservative: exact only for a z-aligned pair"), which over-subtracts 2pi/V (d^2 - dz^2) for every
  // in-plane pair -- a per-pair bias that the legacy dz^2 path never had (exposed by the default flip on
  // the slab goldens).
  double dzAB_loc = 0.0, dzAB = 0.0;
  for (int i=0;i<atom->nlocal;i++)
    if ((mask[i]&groupbit) && (int)tag[i]==best.t) { qa[i] = -1.0; dzAB_loc = x[i][2] - xA[2]; }
  MPI_Allreduce(&dzAB_loc,&dzAB,1,MPI_DOUBLE,MPI_SUM,world);   // exactly one rank owns B

  for (int i=0;i<atom->nlocal;i++) prec[i]=0.0;                 // compute_vector writes/reads locals only
  eksp->compute_vector(prec, groupbit, groupbit, false);

  // EMPTY-OPERATOR TRIPWIRE. A +1 charge at A cannot produce an exactly zero reciprocal potential
  // at A: prec[A] == 0.0 means the kspace backend deposited nothing (measured: the device rho1d weight table zeroed by
  // PPPMKokkos::allocate() at a run boundary -> recip_self = erf(aR)/R, 17-66 % low, ACCEPTED because the mesh counts
  // had changed). The cheapest point to catch the whole "fresh zero View" class (u_brick, rho1d), once
  // per probe on both routes. Collective: reduced flag.
  {
    int empty_loc = (comm->me == ownA && prec[A] == 0.0) ? 1 : 0, empty = 0;
    MPI_Allreduce(&empty_loc, &empty, 1, MPI_INT, MPI_MAX, world);
    if (empty)
      error->all(FLERR, "samqeq: recip_self probe tag {}: the reciprocal potential at the probe atom is IDENTICALLY "
                        "ZERO for a +1/-1 pair -- the kspace backend returned an empty operator (zeroed or stale "
                        "device grid/weight state at a run boundary?); refusing to calibrate on it", tA);
  }

  double s = 0.0;
  if (comm->me==ownA) {
    double slabAB = 0.0;
    if (force->kspace && force->kspace->slabflag == 1) {
      // analytic Yeh-Berkowitz removal: phi_slab(A) = (2pi/V_slab) dz_AB^2 (a pair-GEOMETRY term, not grid self)
      double vslab = domain->xprd*domain->yprd*domain->zprd*force->kspace->slab_volfactor;
      slabAB = MathConst::MY_2PI/vslab * dzAB*dzAB;
    }
    s = prec[A] + erf(lr_alpha*best.d)/best.d - slabAB;
  }
  MPI_Bcast(&s,1,MPI_DOUBLE,ownA,world);
  sk = s;
  return true;
}

int FixQEqSam::calibrate_recip_self_probes()
{
  int *mask = atom->mask; double *qa = atom->q;
  tagint *tag = atom->tag;
  const int nall = atom->nlocal + atom->nghost;
  const int K = lr_recip_probes;

  for (int i=0;i<nall;i++) qsave[i]=qa[i];

  // ---- the K lowest global tags in the group. K Allreduces, trivially order-independent. --------
  std::vector<tagint> ptag; ptag.reserve(K);
  tagint prev = 0;
  for (int k=0;k<K;k++) {
    tagint loc = std::numeric_limits<tagint>::max(), got;
    for (int ii=0;ii<nn;ii++){ int i=ilist[ii];
      if ((mask[i]&groupbit) && tag[i]>prev && tag[i]<loc) loc=tag[i]; }
    MPI_Allreduce(&loc,&got,1,MPI_LMP_TAGINT,MPI_MIN,world);
    if (got == std::numeric_limits<tagint>::max()) break;   // group exhausted
    ptag.push_back(got); prev = got;
  }
  if (ptag.empty()) error->all(FLERR, "samqeq: recip_self calibration: the fix group is empty");   // ahead of every route
  // floor 4 -> 2. The 4 was parser policy (an EXPLICIT K of 1..3 is refused), not a limit of the
  // construction: a probe needs one partner inside the window (spcfq_gas_ewald: hmax 3.5 A vs r_OH 1.0), and a
  // 2- or 3-atom group averaged over ALL its sites is the per-atom mean -- the best homogeneous value there is.
  // a 1-atom group is RUNNABLE -- its single lone probe is the exact per-atom value (there is
  // no pair to measure, so the lone route is the only one); the explicit-K "needs >= 2" error is gone with the fallback.
  if ((int)ptag.size() < 2) {
    lr_fb_why = 1; lr_fb_ngroup = (int)ptag.size();     // recorded for the ROUTE USED NOTE
    calibrate_recip_self_lone(ptag);                     // restores the charges itself
    return RS_ROUTE_SELFPROBES;
  }

  const double hmax = 2.5 * (domain->xprd / (lr_pppm ? std::max(1,lr_pppm->nx_pppm) : 1));
  std::vector<double> S; S.reserve(ptag.size());

  for (size_t k=0;k<ptag.size();k++) {
    tagint tB = 0; double sk = 0.0;
    if (!measure_recip_probe(ptag[k], tB, hmax, sk)) {
      // A probe with no partner inside the window -- a lattice whose nearest neighbour exceeds 2.5
      // grid spacings (Au slab: nn 2.88 A vs hmax 1.84 A on metal_slab_gself; a Zn slab at 45 45 216), liquid
      // water on a fine mesh (r_OH 1.0 > 0.97 on shield_special00), a sparse cluster at ANY mesh -- used to send the whole
      // group to the legacy single pair, whose erf complement carries the periodic-image curvature C(d) of its pair
      // (-2.2e-3 raw = -0.032 eV/e^2 on that slab). Now: the same K tags measured as LONE charges, c_k = prec[A_k] - xi (+ the
      // EW3DC constant) -- exact per atom at the probes, no partner, no window, works for 1-atom groups and on Kokkos.
      // An explicit `recip_probes K` takes this route too (no error). The window keys on the x spacing only.
      if (comm->me == 0)
        utils::logmesg(lmp, "samqeq: recip_self: probe tag {} has no fix-group partner within the pair window [0.1, {:.3f}] "
                            "A (2.5 x-grid spacings) -- calibrating from the K={} lowest-tag atoms as LONE charges instead "
                            "(c_k = K_kk - xi, the exact per-atom grid self at the probes; no fallback)\n",
                       (tagint)ptag[k], hmax, (int)ptag.size());
      lr_fb_why = 2; lr_fb_tag = (tagint)ptag[k]; lr_fb_hmax = hmax;   // for the ROUTE USED NOTE
      calibrate_recip_self_lone(ptag);                     // restores the charges itself (qsave still holds them)
      return RS_ROUTE_SELFPROBES;
    }
    S.push_back(sk);
  }

  double mean = 0.0; for (double v : S) mean += v; mean /= (double)S.size();
  double var = 0.0; for (double v : S) var += (v-mean)*(v-mean);
  lr_self_sigma = (S.size()>1) ? sqrt(var/(double)(S.size()-1)) : 0.0;

  for (int i=0;i<nall;i++) qa[i]=qsave[i];
  lr_route_nprobe = (int)S.size();                       // for the ROUTE USED line
  finish_recip_self(mean, (int)S.size(), RS_ROUTE_PROBES);
  return RS_ROUTE_PROBES;
}

/* ----------------------------------------------------------------------
   The analytic Ewald image self-potential xi of the current (grid-)periodic box at the current
   g_ewald, cached per grid signature. NOT eksp->self_image_term(): the base SamqeqKspace returns 0.0, the Kokkos backend
   never overrides it, and the host backend's self_xi is 0.0 until `recip_self peratom` has built its kernel -- on BOTH
   backends the fix must compute xi itself. One shared definition: samqeq_image_self_xi().
-------------------------------------------------------------------------*/
double FixQEqSam::recip_image_xi()
{
  const double g = force->kspace->g_ewald;
  const double slab = (force->kspace->slabflag == 1) ? force->kspace->slab_volfactor : 1.0;
  const double prd[3] = {domain->xprd, domain->yprd, domain->zprd};
  if (lr_xi_gewald != g || lr_xi_slab != slab || lr_xi_prd[0] != prd[0] || lr_xi_prd[1] != prd[1] || lr_xi_prd[2] != prd[2]) {
    lr_xi_val = samqeq_image_self_xi(prd[0], prd[1], prd[2]*slab, g);
    lr_xi_gewald = g; lr_xi_slab = slab; for (int k = 0; k < 3; k++) lr_xi_prd[k] = prd[k];
  }
  return lr_xi_val;
}

/* ----------------------------------------------------------------------
   ONE lone-charge probe. A = the group atom with global tag tA gets q = +1, every other charge is 0,
   compute_vector gives prec[A] = K_AA (the grid's k != 0 self-potential of a lone charge; k = 0 is dropped by the grid, so
   there is no tinfoil-background term) plus, under EW3DC, the Yeh-Berkowitz term for qsum = 1, M_z = z_A, S2 = z_A^2:
       phi_slab(A) = (2 pi/V) (2 z_A^2 - z_A^2 - z_A^2 - L^2/6) = -pi L^2/(3 V), L = zprd*slab_volfactor, V = xprd*yprd*L
   (the 2z^2 - z^2 - z^2 cancels EXACTLY in floating point: doubling is exact), independent of z_A -- the slab kernel's
   diagonal constant, which the pair route never contained (it cancels for a neutral pair) and which the solve keeps applying
   to every K_ij, so adding it back here double-counts nothing. c = prec[A] + pi L^2/(3V) - xi = K_AA - xi: exactly the
   `recip_self peratom` quantity (pppm_samqeq.cpp compute_self_peratom: out[i] = pref*s - self_xi) at atom A.
   Rank contract: A's owner sets the charge and reads prec[A]; compute_vector deposits/projects locals on every rank;
   c is Bcast from the owner. No partner search, no distance reductions, no tie-break (a bimodal-flip hazard of
   the pair route does not exist here). Runs on Kokkos as is (eksp->compute_vector dispatches to the device wrapper; slab is
   refused there, so slabconst is host-only).
   EMPTY-OPERATOR TRIPWIRE, adapted: a zeroed/stale device grid leaves prec[A] = 0 + phi_slab, i.e. exactly
   -slabconst (under EW3DC `prec[A] == 0.0` could never fire on this route), so the test is
   prec[A] + slabconst == 0.0 -- exact, because slabconst is formed with compute_vector's own operation order,
   pref * (L*L/6.0) with pref = 2 pi / (xprd*yprd*L), and the negation in compute_vector is exact.
   (Exactness assumes the compiler does not contract that expression into an FMA differently in the two places: true for
   the -O3 builds without -march/-ffp-contract=fast; revisit if a build enables FP contraction.)
-------------------------------------------------------------------------*/
void FixQEqSam::measure_recip_lone(tagint tA, double &c)
{
  int *mask = atom->mask; double *qa = atom->q; tagint *tag = atom->tag;
  const int nall = atom->nlocal + atom->nghost;
  for (int i=0;i<nall;i++) qa[i]=0.0;

  int A=-1; for (int ii=0;ii<nn;ii++){ int i=ilist[ii]; if((mask[i]&groupbit)&&tag[i]==tA){A=i;break;} }
  int ownA_in = (A>=0 && A<atom->nlocal) ? comm->me : comm->nprocs, ownA;
  MPI_Allreduce(&ownA_in,&ownA,1,MPI_INT,MPI_MIN,world);
  if (ownA == comm->nprocs) error->all(FLERR, "samqeq: recip_self probe tag {} is owned by no rank", tA);
  if (comm->me==ownA) qa[A] = 1.0;

  for (int i=0;i<atom->nlocal;i++) prec[i]=0.0;                 // compute_vector writes/reads locals only
  eksp->compute_vector(prec, groupbit, groupbit, false);

  double slabconst = 0.0;                                       // +pi L_slab^2/(3 V_slab), in compute_vector's own order
  if (force->kspace && force->kspace->slabflag == 1) {
    const double zprd_slab = domain->zprd * force->kspace->slab_volfactor;
    const double volume = domain->xprd * domain->yprd * zprd_slab;    // PPPM::setup(): volume = xprd * yprd * zprd_slab
    const double pref = MathConst::MY_2PI / volume;
    slabconst = pref * (zprd_slab * zprd_slab / 6.0);
  }
  {
    int empty_loc = (comm->me == ownA && prec[A] + slabconst == 0.0) ? 1 : 0, empty = 0;
    MPI_Allreduce(&empty_loc, &empty, 1, MPI_INT, MPI_MAX, world);
    if (empty)
      error->all(FLERR, "samqeq: recip_self lone probe tag {}: the reciprocal potential at the probe atom is IDENTICALLY "
                        "ZERO for a lone +1 charge (EW3DC constant removed) -- the kspace backend returned an empty operator "
                        "(zeroed or stale device grid/weight state at a run boundary?); refusing to calibrate on it", tA);
  }
  const double xi = recip_image_xi();                           // every rank: pure function of (box, g_ewald)
  double cc = 0.0;
  if (comm->me==ownA) cc = prec[A] + slabconst - xi;
  MPI_Bcast(&cc,1,MPI_DOUBLE,ownA,world);
  c = cc;
}

/* ----------------------------------------------------------------------
   The lone-charge route over the K lowest tags (ptag may hold ONE entry). recip_self = mean_k c_k,
   lr_self_sigma = sd_k c_k (the spread line now reports the true sub-grid spread at the probes). Restores atom->q from
   qsave (filled by calibrate_recip_self_probes). Sanity bound: c must sit near 2g/sqrt(pi) -- the two places a sign error
   would hide are xi (0.28 raw on one slab test, c 0.39) and the EW3DC constant (0.47 raw there), each >= 0.4 of c on every
   suite cell and >= 1 for the slab constant anywhere; legitimate deviations are the sub-grid term (<= 1e-2 relative even
   at h ~ 2.5 A) and the mesh truncation of the Gaussian, which is NOT small on the coarsest grids: the review measured
   a legitimate lone value -21.9 % from 2g/sqrt(pi) on a two-atom box at 4^3 (h*g 1.81). A sign error is >= 68 % on every
   suite cell, so the bound is 50 %: it refuses the sign errors without refusing any coarse mesh the pair route accepts.
-------------------------------------------------------------------------*/
void FixQEqSam::calibrate_recip_self_lone(const std::vector<tagint> &ptag)
{
  double *qa = atom->q;
  const int nall = atom->nlocal + atom->nghost;
  std::vector<double> S; S.reserve(ptag.size());
  for (size_t k=0;k<ptag.size();k++) { double c = 0.0; measure_recip_lone(ptag[k], c); S.push_back(c); }
  for (int i=0;i<nall;i++) qa[i]=qsave[i];

  double mean = 0.0; for (double v : S) mean += v; mean /= (double)S.size();
  double var = 0.0; for (double v : S) var += (v-mean)*(v-mean);
  lr_self_sigma = (S.size()>1) ? sqrt(var/(double)(S.size()-1)) : 0.0;

  const double gnow = force->kspace->g_ewald, ref = 2.0*gnow/MathConst::MY_PIS;
  if (!(fabs(mean/ref - 1.0) < 0.5))
    error->all(FLERR, "samqeq: recip_self lone-charge probes gave {:.6g} raw against 2g/sqrt(pi) = {:.6g} ({:+.1f} %): the "
                      "lone estimator c = K_AA - xi (+ pi L^2/(3V) under EW3DC) is off by more than any sub-grid or mesh "
                      "truncation term -- the image self-potential xi or the EW3DC constant carries the wrong sign/box, or the "
                      "kspace backend is stale; refusing to calibrate on it", mean, ref, 100.0*(mean/ref - 1.0));
  lr_route_nprobe = (int)S.size();                       // for the ROUTE USED line
  finish_recip_self(mean, (int)S.size(), RS_ROUTE_SELFPROBES);
}

void FixQEqSam::calibrate_recip_self()
{
  lr_fb_why = 0;
  if (lr_recip_probes > 0) {                                     // the K route always commits (pair or lone)
    lr_route_used = calibrate_recip_self_probes();              // RS_ROUTE_PROBES or RS_ROUTE_SELFPROBES
    lr_calib_K = lr_recip_probes;                               // the K the held value was measured under
                                                                // (both sub-routes: a re-issued same K is a no-op either way)
    log_recip_route(false);                                    // the route USED, once per run (+ NOTE)
    if (opchg_pending) finish_setup_operator(lr_route_used, lr_route_nprobe);   // route decided after setup
    return;
  }
  int *mask = atom->mask; double *qa = atom->q; tagint *tag = atom->tag;
  const int nall = atom->nlocal + atom->nghost;
  for (int i=0;i<nall;i++) qsave[i]=qa[i];
  // probe pair, STICKY: the first calibration picks the pair and CACHES its tags (lr_tagA/lr_tagB,
  // restart-carried); every RE-calibration re-measures the SAME tagged pair by minimum image, so run-boundary
  // re-draws (PBC-straddling pairs ~40 eV/e low, a different point of the ~0.3-0.5 eV/e per-atom spread) stay gone.
  // the pair is now a property of the SYSTEM, not of the decomposition. First calibration: A = the
  // LOWEST GLOBAL TAG in the group, B = its nearest group atom (min-image, tie -> lower tag; no distance window,
  // the historical pair had none), measured by measure_recip_probe() wherever the two atoms live. Replaces "first
  // two group atoms in ilist order on the lowest rank owning two" (= the setup-sort bin order on ONE rank), the
  // "pair migrated to different ranks -> fresh pick" re-draw (a decomposition-dependent walk under NPT at np>1)
  // and the co-residency refusal. Pre-draws are NOT reproduced (the bin order is an artefact of Atom::sort);
  // the goldens on this route were re-baselined at the flip.
  tagint tA = lr_tagA, tB = lr_tagB;
  const bool fresh = (tA <= 0);
  if (fresh) {
    tagint loc = std::numeric_limits<tagint>::max();
    for (int i=0;i<atom->nlocal;i++) if ((mask[i]&groupbit) && tag[i]<loc) loc=tag[i];
    MPI_Allreduce(&loc,&tA,1,MPI_LMP_TAGINT,MPI_MIN,world);
    if (tA == std::numeric_limits<tagint>::max())
      error->all(FLERR, "samqeq: recip_self calibration: the fix group is empty");
    tB = 0;
  }
  double rs = 0.0;
  if (!measure_recip_probe(tA, tB, 0.0, rs))
    error->all(FLERR, "samqeq: recip_self calibration needs >=2 fix-group atoms (probe tag {} has no group "
                      "partner{})", tA, fresh ? "" : " -- its cached partner left the group");
  lr_tagA = tA; lr_tagB = tB;
  if (fresh && comm->me == 0)
    utils::logmesg(lmp, "samqeq: recip_self legacy pair = tags {} (lowest in group) / {} (nearest, min-image)\n",
                   tA, tB);
  // grid-signature caching, the eV/e log line and the guardrails all live in finish_recip_self()
  // so that neither route can skip them.
  for (int i=0;i<nall;i++) qa[i]=qsave[i];
  finish_recip_self(rs, 1, RS_ROUTE_LEGACY);
  // This tail is reached ONLY for `recip_probes 0` now -- the legacy FALLBACK under K > 0
  // (RS_ROUTE_FALLBACK, lr_calib_K -2) is no longer produced; the enum value survives for older restart files.
  lr_route_used = RS_ROUTE_LEGACY;
  lr_calib_K = 0;                                // the configured K (0) this value was measured under
  log_recip_route(false);
  // the legacy pair is A = the lowest group tag and
  // B = its nearest group atom AT THIS CONFIGURATION, and the single-pair value carries that pair's periodic-image curvature,
  // so it depends on the frame it was measured on. An MD (picked at step 0) and a `rerun` / run-boundary re-solve / second
  // process / later run calibrated on another frame subtract DIFFERENT constants from every solve diagonal (
  // 0.3418654 vs 0.3402653 raw, -3.4e-3 e on every water O). Reached only when unpinned and not peratom (the prelude
  // dispatch skips this function otherwise). Rank 0, warn_budget(3, 100) per process. Log text only: no numerics read it.
  if (comm->me == 0 && warn_budget(nwarn_rs_legacy, 3, 100)) {
    const bool rerun = (lmp->input && lmp->input->command && strcmp(lmp->input->command, "rerun") == 0);
    const double f = force->qqrd2e/ev_scale;
    error->warning(FLERR, "samqeq: recip_self LEGACY single-pair calibration (recip_probes 0, not pinned) at step {}{}: "
                          "pair tags {} / {} ({}), recip_self_full {:.17g} raw = {:.4f} eV/e^2. This value depends on the "
                          "configuration it is measured on, so solves compared across calibrations (an in-loop MD vs a "
                          "`rerun`, a setup re-solve, a second process or a later run measured on another frame) "
                          "carry a UNIFORM solve-diagonal offset of {:.4f} eV/e^2 per 1e-3 raw difference ("
                          "-3.4e-3 e on every water O for 1.6e-3 raw). Remedy: pin `fix_modify {} recip_self <raw>` to "
                          "the REFERENCE run's printed `recip_self_full` value in every deck that is compared, or use "
                          "`fix_modify {} recip_self peratom` (exact per atom, host only) in all of them ["
                          "warning {} of a budget: first 3, then every 100th]",
                   update->ntimestep,
                   rerun ? " under `rerun` -- THIS RERUN picked/re-measured the pair on ITS OWN frame, not the "
                           "configuration the reference MD calibrated on" : "",
                   lr_tagA, lr_tagB, fresh ? "fresh pick: tag B is tag A's nearest group atom in THIS frame"
                                           : "sticky pair re-measured at THIS frame",
                   lr_self_meas, lr_self_meas*f, 1.0e-3*f, id, id, nwarn_rs_legacy);
  }
  if (opchg_pending) finish_setup_operator(lr_route_used, 0);   // route decided after setup
}

/* ----------------------------------------------------------------------
   Make the route line AUTHORITATIVE. The run-start banner named the
   CONFIGURED route ("K=16 deterministic-probe") while the default-K probe calibration had fallen back to the legacy
   single pair on a pair-window miss (2-atom Li+ box: c 0.3339835 vs 2g/sqrt(pi) 0.3385138, Li+ +32.6 meV); the fallback
   was only a plain log line. Here: one `samqeq: recip_self ROUTE USED` line per run (at the first calibration of the
   run, or from the run-start banner when the carried calibration is reused) naming the route actually applied, again
   whenever a re-calibration CHANGES the route, and a WARNING with the condition when that route is a fallback.
   Rank 0 only; the route is rank-uniform (decided after collective reductions). Log text only: no numerics read it.
-------------------------------------------------------------------------*/
std::string FixQEqSam::recip_route_str(int r) const { return recip_route_str(r, lr_route_nprobe); }

std::string FixQEqSam::recip_route_str(int r, int nprobe) const
{
  switch (r) {
    case RS_ROUTE_PROBES:   return fmt::format("K={} deterministic-probe (configured K={}, clamped to the group)",
                                               nprobe, lr_recip_probes);
    case RS_ROUTE_LEGACY:   return std::string("LEGACY single-pair (configured: recip_probes 0)");
    case RS_ROUTE_FALLBACK: return fmt::format("LEGACY single-pair FALLBACK (configured: K={} deterministic-probe; "
                                               "older binaries only)", lr_recip_probes);
    // the lone-charge route. Text pinned by test cases.
    case RS_ROUTE_SELFPROBES: return fmt::format("K={} lone-charge probes (exact per-atom grid self at the probes; configured "
                                                 "K={}, clamped to the group)", nprobe, lr_recip_probes);
    default:                return std::string("unknown");
  }
}

std::string FixQEqSam::recip_fallback_why() const
{
  if (lr_fb_why == 2)
    return fmt::format("probe tag {} has no fix-group partner within the pair window [0.1, {:.3f}] A = 2.5 x-grid spacings",
                       lr_fb_tag, lr_fb_hmax);
  if (lr_fb_why == 1)
    return fmt::format("the fix group has {} atom(s), the pair route needs >= 2", lr_fb_ngroup);
  return std::string("condition not recorded");
}

/* ----------------------------------------------------------------------
   The FELL BACK WARNING is gone with the fallback. The lone route is
   stated on the ROUTE USED line with a NOTE (why the pair window missed; that the K lowest tags sample where they sit),
   never a WARNING -- some smoke classifiers fail on unknown WARNINGs and users grep "FELL BACK"; both are
   told the new line. A route SWITCH recorded by finish_recip_self (pair <-> lone, or a restart-restored legacy fallback
   recalibrated) appends its jump to the same line, once, and clears the record.
-------------------------------------------------------------------------*/
void FixQEqSam::log_recip_route(bool at_run_start)
{
  if (lr_route_used == RS_ROUTE_NONE) return;
  if (lr_route_logged == lr_route_used && !lr_switch_pending) return;   // already stated for this run, and unchanged
  const bool changed = (lr_route_logged != RS_ROUTE_NONE && lr_route_logged != lr_route_used); // a re-calibration switched route
  lr_route_logged = lr_route_used;
  const int sw = lr_switch_pending; lr_switch_pending = 0;   // all ranks clear it (rank-uniform)
  if (comm->me != 0) return;
  std::string note;
  if (lr_route_used == RS_ROUTE_SELFPROBES)
    note = fmt::format(" -- NOTE: {}; the K lowest tags are measured as lone charges (c_k = K_kk - xi, exact per atom at the "
                       "probes, mean over K; their sd is on the `recip_self=` line) -- they sample where they sit (one plane "
                       "of a lattice slab, one species), so the scalar is exact at the probes, not necessarily the group mean "
                       "(`recip_self peratom` is exact everywhere, host only)", recip_fallback_why());
  else if (lr_route_used == RS_ROUTE_FALLBACK)
    note = fmt::format(" -- {}", recip_fallback_why());
  if (sw)
    note += fmt::format(" -- NOTE: route SWITCH from {}{}: recip_self {:.5f} -> {:.5f} raw ({:+.3f} % with g_ewald scaling "
                        "divided out); a pair <-> lone-probe switch moves by the probe pairs' periodic-image curvature, "
                        "not by a calibration defect: the cross-mesh continuity check is skipped once and the drift origin "
                        "restarts here. Pin `fix_modify {} recip_self <raw>` to hold ONE operator across it",
                        recip_route_str(lr_switch_prev, lr_route_nprobe),   // both K routes probe the same K lowest tags
                        lr_switch_restored ? " RESTORED from the restart file (recalibrated at the first solve: that route "
                                             "no longer exists; `recip_probes 0` or a `recip_self` pin keeps a restored value)"
                                           : "",
                        lr_switch_from, lr_self_meas, lr_switch_pct, id);
  // the run-start banner already printed the route itself; a calibration states it on its own line
  if (!at_run_start || sw)
    utils::logmesg(lmp, "samqeq: recip_self ROUTE USED (step {}): {}{}{}\n", update->ntimestep,
                   recip_route_str(lr_route_used), note,
                   changed ? " [route CHANGED at this re-calibration]" : "");
}

/* ----------------------------------------------------------------------
   WARN when a setup of this fix lands on a different reciprocal operator than its PREVIOUS
   setup in this process. Stock PPPM::init() sizes an auto mesh (and adjust_gewald an auto g_ewald) from the charges present
   at each `run` start, and the re-size refines it from the solved charges: a finite-difference reference took 24x24x60 and
   the displaced frames 25/27x..x60, and on one cell the finer mesh also shrank the window (2.5 grid spacings) so
   the K=16 recip_self probe route fell back to the legacy single pair -- pe +0.079 eV, Sum q^2 -0.117 e^2 at the SAME
   geometry. The route line logs a route change as a plain line and warns on a fallback; neither names the mesh, and a mesh change
   on an unchanged route was silent. Trigger: mesh dims differ, or both setups have a known scalar route and it differs.
   NOT a trigger: the first setup of the fix, a g_ewald-only retune (every unpinned multi-run deck; the calibration is redone for
   it), a pinned/per-atom/no-reciprocal recip_self (no route), a restart (nothing recorded). Pinned mesh + gewald cannot
   change the mesh; the route then moves only with the box (NPT across runs). Once per changed setup (rank 0 prints; mesh,
   g_ewald, route and step are rank-uniform). Log text only: no numerical path reads these members.
-------------------------------------------------------------------------*/
void FixQEqSam::note_setup_operator()
{
  if (!eksp || !lr_pppm || lr_nrecip) return;              // no reciprocal operator to compare
  opchg_cur_mesh[0] = lr_pppm->nx_pppm; opchg_cur_mesh[1] = lr_pppm->ny_pppm; opchg_cur_mesh[2] = lr_pppm->nz_pppm;
  opchg_cur_g = force->kspace->g_ewald;
  opchg_cur_step = update->ntimestep;
  const bool scalar = (lr_ewald >= 2) && !lr_self_peratom && !lr_self_pinned;   // a calibrated scalar has a route
  if (!scalar) { opchg_pending = 1; finish_setup_operator(RS_ROUTE_NONE, 0); return; }
  // the route is THIS setup's iff a calibration on the current grid signature exists (setup solve or the solve-less
  // setup_arm_operator_self recalibrated); otherwise (XL without a setup solve, restored from a restart) the first
  // calibration of the run decides it -> calibrate_recip_self() finishes the record.
  opchg_pending = 1;
  if (lr_calibrated && lr_route_used != RS_ROUTE_NONE && !grid_changed())
    finish_setup_operator(lr_route_used, lr_route_nprobe);
}

void FixQEqSam::finish_setup_operator(int route, int nprobe)
{
  if (!opchg_pending) return;
  opchg_pending = 0;
  const int *om = opchg_mesh, *nm = opchg_cur_mesh;
  const bool mesh_chg = opchg_have && (om[0] != nm[0] || om[1] != nm[1] || om[2] != nm[2]);
  // the K comparison covers both K routes (pair probes and lone probes); a pair <-> lone change is a route change
  const bool kroute = (route == RS_ROUTE_PROBES || route == RS_ROUTE_SELFPROBES);
  const bool route_chg = opchg_have && opchg_route != RS_ROUTE_NONE && route != RS_ROUTE_NONE &&
                         (opchg_route != route || (kroute && opchg_nprobe != nprobe));
  if ((mesh_chg || route_chg) && comm->me == 0) {
    auto rstr = [&](int r, int k) {
      return r == RS_ROUTE_NONE ? std::string("n/a (no scalar calibration at that setup)") : recip_route_str(r, k); };
    const bool both_known = opchg_route != RS_ROUTE_NONE && route != RS_ROUTE_NONE;
    const bool pinned = !eksp->mesh_resizable() && eksp->gewald_pinned();
    const std::string cure = pinned
      ? fmt::format("mesh and g_ewald are pinned, so the route moved with the box (grid spacing): pin `fix_modify {} "
                    "recip_self <raw>` or use `fix_modify {} recip_self peratom` for such comparisons", id, id)
      : fmt::format("pin BOTH `kspace_modify mesh {} {} {} gewald {:.17g}` (the previous setup's operator; pinning the "
                    "mesh alone lets adjust_gewald move g_ewald) for such comparisons", om[0], om[1], om[2], opchg_g);
    error->warning(FLERR, "samqeq: fix {} changed its reciprocal operator between setups (step {} -> step {}): PPPM mesh "
                          "{}x{}x{} -> {}x{}x{}{}, recip_self route {} -> {}{}, g_ewald {:.10g} -> {:.10g}. An auto mesh "
                          "(and g_ewald) is sized from the charges/positions present at each setup, so the SAME "
                          "configuration can land on a different operator (measured: a finer mesh flipped the K=16 "
                          "pair route to the legacy fallback, pe +0.079 eV at the same geometry; that flip is now "
                          "pair -> lone probes); energies, forces and charges "
                          "compared ACROSS these setups (finite differences, multi-run decks, rerun frames) mix operators. "
                          "{}", id, opchg_step, opchg_cur_step, om[0], om[1], om[2], nm[0], nm[1], nm[2],
                   mesh_chg ? "" : " (unchanged)", rstr(opchg_route, opchg_nprobe), rstr(route, nprobe),
                   (both_known && !route_chg) ? " (unchanged)" : "", opchg_g, opchg_cur_g, cure);
  }
  for (int k = 0; k < 3; k++) opchg_mesh[k] = nm[k];
  opchg_g = opchg_cur_g; opchg_step = opchg_cur_step;
  opchg_route = route; opchg_nprobe = nprobe;
  opchg_have = 1;
}

/* ----------------------------------------------------------------------
   Has the PPPM grid signature ({nx,ny,nz}_pppm + g_ewald + box lengths) changed since the last
   calibrate_recip_self()? recip_self depends only on this signature, so we recalibrate iff it changes.
   NB (correction of an older claim here): the grid dims/g_ewald are fixed by KSpace::init(), which runs
   BEFORE modify->init()/setup_pre_force (lammps.cpp: force->init() precedes modify->init()) — so pre_force
   always sees the CURRENT run's finalized signature; PPPM::setup() only re-derives volume factors from it.
   Returns false if not in lr_ewald/PPPM mode.
-------------------------------------------------------------------------*/
bool FixQEqSam::grid_changed()
{
  if (!lr_pppm) return false;
  // A calibration RESTORED from a restart file that was measured by the legacy
  // FALLBACK under K > 0 (lr_calib_K -2, written by an older binary) has no route to continue on -- that route no
  // longer exists, and keeping its value "until the grid changes" would let the first later re-calibration jump by the
  // curvature bias (WARN at +0.57 % on one slab test, a hard continuity abort above 2 % on small lateral cells). It is recalibrated at
  // the first opportunity (this gate is the one every calibration path consults), and finish_recip_self treats it as a
  // route switch (continuity check skipped once, drift re-origin, one NOTE with old and new values). lr_ncalib == 0 = nothing measured in
  // this process yet. A `recip_self <raw>` pin (lr_calib_K -1, lr_self_pinned) and `recip_probes 0` keep strict continuity.
  if (lr_calibrated && lr_ncalib == 0 && lr_calib_K == -2 && lr_recip_probes > 0 && !lr_self_pinned) return true;
  double gw = force->kspace ? force->kspace->g_ewald : lr_gewald;
  if ((lr_pppm->nx_pppm != lr_nx) || (lr_pppm->ny_pppm != lr_ny) ||
      (lr_pppm->nz_pppm != lr_nz)) return true;
  // ROOT CAUSE of the spurious every-run-boundary recalibration (5 calibrations for 5 runs
  // on a FIXED box): PPPM::init() re-derives g_ewald from qsum_qsq() at EVERY run start, and q2 = Σq²
  // tracks the live FQ charges — the auto-tuned g_ewald jitters at each run boundary purely from
  // charge drift, so an exact != compare trips every time. The jitter is far below the calibration's
  // own ~0.3 eV/e context spread, and the pinning rationale WANTS the original calibration kept
  // (params were tuned against it). Gate g_ewald on the same 0.1% relative test as the box lengths:
  // real accuracy/grid changes move it far more; charge jitter never does. (Decks that pin
  // `kspace_modify gewald` were never exposed.) Sentinel (-1, pre-first-calibration) stays exact.
  // MEASURED CORRECTION to the "charge jitter never does" clause above -- it does. On a fixed-box
  // 256-molecule TIP4P-FQ liquid the retune between the data-file charges and the solved charges moves
  // g_ewald 0.31499941 -> 0.3160651, i.e. +0.34%, so this gate trips at EVERY run boundary. But the
  // 0.1% THRESHOLD is right and must stay: recip_self is a function of g_ewald, so freezing it while
  // g_ewald moves leaves the diagonal inconsistent with the operator actually being applied.
  // Demonstrated by a recalibration test case: widening this to 1% makes the second run
  // reuse a recip_self measured for the first run's g_ewald, and the charges MOVE across the boundary
  // (0.353392 -> 0.359845 on atom 81) -- the opposite of that case's stated invariant. Reverted.
  // What was wrong at the boundary was never that it recalibrated; it was that the legacy single-pair
  // measurement is not deterministic, so one run in twelve re-picked and drew 0.33940 instead of
  // 0.3564x, over-stiffening the diagonal by 0.23 eV/e and depolarizing the liquid for 100 ps with no
  // error reported. That is cured by `fix_modify <id> recip_probes <K>` and caught by the guard,
  // not by suppressing a correct re-measurement. Evidence + FAIL baselines:
  //
  // since recip_self enters pe (-1/2 c Σq²), so a c kept across a sub-0.1% g_ewald retune offsets
  // pe for the whole run by up to 0.1% of the grid self energy (64-water gated deck: 0.12 eV at Δg -0.067%). The 0.1% gate
  // protected the non-deterministic LEGACY single-pair draw; the deterministic K-probe route (default) is
  // reproducible, so it recalibrates on ANY g_ewald change. Legacy keeps the 0.1% gate.
  const double gtol = lr_recip_probes > 0 ? 1.0e-12 : 1.0e-3;
  if (lr_gewald > 0.0) { if (fabs(gw - lr_gewald) > gtol*lr_gewald) return true; }
  else if (gw != lr_gewald) return true;
  // recip_self also scales with the grid SPACING: under NPT the box changes at FIXED counts (PPPM setup()
  // rescales, counts stay) so the {nx,ny,nz,g_ewald} signature alone goes silently stale. Re-arm on a
  // >0.1% box-length change (below that the drift is well under the measurement's own ~0.3 eV/e spread).
  const double prd[3] = {domain->xprd, domain->yprd, domain->zprd};
  for (int k=0;k<3;k++)
    if (lr_prd[k] > 0.0 && fabs(prd[k]-lr_prd[k]) > 1.0e-3*lr_prd[k]) return true;
  return false;
}

/* ----------------------------------------------------------------------
   add the reciprocal-space Coulomb to the H-block of the matvec result b = M·x.
   The H-block x[0..nlocal) of the matvec argument IS a set of (perturbation) charges; feed it to the per-atom
   kspace potential (PPPMSamqeq::compute_vector — reliable, dedicated, no reentrant stock-PPPM), then:
       b[i] += qqrd2e * (φ_recip,i(x) − recip_self·x[i])
   φ_recip,i is the reciprocal potential at i from all of those charges (incl. i's own recip self, grid-global
   so no comm needed). We subtract the MEASURED grid self recip_self (= lr_self_meas, calibrated in
   calibrate_recip_self via a neutral +1/−1 pair), NOT the analytic point self 2·g_ewald/√π — the analytic
   value is wrong on the finite PPPM grid, and what we need cancelled is precisely PPPM's i=i grid coefficient,
   so the QEq diagonal stays = η + ξ_image (PD; ξ = ψ_{k≠0}(0) − 2α/√π → −2.837/L, the charge's interaction with its
   own periodic images, which the Ewald energy the forces integrate also keeps -- measured: a neutral probe
   pair cancels ξ and so measures 2α/√π − smearing, NOT the lone-charge grid self). Together with the erfc real-space already in H, this is the full
   shielded 1/r Coulomb operator (i≠j) applied to x. compute_vector reads atom->q of the source group, so we
   temporarily stash the argument charges there and restore.
   NB NET CHARGE : the grid has G(k=0)=0 and nothing is added here, so the operator OMITS the
   Ewald background potential -pi·Q/(alpha²V) that PPPM's ENERGY carries (-(pi/2)qsum²/(alpha²V)). Zero for a
   neutral cell; for a single charged conductor in p p p it is a uniform 1/V level
   shift between the solve and the energy (~-0.04 eV/e at Q=2 e, V=24000 Å³); under EW3DC it is what makes the
   code's single-conductor lambda_min drift -122.0/-122.7/-123.1 with the slab factor around the 2D -124.1.
   NB SELF-ENERGY/ENERGY CONSISTENCY (Ewald path): the off-diagonal here matches the physical i≠j Coulomb in pe
   (coul/long's −g_ewald/√π·Σq² self-correction is internal to the Ewald sum, so the REPORTED elong+ecoul is the
   i≠j sum — no extra reported self-energy), and the on-site χq+½ηq² is reported separately by compute_scalar,
   so q* is variational w.r.t. pe + E_self. (The DSF path lr_ewald=0 differs: coul/dsf reports a per-atom
   e_self ∝ q² in pe that the solve's bare-η diagonal omits — a FORCELESS offset, see compute_H setup.)*/
/* ----------------------------------------------------------------------
   Note: pppm/samqeq's E_long use the self term the solve removes, but the term was
   handed over only inside add_reciprocal, i.e. by a solve. A run-boundary setup that SKIPS the solve (`run 0` balance
   decks, 2nd+ runs) therefore reported E_long with the ANALYTIC 2g/sqrt(pi) self term while the running steps used the
   calibrated one: pe at the same (x, q) depended on whether a solve had happened in this process (thermo pe of
   an NVE vs `run 0` at its dumped frames, offset 0.127 eV, per-step mismatch up to 1.3e-3 eV through Sum q^2).
   Arm the term here whenever the scalar value is known (pinned `recip_self`, or calibrated earlier). Uncalibrated, or the
   per-atom route (its array is indexed by local atom and may be stale across a re-neighbor): leave E_long analytic and
   say so once, since a value for comparison then has to come from `fix_modify recip_self <c>`.
-------------------------------------------------------------------------*/
void FixQEqSam::setup_arm_operator_self()
{
  if (!lr_ewald || !eksp) return;
  // PPPM::init re-derives g_ewald at every run start; the self term handed to E_long must be the one for THIS
  // g, so recalibrate here when the grid signature moved (the operator is charge-independent; same call as the solve path)
  if (lr_calibrated && !lr_self_peratom && !lr_self_pinned && !lr_nrecip && grid_changed()) calibrate_recip_self();
  if (lr_calibrated && !lr_self_peratom && std::isfinite(lr_self_meas)) {
    eksp->set_operator_self(lr_self_meas, nullptr, 0, groupbit);
    return;
  }
  // per-atom route with a fill made earlier in this process (a previous run's solve): before, the PREVIOUS run's
  // array stayed armed in pppm/samqeq (nothing clears it between runs) and E_long read it here at the setup's local order --
  // while the warning below said "analytic". Refill it for this setup's list and arm it (the stamp was reset at this setup).
  if (lr_self_peratom && !lr_nrecip && lr_self_atom_have) { refresh_self_peratom_if_stale(); return; }
  if (!opself_skip_warned && comm->me == 0) {
    opself_skip_warned = 1;
    error->warning(FLERR, "samqeq: run-boundary setup without a solve and {} -- pppm/samqeq E_long uses the ANALYTIC "
                          "2g/sqrt(pi) self term here, not the solve's, so pe differs from a solving run's "
                          "at the same (x, q) by 1/2*qqrd2e*(2g/sqrt(pi) - c)*Sum q^2. Pin `fix_modify {} recip_self <c>` "
                          "to the solving run's calibrated c to compare energies", lr_self_peratom ? "the per-atom "
                          "recip_self route" : "no calibrated recip_self", id);
  }
}

void FixQEqSam::add_reciprocal(double *x, double *b)
{
  double *q = atom->q; int *mask = atom->mask;
  for (int ii = 0; ii < nn; ii++) { int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
    qsave[i] = q[i]; q[i] = x[i]; }                       // stash physical q; feed the argument charges
  for (int i = 0; i < atom->nlocal; i++) prec[i] = 0.0;   // compute_vector ACCUMULATES -> must pre-zero.
                                                          // it only ever writes LOCAL sensor atoms
                                                          // (project_psi + slab term: i < nlocal) and prec is
                                                          // only read back for owned in-group atoms, so
                                                          // zeroing nlocal (not nmax) suffices — bit-identical.
  eksp->compute_vector(prec, groupbit, groupbit, false);  // raw reciprocal potential (no qqrd2e)
  // subtract the MEASURED grid recip_self so prec's i=i grid self cancels -> H_ii = eta (PD, force-consistent
  // i≠j Coulomb). (The analytic 2α/√π is wrong on the finite PPPM grid; lr_self_meas is calibrated in pre_force.)
  double pref = force->qqrd2e, selfc = lr_self_meas;
  // NaN TRIPWIRE (metal-slab Ewald). A pure Au(111) slab with a vacuum
  // gap returned resid/b=nan on the FIRST CG iteration under pppm/samqeq (bulk Au and the water slab
  // golden are fine). Localise it: report the first non-finite reciprocal potential with the atom,
  // its argument charge and the inputs, then error out -- a silent all-zero charge set is worse than a stop.
  for (int ii = 0; ii < nn; ii++) { int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
    if (!std::isfinite(prec[i]) || !std::isfinite(x[i]))
      error->one(FLERR, "samqeq add_reciprocal: non-finite value at local atom {} (tag {}): prec={} x={} "
                        "recip_self={} alpha={} -- pppm/samqeq compute_vector returned NaN/Inf",
                 i, atom->tag[i], prec[i], x[i], selfc, lr_alpha); }
  if (!lr_self_peratom && !std::isfinite(selfc))
    error->all(FLERR, "samqeq add_reciprocal: calibrated recip_self is non-finite ({})", selfc);
  // hand pppm/samqeq the self term this operator removes, so its E_long matches the solve's functional
  eksp->set_operator_self(selfc, lr_self_peratom ? lr_self_atom : nullptr, lr_self_atom_nmax, groupbit);
  if (lr_self_peratom) {                                  // exact per-atom grid self removed
    for (int ii = 0; ii < nn; ii++) { int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
      b[i] += pref*(prec[i] - lr_self_atom[i]*x[i]);
      q[i] = qsave[i]; }
    return;
  }
  for (int ii = 0; ii < nn; ii++) { int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
    b[i] += pref*(prec[i] - selfc*x[i]);                  // reciprocal i≠j part (grid self removed)
    q[i] = qsave[i]; }                                    // restore physical q
}

/* ----------------------------------------------------------------------
   GATED EWALD (lr_ewald=3): the gated ACKS2 saddle with full long-range Coulomb. Run the inherited
   augmented (Δ,u) matvec (erfc real-space H-block from compute_H + the gated X-block from compute_X +
   ACKS2 constraints), then complete the s-block Coulomb with the PPPM reciprocal via add_reciprocal — the
   same reciprocal-in-matvec the plain Ewald path uses, but now on the GATED operator. Inter-molecular CT
   emerges through open X channels and per-molecule neutrality recovers where the gate is closed. The
   u-block / constraint rows are untouched (add_reciprocal only writes the local s-block [0,nlocal)).
   Virtual dispatch from FixACKS2Sam::BiCGStab + init_matvec picks this up only when lr_ewald==3.
-------------------------------------------------------------------------*/
void FixQEqSam::sparse_matvec_acks2(sparse_matrix *Hm, sparse_matrix *Xm, double *xv, double *bv)
{
  FixACKS2Sam::sparse_matvec_acks2(Hm, Xm, xv, bv);       // erfc real-space + X gate + constraints
  if (lr_ewald == 3 && !lr_nrecip) add_reciprocal(xv, bv); // + reciprocal on the s-block -> full shielded 1/r
                                                          // (skipped in bondsoft/cutoff mode: H is already tapered)
}

/* OMP: lazily (re)allocate the per-thread project_neutral molsum scratch (nth*nmol_ doubles). nmol_
   is rebuilt every solve (build_molinv), so this regrows often but is cheap (nmol_ = fragment COUNT, not
   raw max(mol)+1). Grown on either an nmol_ increase or an nthreads change; never shrunk (avoids
   realloc churn when nmol_ oscillates near a boundary).*/
void FixQEqSam::ensure_ps_molsum(int nth)
{
  if (ps_molsum_nth == nth && ps_molsum_cap >= nmol_) return;
  int cap = nmol_ > ps_molsum_cap ? nmol_ : ps_molsum_cap;
  memory->destroy(ps_molsum_t);
  memory->create(ps_molsum_t, nth*cap, "samqeq:ps_molsum_t");
  ps_molsum_nth = nth; ps_molsum_cap = cap;
}

/* P: remove each molecule's mean so Σ_{i∈mol} v_i = 0 (project onto the per-molecule-neutral subspace).
   molinv[m] = 1/(in-group atom count of molecule m), precomputed in qeq_solve.
   mol == nullptr (atom_style charge) ⇒ every atom is fragment 0 ⇒ GLOBAL neutrality.
   molsum/molinv are COMPACT-indexed (length nmol_ = nactive, not raw max(mol)+1) — index by the
   per-atom compact slot cmol[i] (built in build_molinv), never by the raw atom->molecule[i]. Elementwise
   MPI_SUM is per-slot independent of how many OTHER slots exist or which slot a molecule occupies, so this
   is BYTE-IDENTICAL to the old raw-indexed sums (same atoms, same accumulation order, just a smaller/denser
   array to reduce).
   the small reductions that used to be SEPARATE Allreduces now
   ride THIS reduce as tail slots of the molsum message (molsum is over-allocated by PN_TAIL_MAX):
     [nmol_] optional fused dot partial <dot_a,dot_b> (caller-requested via dot_out; qeq_dot_local => local
               accumulation byte-identical to a standalone qeq_dot). LEGALITY: only requested by callers whose
               dot operands are NOT touched by this projection (see the header comment) -- the per-CG-iteration
               dots read the PROJECTED vector and stay separate.
   At np=1 MPI_Allreduce is elementwise-trivial and every local partial is unchanged => byte-identical; at
   np>1 the reduced values are unchanged in exact arithmetic (elementwise MPI_SUM of the same partials).
   DEADLOCK SAFETY: the reduce length nred = nmol_ + tail depends only on (dot_out!=nullptr) [same literal at
   every collective call site] -- identical on all ranks. Saves one Allreduce per solve for the fused ||b||.*/
void FixQEqSam::project_neutral(double *v, double *dot_a, double *dot_b, double *dot_out)
{
  const double th_t0 = (th_on == 1) ? platform::walltime() : 0.0;   // host phase timing
  int *mask = atom->mask;
  int nth = comm->nthreads;
  for (int m = 0; m < nmol_; m++) molsum[m] = 0.0;
#if defined(_OPENMP)
  if (omp_go(nth, nn)) {
    // molsum[cmol[i]] += v[i] is a SCATTER-reduction -- two atoms of the same molecule can land in
    // DIFFERENT threads' static ii-chunks and race on the same molsum[m] slot. Each thread accumulates into
    // its OWN private nmol_-length slice (ps_molsum_t), then a deterministic thread-ORDERED sweep (t=0..nth-1,
    // fixed order) folds the slices into molsum before the (unchanged) MPI_Allreduce below.
    ensure_ps_molsum(nth);
    int cap = ps_molsum_cap;
#pragma omp parallel num_threads(nth)
    {
      int tid = omp_get_thread_num();
      double *ms = ps_molsum_t + (size_t)tid*cap;
      for (int m = 0; m < nmol_; m++) ms[m] = 0.0;
#pragma omp for schedule(static)
      for (int ii = 0; ii < nn; ii++){ int i=ilist[ii]; if ((mask[i]&groupbit)) ms[cmol[i]] += v[i]; }
    }
    for (int t = 0; t < nth; t++) { double *ms = ps_molsum_t + (size_t)t*cap;
      for (int m = 0; m < nmol_; m++) molsum[m] += ms[m]; }
  } else
#endif
  { for (int ii = 0; ii < nn; ii++){ int i=ilist[ii]; if ((mask[i]&groupbit)) molsum[cmol[i]] += v[i]; } }
  // fused-collective tail (see the function banner): fill the requested tail slots from PRE-reduce local
  // state, then ONE Allreduce carries molsum + tail. Slot indices are pure functions of rank-uniform state.
  int nred = nmol_;
  int dslot = -1;
  if (dot_out) { dslot = nred++; molsum[dslot] = qeq_dot_local(dot_a, dot_b); }
  MPI_Allreduce(MPI_IN_PLACE, molsum, nred, MPI_DOUBLE, MPI_SUM, world);
  if (dot_out) *dot_out = molsum[dslot];
#if defined(_OPENMP)
  if (omp_go(nth, nn)) {
    // the subtract is purely elementwise (each ii only touches its own v[i]) -- embarrassingly parallel,
    // no reduction, no race; molsum/molinv/cmol are read-only here (already finalized above).
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int ii = 0; ii < nn; ii++){ int i=ilist[ii]; if ((mask[i]&groupbit)) { int m = cmol[i]; v[i] -= molsum[m]*molinv[m]; } }
  } else
#endif
  { for (int ii = 0; ii < nn; ii++){ int i=ilist[ii]; if ((mask[i]&groupbit)) { int m = cmol[i]; v[i] -= molsum[m]*molinv[m]; } } }
  if (th_on == 1) { th_proj += platform::walltime() - th_t0; th_projcalls++; }
}

/* OMP: lazily (re)allocate the per-thread matvec accumulator (nth*atom->nmax doubles), the same
   headroom the other N-dim scratch (q_r, qb, ...) carries. Regrown on either an nthreads change (rare --
   `package omp N` reissued mid-run) or an atom->nmax growth (the normal reallocate_storage trigger); never
   shrunk. nthreads==1 never calls this (see csr_matvec_add's else-branch) -> zero extra memory there.*/
void FixQEqSam::ensure_mv_out(int nth)
{
  int cap = atom->nmax > mv_out_cap ? atom->nmax : mv_out_cap;
  if (mv_out_nth == nth && mv_out_cap >= atom->nmax) return;
  memory->destroy(mv_out_t);
  memory->create(mv_out_t, nth * cap, "samqeq:mv_out_t");   // nth (few) * cap (atom->nmax) fits int in practice
  mv_out_nth = nth; mv_out_cap = cap;
}

/* out[i] += H.val*x[j]; out[j] += H.val*x[i] over ii in nn. Shared by qeq_matvec and
   coulomb_field (identical CSR pattern). Races on out[j] under a plain ii-partitioned parallel-for (j is not
   co-partitioned with i -- it can be any local or ghost atom in i's cutoff sphere). Fix: each thread gets its
   own private nall-length accumulator slice (mv_out_t, ensure_mv_out above); a thread's static ii-chunk is
   race-free INSIDE its own slice (all writes there are exclusively this thread's), then a deterministic
   thread-ORDERED sweep t=0..nthreads-1 (fixed order, NOT dependent on completion timing) folds every slice's
   contribution into the caller's out with a plain += (out already holds the diagonal/zero-fill from the
   caller -- this only ADDS the pairwise part, exactly like the original `out[i]+=`/`out[j]+=`). Memory:
   nthreads*atom->nmax*8 bytes (e.g. 4 threads * 100k atoms = 3.2 MB). No atomics needed -> no runtime-order
   nondeterminism. nthreads==1 OR nn<OMP_GRAIN (the grain gate, fix_qeq_sam.h) takes the ORIGINAL
   untouched serial loop below (byte-identical, no allocation).*/
void FixQEqSam::csr_matvec_add(double *x, double *out)
{
  host_mv_calls++;   // probe — see fix_qeq_sam.h
  // STALE-H TRIPWIRE (fix_qeq_sam.h at h_build_ncalls). The device solve stops the host compute_H
  // once it is engaged (host_H_needed() false), so the CSR below then holds the SETUP geometry with the setup's local
  // indices; any host consumer that still multiplies it reads garbage after the first reneighbor (and a stale geometry
  // before). The setup matvec self-check runs once and cannot catch it; `ridge eig ... stride` hit it at the first stride on a
  // slab deck. Two tests: (a) H predates the current neighbor list -- its jlist indexes atoms that
  // no longer sit there (every path, the garbage class); (b) on a path where the host build is deliberately skipped,
  // H is from another step (the stale-values class). Host-only decks rebuild H in every pre_force before any consumer
  // (and the base host_H_needed() is always true), so (a) and (b) are both false there: byte-identical, one compare.
  if (h_build_ncalls != neighbor->ncalls || (h_build_step != update->ntimestep && !host_H_needed()))
    error->one(FLERR, "samqeq: stale H -- the host CSR matrix was built at step {} for neighbor build {} but is being "
                      "multiplied at step {} under neighbor build {} (host_H_needed={}): a host consumer of H ran on a "
                      "path where the host build is skipped (engaged device solve) or after a reneighbor it never saw; "
                      "route it through lanczos_matvec/coulomb_field or rebuild H first",
               h_build_step, h_build_ncalls, update->ntimestep, neighbor->ncalls, (int) host_H_needed());
  int *mask = atom->mask;
  int nall = atom->nlocal + atom->nghost;
  int nth = comm->nthreads;
#if defined(_OPENMP)
  if (omp_go(nth, nn)) {              // grain gate on nn = the partitioned CSR-row loop (the actual work)
    ensure_mv_out(nth);
    int cap = mv_out_cap;
#pragma omp parallel num_threads(nth)
    {
      int tid = omp_get_thread_num();
      double *ot = mv_out_t + (size_t)tid*cap;
      for (int i = 0; i < nall; i++) ot[i] = 0.0;                  // this thread's private slice only
#pragma omp for schedule(static)
      for (int ii = 0; ii < nn; ii++) { int i=ilist[ii]; if (!(mask[i]&groupbit)) continue;
        for (int itr=H.firstnbr[i]; itr<H.firstnbr[i]+H.numnbrs[i]; itr++) {
          int j=H.jlist[itr]; ot[i] += H.val[itr]*x[j]; ot[j] += H.val[itr]*x[i]; } }
    }
    for (int t = 0; t < nth; t++) { double *ot = mv_out_t + (size_t)t*cap;   // deterministic thread-ORDERED fold
      for (int i = 0; i < nall; i++) out[i] += ot[i]; }
  } else
#endif
  {
    for (int ii = 0; ii < nn; ii++) { int i=ilist[ii]; if (!(mask[i]&groupbit)) continue;
      for (int itr=H.firstnbr[i]; itr<H.firstnbr[i]+H.numnbrs[i]; itr++) {
        int j=H.jlist[itr]; out[i] += H.val[itr]*x[j]; out[j] += H.val[itr]*x[i]; } }
  }
}

/* projected SPD matvec: out = P(η·x + erfc-Coulomb·x + reciprocal·x). N-dim; comm_v/pack_flag=6 forward-
   comm x to ghosts, reverse-comm assembles the pairwise part, add_reciprocal completes 1/r, then project.*/
/* ----------------------------------------------------------------------
   ★ FRONTIER mu READOUT. mu_f = the fragment charge-constraint Lagrange
   multiplier = dE/dQ_f, recovered on demand from the UNPROJECTED gradient.

   WHY THIS EXISTS. `compute samqeq/frontier`'s local route used to scalarize with the BARE
   per-type chi, so a species had ZERO direct level response to the local electrostatic
   potential: a water molecule next to a charged interface reported exactly the same frontier
   level as one in bulk, so levels as a function of the local potential were unmeasurable.

   WHAT mu IS. The solved model is
       E = Sum_i chi_eff,i Delta_i + 1/2 Sum_i D_i Delta_i^2 + 1/2 Sum_{i!=j} J_ij q_i q_j
   subject to Sum_{i in f} q_i = Q_f (project_neutral). Stationarity gives, for every atom of a
   pinned fragment,
       g_i = chi_eff,i + D_i Delta_i + Sum_j J_ij q_j = mu_f (site-INDEPENDENT)
   and by the envelope theorem mu_f = dE/dQ_f exactly, with everything else relaxing. The field
   of nearby charges reaches a neutral solvent molecule through Sum_j J_ij q_j, so mu_f responds to potential where bare chi cannot.

   WHY IT IS NOT ALREADY LYING AROUND. The solve converges P(A.Delta - b) = 0, and P (the
   per-fragment mean-subtraction) annihilates precisely the fragment-constant part -- i.e. it
   throws mu away every iteration. Recovering it costs ~one matvec, taken on demand.

   EXACTNESS. chi_eff, D and the off-diagonal operator are read from the SAME expressions the
   RHS and matvec used (compare qeq_matvec above and the RHS assembly), so g is the gradient of
   the model that was actually solved, not of a re-derived one. coulomb_field(..., project=false)
   is the existing operator with the existing `project` argument; q0field is deliberately NOT
   added because the field is taken on the FULL physical q, which already contains q0 plus any fragment offset.

   OFF THE SOLVE PATH: called only by the compute at end-of-step. Default off => never called.
-------------------------------------------------------------------------*/

void FixQEqSam::frontier_mu_solve()
{
  if (!frontier_mu) return;
  // v1 supported paths: the projected-CG/MINRES lr paths and DSF, i.e. wherever project_neutral IS
  // the constraint machinery and the gradient has no X-block (CT) contribution.
  if (lr_ewald == 3)
    error->all(FLERR, "frontier mu: the gated-Ewald saddle (lr_ewald=3) carries X-block charge-transfer "
                      "terms in the gradient; mu recovery needs the u-block and is not implemented");
  if (!lr_ewald && !lr_alpha)
    error->all(FLERR, "frontier mu: the legacy short-range BiCGStab path is not supported (no "
                      "project_neutral-based constraint machinery); use lr_ewald 1|2 or the DSF path");

  const int nmax = atom->nmax;
  memory->grow(mu_atom,   nmax, "samqeq:mu_atom");
  memory->grow(mu_spread, nmax, "samqeq:mu_spread");
  memory->grow(mu_phi,    nmax, "samqeq:mu_phi");

  int *type = atom->type, *mask = atom->mask;
  double *q = atom->q;

  // Sum_j J_ij q_j on the FULL physical charge, UNPROJECTED (project=false) -- the one call whose
  // `project` argument every other caller leaves true.
  coulomb_field(q, mu_phi, false);

  // g_i = chi_eff,i + D_i*Delta_i + phi_i (mirrors the RHS + matvec diagonal exactly)
  for (int ii = 0; ii < nn; ii++) {
    int i = ilist[ii];
    if (!(mask[i] & groupbit)) { mu_atom[i] = 0.0; mu_spread[i] = 0.0; continue; }
    double chi_eff = chi_b(i) + (ionfield_flag ? fixed_field[i] : 0.0);
    if (efield)     chi_eff += chi_field[i];
    const double D = (etaloc_diag_of(i))
                   + (ridge_local ? ridge_atom[i] : ridge_cur);
    const double del = q[i] - q0[type[i]];             // parabola centred on q0 (dn is a constraint)
    mu_atom[i] = chi_eff + D*del + mu_phi[i];        // = g_i for now; reduced to mu_f below
  }

  // Fragment mean of g over EXACTLY project_neutral's membership predicate (the multiplier is the
  // mean over the atoms that actually carry the constraint).
  auto member = [&](int i) {
    return (mask[i] & groupbit) != 0;
  };

  double *gsum = new double[2*nmol_](), *gall = new double[2*nmol_];
  for (int ii = 0; ii < nn; ii++) { int i = ilist[ii];
    if (!member(i)) continue;
    gsum[cmol[i]]         += mu_atom[i];
    gsum[nmol_ + cmol[i]] += 1.0; }
  MPI_Allreduce(gsum, gall, 2*nmol_, MPI_DOUBLE, MPI_SUM, world);

  // spread_f = max_i |g_i - mu_f|: the equalization witness. A converged solve equalizes g within a
  // fragment, so a large spread means the level is being read off an unconverged / ridge-bounded /
  // ASPC-lagged solve and must not be trusted (see the design's risk 1).
  double *smax = new double[nmol_](), *sall = new double[nmol_];
  for (int ii = 0; ii < nn; ii++) { int i = ilist[ii];
    if (!member(i)) continue;
    const int m = cmol[i];
    const double mu = gall[nmol_+m] > 0.0 ? gall[m]/gall[nmol_+m] : 0.0;
    const double d  = fabs(mu_atom[i] - mu);
    if (d > smax[m]) smax[m] = d; }
  MPI_Allreduce(smax, sall, nmol_, MPI_DOUBLE, MPI_MAX, world);

  for (int ii = 0; ii < nn; ii++) { int i = ilist[ii];
    if (!member(i)) { mu_spread[i] = 0.0; continue; }   // mu_atom already holds g_i for non-members
    const int m = cmol[i];
    mu_atom[i]   = gall[nmol_+m] > 0.0 ? gall[m]/gall[nmol_+m] : 0.0;
    mu_spread[i] = sall[m]; }

  delete[] gsum; delete[] gall; delete[] smax; delete[] sall;
  mu_valid = 1;
}

/* ----------------------------------------------------------------------*/

void FixQEqSam::qeq_matvec(double *x, double *out)
{
  int *type = atom->type, *mask = atom->mask;
  int nth = comm->nthreads;
  comm_v = x; pack_flag = 6; comm->forward_comm(this);              // distribute x to ghosts
  // diagonal fill is purely elementwise (each ii writes only its own out[i]) -- embarrassingly
  // parallel, no race, no reduction.
#if defined(_OPENMP)
  if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int ii = 0; ii < nn; ii++) { int i=ilist[ii]; if (mask[i]&groupbit)   // per-atom ridge in mode 3
      out[i] = ((etaloc_diag_of(i))
               + (ridge_local ? ridge_atom[i] : ridge_cur))*x[i]; }  ///(B) diagonal
  } else
#endif
  { for (int ii = 0; ii < nn; ii++) { int i=ilist[ii]; if (mask[i]&groupbit)   // per-atom ridge in mode 3
      out[i] = ((etaloc_diag_of(i))
               + (ridge_local ? ridge_atom[i] : ridge_cur))*x[i]; } }  ///(B) diagonal
  int nall = atom->nlocal + atom->nghost;
  for (int i = atom->nlocal; i < nall; i++) out[i] = 0.0;
  // TRIPWIRE 4: tripwires 1-3 localised the metal-slab Ewald NaN to A.x with b, the
  // diagonal and the reciprocal all finite. Check the three matvec stages in order so the run names
  // the piece: diagonal -> real-space CSR -> reciprocal.
  auto tw = [&](const char *stage) {
    for (int ii = 0; ii < nn; ii++) { int i=ilist[ii]; if (!(mask[i]&groupbit)) continue;
      if (!std::isfinite(out[i]))
        error->one(FLERR, "samqeq qeq_matvec TRIPWIRE4: non-finite out[{}] (tag {}) after stage '{}' ; x={} "
                          "diag={} nn={} H.m={}", i, atom->tag[i], stage, x[i], etaloc_diag_of(i), nn, H.m); } };
  tw("diagonal");
  csr_matvec_add(x, out);                                           // out[i]+=H.val*x[j]; out[j]+=H.val*x[i]
  comm_v = out; pack_flag = 6; comm->reverse_comm(this);            // assemble ghost contributions into out
  tw("csr_real_space");
  if (!lr_nrecip) add_reciprocal(x, out);                           // + reciprocal − grid self (-> full 1/r); SKIP in taper-cutoff mode (H is already the full tapered shielded Coulomb)
  tw("reciprocal");
  project_neutral(out);                                             // P -> restrict to per-molecule-neutral
  tw("projected");
}

/* off-diagonal full 1/r Coulomb operator: out = P(erfc-shielded·x + reciprocal·x), i.e. qeq_matvec WITHOUT
   the η (or η_loc+ridge) on-site diagonal. Used to build the q0 reference-charge field that the lr RHS must
   carry for force↔solve energy consistency: the physical pair/PPPM forces act on qa = qs+q0, so the energy the
   solve stationarizes must include the Coulomb field [J·q0] from the FIXED q0 reference charges. Computing it
   directly (no diagonal) avoids any entanglement with η_loc/ridge (which are charge-dependent under the quartic
   path); the eta-diagonal belongs to the on-site self-energy ½η q² (gradient η·qs), already on the matvec.*/
void FixQEqSam::coulomb_field(double *x, double *out, bool project)
{
  int nth = comm->nthreads;
  comm_v = x; pack_flag = 6; comm->forward_comm(this);              // distribute x (q0) to ghosts
  int nall = atom->nlocal + atom->nghost;
  // zero-fill is embarrassingly parallel (independent per-index writes).
#if defined(_OPENMP)
  if (omp_go(nth, nall)) {
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int i = 0; i < nall; i++) out[i] = 0.0;
  } else
#endif
  { for (int i = 0; i < nall; i++) out[i] = 0.0; }
  csr_matvec_add(x, out);                                           // out[i]+=H.val*x[j]; out[j]+=H.val*x[i]
  comm_v = out; pack_flag = 6; comm->reverse_comm(this);            // assemble ghost contributions
  if (!lr_nrecip) add_reciprocal(x, out);                           // + reciprocal (− grid self) -> full off-diagonal 1/r
  if (project) project_neutral(out);                                // P -> per-molecule-neutral (all current callers pass project=true, incl. the quartic gate)
}

/* ----------------------------------------------------------------------
   (B') FIELD GATE for the quartic. The quartic must harden ONLY where the field is strong (the ion's shell),
   NOT the bulk equilibrium charge — for SPC-FQ O the bulk charge is already ~-0.85, so an un-gated quartic
   over-hardens bulk water (inflates its entropy: S_rot/D up). Gate the per-atom quartic coefficient on the
   PROJECTED (per-molecule-neutral) reference-charge Coulomb field φ0_i = |P(J·q0)_i| (the ion field at i; q0 is
   fixed ⇒ geometry-only ⇒ no added solve nonlinearity): c4_eff(i) = c4 · φ0²/(φ0² + fld0²). Bulk (φ0≈0) ⇒ gate≈0 ⇒ untouched; shell
   (φ0 large) ⇒ gate≈1 ⇒ bounded. fld0<=0 or no q0 reference ⇒ gate≡1 ⇒ byte-identical un-gated quartic.
   Uses q_d/q_q as scratch (free here: called in pre_force BEFORE the solve uses them); result persists in
   quartic_gate for apply_quartic_eta / the energy / the XL force.
-------------------------------------------------------------------------*/
void FixQEqSam::compute_quartic_gate()
{
  int *type = atom->type, *mask = atom->mask;
  int nth = comm->nthreads;
  if (quartic_fld0 <= 0.0 || !has_q0ref) {
#if defined(_OPENMP)
    if (omp_go(nth, atom->nmax)) {
#pragma omp parallel for num_threads(nth) schedule(static)
      for (int i = 0; i < atom->nmax; i++) quartic_gate[i] = 1.0;   // no gate -> byte-identical
    } else
#endif
    { for (int i = 0; i < atom->nmax; i++) quartic_gate[i] = 1.0; }
    return;
  }
    build_molinv();                                                  // project_neutral needs molinv/nmol_ (qeq_solve hasn't run yet)
#if defined(_OPENMP)
  if (omp_go(nth, atom->nmax)) {
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int i = 0; i < atom->nmax; i++) { q_d[i] = 0.0; quartic_gate[i] = 1.0; }
  } else
#endif
  { for (int i = 0; i < atom->nmax; i++) { q_d[i] = 0.0; quartic_gate[i] = 1.0; } }
#if defined(_OPENMP)
  if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) q_d[i] = q0[type[i]]; }
  } else
#endif
  { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) q_d[i] = q0[type[i]]; } }
  coulomb_field(q_d, q_q, true);                                   // q_q = P(J·q0) = the WITHIN-MOLECULE reference-field
                                                                   // gradient (1/r², sharply localized at the ion's shell —
                                                                   // the asymmetric field that drives intramolecular over-pol;
                                                                   // far better shell/bulk contrast than the 1/r raw potential)
  const double f0sq = quartic_fld0*quartic_fld0;
  double gmax = 0.0, fmax = 0.0;
#if defined(_OPENMP)
  if (omp_go(nth, nn)) {
    // single pass fills quartic_gate[i] (embarrassingly parallel, disjoint writes) AND tracks two
    // diagnostic maxima (gmax/fmax) -- max is order-independent (exact regardless of accumulation order,
    // unlike a sum), so a per-thread partial max + a fixed-order combine is both race-free and deterministic.
    std::vector<double> gmax_t(nth, 0.0), fmax_t(nth, 0.0);
#pragma omp parallel num_threads(nth)
    {
      int tid = omp_get_thread_num();
      double gl = 0.0, fl = 0.0;
#pragma omp for schedule(static)
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
        double f = q_q[i]; double g = f*f/(f*f + f0sq); quartic_gate[i] = g;
        if (g>gl) gl=g; if (fabs(f)>fl) fl=fabs(f); }
      gmax_t[tid]=gl; fmax_t[tid]=fl;
    }
    for (int t = 0; t < nth; t++) { if (gmax_t[t]>gmax) gmax=gmax_t[t]; if (fmax_t[t]>fmax) fmax=fmax_t[t]; }
  } else
#endif
  { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
    double f = q_q[i]; double g = f*f/(f*f + f0sq); quartic_gate[i] = g;
    if (g>gmax) gmax=g; if (fabs(f)>fmax) fmax=fabs(f); } }
  if (update->ntimestep == 0 || update->ntimestep % 1000 == 0) {
    MPI_Allreduce(MPI_IN_PLACE,&fmax,1,MPI_DOUBLE,MPI_MAX,world);   // ALL ranks (collective) — never gate on comm->me
    MPI_Allreduce(MPI_IN_PLACE,&gmax,1,MPI_DOUBLE,MPI_MAX,world);
    if (comm->me == 0)   // diagnostic print: phi0 is deck-unit -> /ev_scale keeps "eV/e" true; fld0 is a
                         // user fix_modify value so it is echoed RAW in deck units, label-free.
      utils::logmesg(lmp, "samqeq QUARTIC-GATE step {}: max|phi0|={:.4g} eV/e, max gate={:.3f} (fld0={:.4g})\n",
                     update->ntimestep, fmax/ev_scale, gmax, quartic_fld0);
  }
}

/* the LOCAL partial of the in-group dot (no MPI). Split out of qeq_dot so
   project_neutral's fused-dot tail slot accumulates the EXACT same local value (same loop, same
   deterministic OMP thread-ordered combine) the standalone qeq_dot would have reduced.*/
double FixQEqSam::qeq_dot_local(double *a, double *b)
{
  int *mask = atom->mask; double s = 0.0;
  int nth = comm->nthreads;
#if defined(_OPENMP)
  if (omp_go(nth, nn)) {
    // deterministic thread-ordered SUM reduction (omp_reduce, see the anonymous-namespace helper above) --
    // NOT `#pragma omp reduction(+:s)`, whose combine order across threads is unspecified by the standard.
    s = omp_reduce(nn, nth, 0.0, omp_sum,
                   [&](int ii)->double{ int i=ilist[ii]; return (mask[i]&groupbit) ? a[i]*b[i] : 0.0; });
  } else
#endif
  { for (int ii = 0; ii < nn; ii++) { int i=ilist[ii]; if (mask[i]&groupbit) s += a[i]*b[i]; } }
  return s;
}

/* MPI-reduced in-group dot over local atoms (N-dim).*/
double FixQEqSam::qeq_dot(double *a, double *b)
{
  double s = qeq_dot_local(a, b);
  double g; MPI_Allreduce(&s, &g, 1, MPI_DOUBLE, MPI_SUM, world); return g;
}

/* projected, Jacobi-preconditioned CG. Ã=P·H is SPD on the per-molecule-neutral subspace (the unconstrained
   H is indefinite — inter-molecular CT mode). RHS b and all iterates stay neutral; the preconditioned
   direction is re-projected (D⁻¹ mixes O/H eta and would otherwise leak out of the subspace).*/
/* ----------------------------------------------------------------------
   build the per-molecule Cholesky blocks of (eta + J_intra).

   Built directly from POSITIONS, not from the CSR H: for each molecule we need only its own n_m^2
   pairs (~10 per atom), which is ~80x less work than filtering the full neighbour list, and it keeps
   working when the host H is not built at all (the device-solve path). Minimum-image distances: a
   molecule may straddle the periodic boundary, and for a PRECONDITIONER an approximation there is
   harmless -- it cannot change the converged charges, only how fast we reach them.
   Any block that fails Cholesky (not positive definite) falls back to Jacobi for its atoms, so a
   pathological molecule degrades locally instead of poisoning the solve.
-------------------------------------------------------------------------*/
void FixQEqSam::build_mol_blocks()
{
  precond_mol_ok = 0;
  if (precond_mode != 2 || nmol_ <= 0 || !cmol) return;
  if (lr_ewald < 2 || lr_alpha <= 0.0) return;          // only the Ewald-split operator is mirrored here

  int *mask = atom->mask, *type = atom->type;
  double **x = atom->x;
  const double pref = force->qqrd2e, a = lr_alpha;

  // bucket the local in-group atoms by compact molecule slot
  mb_n.assign(nmol_, 0);
  for (int ii = 0; ii < nn; ii++) { const int i = ilist[ii];
    if ((mask[i] & groupbit) && i < atom->nlocal) mb_n[cmol[i]]++; }
  mb_off.assign(nmol_ + 1, 0);
  size_t tot = 0, totL = 0;
  for (int m = 0; m < nmol_; m++) { mb_off[m] = (int) tot; tot += mb_n[m];
    totL += (size_t) mb_n[m] * (mb_n[m] + 1) / 2; }
  mb_off[nmol_] = (int) tot;
  mb_idx.assign(tot, 0);
  mb_L.assign(totL, 0.0);
  mb_ok.assign(nmol_, 0);
  { std::vector<int> fill(nmol_, 0);
    for (int ii = 0; ii < nn; ii++) { const int i = ilist[ii];
      if ((mask[i] & groupbit) && i < atom->nlocal) { const int m = cmol[i];
        mb_idx[mb_off[m] + fill[m]++] = i; } } }

  // factorize each block in place (packed lower triangle, column-major by row)
  std::vector<double> B;
  size_t Lpos = 0;
  for (int m = 0; m < nmol_; m++) {
    const int n = mb_n[m];
    if (n <= 0) continue;
    B.assign((size_t) n * n, 0.0);
    for (int p = 0; p < n; p++) {
      const int i = mb_idx[mb_off[m] + p];
      B[(size_t) p * n + p] = etaloc_diag_of(i) + ridge_cur;      // same diagonal the operator uses
      for (int q = p + 1; q < n; q++) {
        const int j = mb_idx[mb_off[m] + q];
        double dx = x[j][0]-x[i][0], dy = x[j][1]-x[i][1], dz = x[j][2]-x[i][2];
        domain->minimum_image(FLERR, dx, dy, dz);
        const double r = sqrt(dx*dx + dy*dy + dz*dz);
        if (r < 1.0e-6 || r > swb) continue;
        const double v = pref * (shielded_coulomb(type[i], type[j], r) - (1.0 - erfc(a*r))/r);
        B[(size_t) p * n + q] = v; B[(size_t) q * n + p] = v;
      }
    }
    // dense Cholesky, bailing out to Jacobi for this molecule if it is not PD
    bool ok = true;
    for (int p = 0; p < n && ok; p++) {
      for (int q = 0; q <= p; q++) {
        double sum = B[(size_t) p * n + q];
        for (int k = 0; k < q; k++) sum -= B[(size_t) p * n + k] * B[(size_t) q * n + k];
        if (p == q) { if (sum <= 1.0e-12) { ok = false; break; } B[(size_t) p * n + p] = sqrt(sum); }
        else B[(size_t) p * n + q] = sum / B[(size_t) q * n + q];
      }
    }
    if (ok) { mb_ok[m] = 1;
      for (int p = 0; p < n; p++) for (int q = 0; q <= p; q++) mb_L[Lpos + (size_t) p*(p+1)/2 + q] = B[(size_t) p * n + q]; }
    Lpos += (size_t) n * (n + 1) / 2;
  }
  precond_mol_ok = 1;
}

/* z = M^-1 r : molecular blocks where they factorized, Jacobi everywhere else (and always when
   `precond mol` is off, which is the default and is byte-identical to the old inline expression).*/
void FixQEqSam::apply_precond(double *r, double *z)
{
  int *mask = atom->mask;
  if (precond_mode != 2 || !precond_mol_ok) {
    // the default Jacobi apply, keeping the OpenMP parallel-for the inline expression used to have
    // (elementwise, no reduction) so threaded CPU runs do not regress by this refactor
#if defined(_OPENMP)
    const int nth = comm->nthreads;
    if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
      for (int ii = 0; ii < nn; ii++) { const int i = ilist[ii];
        if (mask[i] & groupbit) z[i] = r[i] * Hdia_inv[i]; }
    } else
#endif
    { for (int ii = 0; ii < nn; ii++) { const int i = ilist[ii];
        if (mask[i] & groupbit) z[i] = r[i] * Hdia_inv[i]; } }
    return;
  }
  size_t Lpos = 0;
  std::vector<double> y;
  for (int m = 0; m < nmol_; m++) {
    const int n = mb_n[m];
    if (n <= 0) continue;
    if (!mb_ok[m]) {
      for (int p = 0; p < n; p++) { const int i = mb_idx[mb_off[m] + p]; z[i] = r[i] * Hdia_inv[i]; }
    } else {
      y.assign(n, 0.0);
      for (int p = 0; p < n; p++) {                     // forward solve L y = r
        double sum = r[mb_idx[mb_off[m] + p]];
        for (int q = 0; q < p; q++) sum -= mb_L[Lpos + (size_t) p*(p+1)/2 + q] * y[q];
        y[p] = sum / mb_L[Lpos + (size_t) p*(p+1)/2 + p];
      }
      for (int p = n - 1; p >= 0; p--) {                // back solve L^T z = y
        double sum = y[p];
        for (int q = p + 1; q < n; q++) sum -= mb_L[Lpos + (size_t) q*(q+1)/2 + p] * z[mb_idx[mb_off[m] + q]];
        z[mb_idx[mb_off[m] + p]] = sum / mb_L[Lpos + (size_t) p*(p+1)/2 + p];
      }
    }
    Lpos += (size_t) n * (n + 1) / 2;
  }
}

/* (fix_qeq_sam.h at cg_bnorm_ref): the SHIFT-FREE reference norm of a RHS that carries anh_rhs. b is the RHS
   exactly as the next qeq_cg/qeq_minres call will see it (projected, offset-shifted, every linear term in), so
   P(b - anh_rhs) is the physical RHS with the Newton/q0 shift removed (P is linear and idempotent; the subtraction costs
   ~1e-16 relative of the shift, irrelevant for a tolerance scale). anh_bref is scratch: nothing the solve reads is touched,
   and project_neutral/qeq_dot are the collective, rank-uniform reductions the solve itself uses. use = 1 (Newton shift)
   lets the consumer substitute it for bnorm; use = 0 (q0 shift only) records it for the DIAG lines and changes nothing.*/
void FixQEqSam::cg_set_bnorm_ref(double *b, int use)
{
  int *mask = atom->mask;
  anh_rhs_alloc();   // anh_bref is grown together with anh_rhs
  for (int ii = 0; ii < nn; ii++) { const int i = ilist[ii]; anh_bref[i] = (mask[i] & groupbit) ? b[i] - anh_rhs[i] : 0.0; }
  project_neutral(anh_bref);
  cg_bnorm_ref = sqrt(qeq_dot(anh_bref, anh_bref));
  cg_bref_use = use ? 1 : 0;
}

int FixQEqSam::qeq_cg(double *b, double *x)
{
  int *mask = atom->mask;
  int nth = comm->nthreads;
  // TRIPWIRE 2: the metal-slab Ewald NaN was not in add_reciprocal (tripwire 1 silent), and
  // gdb showed Hdia_inv == 0 at the first iteration -> Jacobi z=0 -> alpha = 0/0. Report it with the
  // diagonal inputs so the un-filled path can be named, and stop instead of returning zero charges.
  { int nbad = 0, ibad = -1;
    for (int ii = 0; ii < nn; ii++) { int i = ilist[ii]; if (!(mask[i] & groupbit)) continue;
      if (!(Hdia_inv[i] > 0.0) || !std::isfinite(Hdia_inv[i])) { if (ibad < 0) ibad = i; nbad++; } }
    if (nbad)
      error->one(FLERR, "samqeq qeq_cg: {} in-group atoms have a non-positive/non-finite Jacobi diagonal "
                        "(first: local {} tag {} Hdia_inv={} eta[type]={} etaloc_diag_of={} lr_etaloc={} "
                        "lr_quartic={} ridge_cur={} nn={}) -- the preconditioner was never filled on this path",
                 nbad, ibad, atom->tag[ibad], Hdia_inv[ibad], eta[atom->type[ibad]], etaloc_diag_of(ibad),
                 lr_etaloc, lr_quartic, ridge_cur, nn); }
  qeq_matvec(x, q_q);                                               // q_q = Ã·x
  // every loop below is a pure elementwise update (each ii writes only its own index i across q_r/q_d/
  // q_p/x) -- embarrassingly parallel, no race, no reduction; project_neutral/qeq_dot/qeq_matvec are threaded
  // internally (see their own definitions above).
#if defined(_OPENMP)
  if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) q_r[i]=b[i]-q_q[i]; }
  } else
#endif
  { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) q_r[i]=b[i]-q_q[i]; } }
  apply_precond(q_r, q_d);   // Jacobi, or the molecular blocks under `precond mol`
  // <b,b> is fused onto the q_d-projection reduce (LEGAL: b is not touched by projecting q_d, so its
  // local partial -- computed by the same qeq_dot_local -- is byte-identical to a standalone qeq_dot(b,b);
  // at np=1 the fused elementwise reduce returns the same value). The PER-ITERATION dots below (q_d.q_q at
  // alpha, q_r.q_p at signew) CANNOT be fused the same way: each reads the PROJECTED vector, whose values
  // need the reduced molsum first (and alpha/beta feed the NEXT projection's local sums) -- fusing them
  // requires the algebraic reconstruction, which reorders FP summation and
  // would move the reference outputs. They keep their own qeq_dot calls.
  double bnorm_sq = 0.0;
  project_neutral(q_d, b, b, &bnorm_sq);                            // keep search direction in the subspace
  double bnorm = sqrt(bnorm_sq); if (bnorm==0.0) bnorm = 1.0*ev_scale;  // fallback stands in for an eV/e-normed |b| (inert: b==0 => resid 0)
  // consume the shift-free reference the caller may have set. It replaces
  // bnorm (stopping test, cg_relresid for the ASPC gate, cg_bnorm for the committed-residual report) ONLY under the Newton
  // shift (cg_bref_use); on the q0-shift path and on every deck without an anharmonic shift bnorm is the line above,
  // bit-for-bit. Reset here, so no later call can read a stale reference.
  const double bref_this = cg_bnorm_ref;
  if (cg_bref_use && cg_bnorm_ref > 0.0) bnorm = cg_bnorm_ref;
  cg_bnorm_ref = 0.0; cg_bref_use = 0;
  cg_bnorm_raw = sqrt(bnorm_sq); cg_bnorm_refl = bref_this;
  double signew = qeq_dot(q_r, q_d);
  // ★ ZERO-RHS GUARD. A bare metal slab, or any single
  // homogeneous fragment (every row the same chi, no field, q0 = 0), has P(-chi) == 0 up to round-off: |b| here is
  // ~1e-15 while the RELATIVE criterion sqrt(signew)/|b| <= tol can never be met, so the loop below runs to imax on
  // round-off vectors and the three-term recurrence amplifies them without bound. Measured on the 45-atom Li slab_ref
  // deck (q = 0, tol 1e-9): Q_cell +2e-7 e / pe +7e-7 eV at c = 36 A (p p p), -7.8e-3 e / -23 meV
  // at c = 108, -0.76 e / +3.0 eV at c = 144 (and +10.9 e at maxiter 500, +601 e at 4000 -- a lottery in the cap),
  // -284 e / -87 keV under p p f + slab at c = 54. The exact solution of A x = 0 on the subspace is x = 0 for ANY warm
  // start (A is PD there; the ridge keeps it so). Decide it on the RHS itself: |P b| <= 1e-12 |b_raw| (b_raw = the
  // unprojected RHS, stored by the main solve just before its projection; 0 = another caller => inert) means the
  // projection annihilated the RHS => x = r = d = 0, signew = 0: the loop does not run, resid/b reports 0, nothing
  // warns. A deck whose projected RHS sits 12 digits below its raw one has no non-trivial solution; every other deck
  // takes the same path as before (byte-identical: the test reads values, it changes none).
  if (cg_rhs_raw > 0.0 && sqrt(bnorm_sq) <= 1.0e-12 * cg_rhs_raw) {
    for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit){ x[i]=0.0; q_r[i]=0.0; q_d[i]=0.0; } }
    signew = 0.0; cg_zero_rhs++;
    if (comm->me == 0 && cg_zero_rhs_logged < 3) { cg_zero_rhs_logged++;
      utils::logmesg(lmp, "samqeq: projected RHS is zero to round-off at step {} (|P b| = {:.2e} vs |b| = {:.2e}): a homogeneous "
                          "fragment / bare metal has q = q0 exactly -- CG skipped (its relative criterion resid/|b| is "
                          "undefined here and used to run to maxiter on round-off; {} such solve(s) so far)\n",
                     update->ntimestep, sqrt(bnorm_sq), cg_rhs_raw, cg_zero_rhs); }
  }
  bool cg_skip = false;
  // TRIPWIRE 3: tripwires 1-2 proved prec/x/recip_self and the Jacobi diagonal are all finite
  // and positive on the metal-slab Ewald NaN case, yet resid/b is NaN after 1 iteration. So it is born in
  // the CG scalars. Report them at the first iteration.
  if (comm->me == 0 && update->ntimestep == 0 && (!std::isfinite(signew) || !std::isfinite(bnorm_sq) || signew < 0.0)) {
    double rr = qeq_dot(q_r, q_r), dd = qeq_dot(q_d, q_d), bb = 0.0;
    for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) bb += b[i]*b[i]; }
    utils::logmesg(lmp, "samqeq TRIPWIRE3 it=0: bnorm_sq={} signew=<r,d>={} <r,r>={} <d,d>={} raw<b,b>={} nn={}\n",
                   bnorm_sq, signew, rr, dd, bb, nn);
  }
  // criterion sqrt(sig)/bnorm has units e/sqrt(E) (sig = r.Dinv.r with Dinv ~ e^2/E), NOT
  // dimensionless -> the same tol number is sqrt(ev_scale) ~ 4.8x LOOSER in units real. tol_eff keeps the
  // PHYSICAL convergence unit-independent; `tolerance` stays the user's raw number (logs/other criteria).
  // Exact /1.0 at ev_scale==1 (metal) -> byte-identical.
  const double tol_eff = tolerance / sqrt(ev_scale);
  int it = 1;
  for (; !cg_skip && it < imax && sqrt(fabs(signew))/bnorm > tol_eff; it++) {   // cg_skip: special routes only
    qeq_matvec(q_d, q_q);
    double alpha = signew / qeq_dot(q_d, q_q);
#if defined(_OPENMP)
    if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit){ x[i]+=alpha*q_d[i]; q_r[i]-=alpha*q_q[i]; } }
    } else
#endif
    { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit){ x[i]+=alpha*q_d[i]; q_r[i]-=alpha*q_q[i]; } } }
    apply_precond(q_r, q_p);   // Jacobi, or the molecular blocks under `precond mol`
                               // (its own loop; the OpenMP wrapper that used to be here belonged to
                               //  the inline Jacobi expression and cannot wrap a function call)
    project_neutral(q_p);
    double sigold = signew; signew = qeq_dot(q_r, q_p);
    double beta = signew/sigold;
#if defined(_OPENMP)
    if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) q_d[i]=q_p[i]+beta*q_d[i]; }
    } else
#endif
    { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) q_d[i]=q_p[i]+beta*q_d[i]; } }
    // in-CG RUNAWAY EXIT. On a singular/indefinite operator (ridge eig floor 0) the
    // iterate drifts along the null vector to |q - q0| ~ 1e8 e while resid/b keeps falling, so a round burned 575-1000
    // matvecs before the QGUARD (4 e) discarded it after the fact. Every 25 iterations: max|x| over the group (x = q - q0
    // on the main solve; non-finite counts as a runaway), one Allreduce (rank-uniform, so the break is collective). Above
    // CG_XRUN = 1e3 e (250x QGUARD; no physical solve comes near it) stop at once: the caller's QGUARD then sees the
    // runaway and discards/escalates exactly as before, minus the wasted matvecs. Reads x only => byte-identical below it.
    // the cadence (CG_XRUN_EVERY), threshold (CG_XRUN) and report (cg_runaway_report) are shared with the
    // device CG (FixQEqSamKokkos::run_device_qcg), which carries the same exit; the arithmetic here is unchanged.
    if (it % CG_XRUN_EVERY == 0) {
      double xm = 0.0;
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
        const double a = std::isfinite(x[i]) ? fabs(x[i]) : 1.0e30; if (a > xm) xm = a; }
      MPI_Allreduce(MPI_IN_PLACE, &xm, 1, MPI_DOUBLE, MPI_MAX, world);
      if (xm > CG_XRUN) {
        cg_runaway_report(xm, it, sqrt(fabs(signew))/bnorm);
        ++it;
        break;
      }
    }
  }
  cg_finish(it, signew, bnorm, sqrt(bnorm_sq), bref_this, tol_eff);   // the shared epilogue (below)
  return it;
}

/* The CG runaway report, shared by the host qeq_cg above and the device run_device_qcg
   (fix_qeq_sam_kokkos.cpp) so both paths count into the same cg_runaway and print the same budgeted text (10, then every
   100th). Counts under cg_quiet (the kk device-CG self-check) but does not print there; validate_qcg restores the counter.*/
void FixQEqSam::cg_runaway_report(double xm, int it, double relres)
{
  cg_runaway++;
  if (comm->me == 0 && !cg_quiet && (cg_runaway <= 10 || cg_runaway % 100 == 0))
    error->warning(FLERR, "samqeq projected CG RUNAWAY at step {}: max|q - q0| = {:.3g} e > {:.0f} e after {} iters "
                          "(resid/b {:.2e}) -- the operator is singular or indefinite on the solve subspace; CG "
                          "stopped early and the guard takes over [{} so far]",
                   update->ntimestep, xm, CG_XRUN, it, relres, cg_runaway);
}

/* the CG epilogue, shared by the host qeq_cg above and the device run_device_qcg (fix_qeq_sam_kokkos.cpp).
   Previously the device CG published none of this: cg_relresid stayed at the previous HOST value (the ASPC accept gate
   read a stale number under `devsolve on`), non-convergence at the cap was silent, and no SOLVER-DIAG line was printed
   (log harvesters key on it). The statements are the host's own, moved here verbatim -- same expressions,
   same order, the DIAG formats untouched (log parsers read `nonconv=` from them) -- so every
   host-printed line is byte-identical. bnorm_raw = |b| as passed (the host's sqrt(bnorm_sq); the device's raw dot).*/
void FixQEqSam::cg_finish(int it, double signew, double bnorm, double bnorm_raw, double bref_this, double tol_eff)
{
  // the kk device-CG self-check (FixQEqSamKokkos::validate_qcg) runs this host CG and the device CG once at setup on a
  // SYNTHETIC RHS (|b| 1.584 on aspc_corrector vs the real 14.84), after the real setup solve. Publishing from them
  // overwrote the setup solve's cg_relresid/cg_bnorm, could count a non-convergence into the per-run cg_nonconv, and
  // printed two extra step-0 SOLVER-DIAG lines. A self-check solve publishes nothing (validate_qcg also restores state).
  if (cg_quiet) return;
  cg_relresid = sqrt(fabs(signew))/bnorm;            // expose for the ASPC quality gate
  cg_bnorm = bnorm;                                  // the ASPC committed-residual report uses the same |b|
  // warn only on a GENUINE non-convergence -- residual still above tol_eff at the cap --
  // and never from the ASPC corrector, whose imax is deliberately n_corr (its accept gate is aspc_rtol; its accuracy
  // is reported by the ASPC-DIAG line). `it >= imax` alone fired on every ASPC step and spent LAMMPS' 100-warning
  // budget by step ~103, silencing every later warning of the run. Budgeted: 10 per run, then counted.
  if (!aspc_corr_call && it >= imax && cg_relresid > tol_eff) {
    cg_nonconv++;
    if (comm->me == 0 && cg_nonconv <= 10)
      error->warning(FLERR, "samqeq projected CG did not converge ({} iters, resid/b={:.2e} > tol {:.1e}) at step {}{}",
                     it, cg_relresid, tol_eff, update->ntimestep,
                     cg_nonconv == 10 ? " -- further occurrences are only counted (SOLVER-DIAG nonconv=)" : "");
  }
  if (comm->me == 0 && (update->ntimestep == 0 || update->ntimestep % 200 == 0)) {  // SOLVER-DIAG (periodic)
    if (aspc_on)   // append the cumulative corrector accept/reject counters -- a dead ASPC (permanent
                   // reject, the pathology) is now visible in the log. aspc off => line byte-identical.
      // `|b|` = the projected RHS norm as passed (anharmonic shift included), `|b|ref` = the shift-free
      // reference (0 = none on this RHS). Appended at the END of the line: every known parser reads the fields before it.
      utils::logmesg(lmp, "samqeq SOLVER-DIAG step {}: CG {} iters (={} matvecs){}, resid/b={:.2e}, ASPC acc/rej={}/{}{}{}, "
                          "|b|={:.3e} |b|ref={:.3e}{}\n",   // {} = aspc_diag_tail()
                     update->ntimestep, it, it, warmstart ? " [warm]" : "", sqrt(fabs(signew))/bnorm,
                     aspc_naccept, aspc_nreject,
                     cg_nonconv > 0 ? fmt::format(", nonconv={}", cg_nonconv) : std::string(),
                     nwarn_ridge > 0 ? fmt::format(", ridge={:.3g} (engaged {} solves)", ridge_cur/ev_scale, nwarn_ridge)
                                     : std::string(),
                     bnorm_raw, bref_this, aspc_diag_tail());
    else
      utils::logmesg(lmp, "samqeq SOLVER-DIAG step {}: CG {} iters (={} matvecs){}, resid/b={:.2e}{}{}, |b|={:.3e} |b|ref={:.3e}\n",
                     update->ntimestep, it, it, warmstart ? " [warm]" : "", sqrt(fabs(signew))/bnorm,
                     cg_nonconv > 0 ? fmt::format(", nonconv={}", cg_nonconv) : std::string(),
                     nwarn_ridge > 0 ? fmt::format(", ridge={:.3g} (engaged {} solves)", ridge_cur/ev_scale, nwarn_ridge)
                                     : std::string(),
                     bnorm_raw, bref_this);
  }
}

/* projected MINRES (Paige–Saunders), unpreconditioned. Solves Ã·x=b on the per-molecule-neutral
   subspace, where Ã=P·H is SYMMETRIC. MINRES minimizes ||b−Ã·x|| via the Lanczos tridiagonalization +
   Givens QR, so it stays BOUNDED on indefinite/singular operators and returns the minimal-residual
   (least-squares) solution — no ridge, no model change, bulk water byte-identical.

   CORRECTION. This routine was introduced on the belief that close pairs
   near a strong solute drove a LOCALIZED NEGATIVE EIGENVALUE of Ã which broke CG. That was measured and
   REFUTED: dense diagonalization over 29 configurations found no negative eigenvalue (λ_min ∈ [7.4111,
   7.4252] eV, κ = 2.15). That water operator was PD by MEASUREMENT (the dense diagonalisation over those 29
   configurations) -- NOT by the argument this comment used to give ("J_shield ≤ J_shield(0) = 7.20 eV < η_min =
   13.364 eV at every separation, so indefiniteness is analytically unreachable"). this retracts that argument:
   J ≤ J(0) < η_min is NOT a positivity theorem. Gershgorin needs the ROW SUMS Σ_j |J_ij| (hundreds of eV/e² inside an
   8 Å sphere), not the largest entry, and the "Coulomb matrix with its self term is PSD" route is closed for the cbrt
   kernel 1/∛(r³ + γ⁻³), which is not the interaction of any charge distribution (not Fourier-positive). One test cell
   alkane is the counter-example: η_C − J(0) = 4.05 − 3.60 = +0.45 > 0 and the molecule-pinned operator is nevertheless
   indefinite (Lanczos λ_min −0.0117 eV/e²; −0.0157 for the alkane block alone; −0.0205 on a second frame), PD
   (+5.58) only under per-group constraints.
   The real defect behind the original symptom was in compute_H, which group-tested the matrix ROW but not the
   COLUMN, so a group-restricted solve multiplied ~half of H into never-written solver workspace; CG then converged
   honestly onto a corrupted right-hand side (fixed). MINRES appeared to cure it only because it sets r = b
   and never forms Ã·x₀, so it skipped the one contaminated matrix-vector product. Do NOT reintroduce the
   indefiniteness rationale for THAT symptom. MINRES remains genuinely indefinite-safe as an algorithm and is kept for
   the ACKS2/gated saddles, where the operator IS structurally indefinite.
   `ridge eig` with floor + delta > 0 regularises an indefinite operator; with floor + delta <= 0 the
   shifted operator is not guaranteed positive definite (accepted, not refused).

   Vectors: v=q_d, r1=q_r, r2=q_q, y=m_t, w=q_p, w2=m_w2, x=qs.
   The matvec (qeq_matvec) projects its output ⇒ all Lanczos vectors stay in the neutral subspace.*/
int FixQEqSam::qeq_minres(double *b, double *x, double bref)
{
  int *mask = atom->mask, *type = atom->type;
  int nth = comm->nthreads;
  double beta1 = sqrt(qeq_dot(b, b));
  if (beta1 == 0.0) return 0;                                       // x already 0 (or the warm-start seed is exact)
  // when the caller solves the SEEDED DELTA system Ã·δ = b − Ã·x0 (x0 accumulated in x),
  // the stopping criterion must stay referenced to the FULL-BO RHS norm (passed as bref) — phibar ≤ tol·bref is
  // then the SAME absolute residual bound the cold full solve satisfies, so both converge to the same solution
  // to the same tolerance (fewer digits needed from the small delta RHS = the whole speedup). bref<=0 (every
  // pre-existing call site) keeps the original ||b||-relative criterion — byte-identical.
  const double bnorm_ref = (bref > 0.0) ? bref : beta1;
  // every per-iteration loop below is elementwise (each ii touches only its own index i) -- embarrassingly
  // parallel, no race, no reduction; qeq_matvec/qeq_dot are threaded internally.
#if defined(_OPENMP)
  if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit){
      q_r[i]=b[i]; q_q[i]=b[i]; q_p[i]=0.0; m_w2[i]=0.0; } }
  } else
#endif
  { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit){
      q_r[i]=b[i]; q_q[i]=b[i]; q_p[i]=0.0; m_w2[i]=0.0; } } }           // r1=r2=b, w=w2=0
  double beta=beta1, oldb=0.0, dbar=0.0, epsln=0.0, phibar=beta1, cs=-1.0, sn=0.0;
  int it = 1;
  for (; it <= imax; it++) {
    double s = 1.0/beta;
#if defined(_OPENMP)
    if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) q_d[i]=s*q_q[i]; }
    } else
#endif
    { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) q_d[i]=s*q_q[i]; } }   // v = r2/beta
    qeq_matvec(q_d, m_t);                                           // y = Ã·v (projected)
    if (it >= 2) {
#if defined(_OPENMP)
      if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) m_t[i]-=(beta/oldb)*q_r[i]; }
      } else
#endif
      { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) m_t[i]-=(beta/oldb)*q_r[i]; } }
    }
    double alfa = qeq_dot(q_d, m_t);
#if defined(_OPENMP)
    if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) m_t[i]-=(alfa/beta)*q_q[i]; }
    } else
#endif
    { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) m_t[i]-=(alfa/beta)*q_q[i]; } }   // y -= (alfa/beta) r2
#if defined(_OPENMP)
    if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit){ q_r[i]=q_q[i]; q_q[i]=m_t[i]; } }
    } else
#endif
    { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit){ q_r[i]=q_q[i]; q_q[i]=m_t[i]; } } }  // r1=r2; r2=y
    oldb = beta;
    beta = sqrt(qeq_dot(q_q, q_q));                                 // beta_{k+1} = ||r2||
    // apply previous Givens, then form the next rotation (eliminate beta)
    double oldeps = epsln;
    double delta = cs*dbar + sn*alfa;
    double gbar  = sn*dbar - cs*alfa;
    epsln = sn*beta;
    dbar  = -cs*beta;
    double gamma = sqrt(gbar*gbar + beta*beta); if (gamma < 1.0e-300) gamma = 1.0e-300;
    cs = gbar/gamma; sn = beta/gamma;
    double phi = cs*phibar; phibar = sn*phibar;
    // x += phi*w ; w-recurrence (w2=w_{k-2}=m_w2, w=w_{k-1}=q_p)
    double denom = 1.0/gamma;
#if defined(_OPENMP)
    if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
        double wk = (q_d[i] - oldeps*m_w2[i] - delta*q_p[i])*denom;
        m_w2[i] = q_p[i]; q_p[i] = wk; x[i] += phi*wk; }
    } else
#endif
    { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
      double wk = (q_d[i] - oldeps*m_w2[i] - delta*q_p[i])*denom;
      m_w2[i] = q_p[i]; q_p[i] = wk; x[i] += phi*wk; } }
    if (minres_qcap > 0.0 && sn > 0.995) {                          // iterative regularization, but ONLY when the
      // residual has STALLED: phibar_new = sn*phibar_old, so sn~1 ⇒ <0.5%/iter reduction = MINRES is growing x in
      // the near-null (catastrophe) direction without reducing the residual. A converging solve (sn<0.995) is NOT
      // truncated even if its x transiently overshoots |q|>cap (MINRES is non-monotonic in x) — this was the np=2
      // water NaN: a transient overshoot of a converging solve was truncated prematurely. Gate on the stall.
      double mq = 0.0;
#if defined(_OPENMP)
      if (omp_go(nth, nn)) {
        // max is order-independent (exact regardless of accumulation order) -- per-thread partial max +
        // fixed-order combine is race-free and deterministic (see omp_reduce banner above).
        mq = omp_reduce(nn, nth, 0.0, omp_max, [&](int ii)->double{ int i=ilist[ii];
          if(!(mask[i]&groupbit)) return 0.0; double qi=x[i]+q0[type[i]]; return fabs(qi); });
      } else
#endif
      { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit){ double qi=x[i]+q0[type[i]]; if(fabs(qi)>mq)mq=fabs(qi); } } }
      MPI_Allreduce(MPI_IN_PLACE, &mq, 1, MPI_DOUBLE, MPI_MAX, world);
      if (mq > minres_qcap) break;                                 // stalled AND blown up -> bounded regularized solution
    }
    // dimension note: phibar/bnorm_ref = ||resid||/||b|| UNpreconditioned -- numerator and denominator
    // share one dimension (E/e), a truly relative ratio -> unit-invariant, NO ev_scale factor (unlike the
    // Jacobi-preconditioned qeq_cg criterion above). 1e-300 = IEEE underflow guard, not a physical tol.
    // (bnorm_ref == beta1 unless a seeded caller passed the full-BO reference norm -- see the banner.)
    if (phibar/bnorm_ref <= tolerance || beta <= 1.0e-300) break;   // residual small (or Lanczos breakdown)
  }
  if (it > imax && comm->me == 0)
    error->warning(FLERR, "samqeq projected MINRES did not converge ({} iters, resid/b={:.2e}) at step {}",
                   it, phibar/bnorm_ref, update->ntimestep);
  if (comm->me == 0 && (update->ntimestep == 0 || update->ntimestep % 200 == 0))  // SOLVER-DIAG (periodic)
    utils::logmesg(lmp, "samqeq SOLVER-DIAG step {}: MINRES {} iters (={} matvecs){}, resid/b={:.2e}, |b|={:.3e} |b|ref={:.3e}\n",
                   update->ntimestep, it, it, warmstart ? " [warm]" : "", phibar/bnorm_ref, beta1, cg_bnorm_refl);   
  return it;
}

/* (b) smallest eigenvalue of a symmetric tridiagonal (diag d[0..n-1], off-diag e[0..n-2]) by Sturm-sequence
   bisection: sturm(σ) = # negative LDL pivots of (T−σI) = # eigenvalues < σ. λ_min = smallest σ with ≥1.*/
static int sturm_neg_count(const double *d, const double *e, int n, double sigma)
{
  double q = d[0] - sigma; int c = (q < 0.0) ? 1 : 0;
  for (int i = 1; i < n; i++) {
    if (fabs(q) < 1.0e-300) q = (q < 0.0 ? -1.0 : 1.0)*1.0e-300;
    q = (d[i] - sigma) - e[i-1]*e[i-1]/q;
    if (q < 0.0) c++;
  }
  return c;
}
double FixQEqSam::tridiag_lambda_min(const double *d, const double *e, int n)
{
  if (n <= 0) return 0.0;
  if (n == 1) return d[0];
  double lo = d[0]-fabs(e[0]), hi = d[0]+fabs(e[0]);             // Gershgorin bounds
  for (int i = 1; i < n; i++) { double r = fabs(e[i-1]) + (i < n-1 ? fabs(e[i]) : 0.0);
    if (d[i]-r < lo) lo = d[i]-r;  if (d[i]+r > hi) hi = d[i]+r; }
  // lo/hi are eigenvalue bounds of the eta+Coulomb operator (eV/e^2 family); the 1e-10 factor is a
  // relative tolerance (dimensionless, untouched) but the additive +1.0 floor is eV/e^2-anchored -> *ev_scale.
  for (int it = 0; it < 200 && (hi-lo) > 1.0e-10*(fabs(lo)+fabs(hi)+1.0*ev_scale); it++) {
    double mid = 0.5*(lo+hi);
    if (sturm_neg_count(d, e, n, mid) >= 1) hi = mid; else lo = mid;
  }
  return 0.5*(lo+hi);
}

/* |last component| of the unit eigenvector of the symmetric tridiagonal T (diag d[0..n-1],
   off-diag e[0..n-2]) for its eigenvalue theta, by two inverse-iteration sweeps (Thomas LU of T - sigma*I with a
   signed pivot guard; sigma = theta nudged by 1e-12*scale so the LU is never exactly singular). For the lowest Ritz
   pair (theta, y = V s) of an m-step Lanczos run the residual is computable without the Lanczos vectors:
   ||A y - theta y|| = beta_m |s_m| (Paige; it holds in finite precision to O(eps ||A||) without reorthogonalization),
   and it bounds the distance from theta to SOME eigenvalue of A. That is the certificate that the Ritz value has
   stopped being a loose upper bound -- the 10-step movement alone is not: on a 3074-atom Li/Cu cell the 24-step
   value sat at +1.33 having moved 0.17 over its last 10 steps while the converged value is -1.18 (a plateau).
   Pure function of its arguments (no LAMMPS state), so it can be lifted verbatim into a standalone harness and
   checked against numpy.*/
static double tridiag_ritz_last(const double *d, const double *e, int n, double theta, double scale)
{
  if (n <= 1) return 1.0;
  const double sc = (scale > 0.0) ? scale : 1.0;
  const double tiny = 1.0e-14*sc;
  const double sigma = theta - 1.0e-12*sc;
  std::vector<double> y(n, 1.0), c(n, 0.0), z(n, 0.0);
  for (int sweep = 0; sweep < 2; sweep++) {
    double piv = d[0] - sigma; if (fabs(piv) < tiny) piv = (piv < 0.0) ? -tiny : tiny;
    c[0] = e[0]/piv; z[0] = y[0]/piv;
    for (int i = 1; i < n; i++) {
      piv = (d[i] - sigma) - e[i-1]*c[i-1]; if (fabs(piv) < tiny) piv = (piv < 0.0) ? -tiny : tiny;
      if (i < n-1) c[i] = e[i]/piv;
      z[i] = (y[i] - e[i-1]*z[i-1])/piv;
    }
    for (int i = n-2; i >= 0; i--) z[i] -= c[i]*z[i+1];
    double nrm = 0.0; for (int i = 0; i < n; i++) nrm += z[i]*z[i];
    nrm = sqrt(nrm); if (!(nrm > 0.0) || !std::isfinite(nrm)) return 1.0;   // degenerate sweep: report "not converged"
    for (int i = 0; i < n; i++) y[i] = z[i]/nrm;
  }
  return fabs(y[n-1]);
}

/* (b) Lanczos estimate of the smallest eigenvalue of the BARE projected operator Ã₀ = P(η + Coulomb) (ridge=0)
   on the per-molecule-neutral subspace -- the operator the projected CG sees. The 3-term recurrence builds a
   tridiagonal whose λ_min approximates Ã₀'s (extreme eigenvalues converge fast; no reorthogonalization needed --
   Paige). Deterministic start vector sin(0.7·tag+0.3) (tag-based, so independent of the local atom order and of
   np) ⇒ reproducible λ_min ⇒ deterministic ridge & charges. Reuses the CG scratch (q_p/q_d/q_q) -- called before
   the CG solve. One matvec (incl. reciprocal) per step.
   The m-step Ritz value is an UPPER bound (a Rayleigh quotient on the Krylov
   space). m = 16 read +0.66..0.78 on a Li-metal cell whose bare operator has a -0.58 eV/e^2 Li-contact-Cu mode, so
   `ridge eig 0.0 16` was inert on an indefinite operator; on a Li/Cu reproduction m = 24 (the default) reads
   +1.33 at 3074 atoms against a converged -1.18. The Krylov space simply had not resolved a localized mode below a
   dense metal spectrum under a wide top (Kaniel-Paige: error ~ (tan θ / T_{m-1}(1+2γ))² with γ the relative gap).
   The estimate therefore now runs at least m steps and CONTINUES until the lowest Ritz pair is converged -- residual
   bound beta_j|s_j| <= lanczos_tol AND the Ritz value moved <= lanczos_tol over the last 10 steps -- capped at
   lanczos_mmax (warned when hit: still an upper bound). `conv off` is the exact-m behaviour, bitwise. When the legacy
   m-step value was already converged by this test the new estimate is the SAME m-row tridiagonal (bitwise).
   The Lanczos coefficients are MPI/thread reductions, so at np > 1 they differ from np 1 at the rounding
   level; an UNCONVERGED recurrence amplifies that (64 steps on the relocate deck: 1e-8 e), a converged one does not
   (200 steps: 9e-12 e). With the convergence test the np/order dependence of λ_min is bounded by lanczos_tol (the
   stop step can differ by one at the margin; the value cannot move more than tol across that step).*/
double FixQEqSam::estimate_lambda_min(int m)
{
  int *mask = atom->mask; tagint *tag = atom->tag;
  double *vprev = q_p, *vcur = q_d, *w = q_q;
  double save_ridge = ridge_cur; ridge_cur = 0.0;                // λ_min of the BARE operator (matvec adds ridge_cur)
  if (m < 4) m = 4; if (m > LANCZOS_HARD_CAP) m = LANCZOS_HARD_CAP;
  const bool conv = (lanczos_conv != 0);
  int mmax = conv ? lanczos_mmax : m;                            // conv off: exactly m steps
  if (mmax < m) mmax = m; if (mmax > LANCZOS_HARD_CAP) mmax = LANCZOS_HARD_CAP;
  const double tol = lanczos_tol;                                // deck units (constructor: 1e-6*ev_scale; user: native)
  lmin_steps = 0; lmin_resid = -1.0; lmin_conv = 0;
  const double t_lmin0 = platform::walltime();                   // wall seconds of this estimate (diagnostic only)
  ++lmin_ncalls;                                                 // call count (diagnostic)
  for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; vcur[i] = (mask[i]&groupbit) ? sin(0.7*(double)tag[i]+0.3) : 0.0; }
  project_neutral(vcur);
  double nrm = sqrt(qeq_dot(vcur, vcur));
  if (nrm < 1.0e-300) { ridge_cur = save_ridge; return 0.0; }
  double inv = 1.0/nrm;
  for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit){ vcur[i]*=inv; vprev[i]=0.0; } }
  double *ad = new double[mmax]; double *bo = new double[mmax];  // ad[j]=diag; bo[j]=off-diag after row j
  double bprev = 0.0; int mm = 0;
  double lmin = 0.0; int lmin_at = -1;                           // lmin_at = the mm at which lmin was last evaluated
  for (int j = 0; j < mmax; j++) {
    lanczos_matvec(vcur, w);                                     // w = Ã₀·vcur (projected). Through the
                                                                 // virtual hook -- the device matvec under an engaged device
                                                                 // solve (the host CSR is stale there); host = qeq_matvec
    double aj = qeq_dot(vcur, w);
    ad[j] = aj; mm = j+1;
    for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) w[i] -= aj*vcur[i] + bprev*vprev[i]; }
    project_neutral(w);                                          // keep in the subspace
    double bj = sqrt(qeq_dot(w, w));
    bo[j] = bj;
    if (bj < 1.0e-10*ev_scale) { lmin_resid = 0.0; lmin_conv = 1; break; }   // invariant subspace reached: T is exact.
                                                                 // bj = ||w|| carries the operator's eV/e^2 scale
                                                                 // (vcur is normalized) -> eV-anchored threshold *ev_scale
    if (conv && mm >= m) {
      // convergence test on the lowest Ritz pair (rank-uniform: ad/bo are Allreduced quantities, identical on
      // every rank, so every rank takes the same branch). Cost per step O(mm) for the inverse iteration plus two
      // Sturm bisections -- negligible against the matvec. The 10-step movement is >= 0 by Cauchy interlacing.
      lmin = tridiag_lambda_min(ad, bo, mm); lmin_at = mm;
      const double dl = (mm > 10) ? tridiag_lambda_min(ad, bo, mm - 10) - lmin : 1.0e300;
      double tn = 0.0;                                           // ||T||_inf: the scale for the inverse-iteration guards
      for (int i = 0; i < mm; i++) { const double r = fabs(ad[i]) + (i > 0 ? fabs(bo[i-1]) : 0.0) + fabs(bo[i]); if (r > tn) tn = r; }
      lmin_resid = bj*tridiag_ritz_last(ad, bo, mm, lmin, tn);
      if (dl <= tol && lmin_resid <= tol) lmin_conv = 1;        // break below, after the progress line
    }
    if (comm->me == 0 && !lmin_quiet && (mm % 100) == 0) {   // muted under the indefcheck
      // Progress line every 100 steps, flushed, so a CPU-starved estimate (6.9 s per
      // matvec at nice 19 on a saturated box) reads "step 300/1000, 2000 s" instead of silence. Rank 0 only, no MPI, no
      // matvec: the Ritz value is the in-loop one when the convergence test ran at this mm, else a rank-local bisection of the
      // tridiagonal (O(200 mm), <= mmax/100 times); the residual is printed only when the test computed it. Zero numerics.
      const double th = (lmin_at == mm) ? lmin : tridiag_lambda_min(ad, bo, mm);
      utils::logmesg(lmp, "samqeq: ridge eig Lanczos step {}/{} at step {}: Ritz {:.6g}, resid {}, {:.1f} s\n", mm, mmax,
                     update->ntimestep, th, (lmin_at == mm) ? fmt::format("{:.2e}", lmin_resid) : std::string("n/a"),
                     platform::walltime() - t_lmin0);
      utils::flush_buffers(lmp);
    }
    if (lmin_conv) break;                                        // converged-Ritz exit (moved out of the test)
    double ib = 1.0/bj;
    for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit){ vprev[i]=vcur[i]; vcur[i]=w[i]*ib; } }
    bprev = bj;
  }
  ridge_cur = save_ridge;
  lmin_steps = mm;
  if (lmin_at != mm) lmin = tridiag_lambda_min(ad, bo, mm);     // bo[0..mm-2] are the off-diagonals. Evaluated here on the
                                                                 // legacy path (no in-loop test: the earlier call, bitwise)
                                                                 // and when a breakdown exit followed the last in-loop test
  if (!conv) {
    // A Ritz value is a Rayleigh quotient on the Krylov space, so
    // it is an UPPER bound on lambda_min -- an unconverged m can only MISS a negative mode (m=15 read +2.17 eV on an
    // interface cell whose m>=60 value is -0.31). The convergence readout is free: the (mm-10)-step Ritz value from
    // the same tridiagonal. Logged for the first estimate; one warning if a later estimate is still moving.
    // Diagnostic only -- lmin itself is unchanged. (`conv off` keeps this earlier readout verbatim.)
    if (mm >= 14 && comm->me == 0 && lmin_logged < 2 && !lmin_quiet) {   // muted under the indefcheck
      const double dl = tridiag_lambda_min(ad, bo, mm - 10) - lmin;   // >= 0 (Cauchy interlacing on the tridiagonal)
      const bool moving = dl > 0.05*ev_scale;
      if (!lmin_logged)
        utils::logmesg(lmp, "samqeq: ridge eig lambda_min {:.4f} after {} Lanczos steps (it moved {:.4f} over the last 10"
                            " steps{}); engage target floor+delta = {:.4f}; estimate {:.2f} s wall\n", lmin, mm, dl,
                       moving ? " -- NOT converged: an upper bound that may hide a negative mode; raise m or set delta" : "",
                       lam_floor + ridge_delta, platform::walltime() - t_lmin0);   // wall appended
      else if (moving)
        error->warning(FLERR, "samqeq: ridge eig lambda_min {:.4f} still moved {:.4f} over the last 10 of {} Lanczos "
                              "steps at step {} -- the estimate is an UPPER bound and may hide a negative mode; raise m "
                              "(`fix_modify {} ridge eig <floor> <m>`, m >= 60 for interface cells). Warned once.",
                       lmin, dl, mm, update->ntimestep, id);
      lmin_logged = (lmin_logged == 0) ? 1 : (moving ? 2 : 1);
    }
  } else if (comm->me == 0 && !lmin_quiet) {   // the indefcheck reports its own estimate
    // readout: the first estimate of the run is logged with its certificate; an estimate that hit mmax
    // unconverged is a WARNING (budgeted: first 5, then every 100th -- never silent, policy).
    const double dl = (mm > 10) ? tridiag_lambda_min(ad, bo, mm - 10) - lmin : -1.0;
    if (!lmin_logged) {
      utils::logmesg(lmp, "samqeq: ridge eig lambda_min {:.10g} after {} Lanczos steps (min {}, max {}): {} -- Ritz "
                          "residual {:.2e}, moved {:.2e} over the last 10 steps, tol {:.1e}; engage target floor+delta "
                          "= {:.4f}; estimate {:.2f} s wall\n", lmin, mm, m, mmax,   // 10 digits: a parallel test parses this
                     lmin_conv ? "CONVERGED" : "NOT CONVERGED at mmax (an upper bound that may hide a negative mode; "
                                               "raise mmax or tol, or set delta)",
                     lmin_resid, dl, tol, lam_floor + ridge_delta, platform::walltime() - t_lmin0);   // wall appended
      lmin_logged = 1;
    }
    if (!lmin_conv && warn_budget(nwarn_lmin))
      error->warning(FLERR, "samqeq: ridge eig lambda_min {:.4f} NOT CONVERGED after {} Lanczos steps at step {} (Ritz "
                            "residual {:.2e}, moved {:.2e} over the last 10 steps, tol {:.1e}) -- the estimate is an "
                            "UPPER bound and may hide a negative mode; raise mmax (`fix_modify {} ridge eig <floor> <m> "
                            "<every> <delta> mmax <n>`) or set delta [{} so far]",
                     lmin, mm, update->ntimestep, lmin_resid, dl, tol, id, nwarn_lmin);
  }
  delete[] ad; delete[] bo;
  return lmin;
}


/* the `ridge eig` preset, shared by the BO solve and the ASPC corrector: ridge = max(rbase, floor + delta - lmin).*/
double FixQEqSam::eig_shift_preset(double lmin, double rbase)
{
  const double lam_target = lam_floor + ridge_delta;   // == lam_floor bitwise when delta = 0
  return (lam_target - lmin > rbase) ? lam_target - lmin : rbase;
}

// The environment-row diagonal rule of
// compute_local_levels (the `dd` of fix_qeq_sam_levels.cpp, env rows only), factored out so the per-molecule
// reservoir table below and the cluster block sum the SAME quantity. When a molecule is wholly inside the cluster
// the local subtraction then cancels the table exactly, which is what makes `n_out == 0` fall back to today's hard
// projection bit-for-bit.
double FixQEqSam::etaloc_env_diag(int j) const
{
  // the base is eta0 (gas, default), or the solve's D = eta[t] on gself types under `etaloc envself solve`
  double dd = etaloc_env_base(atom->type[j]);
  if (etaloc_envdiag == 1) dd = eta_scr_lag[j];
  else if (etaloc_envdiag == 2) {
    double e2 = dd;
    (void) anh_secant_add(e2, atom->q[j], atom->type[j], atom->mask[j] & quartic_groupbit, 1.0);
    dd = e2;
  }
  return dd;
}

// per RAW molecule id, the in-group atom count and sum 1/eta_env of the whole molecule (not just its cluster
// members). Collective; raw-keyed so that a ghost member of a molecule split across ranks resolves to the same
// numbers everywhere. Under `envdiag bare` the contents change only with membership, so the table is cached; under
// `envdiag scr|quartic` the diagonals move every pass and the caller refills it.
void FixQEqSam::etaloc_build_molres()
{
  tagint *mol = atom->molecule;
  int *mask = atom->mask;
  if (!mol) { etaloc_molres_valid = 0; return; }        // molecule-free deck -> the block is skipped anyway
  const int nlocal = atom->nlocal;
  tagint maxl = 0;
  for (int i = 0; i < nlocal; i++) if ((mask[i] & groupbit) && mol[i] > maxl) maxl = mol[i];
  tagint maxg = 0;
  MPI_Allreduce(&maxl, &maxg, 1, MPI_LMP_TAGINT, MPI_MAX, world);
  const int n = (int) maxg + 1;
  if (n > etaloc_molres_cap) {
    memory->destroy(etaloc_molres_n); memory->destroy(etaloc_molres_s);
    memory->create(etaloc_molres_n, n, "qeq/sam:etaloc_molres_n");
    memory->create(etaloc_molres_s, n, "qeq/sam:etaloc_molres_s");
    etaloc_molres_cap = n;
  }
  for (int k = 0; k < n; k++) { etaloc_molres_n[k] = 0; etaloc_molres_s[k] = 0.0; }
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    const tagint mi = mol[i];
    if (mi <= 0 || mi >= (tagint) n) continue;          // id 0 = the pooled bare-ion/metal fragment (no constraint)
    const double dd = etaloc_env_diag(i);
    if (dd <= 0.0) continue;                            // defensive: a non-positive diagonal contributes no compliance
    etaloc_molres_n[mi]++;
    etaloc_molres_s[mi] += 1.0/dd;
  }
  MPI_Allreduce(MPI_IN_PLACE, etaloc_molres_n, n, MPI_INT, MPI_SUM, world);
  MPI_Allreduce(MPI_IN_PLACE, etaloc_molres_s, n, MPI_DOUBLE, MPI_SUM, world);
  etaloc_molres_valid = 1;
  etaloc_molres_step = update->ntimestep;
  etaloc_molres_natoms = atom->natoms;
}

/* the ONE fragment-key accessor (see fix_qeq_sam.h at FragKey): the pin map reads fragment keys only
   through this.*/
FixQEqSam::FragKey FixQEqSam::frag_key()
{
  FragKey k; k.mol = atom->molecule;
  return k;
}

void FixQEqSam::build_molinv()
{
  int *mask = atom->mask;
  const FragKey fk = frag_key();                     // the shared accessor
  auto PM = [&](int i) -> tagint { return fk[i]; };
  const bool have_pin = (fk.mol != nullptr);

  // ★ CACHE HIT. Everything this function reduces/derives globally (the active raw-ID
  // set -> mol2c/c2mol/nmol_, the per-fragment in-group counts -> molsum/molinv, and the per-fragment offset refill)
  // is INVARIANT under atom migration: it depends only on the global multiset of
  // (raw mol id, in-group membership) plus any offset map, none of which changes between invalidation events.
  // Under the `set group metal mol 900000` metal convention the pass-1 rebuild is a ~3.6 MB zeroed
  // alloc + ~3.6 MB MPI_Allreduce EVERY solve (and every Picard iteration) — pure waste.
  // Invalidation (molinv_valid=0) sites: ctor/init() (run boundary — covers deck-level `set`/group edits
  // between runs), deallocate_storage (arrays freed), and every offset-map
  // mutation
  // direct-map sites and restart()). Atom insertion/deletion is caught by the global atom->natoms snapshot;
  // dynamic groups change membership without any hook ⇒ never cached.
  // ★ DEADLOCK SAFETY (— this REPLACES a false claim). The previous comment asserted every gate term
  // below is rank-uniform, and gated the branch on the bare local flags. It is not: reallocate_storage()
  // -> deallocate_storage() clears molinv_valid AND nulls molinv/mol2c, and its trigger is
  // `atom->nmax > nmax` — a PER-RANK condition that fires on whichever rank's atom arrays regrow at an
  // exchange event. The ranks then split at this gate: the regrown subset entered the collective rebuild
  // below (MPI_Allreduce) while the rest served the cache and marched on to the solve's own collectives —
  // mismatched collectives, permanent silent hang. Observed: np4 MD, both diagnostics hung at the
  // first reneighbor-with-growth step, two ranks in build_molinv's Allreduce and two in coulomb_field's
  // forward_comm (forced one workflow to run
  // serial). The branch decision is therefore made COLLECTIVE: each rank forms a local verdict and an
  // Allreduce(MIN) makes the branch unanimous BY CONSTRUCTION — a rank that desynchronises for ANY reason
  // (this one or a future one) costs one forced rebuild, never a split branch. min!=max additionally trips
  // a one-shot warning so a recurrence is LOUD (the failure it replaces was 14+ min of silence at 92% CPU).
  // Cost: one 2-int Allreduce per BUILD (per solve entry, not per CG/MINRES iteration), next to the
  // projector's own per-iteration allreduce — noise. Serial (np1): the reduce is an identity and the
  // decision equals the old gate's, so the bit-suite path is untouched.
  // BIT-PRESERVATION: a full rebuild would recompute byte-identical values (pass 1 is a {0,1} MAX; the
  // molsum counts are integer-valued doubles, summed exactly in FP regardless of rank distribution), so
  // serving the cache changes nothing — and, equally, a forced rebuild on a rank whose cache was still
  // valid changes nothing. Only the per-LOCAL-atom cmol cache must be refreshed every call
  // (atoms migrate/reorder on reneighbor) — a local O(nlocal) pass, no comm.
  int mvok = (molinv_valid && molinv && mol2c && !group->dynamic[igroup]
              && molinv_natoms == atom->natoms) ? 1 : 0;
  int mvmm[2] = {mvok, -mvok};                       // one call reduces both: MIN(ok) and -MAX(ok)
  MPI_Allreduce(MPI_IN_PLACE, mvmm, 2, MPI_INT, MPI_MIN, world);
  if (mvmm[0] != -mvmm[1]) {                         // verdicts DIVERGED — the deadlock condition
    if (!molinv_desync_note && comm->me == 0)
      error->warning(FLERR, "samqeq: build_molinv cache validity diverged across ranks at step {} "
                            "(per-rank atom-storage regrow; expected under migration). Recovered by a "
                            "collective rebuild — before the fix this was a permanent MPI deadlock",
                     update->ntimestep);
    molinv_desync_note = 1;                          // one-shot; set on ALL ranks (stays rank-uniform)
  }
  if (mvmm[0]) {
    if (have_pin) {
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
        tagint mr = PM(i);
        int c = (mr >= 0 && mr < (tagint)maxmol_) ? mol2c[mr] : -1;
        if (c < 0)   // invariant violated (an in-group mol id outside the cached active set): abort loudly
                     // (LAMMPS error->one convention) rather than solve with a corrupted projector.
          error->one(FLERR, "samqeq: cached molecule map is stale (raw mol id {} not in the cached active "
                     "set) at step {}", (long)mr, update->ntimestep);
        cmol[i] = c; }
    } else {
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) cmol[i] = 0; }   // one global fragment
    }
    return;
  }

  tagint maxmol_l = 0;
  if (have_pin) for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if((mask[i]&groupbit) && PM(i)>maxmol_l) maxmol_l=PM(i); }
  tagint maxmol; MPI_Allreduce(&maxmol_l, &maxmol, 1, MPI_LMP_TAGINT, MPI_MAX, world);
  int nraw = (int)maxmol + 1;                        // raw ID space (0..maxmol); molecule-free (mol==nullptr) ⇒ nraw=1

  // pass 1 (replaces the OLD nmol_-length molsum count-reduce with an equivalent-cost single allreduce, still
  // ONE per BUILD i.e. per solve — never per CG/MINRES iteration): mark which raw IDs have ≥1 in-group atom
  // on ANY rank. int reduce buffer is still 2x smaller than the double molsum it replaces here (and MPI_INT
  // is portable under the Kokkos/nvcc host-compile path, where MPI_SIGNED_CHAR is not always declared).
  if (nraw != maxmol_) { memory->destroy(mol2c); memory->create(mol2c, nraw, "samqeq:mol2c"); maxmol_ = nraw; }
  // persistent pass-1 scratch, grown monotonically (was `new int[nraw]` — a 3.6 MB heap-churn per
  // solve under the mol-900000 convention even before the caching above).
  if (nraw > molinv_active_cap) {
    memory->destroy(molinv_active);
    memory->create(molinv_active, nraw, "samqeq:molinv_active");
    molinv_active_cap = nraw;
  }
  int *active = molinv_active;
  memset(active, 0, (size_t)nraw*sizeof(int));
  if (have_pin) { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) active[PM(i)] = 1; } }
  else     { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit){ active[0] = 1; break; } } }
  MPI_Allreduce(MPI_IN_PLACE, active, nraw, MPI_INT, MPI_MAX, world);

  // deterministic ascending-raw-ID compaction (see the function banner above for the determinism + byte-id
  // argument): mol2c[raw] = compact index, or -1 for a raw ID with no current in-group atom anywhere.
  int nactive = 0;
  for (int m = 0; m < nraw; m++) mol2c[m] = active[m] ? nactive++ : -1;
  if (nactive < 1) nactive = 1;                      // floor (mirrors the old maxmol+1 ≥ 1 invariant)

  if (nactive != nmol_) { memory->destroy(molinv); memory->destroy(molsum);
    memory->destroy(c2mol);
    // molsum carries PN_TAIL_MAX extra slots so project_neutral can append a fused-reduction tail
    // (the dot partial) to the same Allreduce message; slots [0,nmol_) semantics unchanged.
    memory->create(molinv, nactive, "samqeq:molinv"); memory->create(molsum, nactive+PN_TAIL_MAX, "samqeq:molsum");
    memory->create(c2mol, nactive, "samqeq:c2mol");
    nmol_ = nactive; }
  for (int c = 0; c < nmol_; c++) c2mol[c] = 0;        // defensive default; only ever read for a c that DOES
                                                       // come from an active raw id via the fill below
  for (int m = 0; m < nraw; m++) if (mol2c[m] >= 0) c2mol[mol2c[m]] = m;

  // per-LOCAL-atom compact index cache (nmax array; project_neutral/qeq_solve only ever read
  // cmol[i] for i in ilist — local owned atoms — so ghosts are neither filled nor read).
  for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) cmol[i] = have_pin ? mol2c[PM(i)] : 0; }

  for (int m=0;m<nmol_;m++) molsum[m]=0.0;
  for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) molsum[cmol[i]] += 1.0; }
  MPI_Allreduce(MPI_IN_PLACE, molsum, nmol_, MPI_DOUBLE, MPI_SUM, world);
  for (int m=0;m<nmol_;m++) molinv[m] = (molsum[m]>0.0) ? 1.0/molsum[m] : 0.0;
  molinv_valid = 1; molinv_natoms = atom->natoms;    // cache is now current (see the cache-hit banner above)
}

/* ionfield: fixed_field[i] (i in the solve group) = shielded Coulomb field from the FIXED non-group (ion)
   charges, in the SAME split the matvec uses for in-group pairs (net = J_shield): real-space (FULL list,
   group->non-group pairs, J_shield(γ) − erf(αr)/r) + reciprocal (compute_vector with invert_source=true =
   potential at the group atoms from the non-group charges). Sources fixed ⇒ computed once per step → RHS.*/
void FixQEqSam::add_fixed_charge_field()
{
  double **x = atom->x; double *q = atom->q; int *type = atom->type, *mask = atom->mask;
  tagint *mol = atom->molecule;   // mol: lr_ewald=1 intra test (NULL without molecule IDs)
  double a = lr_alpha, pref = force->qqrd2e;
  // ★ `realonly` = the real-space-only,
  // tapered branch. It was keyed on lr_nrecip alone; the GAS route (lr_ewald 0, lr_alpha <= 0, no kspace) needs the same
  // branch -- its H is the tapered shielded kernel (calc_Hval), there is no reciprocal, `a` is 0 and eksp is null. For
  // every route that reached this function before the gas route was added, realonly == lr_nrecip (lr_ewald != 0, or DSF with lr_alpha
  // > 0), and every expression below is unchanged => byte-identical there. DSF without lr_nrecip is NOT realonly.
  const bool realonly = lr_nrecip || (lr_ewald == 0 && lr_alpha <= 0.0);
  for (int i = 0; i < atom->nmax; i++) fixed_field[i] = 0.0;

  // SKIP the pass when there is no SOURCE anywhere -- no atom OUTSIDE the solve
  // group with a nonzero charge among this rank's locals or ghosts, on any rank. `ionfield` is on by default
  // `ionfield` is on by default, so every deck whose group covers all charged atoms paid a full-list sweep plus a full HOST
  // compute_vector per solve for a field that is identically zero: 55 % of host samples and 2.2x the loop on
  // the A100 (99k-atom cell, nsys). On CPU it is only ~2 % of the loop (callgrind): with no
  // source the sweep is one mask test per neighbour -- the A100 cost is that sweep on ONE host thread over the
  // whole system while everything else runs on device, plus a host<->device compute_vector round trip per solve.
  // Skipping is BIT-IDENTICAL by construction: with every source charge zero the real-space sum adds only
  // (finite)*0.0 and make_rho deposits an all-zero density (FFT -> greensfn -> FFT -> stencil of exact zeros), so
  // the full pass leaves fixed_field at the +0.0 written above. Locals AND
  // ghosts are scanned because ghosts are what the full-list sweep reads: a ghost recharged since the last border
  // comm errs on the side of running the pass. One MPI_MAX Allreduce per call; every call site is collective
  // (pre_force / init_matvec / XL), so every rank takes the same branch. NOT cached on purpose: fix deposit/evaporate, `set`, fix
  // adapt and atom creation would all have to invalidate it, and the key costs the same O(nall) scan.
  // Golden `ionfield_cl_water` keeps the source branch under test.
  {
    const int nall = atom->nlocal + atom->nghost;
    int src_local = 0;
    for (int j = 0; j < nall; j++)
      if (!(mask[j] & groupbit) && q[j] != 0.0) { src_local = 1; break; }
    int src_any = 0;
    MPI_Allreduce(&src_local, &src_any, 1, MPI_INT, MPI_MAX, world);
    if (!src_any) return;                                    // field == +0.0 exactly; nothing to add
  }

  // real-space: each core's non-group (shell) neighbors via the FULL list (so a core sees ALL of them)
  NeighList *fl = list_full ? list_full : list;
  int inum = fl->inum; int *ilst = fl->ilist; int *nnb = fl->numneigh; int **fnb = fl->firstneigh;
  for (int ii = 0; ii < inum; ii++) {
    int i = ilst[ii];
    if (!(mask[i] & groupbit)) continue;                       // field only ON cores
    int *jl = fnb[i]; int jn = nnb[i]; double fi = 0.0;
    for (int jj = 0; jj < jn; jj++) {
      int j = jl[jj] & NEIGHMASK;
      if (mask[j] & groupbit) continue;                        // only FIXED non-group (shell) charges as sources
      double dx=x[j][0]-x[i][0], dy=x[j][1]-x[i][1], dz=x[j][2]-x[i][2];
      double rsq = dx*dx+dy*dy+dz*dz;
      if (rsq > swb*swb || rsq < 1e-10) continue;
      double r = sqrt(rsq);
      if (lr_ewald == 1 && !realonly && !(mol && mol[i] != 0 && mol[i] == mol[j])) {
        // lr_ewald=1 shields INTRA-molecular pairs only -- compute_H's inter branch
        // is bare 1/r, and the channel-5 scope check makes the pair (no `all`) bare there too. This pass used to
        // shield EVERY source, so a fixed ion in another molecule acted on the solve through J_shield and on pe/forces
        // through 1/r (mu != dpe/dQ wherever J_shield != 1/r, i.e. inside the shielding range). Same test as compute_H.
        fi += (erfc(a*r)/r) * q[j];                            // Ewald real-space of bare 1/r (net with the reciprocal)
      } else {
        double shielded = shielded_coulomb(type[i], type[j], r);  // cbrt J_shield or PQEq Gaussian (consistent w/ compute_H)
        if (realonly) fi += shielded * taper_poly(r) * q[j];   // taper-cutoff / gas: full tapered shielded field, no reciprocal
        else fi += (shielded - (1.0 - erfc(a*r))/r) * q[j];    // Ewald real-space (net with the reciprocal = shielded)
      }
    }
    fixed_field[i] += pref * fi;
  }

  if (realonly) return;                                        // taper-cutoff / gas: field is real-space only, no reciprocal
  // the reciprocal needs the pppm/samqeq object. A DSF deck (lr_ewald 0, lr_alpha > 0, no kspace) reaching
  // this line would dereference a null eksp (segfault); no caller reaches it today (init_matvec's fld_ok excludes DSF),
  // so this is a collective guard that turns any future path into an error.
  if (!eksp)
    error->all(FLERR, "samqeq: the fixed-charge (ionfield) field needs a reciprocal on this route "
                      "(lr_ewald {}, lr_alpha {:.4g}) but no kspace_style pppm/samqeq is attached; the DSF route has no "
                      "fixed-charge field. Use the gas route (param header lr_alpha 0, lr_ewald 0) or lr_ewald 2 with "
                      "pppm/samqeq", lr_ewald, lr_alpha);
  // reciprocal: potential at the cores from the NON-core (shell) charges (invert_source flips the source group)
  for (int i = 0; i < atom->nlocal; i++) prec[i] = 0.0;        // compute_vector writes/reads locals only
  eksp->compute_vector(prec, groupbit, groupbit, true);        // sensors=cores, sources=non-cores (shells)
  for (int ii = 0; ii < nn; ii++) { int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
    fixed_field[i] += pref * prec[i]; }
}

/* the MINRES solve path: bare projected operator (no ridge), symmetric-INDEFINITE-safe. Primary solver when
   `solver minres`, AND the auto-fallback when CG diverges. Assumes build_molinv() and the fragment offsets are already set.*/
/* FREEZE-AND-RIDE-THROUGH: when a solve over-polarizes past lr_qfreeze even after the adaptive ridge / MINRES,
   committing it injects energy into the dynamics (a 300 K temperature spike was observed). Return true (and leave
   atom->q at the PREVIOUS step's values — the caller then skips its commit AND its ASPC-history advance) so the
   frozen-charge dynamics rides through the transient near-singular config. A genuinely stuck config (frozen for
   freeze_max consecutive steps) is a hard error. lr_qfreeze<=0 disables (byte-identical).*/
bool FixQEqSam::freeze_overpolarized(double maxq)
{
  if (lr_qfreeze <= 0.0 || maxq <= lr_qfreeze) { freeze_nconsec = 0; return false; }
  freeze_nconsec++;
  freeze_hit = 1;   // Wall fix: quartic_scf reads this (a store only; nothing else changes)
  freeze_lastq = maxq;   // the tripping max|q-q0|, reported by quartic_scf (f_ID Picard dq) on a frozen SCF
  if (comm->me == 0 && (freeze_nconsec <= 3 || (freeze_nconsec % 100) == 0))
    error->warning(FLERR, "samqeq: over-polarized solve (max|q-q0|={:.3g} > qfreeze={:.3g}) at step {} -> FREEZING "
                   "charges at the previous step ({} consecutive); this solve is NOT converged", maxq, lr_qfreeze,
                   update->ntimestep,
                   (long)freeze_nconsec);
  if (freeze_max > 0 && freeze_nconsec > freeze_max)
    error->all(FLERR, "samqeq: charges frozen {} consecutive steps (config stuck near-singular) at step {} -- "
               "raise the `freeze` cap, reduce the timestep, or fix the model", (long)freeze_nconsec,
               update->ntimestep);
  comm_v = atom->q; pack_flag = 6; comm->forward_comm(this);   // refresh ghosts with the (unchanged) charges
  return true;
}

void FixQEqSam::qeq_solve_minres()
{
  int *type = atom->type, *mask = atom->mask; double *qa = atom->q;
  int nth = comm->nthreads;
  ridge_cur = lr_ridge; ridge_local = false;         // bare operator (MINRES handles the negative mode itself)
  // a SEEDED MINRES must solve the DELTA system. qeq_minres never forms
  // b − Ã·x0 (it initializes r = b and ACCUMULATES corrections onto the passed x), so the historical
  // `warmstart` seed here silently produced x0 + Ã⁻¹b (seed + FULL solution) — the opt-in warmstart+minres
  // combo was latently broken and can never have been used in anger. Correct seeded form: shift the RHS to
  // qb ← qb − Ã·x0 and let qeq_minres accumulate δ = Ã⁻¹(b − Ã·x0) onto x0, stopping at the SAME absolute
  // residual bound as the cold solve (phibar ≤ tol·||b_full||, via bref). want_seed = the `warmstart` opt-in.
  // pass 0 = seeded; pass 1 = COLD canonical full-BO (the only pass when !want_seed => byte-identical, and
  // the FALLBACK if the seeded pass fails to converge — the answer is never approximate).
  const int want_seed = warmstart;
  for (int pass = (want_seed ? 0 : 1); pass < 2; pass++) {
    const int seed0 = (pass == 0);
    // RHS/Hdia_inv/qs fill is elementwise (each ii writes only its own index i) -- embarrassingly parallel.
#if defined(_OPENMP)
    if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
        Hdia_inv[i] = 1.0/((etaloc_diag_of(i)) + ridge_cur);
        qb[i] = -(chi_b(i) + (ionfield_flag ? fixed_field[i] : 0.0) + q0field[i]);
        if (efield) qb[i] -= chi_field[i];
        if (anh_newton_now || anh_q0shift) qb[i] += anh_rhs[i];   // Newton shift on the MINRES path too
        qs[i] = seed0 ? (qa[i] - q0[type[i]]) : 0.0; }
    } else
#endif
    { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
      Hdia_inv[i] = 1.0/((etaloc_diag_of(i)) + ridge_cur);    // (unused by MINRES; kept consistent)
      qb[i] = -(chi_b(i) + (ionfield_flag ? fixed_field[i] : 0.0) + q0field[i]);   // + q0 reference-charge field (conservation)
      if (efield) qb[i] -= chi_field[i];                                        // external-field coupling (fix efield)
      if (anh_newton_now || anh_q0shift) qb[i] += anh_rhs[i];                                 // Newton shift (MINRES + |q| fallback)
      qs[i] = seed0 ? (qa[i] - q0[type[i]]) : 0.0; } }   // warm-start from the previous charges
    if (seed0) project_neutral(qs);                                  // keep the seed in the neutral subspace
    project_neutral(qb);
    double bref = -1.0;
    if (anh_newton_now || anh_q0shift) cg_set_bnorm_ref(qb, anh_newton_now || (q0shift_bnorm_ref && anh_q0shift));   // (MINRES path; consumed below); opt-in
    if (seed0) {
      bref = sqrt(qeq_dot(qb, qb));      // FULL-BO RHS norm -> same absolute stopping bound as the cold solve
      qeq_matvec(qs, m_t);               // delta shift: qb ← b − Ã·x0 (qeq_minres accumulates δ onto x0 = qs)
#if defined(_OPENMP)
      if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) qb[i] -= m_t[i]; }
      } else
#endif
      { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) qb[i] -= m_t[i]; } }
    }
    if (cg_bref_use && cg_bnorm_ref > 0.0) bref = cg_bnorm_ref;        // Newton-only shift-free reference
    cg_bnorm_refl = cg_bnorm_ref; cg_bnorm_ref = 0.0; cg_bref_use = 0;   // consumed (the MINRES DIAG prints refl)
    matvecs = qeq_minres(qb, qs, bref);
    if (!(seed0 && matvecs > imax)) break;   // converged (or the cold pass) -> done
    if (comm->me == 0)                       // seeded pass failed -> FULL-BO cold fallback (never approximate)
      error->warning(FLERR, "samqeq: seeded (DeltaSCF) MINRES did not converge at step {} -> cold full-BO re-solve",
                     update->ntimestep);
  }
  if (lr_qfreeze > 0.0) {                                             // FREEZE guard (skip if disabled => byte-id)
    double mq = 0.0;
#if defined(_OPENMP)
    if (omp_go(nth, nn)) {
      mq = omp_reduce(nn, nth, 0.0, omp_max, [&](int ii)->double{ int i=ilist[ii];
        if(!(mask[i]&groupbit)) return 0.0; double qi = qs[i];
        return std::isfinite(qi) ? fabs(qi) : 1.0e30; });             // DEVIATION from q0; non-finite -> sentinel
    } else
#endif
    { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
      double qi = qs[i];                               // DEVIATION from q0 (formal-charge ions
      if (!std::isfinite(qi)) { mq = 1.0e30; break; } if (fabs(qi) > mq) mq = fabs(qi); } }   // must not trip on |q|)
    MPI_Allreduce(MPI_IN_PLACE, &mq, 1, MPI_DOUBLE, MPI_MAX, world);
    if (freeze_overpolarized(mq)) return;                            // over-polarized -> keep previous charges
  }
#if defined(_OPENMP)
  if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) qa[i] = qs[i] + q0[type[i]]; }
  } else
#endif
  { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) qa[i] = qs[i] + q0[type[i]]; } }
  comm_v = qa; pack_flag = 6; comm->forward_comm(this);
}

/* plain-QEq solve in the per-molecule-neutral subspace: build molinv (per-mol 1/count), RHS b=P(−χ),
   projected CG -> qs (already per-molecule neutral), atom->q = qs + q0.*/
void FixQEqSam::qeq_solve()
{

  int *type = atom->type, *mask = atom->mask; double *qa = atom->q;
  int nth = comm->nthreads;
  { const double t0 = (th_on == 1) ? platform::walltime() : 0.0;
    build_molinv();
    build_mol_blocks();   // molecular block-Jacobi factors (no-op unless `precond mol`)
    if (th_on == 1) th_molinv += platform::walltime() - t0; }
  if (!indef_done) indef_check();   // once per run (indefcheck on, the default); touches no solve state
  // every fill/zero loop in this function is elementwise (disjoint per-i writes) -- embarrassingly
  // parallel, no race, no reduction -- unless noted otherwise (the mq/any_over reductions below are called out).

  // q0 reference-charge Coulomb field (energy-conservation): the physical forces use qa = qs+q0, so the RHS
  // must carry [J·q0] (the field from the fixed q0 reference charges). Compute it ONCE per solve and reuse
  // across all RHS builds (ASPC / adaptive-ridge CG / MINRES / auto-fallback). q0=0 models skip it (q0field
  // stays 0 -> byte-identical, no extra matvec). Mirrors the base ACKS2 path's `reffield` (fix_qeq_sam.cpp).
  if (has_q0ref) {
#if defined(_OPENMP)
    if (omp_go(nth, atom->nmax)) {
#pragma omp parallel for num_threads(nth) schedule(static)
      for (int i = 0; i < atom->nmax; i++) m_t[i] = 0.0;
    } else
#endif
    { for (int i = 0; i < atom->nmax; i++) m_t[i] = 0.0; }           // m_t = q0 vector (free scratch here)
#if defined(_OPENMP)
    if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) m_t[i] = q0[type[i]]; }
    } else
#endif
    { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) m_t[i] = q0[type[i]]; } }
    { const double t0 = (th_on == 1) ? platform::walltime() : 0.0;
      coulomb_field(m_t, q0field);                                 // q0field = P(J_offdiag · q0)
      if (th_on == 1) th_q0field += platform::walltime() - t0; }
    q0field_step = update->ntimestep;                              // stamp the step this array is valid for
  } else {
#if defined(_OPENMP)
    if (omp_go(nth, atom->nmax)) {
#pragma omp parallel for num_threads(nth) schedule(static)
      for (int i = 0; i < atom->nmax; i++) q0field[i] = 0.0;
    } else
#endif
    { for (int i = 0; i < atom->nmax; i++) q0field[i] = 0.0; }
  }

  // ★ ASPC — predictor-corrector on the PRODUCTION projected-CG path (the lr_ewald=2 solver). qeq_solve
  // is already q-direct (qs = neutral charge perturbation, qa = qs + offsets + q0). ASPC: build a multi-step
  // time-reversible predictor from q_hist (vs the existing 1-step warm-start), cap qeq_cg at n_corr, omega-mix.
  // Reset history on neighbor rebuild. Falls through to the full BO solve below on runaway.
  bool aspc_reject = false;   // set iff an ASPC corrector actually ran and failed the accept gate below --
                              // used to suppress the q_hist push in the BO fallback (an SCF-inconsistent sample).
  if (aspc_on) {   // re-projected after the omega-mix below
    // q_hist now MIGRATES with atoms (copy_arrays/pack_exchange in FixACKS2Sam) -> no per-reneighbor reset; the
    // warmup (aspc_have climbing to nhist via the BO finalize) happens once at the start of dynamics.
    if (aspc_nhist != aspc_korder + 2 || ngroup_fq <= 0) aspc_setup();
    if (aspc_have >= aspc_nhist) {
      // ASPC predictor is embarrassingly parallel (each ii's inner j-loop over aspc_nhist~4-6 history
      // slots touches only q_hist[i][*] and writes only qs[i] -- no cross-atom dependency).
#if defined(_OPENMP)
      if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
          double acc=0.0; for (int j=0;j<aspc_nhist;j++) acc += aspc_B[j]*q_hist[i][j];
          qs[i]=acc; }
      } else
#endif
      { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
        double acc=0.0; for (int j=0;j<aspc_nhist;j++) acc += aspc_B[j]*q_hist[i][j];
        qs[i]=acc; } }                                  // ASPC predictor (per-molecule-neutral perturbation)
      const bool aspc_newton = lr_quartic && quartic_prox > 0.0 && quartic_newton;   // the bundle's light path
      if (lr_quartic) {   // ASPC-quartic: set the charge-dependent eta_eff AT the predictor (≈ q*) so this ONE
        // snapshot atom->q (qsave = free CG-path scratch here) before overwriting it with the predictor
        // charge -- apply_quartic_eta() only needs atom->q to EVALUATE eta_eff(q*); restore right after so a
        // rejected corrector's BO fallback below warm-starts from the real previous-step charges (not the
        // predictor), and freeze_overpolarized (if it fires) freezes the real previous charges too.
#if defined(_OPENMP)
        if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
          for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) { qsave[i]=qa[i]; qa[i]=qs[i]+q0[type[i]]; } }
        } else
#endif
        { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) { qsave[i]=qa[i]; qa[i]=qs[i]+q0[type[i]]; } } }
        // Wall fix (fix_qeq_sam.h at quartic_prox): under the bundle the corrector linearises in the NEWTON
        // form at the predictor -- tangent (+P) diagonal and the shift D x* - E'(q*) in anh_rhs -- instead of the secant.
        // anh_newton_now stays set through the RHS fill below and is cleared there; prox_cur is cleared right here.
        if (aspc_newton) { anh_newton_now = 1; prox_cur = quartic_prox; }
        apply_quartic_eta();                          // capped-CG corrector then refines q* at eta_eff(predictor)
        prox_cur = 0.0;
#if defined(_OPENMP)
        if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
          for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) qa[i]=qsave[i]; }
        } else
#endif
        { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) qa[i]=qsave[i]; } }   // restore pre-predictor q
      }
      // ★ the corrector must solve the SAME (ridged) operator the accepted BO path
      // solves. The BO path below presets ridge_cur from the Lanczos λ_min when ridge_mode==2 (`ridge eig`);
      // the corrector used to hardwire ridge_cur=lr_ridge, so on a near-critical operator (λ_min far below
      // lam_floor) a capped ~2-iter CG could never reach aspc_rtol -> permanent reject -> ASPC dead
      // (~29 matvecs/step instead of ~2-8). Same policy incl. the ridge_every cache; a refresh here also
      // serves the BO fallback on a reject (lmin_step==ntimestep -> it reuses lmin_cache, no double Lanczos).
      // Placed BEFORE the Hdia_inv/matvec fills so preconditioner, RHS shift and corrector CG all see
      // one consistent ridge (the matvec used to run at the PREVIOUS solve's leftover ridge_cur).
      // Byte-identical when ridge_mode!=2 (ridge_cur = lr_ridge, exactly the old hardwire) or aspc off.
      ridge_cur = lr_ridge; ridge_local = false;
      if (ridge_mode == 2) {
        if ((ridge_every <= 1 || lmin_step < 0 || (update->ntimestep - lmin_step) >= ridge_every)) {
          lmin_cache = estimate_lambda_min(nlanczos);
          lmin_step = update->ntimestep;
        }
        ridge_cur = eig_shift_preset(lmin_cache, ridge_cur);   // λ_min(A+ridge) ≥ floor if err ≤ δ
      }
#if defined(_OPENMP)
      if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
          Hdia_inv[i]=1.0/((etaloc_diag_of(i))+ridge_cur);   // match the ridged operator
          qb[i]=-(chi_b(i)+(ionfield_flag?fixed_field[i]:0.0)+q0field[i]);
          if (anh_q0shift || anh_newton_now) qb[i] += anh_rhs[i]; }   // Picard q0 shift at the predictor's eta_eff; or the Newton shift
      } else
#endif
      { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
        Hdia_inv[i]=1.0/((etaloc_diag_of(i))+ridge_cur);     // match the ridged operator
        qb[i]=-(chi_b(i)+(ionfield_flag?fixed_field[i]:0.0)+q0field[i]);     // + q0 reference-charge field (conservation)
        if (anh_q0shift || anh_newton_now) qb[i] += anh_rhs[i]; } }   // Picard q0 shift (apply_quartic_eta at the predictor filled it); or the Newton shift
      anh_newton_now = 0;   // the light path's Newton form ends with its RHS; quartic_scf arms its own
      if (efield) {
#if defined(_OPENMP)
        if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
          for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) qb[i] -= chi_field[i]; }
        } else
#endif
        { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) qb[i] -= chi_field[i]; } }   
      }
      project_neutral(qs); project_neutral(qb);
                                // manifold (the m_t predictor saved below then inherits it via qs; no-op if neutral)
      // (ridge_cur/ridge_local are set ABOVE, before the Hdia_inv/matvec fills)
#if defined(_OPENMP)
      if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) m_t[i]=qs[i]; }
      } else
#endif
      { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) m_t[i]=qs[i]; } }   // save predictor (m_t = free CG-path scratch)
      int imax_save=imax; imax=aspc_ncorr; aspc_corr_call = true; int it;   // the capped corrector never warns
      if (aspc_newton || anh_q0shift) cg_set_bnorm_ref(qb, (aspc_newton || (q0shift_bnorm_ref && anh_q0shift)) ? 1 : 0);   // the corrector's accept gate; opt-in
                                                                                    // (rresid) is referenced shift-free under Newton
      { const double t0 = (th_on == 1) ? platform::walltime() : 0.0; it=qeq_cg(qb, qs); imax=imax_save; if (th_on == 1) th_cg += platform::walltime() - t0; }            // capped corrector
      aspc_corr_call = false;
      double rresid=cg_relresid;   // corrector solve quality (globally reduced in qeq_cg) -> accept gate below
      double w=aspc_omega, mq=0.0;
#if defined(_OPENMP)
      if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) qs[i]=w*qs[i]+(1.0-w)*m_t[i]; }
      } else
#endif
      { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) qs[i]=w*qs[i]+(1.0-w)*m_t[i]; } }  // omega-damped mix
      // (fix_qeq_sam.h at quartic_prox): wall-row consistency of the COMMITTED charge against the predictor's
      // linearisation, D_i = [E'(q_c) - E'(q*)] - (T* + P)(x_c - x*), with E' = dE_anh/dq (anh_force_add gives -E'), T* the
      // tangent at the predictor and x = q - q0 (x_c - x* = qs - m_t; fragment offsets cancel). Exact for the on-site model, local,
      // one Allreduce (rank-uniform). A good step gives ~0; the damped step from a predictor INSIDE the wall lands in the
      // stiff wall with D ~ 2e4 eV/e and a ZERO linear residual, which the relative gate below
      // cannot see. max|D| > dmax (quartic_prox_dmax, eV/e) => reject (wall-row check). aspc_newton == 0 => dwall stays 0, wall_ok.
      double dwall = 0.0;
      if (aspc_newton) {
        for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit) || !(mask[i]&quartic_groupbit)) continue;
          const int t = type[i]; const double g = quartic_gate[i];
          const double qc = qs[i] + q0[t], qp = m_t[i] + q0[t];
          double fc = 0.0, fp = 0.0, tp = 0.0;
          anh_force_add(fc, qc, t, true, g); anh_force_add(fp, qp, t, true, g);   // f = -E'
          anh_tangent_add(tp, qp, t, true, g);
          const double d = fabs((fp - fc) - (tp + quartic_prox)*(qs[i] - m_t[i]));   // [E'(q_c) - E'(q*)] - (T* + P)(x_c - x*)
          if (d > dwall) dwall = d; }
        MPI_Allreduce(MPI_IN_PLACE, &dwall, 1, MPI_DOUBLE, MPI_MAX, world);
      }
      const bool wall_ok = !(aspc_newton && dwall > quartic_prox_dmax*ev_scale);
      // on SOLVER-DIAG steps also measure the residual of the COMMITTED (omega-mixed,
      // projected) charge. The corrector's own resid/b is taken BEFORE the mix, and the mix keeps (1-omega) of the
      // predictor error whatever n_corr is -- so resid/b alone overstates the accuracy. Same preconditioned,
      // projected norm as qeq_cg; one extra matvec per 200 steps. Rank-uniform condition (qeq_matvec communicates).
      if (update->ntimestep == 0 || update->ntimestep % 200 == 0) {
        lanczos_matvec(qs, q_q);   // the engaged solver's operator (device under devsolve); host = qeq_matvec
        for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) q_r[i]=qb[i]-q_q[i]; }
        apply_precond(q_r, q_d);
        project_neutral(q_d);
        const double cres = sqrt(fabs(qeq_dot(q_r, q_d)))/cg_bnorm;
        if (comm->me == 0)
          utils::logmesg(lmp, "samqeq ASPC-DIAG step {}: resid/b corrector={:.2e} committed={:.2e} (omega={:.4g}); "
                              "accepted steps above tolerance {}/{}; |b|={:.3e} |b|ref={:.3e} wallD={:.3g}{}\n",   // {} = aspc_diag_tail()
                         update->ntimestep, rresid, cres, w, aspc_nabove, aspc_naccept, cg_bnorm_raw, cg_bnorm_refl,
                         dwall/ev_scale, aspc_diag_tail());
      }
#if defined(_OPENMP)
      if (omp_go(nth, nn)) {
        mq = omp_reduce(nn, nth, 0.0, omp_max, [&](int ii)->double{ int i=ilist[ii];
          if(!(mask[i]&groupbit)) return 0.0; double qi=qs[i];
          return std::isfinite(qi) ? fabs(qi) : 1.0e30; });
      } else
#endif
      { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
        double qi=qs[i]; if(!std::isfinite(qi)){mq=1e30;break;} if(fabs(qi)>mq)mq=fabs(qi); } }   // |q-q0|
      MPI_Allreduce(MPI_IN_PLACE,&mq,1,MPI_DOUBLE,MPI_MAX,world);
      // ACCEPT only if the corrector is BOTH non-runaway (max|q| < the same over-polarization threshold the BO
      // freeze guard uses, lr_qfreeze if set else 4.0) AND actually converged (rel-resid < aspc_rtol). The
      // max|q| gate alone let strongly polarized metal predictions through with resid/b~2 (charges bounded but WRONG,
      // contaminating the result); the residual gate falls those through to the exact BO solve below.
      // rresid = cg_relresid = sqrt(sig)/bnorm carries e/sqrt(E) units (same criterion as qeq_cg),
      // so aspc_rtol gets the same /sqrt(ev_scale) correction (exact /1.0 in metal). The 4.0 is charge (e).
      if (mq < (lr_qfreeze > 0.0 ? lr_qfreeze : 4.0) && rresid < aspc_rtol/sqrt(ev_scale) && wall_ok) {   // accept (converged, not runaway; wall rows consistent)
        freeze_nconsec = 0;                                                                   // a good commit ends any freeze run
        aspc_naccept++;                                     // diag: cumulative accept count (SOLVER-DIAG acc/rej)
        aspc_note_accept(rresid);                           // accepted-corrector residual (acc_last/acc_max)
        if (rresid > tolerance/sqrt(ev_scale)) {            // accepted, but above the user's tolerance
          aspc_nabove++;
          if (++aspc_nabove_run >= 100 && !aspc_above_warned) {
            aspc_above_warned = 1;
            if (comm->me == 0)
              error->warning(FLERR, "samqeq ASPC: the capped corrector (n_corr={}) has been above `tolerance` on 100 "
                                    "consecutive accepted steps (last resid/b {:.2e}): the committed charge keeps "
                                    "(1-omega)={:.2f} of the predictor error whatever n_corr is, so this is a property of "
                                    "the predictor (how smoothly q(t) moves -- e.g. `etaloc diagonal on`), not of the "
                                    "corrector. If Born-Oppenheimer accuracy is required use `aspc off` (~3.5x the "
                                    "matvecs). Warned once.", aspc_ncorr, rresid, 1.0 - w);
          }
        } else aspc_nabove_run = 0;
        // commit + q_hist shift is embarrassingly parallel (each ii owns its own q_hist[i][*] row).
#if defined(_OPENMP)
        if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
          for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
            qa[i]=qs[i]+q0[type[i]];
            for (int j=aspc_nhist-1;j>0;j--) q_hist[i][j]=q_hist[i][j-1];
            q_hist[i][0]=qs[i]; }
        } else
#endif
        { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
          qa[i]=qs[i]+q0[type[i]];
          for (int j=aspc_nhist-1;j>0;j--) q_hist[i][j]=q_hist[i][j-1];
          q_hist[i][0]=qs[i]; } }                                                             // store neutral perturbation
        // the accepted corrector commits at the mode-2 preset ridge (set above), so an ENGAGED preset must leave
        // the same evidence as the main path's (nridge > 0 there <=> ridge_cur > lr_ridge + 1e-30 under mode 2, mq < QGUARD
        // here by the accept gate): the same budgeted warning text (a test regex reads
        // it unchanged; the marker trails the line) and the shared nwarn_ridge count that SOLVER-DIAG's "ridge=... (engaged
        // N solves)" field prints. Diagnostics only: nwarn_ridge feeds no solve, energy, force or restart, and every number
        // below was already final (ridge_cur, lmin_cache, mq are read, not written). The BO fallback after a REJECT needs no
        // hook: it is the main path below, which reuses lmin_cache (lmin_step == ntimestep) and warns through nridge.
        if (ridge_mode == 2 && ridge_cur > lr_ridge + 1.0e-30 && comm->me == 0 && warn_budget(nwarn_ridge))
          error->warning(FLERR, "samqeq: Lanczos lambda_min={:.4g} eV at step {} -> ridge={:.4g} eV (max|q|={:.3f}) "
                                "[{} engaged solves so far] [aspc corrector]",
                         lmin_cache/ev_scale, update->ntimestep, ridge_cur/ev_scale, mq, nwarn_ridge);
        matvecs=it; comm_v=qa; pack_flag=6; comm->forward_comm(this);
        return;
      }
      aspc_reject = true;   // runaway/non-converged corrector -> fall through to the full BO solve below
                            // (the BO solution IS pushed into q_hist there and the history depth is
                            // reset -- see the revised rationale at the q_hist push)
      aspc_nreject++;       // diag: cumulative reject count (SOLVER-DIAG acc/rej; a dead ASPC is visible)
      if (!wall_ok) {       // the wall-row check rejected this commit (alone or with the gates above)
        nprox_rejwall++;
        if (comm->me == 0 && warn_budget(nwarn_prox))
          error->warning(FLERR, "samqeq wall-Newton: light-path commit rejected at step {}: wall-row linearisation mismatch "
                                "max|D| = {:.4g} eV/e > dmax {:.4g} (resid/b {:.2e}, max|q-q0| {:.3g}) -> full Newton SCF "
                                "[{} wall-rejects so far]", update->ntimestep, dwall/ev_scale, quartic_prox_dmax, rresid, mq,
                         nprox_rejwall);
      }
      if (aspc_newton) {    // Wall fix: no single-solve fallback here.
        aspc_reject_scf = 1;    // atom->q (local rows) was restored to the previous step's charges above and the ghosts
        matvecs = it;           // were never touched; pre_force runs quartic_scf (full Newton SCF) from that state.
        return;
      }
    }
  }

  // The light-path FALLBACK lock. When an ASPC corrector was rejected
  // (aspc_reject) and the fallback solve below then FREEZES, qeq_solve returned with no push and no restart, so q_hist kept
  // the stale pre-reject samples: the next step's predictor/corrector failed the same way, its fallback froze again, and the
  // full solve (quartic: the Picard SCF) was never retried (measured: 80 consecutive rejects to the end of a 200-step run).
  // A frozen fallback now restarts the history (aspc_have = 0, as item 2 does for a frozen quartic SCF), so the next step
  // runs the warmup / full solve. Only reached with aspc_reject set, i.e. ASPC on, a rejected corrector AND a freeze, so
  // every other step is byte-identical. freeze_hit (armed here) covers the MINRES paths, whose guard is their own.
  auto fb_frozen_restart = [&]() {
    if (!aspc_reject) return;
    aspc_have = 0;
    if (comm->me == 0 && warn_budget(nwarn_aspcfbfrozen))
      utils::logmesg(lmp, "samqeq: ASPC history RESTARTED at step {}: the rejected corrector's fallback solve was frozen by "
                          "rnd, so the stale history is dropped and the next step runs the full solve "
                          "[{} so far]\n", update->ntimestep, nwarn_aspcfbfrozen);
  };
  if (use_minres) {                                   // primary MINRES path (indefinite-safe; no ridge)
    if (aspc_reject) freeze_hit = 0;                  // arm (read only by quartic_scf / the MC hooks, which
    qeq_solve_minres();                               //   arm or clear it themselves first: no number changes)
    if (aspc_reject && lr_qfreeze > 0.0 && freeze_hit) fb_frozen_restart();
    return;
  }

  // ADAPTIVE-RIDGE solve. The SPC-FQ+full-Ewald operator is near-critical: at rare configs the collective
  // polarization mode goes soft and the (converged) charge runs away. A FIXED ridge can't help (the average
  // is near-critical too, so any ridge big enough to bound the worst config over-hardens the average and
  // kills the dipole). Instead: solve at the base ridge (usually 0, preserving the dipole); only if a config
  // produces a runaway charge, re-solve THAT step with an escalating Tikhonov ridge until bounded. Good
  // configs (the vast majority) are untouched; rare bad configs are bounded instead of crashing.
  const double QGUARD = 4.0;            // |q-q0| above this = runaway (deviation metric: formal-charge
                                        // ions with q0=+2..+4 must not sit permanently above the guard)
  int it = 0; double maxq = 0.0; int nridge = 0;
  ridge_cur = lr_ridge;
  double lmin_est = 0.0;
  if (ridge_mode == 2) {                              // (b) Lanczos: preset the ridge from the smallest eigenvalue
    // λ_min varies SMOOTHLY with config -> recompute every ridge_every steps (default 1 = every step, byte-id);
    // the estimate is nlanczos matvecs (each a PPPM FFT), so caching is a big win for ridge>1. A stale ridge that
    // under-bounds a sudden near-critical config is caught by the adaptive re-solve + CG->MINRES auto-fallback.
    if (ridge_every <= 1 || lmin_step < 0 || (update->ntimestep - lmin_step) >= ridge_every) {
      lmin_cache = estimate_lambda_min(nlanczos);     //     of the BARE projected operator (smooth through crit)
      lmin_step = update->ntimestep;
    }
    lmin_est = lmin_cache;
    ridge_cur = eig_shift_preset(lmin_est, ridge_cur);    // shift so λ_min(A+ridge) ≥ floor if err ≤ δ
  }
  if (ridge_mode == 3) {                              // LOCAL per-atom ridge: start at the base everywhere
    ridge_local = true;
#if defined(_OPENMP)
    if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) ridge_atom[i] = lr_ridge; }
    } else
#endif
    { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) ridge_atom[i] = lr_ridge; } }
  }
  double rmax = lr_ridge;                             // max per-atom ridge applied (for the warning)
  // warm-start: `solver warmstart on` seeds attempt 0 from the previous charges in atom->q (qeq_cg forms the true
  // residual b - A x0 and stops on the full-RHS norm, so the seeded solve converges to the same solution). warmstart off
  // => seed0 == 0 => byte-identical.
  const int seed0 = warmstart;
  for (int attempt = 0; attempt < 16; attempt++) {
#if defined(_OPENMP)
    if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
        Hdia_inv[i] = 1.0/((etaloc_diag_of(i)) + (ridge_local ? ridge_atom[i] : ridge_cur));
        qb[i] = -(chi_b(i) + (ionfield_flag ? fixed_field[i] : 0.0) + q0field[i]);
        if (efield) qb[i] -= chi_field[i];
        if (anh_newton_now || anh_q0shift) qb[i] += anh_rhs[i];   // Newton RHS shift
        qs[i] = (seed0 && attempt==0) ? (qa[i] - q0[type[i]]) : 0.0; }
    } else
#endif
    { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
      Hdia_inv[i] = 1.0/((etaloc_diag_of(i)) + (ridge_local ? ridge_atom[i] : ridge_cur));
      qb[i] = -(chi_b(i) + (ionfield_flag ? fixed_field[i] : 0.0) + q0field[i]);   // + fixed-charge field + q0 reference field (conservation)
      if (efield) qb[i] -= chi_field[i];                                       // external-field coupling (fix efield)
      if (anh_newton_now || anh_q0shift) qb[i] += anh_rhs[i];                                 // Newton RHS shift D·qs_k − E'(q_k)
      qs[i] = (seed0 && attempt==0) ? (qa[i] - q0[type[i]]) : 0.0; } }  // warm-start (attempt 0)
    if (seed0 && attempt==0) project_neutral(qs);                  // keep the seed in the neutral subspace
    cg_rhs_raw = sqrt(qeq_dot(qb, qb));                             // |b| BEFORE projection = the zero-RHS guard's scale (collective)
    project_neutral(qb);                                            // RHS into the per-molecule-neutral subspace
                              // CG directions then keep the solution on that affine manifold (no-op if neutral)
    if (anh_newton_now || anh_q0shift) cg_set_bnorm_ref(qb, anh_newton_now || (q0shift_bnorm_ref && anh_q0shift));   // shift-free |b| (used: Newton; q0 shift only under `q0shift_bnorm ref`)
    { const double t0 = (th_on == 1) ? platform::walltime() : 0.0; it = qeq_cg(qb, qs); if (th_on == 1) th_cg += platform::walltime() - t0; }                                            // projected CG: Ã qs = P(−χ) − P·H·Δ_p
    cg_rhs_raw = 0.0;                                               // the guard is armed for the main solve only (corrector calls stay as they were)
    double mq = 0.0;
#if defined(_OPENMP)
    if (omp_go(nth, nn)) {
      // max is order-independent -- per-thread partial max + fixed-order combine (see omp_reduce banner).
      mq = omp_reduce(nn, nth, 0.0, omp_max, [&](int ii)->double{ int i=ilist[ii];
        if(!(mask[i]&groupbit)) return 0.0; double qi = qs[i];
        return std::isfinite(qi) ? fabs(qi) : 1.0e30; });
    } else
#endif
    { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
      double qi = qs[i];                              // guard on the DEVIATION |q - q0| — the
      if (!std::isfinite(qi)) { mq = 1.0e30; break; }               // runaway metric; q0=0 decks byte-identical
      if (fabs(qi) > mq) mq = fabs(qi); } }
    MPI_Allreduce(MPI_IN_PLACE, &mq, 1, MPI_DOUBLE, MPI_MAX, world);
    maxq = mq;
    // Wall fix (fix_qeq_sam.h at quartic_prox): inside a proximal-Newton SCF with doublings left, an inner
    // solve past the guard is DISCARDED here -- no ridge escalation, no MINRES/freeze guard, no commit, atom->q untouched
    // (qs is scratch) -- and quartic_scf doubles P and retries. prox_discard_armed == 0 everywhere else => byte-identical.
    // Rank-uniform: maxq is the Allreduced value.
    if (prox_discard_armed && maxq >= QGUARD) { solve_maxq = maxq; matvecs = it; ridge_local = false; cg_rhs_raw = 0.0; return; }
    if (ridge_mode == 2) {
      // (b) Lanczos: the ridge preset from λ_min before the loop normally sizes the operator PD -> one
      // solve, done. Any solve that stays bounded (|q-q0| < QGUARD: all regression
      // decks) takes the break here -> byte-identical.
      //
      // Every ridge mode tests maxq before breaking: a solve whose charges land between QGUARD and the
      // |q|>50 divergence guard takes the local-ridge escalation below (observed without it: a silent commit
      // at max|q| = 14.79 e with pe = +17288 eV), bounded by the 16-attempt cap and backed by the
      // auto-fallback / freeze / |q|>50 guards after the loop. Byte-identical wherever maxq < QGUARD,
      // which is every regression case.
      if (maxq < QGUARD) {
        if (ridge_cur > lr_ridge + 1.0e-30) nridge = 1;
        break;
      }
      if (!ridge_local && comm->me == 0 && warn_budget(nwarn_overpol))   // never silent; budgeted
        error->warning(FLERR, "samqeq: committed solve over-polarized at step {} (max|q-q0| = {:.4g} e > {:.4g}) "
                              "— escalating the local ridge and re-solving; inspect this result [{} so far]",
                       update->ntimestep, maxq, QGUARD, nwarn_overpol);
      // A solve on a NEAR-CRITICAL cell over-polarizes past QGUARD (a soft solvent collective mode; the
      // single preset solve runs to |q|~20e, below the |q|>50 MINRES/freeze rescues). Condition it with a LOCAL per-atom
      // ridge (reuse the ridge_atom machinery -- always allocated): escalate ONLY the runaway atoms'
      // diagonal, leaving the BULK solvent at the physical Lanczos ridge, then re-solve.
      //   ★ WHY LOCAL, NOT global ridge_cur*=4: a global escalation de-polarizes the WHOLE cell, and
      //   the energy evaluates the ½·η·q² self-energy over THOUSANDS of
      //   damped water O -> a spurious ion-INDEPENDENT energy offset (observed constant ~-2850 eV).
      //   Escalating only the runaway atoms keeps the bulk energy physical.
      //   ★ NOTE: if the runaway is a DELOCALIZED collective mode (a near-critical brine), local
      //   escalation only partially bounds it -- the reliable cure for the fold is a deck-level
      //   continuation that path-follows the physical branch, so the solve never over-polarizes and this
      //   branch stays dormant (byte-identical).
      if (!ridge_local) {                                          // first over-polarization this solve: go local,
        ridge_local = true;                                        //   seed every group atom at the physical
        for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) ridge_atom[i] = ridge_cur; }  // Lanczos ridge
      }
      { const double FAC = (ridge_gain > 1.0 ? ridge_gain : 4.0);  // ratchet only the atoms above the onset
        for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
          if (fabs(qs[i]) > QGUARD) ridge_atom[i] *= FAC; } }
      nridge++;
    } else if (ridge_mode == 1) {
      // (a) SMOOTH max|q| ridge: damped fixed point on a quadratic ramp
      //   ridge = lr_ridge + ridge_gain*(max|q| - ridge_qonset)^2 (0 below onset).
      double over = maxq - ridge_qonset;
      double ridge_tgt = lr_ridge + (over > 0.0 ? ridge_gain*over*over : 0.0);
      // 1e-3 = relative tolerance (dimensionless); the +1.0 additive floor is eV/e^2-anchored -> *ev_scale
      if (fabs(ridge_tgt - ridge_cur) <= 1.0e-3*(ridge_cur + 1.0*ev_scale)) break;   // fixed point reached
      ridge_cur += 0.6*(ridge_tgt - ridge_cur);                            // under-relaxed update
      nridge++;
    } else if (ridge_mode == 3) {
      // LOCAL per-atom RATCHET escalation: where |q_i| exceeds ridge_qonset (runaway), multiply that
      // atom's diagonal ridge by ridge_gain (×4 default) and re-solve. MONOTONIC (never released) ⇒ no
      // oscillation, converges to the minimal ridge that bounds |q| (the smooth |q|-ramp RELEASES when |q|
      // drops below onset → blows up again → never converges). Lifts the runaway-charge block
      // ONLY on the offending atoms ⇒ bulk dipole untouched (unlike the global ridge that over-hardens all).
      int any_over = 0;
      const double FAC = (ridge_gain > 1.0 ? ridge_gain : 4.0);
#if defined(_OPENMP)
      if (omp_go(nth, nn)) {
        // each ii only ever writes its OWN ridge_atom[i] (no cross-atom write) -- the parallel-for is
        // race-free on the write side; any_over (OR) and rmax (MAX) are both order-independent reductions,
        // so a per-thread partial + fixed-order combine is exact and deterministic (see omp_reduce banner).
        std::vector<int> over_t(nth, 0);
        std::vector<double> rmax_t(nth, 0.0);
#pragma omp parallel num_threads(nth)
        {
          int tid = omp_get_thread_num();
          int ol = 0; double rl = 0.0;
#pragma omp for schedule(static)
          for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
            double qi = qs[i] + q0[type[i]];
            if (fabs(qi) > ridge_qonset) {
              ridge_atom[i] = (ridge_atom[i] > 0.0 ? ridge_atom[i]*FAC : 0.5*ev_scale);
              if (ridge_atom[i] > rl) rl = ridge_atom[i];
              ol = 1; } }
          over_t[tid]=ol; rmax_t[tid]=rl;
        }
        for (int t=0;t<nth;t++){ if(over_t[t]) any_over=1; if(rmax_t[t]>rmax) rmax=rmax_t[t]; }
      } else
#endif
      { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
        double qi = qs[i] + q0[type[i]];
        if (fabs(qi) > ridge_qonset) {                            // this atom is running away -> escalate ITS ridge
          ridge_atom[i] = (ridge_atom[i] > 0.0 ? ridge_atom[i]*FAC : 0.5*ev_scale);   // eV/e^2 seed -> deck units (FAC = dimensionless ratchet)
          if (ridge_atom[i] > rmax) rmax = ridge_atom[i];
          any_over = 1; } } }
      MPI_Allreduce(MPI_IN_PLACE, &any_over, 1, MPI_INT, MPI_MAX, world);
      if (!any_over) { if (rmax > lr_ridge + 1.0e-30) nridge = 1; break; }   // all atoms bounded -> done
      nridge++;
    } else {
      // LEGACY discrete escalation (mode 0, default -> byte-identical): 0 below QGUARD, x4 above.
      if (maxq < QGUARD) break;                                     // bounded -> accept (QGUARD = 4 e: charge, unit-invariant)
      ridge_cur = (ridge_cur > 0.0) ? ridge_cur*4.0 : 0.5*ev_scale; // escalate and re-solve this step
                                                                    // (0.5 eV/e^2 seed -> deck units; x4 = dimensionless)
      nridge++;
    }
  }
  ridge_local = false;                                              // reset: modes 0/1/2 + Lanczos use scalar
  matvecs = it;
  if (nridge > 0 && comm->me == 0 && warn_budget(nwarn_ridge)) {   // budgeted; SOLVER-DIAG carries the count
    // diagnostic print: deck-unit energies /ev_scale so the "eV" labels stay TRUE eV in units real
    // (exact /1.0 in metal -> byte-identical warnings). max|q| is charge (e), unconverted.
    if (ridge_mode == 2)
      error->warning(FLERR, "samqeq: Lanczos lambda_min={:.4g} eV at step {} -> ridge={:.4g} eV (max|q|={:.3f}) "
                            "[{} engaged solves so far]",
                     lmin_est/ev_scale, update->ntimestep, ridge_cur/ev_scale, maxq, nwarn_ridge);
    else if (ridge_mode == 3)
      error->warning(FLERR, "samqeq: near-critical config at step {} bounded with LOCAL ridge (max ridge_atom="
                            "{:.3g} eV, max|q|={:.3f}) [{} engaged solves so far]", update->ntimestep, rmax/ev_scale,
                     maxq, nwarn_ridge);
    else
      error->warning(FLERR, "samqeq: near-critical config at step {} bounded with adaptive ridge={:.3g} eV "
                            "(max|q|={:.3f}) [{} engaged solves so far]", update->ntimestep, ridge_cur/ev_scale, maxq,
                     nwarn_ridge);
  }
  // The guard ladder is MONOTONE in max|q-q0|. With `rnd` on, every solve past qfreeze is
  // frozen, the > 50 e band included: the freeze test now runs BEFORE the MINRES auto-fallback. Before, (qfreeze, 50]
  // froze while > 50 went to the MINRES rescue (|q| truncated at 4 e on a stall) and was usually COMMITTED (the rescue's
  // own freeze guard passes a truncated 4 e state when qfreeze > 4), so a worse iterate got the better fate. Changed
  // runs: only `rnd` on + max|q-q0| > max(50, qfreeze) + auto-fallback on (they now freeze instead of MINRES). With
  // `rnd` off, or maxq <= qfreeze, this call returns false with no side effect beyond resetting freeze_nconsec (which
  // the rescue's own guard / a good commit resets anyway) => bit-identical.
  //
  if (lr_qfreeze > 0.0 && freeze_overpolarized(maxq)) { fb_frozen_restart(); return; }
  if (maxq > 50.0 && lr_autofb) {   // AUTO-FALLBACK: rescue the divergent step with MINRES
    if (comm->me == 0)
      error->warning(FLERR, "samqeq: CG diverged (|q|>50) at step {} -> MINRES auto-fallback", update->ntimestep);
    double save_qcap = minres_qcap;                                // bound the charges on the rescue solve
    if (minres_qcap <= 0.0) minres_qcap = 4.0;
    if (!host_H_needed()) compute_H();                             // the host MINRES multiplies the CSR H, which an
                                                                   //   engaged device solve stops maintaining -- rebuild it on
                                                                   //   demand (else a tripwire fires). Host: never true.
    if (aspc_reject) freeze_hit = 0;                               // arm (see fb_frozen_restart)
    qeq_solve_minres();                                            // re-solve this step (build_molinv and fragment offsets valid;
    minres_qcap = save_qcap;                                       //   its own freeze guard applies if still bad)
    if (aspc_reject && lr_qfreeze > 0.0 && freeze_hit) fb_frozen_restart();
    return;
  }
  // (the FREEZE-AND-RIDE-THROUGH test moved above the auto-fallback; reaching here means it did not fire)
  if (maxq > 50.0)                                                 // freeze + autofb both off -> original hard error
    error->all(FLERR, "samqeq: charge solve diverged (|q|>50) even with adaptive ridge at step {}", update->ntimestep);

#if defined(_OPENMP)
  if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
      qa[i] = qs[i] + q0[type[i]]; }
  } else
#endif
  { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
    qa[i] = qs[i] + q0[type[i]]; } }                    // qs neutral + Δ_p net offset
  if (aspc_on) {                                                    // ASPC: seed/advance predictor history (BO path)
    // REVISED: the ORIGINAL rationale skipped the q_hist push on a rejected
    // corrector (its fallback solve here is SCF-inconsistent with q_hist's accepted samples, and skipping
    // preserved uniform spacing). But under CONSECUTIVE rejects that policy FREEZES q_hist permanently:
    // the predictor extrapolates from an ever-staler history, the corrector's start point only degrades,
    // and the reject becomes SELF-LOCKING (measured: permanent reject, ~29 matvecs/step). A frozen history
    // is strictly worse than a restarted one -- so on reject we now PUSH the converged BO solution (with
    // the usual shift) and RESET the history depth to 1: the predictor stays off while aspc_nhist
    // uniformly-spaced BO samples re-accumulate (exactly the initial-warmup semantics), then resumes.
    // embarrassingly parallel (each ii owns its own q_hist[i][*] row).
#if defined(_OPENMP)
    if (omp_go(nth, nn)) {
#pragma omp parallel for num_threads(nth) schedule(static)
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
        for (int j=aspc_nhist-1;j>0;j--) q_hist[i][j]=q_hist[i][j-1];
        q_hist[i][0]=qs[i]; }
    } else
#endif
    { for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(!(mask[i]&groupbit)) continue;
      for (int j=aspc_nhist-1;j>0;j--) q_hist[i][j]=q_hist[i][j-1];
      q_hist[i][0]=qs[i]; } }                                         // store the neutral perturbation
    if (aspc_reject) aspc_have = 1;                                   // restart the history from this BO sample
    else if (aspc_have < aspc_nhist) aspc_have++;
  }
  comm_v = qa; pack_flag = 6; comm->forward_comm(this);             // update ghost q for the pair force compute
  field_diag();                                                     // DEBUG (env SAMQEQ_FIELDDIAG): matvec field on tags 4/5
}

/* ----------------------------------------------------------------------
   DEBUG (gated on env SAMQEQ_FIELDDIAG, whose value = how many invocations to dump; default 1):
   dump the matvec's electrostatic field on the
   O/H cores of molecule 2 (tags 4,5), broken into core-core real-space (the H.val formula), core-core
   reciprocal (add_reciprocal), and the fixed-charge (ionfield) field. Compare V_O-V_H to pe's FD field (14.16) and
   the BO-implied mu_self_H-mu_self_O (18.34) to pin the force<->solve non-conservation.
-------------------------------------------------------------------------*/
void FixQEqSam::field_diag()
{
  // the env value is now how many INVOCATIONS to dump (default 1 = the previous
  // one-shot behaviour). Needed to compare the per-atom reciprocal at step 1, where the
  // pppm/samqeq/kk defect shows, against step 0, where it does not.
  const char *fdenv = getenv("SAMQEQ_FIELDDIAG");
  if (!fdenv) return;
  static int fd_left = -1;
  if (fd_left < 0) { fd_left = atoi(fdenv); if (fd_left <= 0) fd_left = 1; }
  if (fd_left == 0) return;
  fd_left--;
  double **x = atom->x; double *qa = atom->q; int *type = atom->type, *mask = atom->mask;
  tagint *tag = atom->tag;
  int nall = atom->nlocal + atom->nghost;
  double pref = force->qqrd2e, a = lr_alpha;
  double *rec = q_p;                                                // scratch (free post-solve)
  for (int i = 0; i < atom->nmax; i++) rec[i] = 0.0;
  add_reciprocal(qa, rec);                                          // core-core reciprocal field (recip_self removed)
  const char *e1 = getenv("SAMQEQ_FD_TAG1"), *e2 = getenv("SAMQEQ_FD_TAG2");
  tagint tgts[2] = { (tagint)(e1 ? atoi(e1) : 4), (tagint)(e2 ? atoi(e2) : 5) };
  for (int t = 0; t < 2; t++) {
    int li = -1; for (int i = 0; i < atom->nlocal; i++) if (tag[i] == tgts[t]) { li = i; break; }
    if (li < 0) continue;
    int ti = type[li]; double xi = x[li][0], yi = x[li][1], zi = x[li][2];
    double mreal = 0.0;
    for (int j = 0; j < nall; j++) {
      if (j == li || !(mask[j] & groupbit)) continue;              // CORE neighbors only (compute_H is core-core)
      double dx = x[j][0]-xi, dy = x[j][1]-yi, dz = x[j][2]-zi, rsq = dx*dx+dy*dy+dz*dz;
      if (rsq > swb*swb || rsq < 1e-10) continue;
      double r = sqrt(rsq);
      mreal += pref * (shielded_coulomb(ti, type[j], r) - (1.0 - erfc(a*r))/r) * qa[j];
    }
    double df = ionfield_flag ? fixed_field[li] : 0.0;
    utils::logmesg(lmp, "FIELDDIAG tag={} q={:.5f} mreal={:.5f} mrecip={:.5f} fixed={:.5f} matvec_total={:.5f}\n",
                   (long)tgts[t], qa[li], mreal, rec[li], df, mreal + rec[li] + df);
  }
  // PER-ATOM recip_self spread: measure recip_self at several atoms (neutral +1/-1 vs a fixed reference R,
  // remove the A-R cross-term analytically) -> if S_A varies across atoms, the homogeneous lr_self_meas is
  // the ~0.3 eV inconsistency source. (serial diag only: eksp->compute_vector is COLLECTIVE -- calling it from
  // just rank 0 deadlocks at np>1, so this probe is gated to np==1.)
  if (comm->me == 0 && comm->nprocs == 1) {
    int R = ilist[0];                                           // fixed reference core
    double xr = x[R][0], yr = x[R][1], zr = x[R][2];
    for (int probe = 0; probe < 12; probe++) {
      int A = ilist[probe % nn];
      if (A == R) continue;
      for (int i = 0; i < atom->nmax; i++) qsave[i] = qa[i];
      for (int i = 0; i < atom->nmax; i++) qa[i] = 0.0;
      qa[A] = 1.0; qa[R] = -1.0;
      for (int i = 0; i < atom->nmax; i++) prec[i] = 0.0;
      eksp->compute_vector(prec, groupbit, groupbit, false);
      double dxr = x[A][0]-xr, dyr = x[A][1]-yr, dzr = x[A][2]-zr;
      double rAR = sqrt(dxr*dxr+dyr*dyr+dzr*dzr);
      double S_A = prec[A] + erf(lr_alpha*rAR)/rAR;             // remove the A-R cross-term -> A's grid self
      if (force->kspace && force->kspace->slabflag == 1)        // EW3DC: remove the analytic slab pair term too (see calibrate_recip_self)
        S_A -= MathConst::MY_2PI/(domain->xprd*domain->yprd*domain->zprd*force->kspace->slab_volfactor) * dzr*dzr;
      for (int i = 0; i < atom->nmax; i++) qa[i] = qsave[i];
      double cA = 0.0;                                            // the exact per-atom coefficient, for comparison
      { std::vector<double> tmp(atom->nmax, 0.0); if (eksp->compute_self_peratom(tmp.data(), groupbit)) cA = tmp[A]; }
      const double xiA = eksp->self_image_term();
      utils::logmesg(lmp, "SELFDIAG atomtag={} recip_self_A={:.6f}  (homogeneous lr_self_meas={:.6f}, diff={:.6f} = {:.4f} eV/e; "
                          "exact c_A=K_A−ξ={:.6f} [K_A={:.6f}, ξ={:.6f}], probe−exact={:+.6f})\n",
                     (long)atom->tag[A], S_A, lr_self_meas, S_A - lr_self_meas,
                     (S_A - lr_self_meas)*force->qqrd2e/ev_scale, cA, cA + xiA, xiA, S_A - cA);   // /ev_scale keeps the eV/e label true in units real
    }
  }
}


/* ----------------------------------------------------------------------
   fill lr_self_atom with the exact per-atom grid self-coefficient for this solve (positions
   moved since the last one), and print min/mean/max over the group once per run so the operator's
   diagonal is disclosed the way the scalar route's calibration line discloses it.
   Per-atom c_i is force-free by construction -- do not differentiate it. Its
   x-dependence cancels the grid self-energy 1/2 KE sum K_ii(x) q_i^2 that stock PPPM leaves in E but never in F
   (ik: self-force identically zero; ad: removed by LAMMPS's sf fit on a grid-aligned box). Adding grad c_i to the
   forces would inject a self-force of ~3e-5 eV/A per e^2 at 0.83 A spacing. Under peratom the reported pe is the
   quantity the forces integrate; the scalar route's pe carries that term without a force.
-------------------------------------------------------------------------*/
void FixQEqSam::compute_self_peratom_now()
{
  if (atom->nmax > lr_self_atom_nmax) {
    memory->grow(lr_self_atom, atom->nmax, "samqeq:lr_self_atom");
    lr_self_atom_nmax = atom->nmax;
  }
  for (int i = 0; i < atom->nmax; i++) lr_self_atom[i] = 0.0;
  lr_self_atom_ncalls = neighbor->ncalls; lr_self_atom_have = 1;   // the build this fill is indexed by
  if (!eksp->compute_self_peratom(lr_self_atom, groupbit))
    error->all(FLERR, "samqeq: fix_modify recip_self peratom needs kspace_style pppm/samqeq (the Kokkos backend "
                      "does not implement compute_self_peratom)");
  for (int ii = 0; ii < nn; ii++) { int i = ilist[ii]; if (!(atom->mask[i] & groupbit)) continue;
    if (!std::isfinite(lr_self_atom[i]))
      error->one(FLERR, "samqeq: per-atom grid self-coefficient is non-finite at atom {} (tag {})", i, atom->tag[i]); }
  if (!lr_self_atom_logged) {
    lr_self_atom_logged = 1;
    double lo = 1.0e300, hi = -1.0e300, sum = 0.0; bigint cnt = 0;
    for (int ii = 0; ii < nn; ii++) { int i = ilist[ii]; if (!(atom->mask[i] & groupbit)) continue;
      const double c = lr_self_atom[i]; if (c < lo) lo = c; if (c > hi) hi = c; sum += c; cnt++; }
    double g[3] = {lo, -hi, 0.0}; MPI_Allreduce(MPI_IN_PLACE, g, 2, MPI_DOUBLE, MPI_MIN, world);
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, world);
    MPI_Allreduce(MPI_IN_PLACE, &cnt, 1, MPI_LMP_BIGINT, MPI_SUM, world);
    if (comm->me == 0 && cnt > 0) {
      const double f = force->qqrd2e/ev_scale, mean = sum/(double)cnt;
      const double xi = eksp->self_image_term();
      utils::logmesg(lmp, "samqeq: exact per-atom grid self-coefficient at step {}: mean {:.5f}, min {:.5f}, max {:.5f} raw "
                          "(= {:.4f} eV/e mean, spread {:.4f} eV/e) over {} atoms = K_ii − ξ with image term ξ = {:.5f} raw "
                          "({:.4f} eV/e; the diagonal keeps η+ξ, as the Ewald energy does); refreshed every solve, no calibration\n",
                     update->ntimestep, mean, g[0], -g[1], mean*f, (-g[1]-g[0])*f, cnt, xi, xi*f);
    }
  }
}

/* ----------------------------------------------------------------------
   re-fill the per-atom grid self-coefficient on a path that does NOT solve -- an nevery > 1 skip step, legacy
   XL's pre_force (XL refills in final_integrate, i.e. BEFORE the next step's reneighbor), a solve-skipping run-boundary
   setup -- iff the neighbor list was rebuilt since the last fill. lr_self_atom is indexed by local atom and does not
   migrate, while pppm/samqeq's E_long reads it (set_operator_self) on every step: after an exchange/sort the old fill
   paired c_i with another atom's q_i (energy only: c_i is force-free). Collective (compute_self_peratom_now);
   every input is rank-uniform (deck flags, neighbor->ncalls, the collective `have`). Cost: one particle_map + one
   (2P-1)^3 stencil sum per local group atom (729 multiply-adds at order 5) per reneighbor that lands on a non-solve
   step -- the same pass every solve already makes; zero on decks without peratom and on solve steps. A fill never made
   in this process (`have` 0: XL's fresh step-0 setup, a skip right after read_restart) is left alone: E_long is analytic
   there, as before. nn/ilist are the solve's cached list view; they are swapped for this call only.
-------------------------------------------------------------------------*/
void FixQEqSam::refresh_self_peratom_if_stale()
{
  if (!lr_self_peratom || lr_nrecip || !lr_ewald || !eksp || !lr_self_atom_have) return;
  if (lr_self_atom_ncalls == neighbor->ncalls) return;
  const int nn_save = nn; int *ilist_save = ilist;
  nn = list->inum; ilist = list->ilist;
  compute_self_peratom_now();
  nn = nn_save; ilist = ilist_save;
  eksp->set_operator_self(lr_self_meas, lr_self_atom, lr_self_atom_nmax, groupbit);   // re-arm: the fill may have grown it
  lr_self_atom_nrefresh++;
  if (comm->me == 0 && lr_self_atom_nrefresh <= 3)
    utils::logmesg(lmp, "samqeq: recip_self peratom refreshed WITHOUT a solve at step {} (neighbor list rebuilt since the "
                        "last fill){}\n", update->ntimestep,
                   lr_self_atom_nrefresh == 3 ? " -- further refreshes are silent" : "");
}

/* ----------------------------------------------------------------------
   Refresh the per-atom caches a run-boundary setup
   that SKIPS the solve (setup_resolve && !setup_force_solve) still consumes. FixQEqBaseSam::setup_pre_force runs
   deallocate_storage()+allocate_storage() at EVERY run, so these arrays are freshly zeroed (or uninitialised)
   here, and nothing refills them before the setup energy (compute_scalar, output->setup) and the setup forces
   (post_force) read them; the first in-loop solve refilled them one step later, so every run starting at
   step > 0 reported a wrong first thermo row:
     - offsets (Δ_p, the committed per-fragment net offset): compute_scalar's `eselfref qs` basis read
                 qs = q - q0 instead of q - q0 - Δ_p -> pe high by Σ η (q-q0) Δ_p - ½ Σ η Δ_p² (= ½ η Q²/N
                 for a single-type fragment; 0.794 eV at Q = -8 e on an 847-atom Li slab, 3.0605 eV
                 on the 27-water restart_roundtrip deck); add_etaloc_forces uses the same s_i.
     - eta_scr (`etaloc diagonal on`): freed and re-created, but etaloc_valid stayed 1 -> eself_diag_of read
                 the fresh (zero/garbage) buffer unless the etaloc force's post_force refresh ran first; with
                 `etacache yes` the FIRST IN-LOOP SOLVE of the next run then aborted ("non-finite Jacobi
                 diagonal"). deallocate_storage now clears etaloc_valid; this refresh covers the setup row
                 when post_force will not (etaloc force off).
   Every call is one the first in-loop solve makes anyway (build_molinv,
   compute_local_levels), so the cache state they leave is the state that solve would have produced; all are
   rank-uniform (setup_resolve/lr_etaloc are deck state) and collective-safe. Byte-identical for a
   deck without fragment offsets and without etaloc (every branch is a no-op), and for every
   fresh first setup (ntimestep == 0 solves normally; this is not reached). The run-boundary solve setting solves instead
   and is unchanged. Shared by the Kokkos fix (FixQEqSamKokkos::setup_pre_force -> FixQEqSam::pre_force).
-------------------------------------------------------------------------*/
void FixQEqSam::setup_refresh_caches(bool etaloc_force_on)
{
  if (lr_etaloc && !etaloc_force_on) etaloc_refresh_levels();   // eta_scr for eself_diag_of; with the etaloc force on, post_force's add_etaloc_forces(refresh) does it
  if (lr_quartic && !lr_etaloc && lr_ewald != 3 && !lr_bondsoft && precond_mode != 2 && (quartic_fld0 <= 0.0 || !has_q0ref)) { const int nw_ = anh_newton_now; anh_newton_now = 0; apply_quartic_eta(); anh_newton_now = nw_; }   // per-atom f_<id> on this row = the secant diagonal eta0 + (dE_anh/dq)/q at the HELD charges (what the next cold Picard's first iteration builds). Output only: the next solve rewrites eta_loc (and anh_rhs) before reading them; withheld under `precond mol` (build_mol_blocks reads eta_loc ahead of the ASPC light path's refill) and under a live field gate (quartic_gate is reset to 1 on this row)
}

/* Rank-invariant signature of the current geometry. Over the UNWRAPPED coordinates (a
   between-run pbc re-wrap / atom migration / sort is not a "move"; only summation order changes, ~1e-16 relative):
     sig[0] = Sum w1 (xu + 1.7 yu + 2.3 zu) sig[1] = Sum w1 (|xu| + |yu| + |zu|) (scale of sig[0])
     sig[2] = Sum w2 (xu^2 + yu^2 + zu^2) sig[3] = Sum w2 (1 + xu^2 + yu^2 + zu^2) (scale of sig[2])
   w1, w2: two independent tag hashes in [1, 2) -- a swap of two atoms changes the sums, and the quadratic term catches a
   rigid translation along the null direction of the linear one. Collective (one MPI_Allreduce of 4 doubles).*/
void FixQEqSam::position_signature(double *sig)
{
  double **x = atom->x; imageint *image = atom->image; tagint *tag = atom->tag;
  double loc[4] = {0.0, 0.0, 0.0, 0.0}, xu[3];
  for (int i = 0; i < atom->nlocal; i++) {
    domain->unmap(x[i], image[i], xu);
    const unsigned long long t = (unsigned long long) tag[i];
    const double w1 = 1.0 + (double) ((t * 2654435761ULL) % 1000ULL) / 1000.0;   // the weight (unchanged)
    const double w2 = 1.0 + (double) ((t * 40503ULL + 12345ULL) % 997ULL) / 997.0;
    const double r2 = xu[0]*xu[0] + xu[1]*xu[1] + xu[2]*xu[2];
    loc[0] += w1*(xu[0] + 1.7*xu[1] + 2.3*xu[2]);
    loc[1] += w1*(fabs(xu[0]) + fabs(xu[1]) + fabs(xu[2]));
    loc[2] += w2*r2;
    loc[3] += w2*(1.0 + r2);
  }
  MPI_Allreduce(loc, sig, 4, MPI_DOUBLE, MPI_SUM, world);
}

/* the reference := the current configuration. Called when the fix is DEFINED (origin 0: the charges present
   then -- data/restart file, `set` -- are taken to belong to the positions present then; the Kokkos fix re-records after a
   host sync) and at every post_run (origin 1: the charges the run ended with). Collective.*/
void FixQEqSam::record_qpos(int origin)
{
  position_signature(qpos_ref);
  for (int k = 0; k < 6; k++) qpos_box[k] = domain->h[k];
  qpos_natoms = atom->natoms;
  qpos_valid = 1; qpos_origin = origin; qpos_solved = 0;
}

/* Does THIS setup keep the stored atom->q without a solve? Rank-uniform (deck state + ntimestep).
     - not a run-boundary setup (ntimestep 0) -> the setup solves -> false
     - run-boundary solve on -> every route solves (Ewald setup_force, legacy-xl BO solve, gas path
                                                  with its nevery gate bypassed) -> false
     - legacy xl -> never solves at a setup -> true
     - gas path (lr_ewald 0) -> solves unless the step is off its nevery grid
     - Ewald routes -> the skip -> true*/
bool FixQEqSam::setup_will_skip() const
{
  if (!setup_resolve || setup_force_solve) return false;
  if (lr_xl) return true;
  if (!lr_ewald) return (update->ntimestep % nevery) != 0;
  return true;
}

/* What does a stale skip cost in THIS setup?
     1 `run 0` (update->nsteps == 0) -- the stale charges ARE the result: nothing ever re-solves -> ERROR
     2 minimize (whichflag 2) -- the minimizer's first energy/force evaluation uses them -> ERROR
     3 rerun -- every frame's energy/forces use them (rerun never solves at a
                                         run-boundary setup) -> ERROR
     0 `run N > 0` -- only the setup forces and the first half-step; step 1 re-solves -> WARNING
   rerun is detected the only way a fix can see it: a run/minimize sets firststep = ntimestep and laststep = firststep +
   nsteps before its single setup, while rerun sets firststep/laststep from its `first`/`last` keywords, resets the step
   to each frame's and calls setup once per frame with no post_run in between (qpos_nsetup > 1). Rank-uniform.*/
int FixQEqSam::setup_stale_kind() const
{
  if (update->whichflag == 2) return 2;
  if (qpos_nsetup > 1 || update->ntimestep != update->firststep ||
      update->laststep != update->firststep + update->nsteps) return 3;
  return (update->nsteps == 0) ? 1 : 0;
}

/* At a run-boundary setup that will NOT solve, compare the current
   configuration with the one the stored charges belong to (record_qpos). Moved => ERROR when the stale charges ARE the
   result (`run 0`, minimize, rerun: setup_stale_kind), a loud WARNING for `run N > 0` (only the setup and the first
   half-step are stale). `fix_modify <id> setup_skip allow` => the WARNING everywhere, once per run/rerun.
   Unchanged configuration => nothing (continuation runs are byte-identical: no extra output, no state touched). Collective: called on every rank from setup_pre_force under rank-uniform conditions; rank 0
   decides and broadcasts, so every rank takes the same branch into error->all / the warning.*/
void FixQEqSam::setup_skip_guard()
{
  qpos_nsetup++;   // rerun: one setup per frame, no post_run in between (setup_stale_kind)
  if (!setup_will_skip() || !qpos_valid) return;
  double sig[4]; position_signature(sig);
  double info[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};   // {moved, |dsig1|, |dsig2|, box changed, natoms changed, pos moved}
  if (comm->me == 0) {
    const double tol1 = 1.0e-10*(sig[1] > 1.0 ? sig[1] : 1.0);
    const double tol2 = 1.0e-10*(sig[3] > 1.0 ? sig[3] : 1.0);
    info[1] = fabs(sig[0] - qpos_ref[0]); info[2] = fabs(sig[2] - qpos_ref[2]);
    // periodic edge vectors only: a shrink-wrapped dimension is re-fitted to the atoms by domain->reset_box() at every
    // setup (and moves with them), and boxlo alone is a rigid shift of the lattice under full periodicity.
    const double *h = domain->h; const int *per = domain->periodicity;
    const double hs = 1.0e-10*MAX(1.0, MAX(fabs(h[0]), MAX(fabs(h[1]), fabs(h[2]))));
    const int comp_per[6] = {per[0], per[1], per[2], per[2], per[2], per[1]};   // h = {xprd, yprd, zprd, yz, xz, xy}
    for (int k = 0; k < 6; k++) if (comp_per[k] && fabs(h[k] - qpos_box[k]) > hs) info[3] = 1.0;
    info[4] = (atom->natoms != qpos_natoms) ? 1.0 : 0.0;
    info[5] = (info[1] > tol1 || info[2] > tol2) ? 1.0 : 0.0;
    info[0] = (info[5] != 0.0 || info[3] != 0.0 || info[4] != 0.0) ? 1.0 : 0.0;
  }
  MPI_Bcast(info, 6, MPI_DOUBLE, 0, world);
  if (info[0] == 0.0) return;
  const std::string what = fmt::format("{}{}{}", info[5] != 0.0
                                       ? fmt::format("position signature changed by {:.3g} (linear) / {:.3g} (quadratic)",
                                                     info[1], info[2]) : std::string("positions unchanged"),
                                       info[3] != 0.0 ? "; periodic box changed" : "",
                                       info[4] != 0.0 ? fmt::format("; natoms {} -> {}", qpos_natoms, atom->natoms)
                                                      : std::string());
  const char *since = qpos_origin ? "the stored charges were solved (end of the last run that solved them)"
                                  : "the fix was defined (its charges were restored from the data/restart file or `set` "
                                    "and have not been solved by this fix since)";
  const char *route = lr_xl ? " (legacy xl: the integrator would then carry them on)" : "";
  const int kind = setup_stale_kind();   // 0 run N>0, 1 run 0, 2 minimize, 3 rerun
  const char *harm = kind == 1 ? "this `run 0` reports energies/forces on charges of ANOTHER geometry and NEVER re-solves"
                   : kind == 2 ? "the minimizer's first energy/force evaluation uses charges of ANOTHER geometry"
                   : kind == 3 ? "this rerun frame reports energies/forces on charges of ANOTHER geometry (rerun never "
                                 "solves at a run-boundary setup)"
                   : "the setup energy/forces (and the first half-step) use charges of ANOTHER geometry; the first "
                     "in-loop step re-solves";
  // WARNING: allow mode everywhere, and `run N > 0` by default (the stale charges are not the result there).
  if (setup_skip_allow || kind == 0) {
    if (setup_skip_allow && qpos_allow_warned) { qpos_allow_quiet++; return; }   // rerun: once per rerun, not per frame
    if (setup_skip_allow) qpos_allow_warned = 1;
    if (comm->me == 0)
      error->warning(FLERR, "samqeq: setup solve SKIPPED at run-boundary step {} but the atoms MOVED since {} ({}): {}{} "
                            "-- {}; `reset_timestep 0` before the run re-solves at the setup",
                     update->ntimestep, since, what, harm, route,
                     setup_skip_allow ? fmt::format("kept by `fix_modify {} setup_skip allow`", id)
                                      : std::string("*** STALE SETUP CHARGES *** (an ERROR under `run 0`, minimize and "
                                                    "rerun)"));
    return;
  }
  error->all(FLERR, "samqeq: setup solve REFUSED at run-boundary step {}: the atoms MOVED since {} ({}), and a setup at "
                    "step > 0 does not solve the charges: {}{}. Typical cause: `read_dump` (it resets the step to "
                    "the frame's), displace_atoms, change_box, `set` x/y/z, create/delete_atoms, `rerun`. "
                    "Cure: `reset_timestep 0` before the run (in a frozen-snapshot loop also `fix_modify {} aspc off`, so each "
                    "frame is an independent converged solve). To use the stored charges deliberately (e.g. read WITH the frame by `read_dump ... q` / "
                    "`rerun ... q`), or for a known false alarm (HOWTO 02): `fix_modify {} setup_skip allow` (warns instead)",
             update->ntimestep, since, what, harm, route, id, id);
}

/* The setup-skip guard cannot see a fix DEFINED after the geometry moved -- read_data ->
   `read_dump ... box yes` (the step becomes the frame's) -> `fix qeq/sam` -> `run 0`: the ctor's record_qpos(0) takes the
   dumped positions as the ones the data-file charges belong to, setup_resolve = (step > 0) skips the solve, and the guard
   compares the reference with itself. Silent: one run reported pe -361.57 eV against -375.80 solved. Rule: the
   FIRST setup of a fix CREATED at step > 0 (ctor_step > 0) SOLVES (setup_force_solve raised for that setup only) unless
     - this fix's own restart state was restored (FixQEqSam::restart / unpack_restart ran: Modify::add_fix matched the
       fix ID+style in a read_restart file) -> a genuine continuation stays warm, byte-identical to before, or
     - the deck said the run-boundary solve setting explicitly (yes solves anyway; NO = "trust the present charges",
       the documented opt-out for `read_dump ... q` decks), or `setup_skip allow`.
   The rule keys on the CREATION step, not on the
   first setup's step. A fix created at step 0 has a valid ctor reference (the data/`set` charges at those positions), so
   create -> read_dump (step 800) -> run 0 / minimize / rerun must stay a guard REFUSAL, not become a silent solve.
   Step 0 (incl. `reset_timestep 0` after read_dump) solves as before and is not touched. Later setups are untouched (the
   skip guard owns them). Collective: setup_pre_force on every rank; the restored flag is rank-local (unpack_restart
   runs only where atoms live) and MAX-reduced. The Kokkos fix calls this ahead of its own setup_skip_guard.*/
void FixQEqSam::late_fix_first_setup()
{
  if (late_first_solve) { setup_force_solve = 0; late_first_solve = 0; }   // the next setup without a post_run: a rerun frame
                                                                        // or a run that threw (library mode)
  if (first_setup_seen) return;
  first_setup_seen = 1;
  if (ctor_step <= 0 || update->ntimestep <= 0) return;   // created at step 0 -> the skip guard owns it
  int restored = restart_restored;
  MPI_Allreduce(MPI_IN_PLACE, &restored, 1, MPI_INT, MPI_MAX, world);
  if (restored || setup_skip_allow) return;
  // a remapped header-0 deck already solves at every run-boundary setup (lr0_remap_ss raised setup_force_solve for the
  // whole run). Raising late_first_solve on top would LOWER it again at the next rerun frame / post_run, i.e. stop the
  // gas-route behaviour the remap default keeps. Nothing is skipped: this setup solves either way.
  if (lr0_remap_ss) return;
  setup_force_solve = 1; late_first_solve = 1;
  if (comm->me == 0)
    utils::logmesg(lmp, "samqeq: late-defined fix: first setup at step {} SOLVES the charges (fix {} was defined at "
                        "step > 0 and no restart state of it was restored, so the stored atom->q need not belong to these "
                        "positions)\n",
                   update->ntimestep, id);
}

/* ----------------------------------------------------------------------
   WARN when an AUTO-calibrated recip_self is far from the
   exact Ewald self-term 2g/sqrt(pi), and when the PPPM mesh it was measured on is coarse. Called from the tail of
   finish_recip_self(), i.e. ONLY for a calibrated scalar (pair K, lone K or legacy pair): a pinned literal (`recip_self
   <raw>`) and `recip_self peratom` never reach finish_recip_self, so they can trigger neither warning (a pin is identical on
   every leg by construction; peratom is the exact per-atom K_ii - xi at any mesh, so neither carries the leg-to-leg
   calibration difference this guards against -- the mesh's off-diagonal accuracy is PPPM's own `accuracy` estimate).
   WHAT HAPPENED: an energy-difference deck on an auto mesh 4x3x40 (h ~3 A, g 0.30) calibrated 0.32013 raw for the complex
   (-5.4 %) and 0.33682 for the water (-0.5 %), both on that AUTO mesh, against 2g/sqrt(pi) = 0.338514; recip_self enters pe
   at first order (1/2 qqrd2e c Sum q^2), so E_int came out +10.5 kJ/mol instead of -0.56. With the mesh PINNED the water-only
   leg took the O-H pair route (0.33672) and the legs still differed by +1.48 kJ/mol. Nothing was printed in either case, and
   such a pinned-mesh case stays silent here when h <= 1 A (both values well inside 2 %): these warnings are necessary,
   not sufficient -- the guard for energy differences is a pinned mesh plus `recip_self peratom` or one literal on every leg.
   TOLERANCE 2 % on |c/(2g/sqrt(pi)) - 1|, from this file's own documented biases: (a) a converged-mesh PAIR estimator sits
   at 2g/sqrt(pi) + C_bar, the probe pairs' periodic-image curvature, -2.2e-3 raw = -0.65 % for the in-plane 2.83 A pair of
   a test slab (finish_recip_self continuity comment); (b) the lone/peratom value has no C_bar, only the sub-grid term,
   <= 1e-2 relative even at h ~ 2.5 A (calibrate_recip_self_lone comment); (c) an 18.77 A water box on a 25^3 mesh (h 0.75 A)
   measures 0.33822 = -0.09 %. The largest documented legitimate pair bias, +3.4 % for a 10 A pair in a 30 A box, needs on
   the K route a 2.5-spacing window >= 10 A, i.e. h >= 4 A, which the coarse-mesh warning names anyway. The LEGACY pair route
   (`recip_probes 0`) has NO distance window: with a sparse group (ions only) its partner can sit ~10 A away on a FINE mesh and
   carry that +3.4 %, so the deviation warning can fire on a converged mesh there -- correctly (the value is then set by the
   probe pair, not the physics), and its text says so. 2 % is also the code's existing
   "different model" line (continuity jump / drift abort). Larger deviations come from mesh truncation of the Gaussian (-21.9 %
   at h*g 1.81, review) and, on the legacy route, from a far partner -- either way the value is set by the mesh and the
   probe atoms, not by the physics, and it differs between systems.
   COARSE MESH h = max over x/y/z of (box edge length, slab-extended z under EW3DC) / mesh points > 1 A (the notice's
   number; an 18.77 A water box on a 25^3 mesh sits at 0.75 A). Skipped in lj units (no Angstrom scale). A coarse
   mesh with a small deviation still warns: the water leg of such a test was -0.5 % on the coarse mesh, and it is the
   DIFFERENCE between legs' routes that biases E_int. Both are once per mesh-count signature per fix instance (an NPT
   re-calibration at fixed counts does not re-warn); each kind then passes warn_budget(4, 100): the first 4 such warnings
   per fix instance print, then every 100th. Rank 0 prints; all inputs are
   rank-uniform (rs is Bcast and consensus-checked, mesh and box are global). Log text only: no numerical path reads any of this.
-------------------------------------------------------------------------*/
void FixQEqSam::note_recip_self_quality(double rs, int nprobe, int route)
{
  constexpr double SELFTERM_DEV_TOL = 0.02;   // relative |c/(2g/sqrt(pi)) - 1|, see above
  constexpr double COARSE_MESH_H_MAX   = 1.0;    // Angstrom
  if (!force->kspace || !lr_pppm || !std::isfinite(rs)) return;
  const double g = force->kspace->g_ewald;
  const int nx = lr_pppm->nx_pppm, ny = lr_pppm->ny_pppm, nz = lr_pppm->nz_pppm;
  if (!(g > 0.0) || nx <= 0 || ny <= 0 || nz <= 0) return;
  if (nx != meshwarn_nx || ny != meshwarn_ny || nz != meshwarn_nz) {      // a new mesh re-arms both warnings
    meshwarn_nx = nx; meshwarn_ny = ny; meshwarn_nz = nz; meshwarn_dev_done = 0; meshwarn_h_done = 0;
  }
  const double exact = 2.0*g/MY_PIS;
  const double dev = rs/exact - 1.0;
  // grid spacing along each cell edge (pppm/samqeq refuses triclinic today; the edge-length branch is a harmless guard)
  const double slab = (force->kspace->slabflag == 1) ? force->kspace->slab_volfactor : 1.0;
  double la = domain->xprd, lb = domain->yprd, lc = domain->zprd;
  if (domain->triclinic) {
    lb = sqrt(domain->xy*domain->xy + domain->yprd*domain->yprd);
    lc = sqrt(domain->xz*domain->xz + domain->yz*domain->yz + domain->zprd*domain->zprd);
  }
  const double ang = (force->angstrom > 0.0) ? force->angstrom : 1.0;
  const double hx = la/nx/ang, hy = lb/ny/ang, hz = lc*slab/nz/ang;
  const double h = std::max(hx, std::max(hy, hz));
  const bool lj = (strcmp(update->unit_style, "lj") == 0);
  const std::string rstr = recip_route_str(route, nprobe);

  if (fabs(dev) > SELFTERM_DEV_TOL && !meshwarn_dev_done) {
    meshwarn_dev_done = 1;
    if (warn_budget(nwarn_mesh_dev, 4, 100) && comm->me == 0)
      error->warning(FLERR, "samqeq: recip_self AUTO calibration {:.5f} raw ({}) is {:+.2f}% from the exact Ewald "
                            "self-term 2g/sqrt(pi) = {:.5f} raw (g_ewald {:.5f}, mesh {}x{}x{}, max grid spacing h = "
                            "{:.3f}{}) -- beyond the 2% any converged-mesh K-route bias reaches (the LEGACY pair route, "
                            "`recip_probes 0`, has no distance window: a far partner carries up to a few % of periodic-image "
                            "curvature even on a fine mesh), so the value is set by the mesh, the route and the probe atoms "
                            "and differs between systems. It enters the solve diagonal and pe at "
                            "first order (1/2*qqrd2e*(c - 2g/sqrt(pi))*Sum q^2; {:+.4f} eV/e^2 here): ENERGY DIFFERENCES "
                            "between separately calibrated runs are biased (one energy-difference test, 4x3x40 mesh: -5.4% vs "
                            "-0.5% between legs, E_int +10.5 instead of -0.56 kJ/mol). For differences pin `kspace_modify "
                            "mesh ... gewald ...` and use `fix_modify {} recip_self peratom` (host) or one literal "
                            "`recip_self <raw>` on every leg [once per mesh; first 4, then every 100th]",
                     rs, rstr, 100.0*dev, exact, g, nx, ny, nz, h, lj ? " sigma" : " A",
                     (rs - exact)*force->qqrd2e/ev_scale, id);
  }
  if (!lj && h > COARSE_MESH_H_MAX && !meshwarn_h_done) {
    meshwarn_h_done = 1;
    if (warn_budget(nwarn_mesh_h, 4, 100) && comm->me == 0)
      error->warning(FLERR, "samqeq: recip_self AUTO calibration on a COARSE PPPM mesh {}x{}x{}: max grid spacing h = "
                            "{:.3f} A (x/y/z {:.3f}/{:.3f}/{:.3f} A{}) > 1 A; recip_self {:.5f} raw is {:+.2f}% from "
                            "2g/sqrt(pi) = {:.5f} ({}). On a coarse mesh the auto value depends on the route and the probe "
                            "atoms, so two systems calibrate differently even when each looks close (one energy-difference test "
                            "at h ~3 A: legs -5.4% and -0.5%, E_int off by +11 kJ/mol). For energy differences pin a finer "
                            "mesh (`kspace_modify mesh ... gewald ...`, h <~ 1 A) and use `fix_modify {} recip_self "
                            "peratom` or one literal `recip_self <raw>` on every leg [once per mesh; first 4, then "
                            "every 100th]",
                     nx, ny, nz, h, hx, hy, hz, slab != 1.0 ? ", z slab-extended" : "", rs, 100.0*dev, exact, rstr, id);
  }
}

/* ==================== INDEFINITE charge-operator warning, every deck ====================
   The motivating case (benzene/graphite, lr_ewald 2: Lanczos lambda_min -8.24 eV/e^2, the solve sat on a saddle with wrong-sign charges or
   near a pole where the x4 ridge engaged). Appended at the end of the file so that no FLERR line moves.

   WHEN. At the first qeq_solve of a run (init() re-arms indef_done), with `indefcheck on`
   (the default), unless the previous check was fewer than `every` (default 10000) steps earlier at the same or a later
   timestep (indef_due: a `run 0` FD loop or a chain of short runs pays for one check, not one per run).
   WHERE. qeq_solve is the charge-form route: lr_ewald 1|2 (plain lr and Route B), and every sub-path
   inside it -- the adaptive-ridge CG, `ridge eig`, the local ridge, MINRES (the MINRES saddle solver and the auto-fallback),
   ASPC / warm starts, quartic (the operator at the iteration-0 diagonal),
   fragment offsets, ionfield (they change the RHS, not the operator), and the
   Kokkos device solve (lanczos_matvec is the device matvec there). The estimator multiplies exactly the operator those
   solves invert (qeq_matvec: diagonal + CSR + reciprocal, projected). Routes that solve something else print ONE log line
   per run instead (indef_route_note): lr_ewald 0 (gas ACKS2 saddle), lr_ewald 3 (gated ACKS2 saddle), bondsoft 1 (ACKS2
   bond-softness saddle), and legacy XL (charges propagated, no BO solve in the run's
   first step).
   WHAT. lambda_min comes from the EXISTING estimator, estimate_lambda_min (bare projected operator, ridge 0, the
   convergence test, the deterministic sin(0.7 tag + 0.3) start vector -- no RNG anywhere), run with the check's own
   settings: min 24 steps, tol 1e-6 eV/e^2, at most `indefcheck maxsteps` (default 1000) steps; the deck's `ridge eig`
   m / tol / mmax / conv are saved and restored around the call. It is diagnostic only:
   - the estimator runs on PRIVATE scratch (the q_p/q_d/q_q pointers are swapped to local vectors and swapped back), and
     every member it writes (lmin_steps/resid/conv/ncalls, ridge_cur, ridge_local) is restored; lmin_quiet mutes its
     own log lines and warnings, so a `ridge eig` deck still gets its first-estimate line from its own estimate;
   - add_reciprocal writes atom->q and restores it bitwise, and uses qsave/prec as scratch (every reader writes its own
     slots first); both are saved and restored over the local rows here anyway;
   - atom->q, the solve's warm-start/ASPC history, lmin_cache/lmin_step and every counter the solve reads are untouched.
   Only when lambda_min < 0 does a second pass re-run the same recurrence for exactly the steps the estimator took (the
   same operations in the same order: the same tridiagonal) storing the Lanczos vectors, to form the Ritz vector of the
   lowest mode and name its dominant atoms and types. A Ritz value < 0 is a Rayleigh quotient < 0, i.e. a CERTIFICATE of
   indefiniteness whether or not the estimate converged; a non-negative value that did not converge within maxsteps is
   reported as a log line (no WARNING: no negative mode was found, but definiteness is not certified). The vector store is
   skipped above 512 MB on any rank.*/
static void tridiag_ritz_vec(const double *d, const double *e, int n, double theta, double scale, std::vector<double> &y)
{
  // inverse iteration on (T - sigma), sigma just below theta: three sweeps of the tridiagonal Thomas solve (as in
  // tridiag_ritz_last, which returns only |y_n|); y = the normalised Ritz eigenvector of the n x n tridiagonal
  y.assign(n, 1.0);
  if (n <= 1) return;
  const double sc = (scale > 0.0) ? scale : 1.0;
  const double tiny = 1.0e-14*sc;
  const double sigma = theta - 1.0e-12*sc;
  std::vector<double> c(n, 0.0), z(n, 0.0);
  for (int sweep = 0; sweep < 3; sweep++) {
    double piv = d[0] - sigma; if (fabs(piv) < tiny) piv = (piv < 0.0) ? -tiny : tiny;
    c[0] = e[0]/piv; z[0] = y[0]/piv;
    for (int i = 1; i < n; i++) {
      piv = (d[i] - sigma) - e[i-1]*c[i-1]; if (fabs(piv) < tiny) piv = (piv < 0.0) ? -tiny : tiny;
      if (i < n-1) c[i] = e[i]/piv;
      z[i] = (y[i] - e[i-1]*z[i-1])/piv;
    }
    for (int i = n-2; i >= 0; i--) z[i] -= c[i]*z[i+1];
    double nrm = 0.0; for (int i = 0; i < n; i++) nrm += z[i]*z[i];
    nrm = sqrt(nrm); if (!(nrm > 0.0) || !std::isfinite(nrm)) return;
    for (int i = 0; i < n; i++) y[i] = z[i]/nrm;
  }
}

/* the hold test: marks this run as handled and says whether the check (or a route note) is due now. Rank-uniform: every
   operand is a deck setting or update->ntimestep.*/
bool FixQEqSam::indef_due()
{
  indef_done = 1;
  if (!indefcheck_on) return false;
  const bigint st = update->ntimestep;
  if (indef_last_step >= 0 && indef_every > 0 && st >= indef_last_step && st - indef_last_step < indef_every) return false;
  indef_last_step = st;
  return true;
}

void FixQEqSam::indef_route_note(const char *route)
{
  if (!indef_due() || comm->me != 0) return;
  utils::logmesg(lmp, "samqeq: indefcheck: not run on this route ({}) at step {}: the Lanczos lambda_min estimator multiplies "
                      "the charge-form projected operator, which is not the operator this route solves, so definiteness "
                      "is not checked (`fix_modify {} indefcheck off` drops this line)\n", route,
                 update->ntimestep, id);
}

void FixQEqSam::indef_check()
{
  if (!indef_due()) return;
  const int nmax = atom->nmax, nlocal = atom->nlocal;
  int *mask = atom->mask, *type = atom->type; tagint *tag = atom->tag;
  const double t0 = platform::walltime();

  // ---- private scratch + saved state (nothing the solve reads may change) ----
  std::vector<double> sp(nmax, 0.0), sd(nmax, 0.0), sq(nmax, 0.0);
  std::vector<double> keep_qsave(nlocal, 0.0), keep_prec(nlocal, 0.0);
  for (int i = 0; i < nlocal; i++) { keep_qsave[i] = qsave[i]; keep_prec[i] = prec[i]; }
  double *sv_p = q_p, *sv_d = q_d, *sv_q = q_q;
  const double sv_rcur = ridge_cur; const bool sv_local = ridge_local;
  const int sv_steps = lmin_steps, sv_conv = lmin_conv; const double sv_resid = lmin_resid;
  const bigint sv_ncalls = lmin_ncalls;
  const int sv_lconv = lanczos_conv, sv_lmmax = lanczos_mmax; const double sv_ltol = lanczos_tol;
  q_p = sp.data(); q_d = sd.data(); q_q = sq.data();
  ridge_local = false;                               // the BARE operator: scalar ridge 0 (estimate_lambda_min zeroes ridge_cur)
  lanczos_conv = 1; lanczos_tol = 1.0e-6*ev_scale; lanczos_mmax = indef_maxsteps;   // the check's own settings

  lmin_quiet = 1;
  const double lmin = estimate_lambda_min(24);
  lmin_quiet = 0;
  const int steps = lmin_steps, conv = lmin_conv; const double resid = lmin_resid;
  lanczos_conv = sv_lconv; lanczos_tol = sv_ltol; lanczos_mmax = sv_lmmax;
  const double t_est = platform::walltime() - t0;

  // ---- lowest mode (only when indefinite): re-run the same recurrence for `steps` steps, storing the vectors ----
  const int ntypes = atom->ntypes;
  std::vector<double> tw(ntypes + 1, 0.0);           // per-type weight of the mode
  const int TOPK = 5;
  std::vector<double> top_all;                       // rank 0: nprocs*TOPK*4 (weight, tag, type, solve diagonal)
  int mode_ok = 0; double rq = 0.0;
  if (lmin < 0.0 && steps > 0) {
    double mb = 8.0e-6*(double) nlocal*(double) steps, mbmax = 0.0;
    MPI_Allreduce(&mb, &mbmax, 1, MPI_DOUBLE, MPI_MAX, world);
    if (mbmax <= 512.0) {
      mode_ok = 1;
      std::vector<double> V((size_t) steps*(size_t) (nlocal > 0 ? nlocal : 1), 0.0);
      std::vector<double> ad(steps, 0.0), bo(steps, 0.0);
      double *vprev = q_p, *vcur = q_d, *w = q_q;
      ridge_cur = 0.0;
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; vcur[i] = (mask[i]&groupbit) ? sin(0.7*(double)tag[i]+0.3) : 0.0; }
      project_neutral(vcur);
      double nrm = sqrt(qeq_dot(vcur, vcur));
      double inv = (nrm > 1.0e-300) ? 1.0/nrm : 0.0;
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit){ vcur[i]*=inv; vprev[i]=0.0; } }
      double bprev = 0.0; int mm = 0;
      for (int j = 0; j < steps; j++) {
        for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if (i < nlocal && (mask[i]&groupbit)) V[(size_t) j*nlocal + i] = vcur[i]; }
        lanczos_matvec(vcur, w);
        double aj = qeq_dot(vcur, w);
        ad[j] = aj; mm = j+1;
        for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit) w[i] -= aj*vcur[i] + bprev*vprev[i]; }
        project_neutral(w);
        double bj = sqrt(qeq_dot(w, w));
        bo[j] = bj;
        if (bj < 1.0e-10*ev_scale || j == steps - 1) break;
        double ib = 1.0/bj;
        for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if(mask[i]&groupbit){ vprev[i]=vcur[i]; vcur[i]=w[i]*ib; } }
        bprev = bj;
      }
      const double th = tridiag_lambda_min(ad.data(), bo.data(), mm);
      double tn = 0.0;
      for (int i = 0; i < mm; i++) { const double r = fabs(ad[i]) + (i > 0 ? fabs(bo[i-1]) : 0.0) + fabs(bo[i]); if (r > tn) tn = r; }
      std::vector<double> y;
      tridiag_ritz_vec(ad.data(), bo.data(), mm, th, tn, y);
      double *x = q_p;                                 // the Ritz vector (local rows), ghosts zeroed
      for (int i = 0; i < nmax; i++) x[i] = 0.0;
      for (int j = 0; j < mm; j++) { const double yj = y[j];
        for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if (i < nlocal && (mask[i]&groupbit)) x[i] += yj*V[(size_t) j*nlocal + i]; } }
      project_neutral(x);
      const double xx = qeq_dot(x, x);
      lanczos_matvec(x, w);                            // Rayleigh quotient of the Ritz vector: the mode check
      rq = (xx > 0.0) ? qeq_dot(x, w)/xx : 0.0;
      std::vector<double> loc(TOPK*4, 0.0);            // local top-K by weight (weight, tag, type, diagonal); weight 0 = empty
      for (int ii=0; ii<nn; ii++){ int i=ilist[ii]; if (i >= nlocal || !(mask[i]&groupbit)) continue;
        const double wi = (xx > 0.0) ? x[i]*x[i]/xx : 0.0;
        tw[type[i]] += wi;
        int k = TOPK - 1;
        if (wi <= loc[4*k]) continue;
        while (k > 0 && wi > loc[4*(k-1)]) { for (int c = 0; c < 4; c++) loc[4*k+c] = loc[4*(k-1)+c]; k--; }
        loc[4*k] = wi; loc[4*k+1] = (double) tag[i]; loc[4*k+2] = (double) type[i]; loc[4*k+3] = etaloc_diag_of(i); }
      MPI_Allreduce(MPI_IN_PLACE, tw.data(), ntypes + 1, MPI_DOUBLE, MPI_SUM, world);
      if (comm->me == 0) top_all.assign((size_t) comm->nprocs*TOPK*4, 0.0);
      MPI_Gather(loc.data(), TOPK*4, MPI_DOUBLE, comm->me == 0 ? top_all.data() : nullptr, TOPK*4, MPI_DOUBLE, 0, world);
    }
  }

  // ---- restore every piece of state the estimate or the mode pass touched ----
  q_p = sv_p; q_d = sv_d; q_q = sv_q;
  ridge_cur = sv_rcur; ridge_local = sv_local;
  lmin_steps = sv_steps; lmin_conv = sv_conv; lmin_resid = sv_resid; lmin_ncalls = sv_ncalls;
  for (int i = 0; i < nlocal; i++) { qsave[i] = keep_qsave[i]; prec[i] = keep_prec[i]; }
  const double t_all = platform::walltime() - t0;
  if (steps <= 0) return;                            // empty group / zero start vector: nothing to report

  if (comm->me != 0) return;
  const double es = (ev_scale > 0.0) ? ev_scale : 1.0;
  const std::string cstat = conv ? fmt::format("CONVERGED, Ritz residual {:.2e}", resid / es)
                                 : fmt::format("NOT CONVERGED at maxsteps {}", indef_maxsteps);
  if (lmin >= 0.0) {
    if (conv)
      utils::logmesg(lmp, "samqeq: indefcheck: lambda_min {:.10g} eV/e^2 after {} Lanczos steps ({}) at step {}: the "
                          "constrained charge operator is positive definite; {:.2f} s wall (`fix_modify {} "
                          "indefcheck off` skips it)\n", lmin / es, steps, cstat, update->ntimestep, t_est, id);
    else
      utils::logmesg(lmp, "samqeq: indefcheck: lambda_min <= {:.10g} eV/e^2 after {} Lanczos steps ({}) at step {}: no "
                          "negative mode found, but positive definiteness is NOT certified (a Ritz value is an upper bound; "
                          "`fix_modify {} indefcheck on maxsteps <n>` to settle it); {:.2f} s wall\n",
                     lmin / es, steps, cstat, update->ntimestep, id, t_est);
    return;
  }
  std::string types_s, atoms_s;
  if (mode_ok) {
    std::vector<std::pair<double,int>> tv;
    for (int t = 1; t <= ntypes; t++) if (tw[t] > 0.0) tv.emplace_back(tw[t], t);
    std::sort(tv.begin(), tv.end(), [](const std::pair<double,int> &a, const std::pair<double,int> &b)
              { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    for (size_t k = 0; k < tv.size() && k < 3; k++)
      types_s += fmt::format("{}type {} {:.1f}% (eta {:.4g})", k ? ", " : "", tv[k].second, 100.0*tv[k].first,
                             eta[tv[k].second] / es);
    std::vector<int> idx;
    for (int k = 0; k < (int) (top_all.size()/4); k++) if (top_all[4*k] > 0.0) idx.push_back(k);
    std::sort(idx.begin(), idx.end(), [&](int a, int b)
              { return top_all[4*a] > top_all[4*b] || (top_all[4*a] == top_all[4*b] && top_all[4*a+1] < top_all[4*b+1]); });
    for (size_t k = 0; k < idx.size() && k < (size_t) TOPK; k++) { const double *r = &top_all[4*idx[k]];
      atoms_s += fmt::format("{}tag {} (type {}, {:.1f}%, diag {:.4g})", k ? ", " : "", (bigint) r[1], (int) r[2], 100.0*r[0],
                             r[3] / es); }
  }
  const std::string mode_s = mode_ok
    ? fmt::format("Lowest mode (Ritz vector, Rayleigh quotient {:.6g} eV/e^2; weight x_i^2): {}; atoms {}.", rq / es,
                  types_s, atoms_s)
    : std::string("Lowest mode not resolved (Lanczos vector store > 512 MB on a rank).");
  const std::string diag_s = lr_etaloc ? fmt::format(", or `fix_modify {} etaloc diagonal off`", id) : std::string();
  if (ridge_mode == 2 && sv_lconv) {
    // `ridge eig` with its convergence test on: the deck already regularises this operator. One log line, not a WARNING.
    utils::logmesg(lmp, "samqeq: indefcheck: the constrained charge operator is INDEFINITE at step {} (Lanczos lambda_min "
                        "{:.10g} eV/e^2 after {} steps, {}); `ridge eig` regularises it. {} {:.2f} s wall\n", update->ntimestep, lmin / es, steps, cstat, mode_s, t_all);
    return;
  }
  error->warning(FLERR, "samqeq: indefcheck: the constrained charge operator is INDEFINITE at step {} (Lanczos lambda_min "
                        "{:.10g} eV/e^2 after {} steps, {}; a negative Ritz value certifies it): the charge solve is a "
                        "SADDLE, not a minimum, so the charges may be unphysical (wrong sign inside a molecule, or a runaway "
                        "near a pole), and if a ridge engages the forces match pe + the ridge energy, not pe. {} Remedies: "
                        "raise eta on the dominant types, or regularise the solve to positive definite (`fix_modify {} ridge "
                        "eig <floor>`, floor > 0){}. {:.2f} s wall; skip with `fix_modify {} indefcheck off`",
                 update->ntimestep, lmin / es, steps, cstat, mode_s, id, diag_s, t_all, id);
}


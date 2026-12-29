/* ----------------------------------------------------------------------
   fix_qeq_sam_kokkos.cpp — KOKKOS-aware fix qeq/sam.

   See fix_qeq_sam_kokkos.h. This milestone makes samQEq RUN under -sf kk:
   native Kokkos neighbor lists (no copy_to_cpu crash) mirrored to host each
   solve so the inherited CPU charge solve + CPU PPPMSamqeq reciprocal run
   unchanged. No GPU solve speedup yet (that is the next milestone). Not
   bit-identical to the plain CPU fix: the full-list neighbor order differs
   from the newton-off half list, so the iterative solve converges to the
   same physical charges within tolerance, not byte-for-byte.
----------------------------------------------------------------------*/

#include "fix_qeq_sam_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "platform.h"   // platform::walltime for the phase timers
#include "min.h"        // update->minimize->neval (stored-H key under a minimize)
#include "update.h"     // update->ntimestep (the once-per-step stored-H stamp)
#include "pppm_samqeq_kokkos.h"   // device reciprocal for lr_ewald==3
#include "utils.h"

#include <cfloat>   // DBL_MAX (device runaway metric)
#include <cmath>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>   // std::make_pair for the subview transfers in qeq_matvec_device

using namespace LAMMPS_NS;
using namespace FixConst;

/* ----------------------------------------------------------------------*/

template<class DeviceType>
FixQEqSamKokkos<DeviceType>::FixQEqSamKokkos(LAMMPS *lmp, int narg, char **arg) :
  FixQEqSam(lmp, narg, arg)
{
  kokkosable = 1;
  atomKK = (AtomKokkos *) atom;
  // ★ Host execution space: this milestone runs the charge solve on the HOST
  // (we mirror the kokkos neighbor list down and use the inherited CPU solve +
  // CPU PPPM). It must NOT be Device — with execution_space=Device the framework
  // auto-marks q modified on the DEVICE after the fix while our solve marked it
  // modified on the HOST, tripping DualView "concurrent host+device modification
  // of atom:q". Host execution => the framework's sync(Host,read)/modified(Host,
  // modify) bookkeeping is consistent with our host write; q is pushed to device
  // before the next kk kernel. (a device solve moves the solve on-device and
  // switch this back to ExecutionSpaceFromDevice<DeviceType>.)
  execution_space = Host;

  // host charge solve reads these; q is what we modify. forward_comm_device
  // left 0 so CommKokkos::forward_comm(Fix*) uses the host fallback for the
  // solve's ghost-charge comm on the host arrays we sync here.
  datamask_read = X_MASK | V_MASK | F_MASK | Q_MASK | MASK_MASK | TYPE_MASK |
                  TAG_MASK | MOLECULE_MASK | SPECIAL_MASK;   // SPECIAL for `etaloc edges topology` (host lists)
  datamask_modify = Q_MASK;
  // the base ctor recorded the reference configuration from the HOST x/image, which can trail the device
  // after an earlier Kokkos run -- re-record after a host sync (collective, like the base call).
  atomKK->sync(Host, X_MASK | IMAGE_MASK);
  record_qpos(0);
}

/* ----------------------------------------------------------------------*/

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::init()
{
  FixQEqSam::init();   // makes the two neighbor requests (id 0 = charge solve, id 1 = local levels)
  // FixQEqSam::init() runs lr0_ewald_remap() FIRST, so every lr_ewald read below (the molecule fence) and at run
  // time (device_eligible, the eksp_kk binds in upload_device_state / run_device_bicgstab / BiCGStab) sees the effective
  // route. A run that un-remaps (header 0, kspace dropped) nulls eksp; drop the device alias with it, since the binds only
  // ever SET eksp_kk from a non-null eksp and the timing report reads it (no deck without a remap reaches this: eksp
  // is null from the ctor on, or non-null on every Ewald run).
  if (!eksp) eksp_kk = nullptr;
  // FixQEqSam::init() just (re)built the host Slater J(r) tables (build_slater_tables(), active
  // in SHIELD_SLATER mode only) -> the device copy the H functors read is now stale by construction.
  // Same for the rest of the per-RUN device state: a fix_modify between runs can have changed the
  // shielding mode/lambda, and Neighbor::init() resets lastcall to -1, which would otherwise let a
  // stale neighbor-list mirror from the previous run look current here.
  slater_dev_stale = true;
  kernel_dev_stale = true;
  uds_types_done = false;   // per-type device constants are re-uploaded once per run
  molinv_dev_stale = true;
  mirror_stamp = -2; mirror_nmax = -1; mirror_inum = -1; mirror_inum_f = -1;
  // the device stored H (d_Hval) is per-RUN state too: a fix_modify between runs can change the kernel it was
  // built with, and every run setup rebuilds (and on the GPU reorders) the neighbour slots it is indexed by. Before
  // this re-arm a second setup that solved at the step of the last build (run 0; run 0) reused run-1 H.
  hmat_step = -1; hmat_nbuild = -1; hmat_neval = -1; hmat_alpha = -1.0; hmat_stale = true;

  // the host fix supports molecule-free (atom_style charge) via the one-global-fragment projector,
  // but the kk device paths (project_neutral_device and its self-check) index k_molecule unconditionally
  // — fence until the device projector learns the fallback. Use fix qeq/sam (host) for bare solids.
  if (lr_ewald && !atom->molecule_flag)
    error->all(FLERR, "fix qeq/sam/kk long-range: molecule-free (atom_style charge) systems are "
                      "host-only for now; use fix qeq/sam");

  // Make both requests native KOKKOS requests (a plain CPU request crashes the
  // kk neighbor build: copy_to_cpu null listcopy). The kk neighbor machinery
  // then builds them from the pair styles' FULL kokkos list:
  //   id 0 (charge solve): keep its HALF/newton-off geometry (do NOT enable_full)
  //     -> built via the kk halffull/newtoff path, EXACTLY mirroring the CPU fix
  //     list. compute_H needs the half list (each local pair ONCE); a full list
  //     stores every local pair twice -> doubled off-diagonals -> indefinite H
  //     -> huge ridge + wrong charges (the bug this fixes).
  //   id 1 (local levels): FULL (compute_local_levels needs the complete cluster).
  const bool on_host = std::is_same_v<DeviceType, LMPHostType> &&
                       !std::is_same_v<DeviceType, LMPDeviceType>;
  const bool on_device = std::is_same_v<DeviceType, LMPDeviceType>;
  for (int id = 0; id <= 1; ++id) {
    if (auto *r = neighbor->find_request(this, id)) {
      r->set_kokkos_host(on_host);
      r->set_kokkos_device(on_device);
      if (id == 1) r->enable_full();   // levels list only; charge-solve stays half/newton-off
    }
  }

  atomKK->sync(Host, Q_MASK);
}

/* ----------------------------------------------------------------------*/

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::init_list(int id, NeighList *ptr)
{
  // base routes id 0 -> list (charge solve), id 1 -> list_full (local levels)
  FixQEqSam::init_list(id, ptr);
}

/* ----------------------------------------------------------------------*/

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::sync_before_solve()
{
  atomKK->sync(Host, datamask_read);
}

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::modified_after_solve()
{
  atomKK->modified(Host, datamask_modify);
  // host position-force helpers (etaloc, gate) write atom->f on the host. datamask_modify
  // is Q only, so without this mark VerletKokkos's device F (cleared in force_clear, marked device-modified) wins
  // the next sync and those forces are silently dropped.
  if (host_f_dirty) { atomKK->modified(Host, F_MASK); host_f_dirty = 0; }
}

/* ----------------------------------------------------------------------
   mirror one native Kokkos neighbor list's device views to host and fill its
   legacy CPU ilist/numneigh/firstneigh (backed by fix-owned buffers) so the
   inherited host solve can traverse it. A controlled copy_to_cpu.
-------------------------------------------------------------------------*/

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::alias_one(NeighList *klist, std::vector<int> &h_ilist,
                                            std::vector<int> &h_numneigh, std::vector<int> &h_neigh,
                                            std::vector<int *> &h_first, int *&sav_ilist,
                                            int *&sav_numneigh, int **&sav_first, bool refresh)
{
  if (!klist) return;
  auto *kk = static_cast<NeighListKokkos<DeviceType> *>(klist);
  const int inum = klist->inum;

  // perf: the buffers below are still valid from a previous call in the same neighbor-build
  // epoch (see the mirror-cache comment in the header) — swap the pointers and skip the copies.
  if (!refresh) {
    sav_ilist = klist->ilist;
    sav_numneigh = klist->numneigh;
    sav_first = klist->firstneigh;
    klist->ilist = h_ilist.data();
    klist->numneigh = h_numneigh.data();
    klist->firstneigh = h_first.data();
    return;
  }

  auto hv_ilist = Kokkos::create_mirror_view_and_copy(LMPHostType(), kk->d_ilist);
  auto hv_numneigh = Kokkos::create_mirror_view_and_copy(LMPHostType(), kk->d_numneigh);
  auto hv_neighbors = Kokkos::create_mirror_view_and_copy(LMPHostType(), kk->d_neighbors);

  // numneigh/firstneigh are indexed by ATOM index (i = ilist[ii]); size by
  // atom->nmax which is >= any local/ghost index (the list-view extent can be
  // smaller than the index range the inherited solve touches -> overflow).
  const int nslots = atom->nmax;
  const int vext = (int) hv_numneigh.extent(0);
  h_ilist.assign(inum, 0);
  h_numneigh.assign(nslots, 0);
  h_first.assign(nslots, nullptr);

  size_t total = 0;
  for (int ii = 0; ii < inum; ii++) {
    const int i = hv_ilist(ii);
    if (i < 0 || i >= vext) continue;         // defensive: stale/out-of-range ilist entry
    total += (size_t) hv_numneigh(i);
  }
  h_neigh.assign(total, 0);

  size_t off = 0;
  for (int ii = 0; ii < inum; ii++) {
    const int i = hv_ilist(ii);
    if (i < 0 || i >= vext || i >= nslots) continue;
    const int jnum = hv_numneigh(i);
    h_ilist[ii] = i;
    h_numneigh[i] = jnum;
    h_first[i] = h_neigh.data() + off;        // h_neigh is fully sized -> stable pointer
    for (int jj = 0; jj < jnum; jj++) h_neigh[off + jj] = hv_neighbors(i, jj);
    off += jnum;
  }

  // save the list's own legacy pointers, then alias onto the fix-owned buffers
  // (restored after the solve so ~NeighList frees its own, not ours)
  sav_ilist = klist->ilist;
  sav_numneigh = klist->numneigh;
  sav_first = klist->firstneigh;
  klist->ilist = h_ilist.data();
  klist->numneigh = h_numneigh.data();
  klist->firstneigh = h_first.data();
}

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::restore_one(NeighList *klist, int *sav_ilist,
                                              int *sav_numneigh, int **sav_first)
{
  if (!klist) return;
  klist->ilist = sav_ilist;
  klist->numneigh = sav_numneigh;
  klist->firstneigh = sav_first;
}

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::alias_host_neighbor_lists()
{
  if (alias_depth++ > 0) return;   // nested (setup_pre_force -> pre_force); outer already aliased
  // perf: rebuild the host mirrors only when the neighbor lists were actually REBUILT. Between
  // builds their contents are fixed (atoms move, the stored index lists do not), so re-copying them
  // on every hook entry was pure waste — the dominant cost of the whole kk path. See the header.
  const bigint build = neighbor->lastcall;
  const int inum_h = list ? list->inum : -1;
  const int inum_f = (list_full && list_full != list) ? list_full->inum : -1;
  const bool fresh = (mirror_stamp == build) && (mirror_nmax == atom->nmax)
                     && (mirror_inum == inum_h) && (mirror_inum_f == inum_f);
  alias_one(list, hb_ilist, hb_numneigh, hb_neigh, hb_first, sav_il, sav_nn, sav_fn, !fresh);
  aliased = (list != nullptr);
  // ALWAYS alias the full list when present: the gated ACKS2 path (lr_ewald=0/3) calls
  // FixQEqSam::init_matvec -> compute_local_levels, which reads list_full regardless of
  // lr_etaloc (lr_etaloc only gates it on the plain lr_ewald>0 path). Without this, the
  // gated path reads the kokkos list's unpopulated legacy ilist/firstneigh -> garbage/OOB.
  if (list_full && list_full != list) {
    alias_one(list_full, hbf_ilist, hbf_numneigh, hbf_neigh, hbf_first, savf_il, savf_nn, savf_fn, !fresh);
    aliasedf = true;
  }
  mirror_stamp = build; mirror_nmax = atom->nmax;
  mirror_inum = inum_h; mirror_inum_f = inum_f;
}

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::restore_host_neighbor_lists()
{
  if (--alias_depth > 0) return;   // still inside an outer alias; defer restore to it
  if (aliased) { restore_one(list, sav_il, sav_nn, sav_fn); aliased = false; }
  if (aliasedf) { restore_one(list_full, savf_il, savf_nn, savf_fn); aliasedf = false; }
}

/* ----------------------------------------------------------------------
   host-side pack/unpack of the augmented (s,u) iterate to ghost atoms.
   Only pack_flag==SAMKK_FWD (the periodic device solve) is handled here; every
   other flag delegates to FixQEqSam so the host solve + all
   levels comms stay byte-identical. 2 doubles/atom: kk_sv[j], kk_sv[s3_NN+j].
-------------------------------------------------------------------------*/

template<class DeviceType>
int FixQEqSamKokkos<DeviceType>::pack_forward_comm(int n, int *lst, double *buf,
                                                   int pbc_flag, int *pbc)
{
  if (pack_flag == SAMKK_FWD) {
    const int NN = s3_NN; int m = 0;
    for (int i = 0; i < n; i++) { const int j = lst[i]; buf[m++] = kk_sv[j]; buf[m++] = kk_sv[NN + j]; }
    return m;
  }
  return FixQEqSam::pack_forward_comm(n, lst, buf, pbc_flag, pbc);
}

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::unpack_forward_comm(int n, int first, double *buf)
{
  if (pack_flag == SAMKK_FWD) {
    const int NN = s3_NN; int m = 0;
    for (int i = first; i < first + n; i++) { kk_sv[i] = buf[m++]; kk_sv[NN + i] = buf[m++]; }
    return;
  }
  FixQEqSam::unpack_forward_comm(n, first, buf);
}

/* ---- BO charge-solve hooks -------------------------------------------*/

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::setup_pre_force(int vflag)
{
  sync_before_solve();
  atomKK->sync(Host, IMAGE_MASK);   // setup_skip_guard unwraps host x with host image (not in datamask_read)
  // Library mode: run the guard BEFORE aliasing the host neighbor lists, so a refusal thrown as an
  // exception leaves nothing aliased; the host setup_pre_force then skips it (qpos_guard_done).
  setup_resolve = (update->ntimestep > 0) ? 1 : 0;
  late_fix_first_setup();   // a fix defined at step > 0 solves at its first setup (raises setup_force_solve,
                            // which the S-validators below and validate_qeq_matvec/qcg read as "this setup solves")
  setup_skip_guard();
  qpos_guard_done = 1;
  alias_host_neighbor_lists();
  FixQEqSam::setup_pre_force(vflag);
  restore_host_neighbor_lists();
  modified_after_solve();
  validate_matvecH();   // one-time device H-block matvec self-check (lr_ewald=0 only)
  validate_matvecX();   // one-time device gated X-block matvec self-check (lr_ewald=0, default gate)
  validate_matvecFull(); // one-time device full augmented matvec self-check
  validate_solve();      // one-time device BiCGStab (no-ghost) self-check
  validate_project_neutral();  // one-time device per-molecule neutral-projection self-check (q-direct primitive)
  validate_qeq_matvec();       // one-time device q-direct matvec self-check (eta+H+recip+project)
  validate_qcg();              // one-time device q-direct CG self-check (vs host qeq_cg)
  host_mv_calls = 0;           // count host CSR matvecs from here -- above call the host matvec/CG on
                               // purpose; post_run reports the count ("ran 0 times" = every later consumer stayed on device)
}

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::pre_force(int vflag)
{
  route_guard();   // refuse BEFORE the host lists are aliased; the host call repeats it (fast path)
  sync_before_solve();
  alias_host_neighbor_lists();
  FixQEqSam::pre_force(vflag);
  restore_host_neighbor_lists();
  modified_after_solve();
}

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::min_pre_force(int vflag)
{
  sync_before_solve();
  alias_host_neighbor_lists();
  FixQEqSam::min_pre_force(vflag);
  restore_host_neighbor_lists();
  modified_after_solve();
}

/* ---- The fix-owned position forces are applied in the POST_FORCE-class hooks, so the
   device<->host wrappers live there too (a host-only change cannot: the host body writes host atom->f and
   `modified_after_solve` is what marks F_MASK). Each mirrors the host body's own early-out
   rule, so a deck with no pending force pays no device->host->device round trip. `alias_host_neighbor_lists` is
   kept because the host force routines walk the aliased lists.
   the gate force (add_gate_forces, host) rides the same wrappers: it walks the aliased half list `list`
   (hb_* mirrors), reads host x/tag/molecule/mask (all in datamask_read) and the host u history that calculate_Q
   wrote after the device solve, and writes host atom->f (host_f_dirty -> F_MASK). No device kernel; the kk gated
   routes therefore carry the force and E_X exactly as the host does, at one round trip per step (gate_pending is
   set on every step of a gated route, so the early-out below no longer skips those decks).
   the eta_loc(R) chain term rides the same host routine -- the gradient cache is built on the HOST by
   compute_local_levels inside init_matvec (eta_loc is host-computed and uploaded; see the eta_loc note near s2_calc_w),
   the per-site Lambda is accumulated and reverse-comm'd on the host, and the contraction lands in host atom->f with the
   pair term. Host/kk parity by construction (the device matvec never sees forces); no device code, no new member that
   the per-dispatch copy of this fix could deep-copy (gate_lam is a raw pointer, the cache is held by pointer). ----*/

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::post_force(int vflag)
{
  v_init(vflag);   // zero the tallied virial before the early-out (see FixQEqSam::post_force)
  if (!etaloc_pending && !gate_pending) return;   // == the host body's first line
  sync_before_solve();
  alias_host_neighbor_lists();
  FixQEqSam::post_force(vflag);
  restore_host_neighbor_lists();
  modified_after_solve();
}

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::setup(int vflag)
{
  v_init(vflag);   // zero the tallied virial before the early-out (see FixQEqSam::post_force)
  if (!etaloc_pending && !gate_pending) return;   // == the host body's first line
  sync_before_solve();
  alias_host_neighbor_lists();
  FixQEqSam::setup(vflag);
  restore_host_neighbor_lists();
  modified_after_solve();
}

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::min_setup(int vflag)
{
  v_init(vflag);   // zero the tallied virial before the early-out (see FixQEqSam::post_force)
  gate_ex_min = 0.0;   // nothing folded into the minimizer energy unless add_gate_forces applies the force
  if (!etaloc_pending && !gate_pending) return;   // == the host body's first line
  sync_before_solve();
  alias_host_neighbor_lists();
  FixQEqSam::min_setup(vflag);
  restore_host_neighbor_lists();
  modified_after_solve();
}

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::min_post_force(int vflag)
{
  v_init(vflag);   // zero the tallied virial before the early-out (see FixQEqSam::post_force)
  gate_ex_min = 0.0;   // nothing folded into the minimizer energy unless add_gate_forces applies the force
  if (!etaloc_pending && !gate_pending) return;   // == the host body's first line
  sync_before_solve();
  alias_host_neighbor_lists();
  FixQEqSam::min_post_force(vflag);
  restore_host_neighbor_lists();
  modified_after_solve();
}

/* ---- XL charge-propagation hooks (no-op at runtime in BO mode) --------
   perf: FixQEqSam::setmask() ALWAYS claims INITIAL/FINAL_INTEGRATE (the mask is
   cached before fix_modify can enable XL), and the bodies return immediately in BO mode
   — but these wrappers still paid a full atom sync + neighbor-list mirror for each of them, i.e.
   wasted mirror cycles per step on every production deck. Mirror the wrapped call's own
   early-out condition here so the wrapper costs nothing when the body does nothing. Keep the two
   conditions in step if the bodies' guards ever change (fix_qeq_sam_xl.cpp). -------------------*/

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::initial_integrate(int vflag)
{
  if (!lr_xl) return;   // == FixQEqSam::initial_integrate's first line
  route_guard();   // refuse BEFORE the host lists are aliased; the host call repeats it (fast path)
  sync_before_solve();
  alias_host_neighbor_lists();
  FixQEqSam::initial_integrate(vflag);
  restore_host_neighbor_lists();
  modified_after_solve();
}

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::final_integrate()
{
  if (!lr_xl) return;   // == FixQEqSam::final_integrate's first line (see initial_integrate above)
  sync_before_solve();
  alias_host_neighbor_lists();
  FixQEqSam::final_integrate();
  restore_host_neighbor_lists();
  modified_after_solve();
}

/* ---- host-current q/type/mask/molecule for the host energy readout ----*/

template<class DeviceType>
double FixQEqSamKokkos<DeviceType>::compute_scalar()
{
  atomKK->sync(Host, Q_MASK | TYPE_MASK | MASK_MASK | MOLECULE_MASK);
  return FixQEqSam::compute_scalar();
}

/* ----------------------------------------------------------------------
   matrix-free device matvec of the short-range DSF H-block.
   b_H[i] = sum over FULL neighbors j with r<swb of H_ij * x[j], where
   H_ij = Taper(r)*qqrd2e / (r^3 + shld_ij)^(1/3). Each local i writes only
   d_bH(i) (no scatter -> no atomics); equals the CPU half-list symmetric apply.
-------------------------------------------------------------------------*/

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void FixQEqSamKokkos<DeviceType>::operator()(TagSamMatvecH, const int &ii) const
{
  const int i = d_ilist_f(ii);
  if (!(d_mask(i) & s1_gbit)) { d_bH(i) = 0.0; return; }
  const int ti = d_type(i);
  const double xi = d_x(i, 0), yi = d_x(i, 1), zi = d_x(i, 2);
  const int jnum = d_numneigh_f(i);
  const double swb2 = s1_swb * s1_swb;
  double sum = 0.0;
  for (int jj = 0; jj < jnum; jj++) {
    int j = d_neighbors_f(i, jj);
    j &= NEIGHMASK;
    if (!(d_mask(j) & s1_gbit)) continue;   // COLUMN group test: d_xvec(j) is the
                                            // SOLVE vector, never written for non-group atoms. See
                                            // FixQEqSam::compute_H (fix_qeq_sam.cpp) for the full
                                            // rationale. Whole-system solves => byte-identical.
    const double dx = d_x(j, 0) - xi, dy = d_x(j, 1) - yi, dz = d_x(j, 2) - zi;
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 > swb2) continue;
    const double r = sqrt(r2);
    const double gamma = d_shld(ti * s1_ntp1 + d_type(j));
    double Tp = d_tap(7) * r + d_tap(6);
    Tp = Tp * r + d_tap(5); Tp = Tp * r + d_tap(4); Tp = Tp * r + d_tap(3);
    Tp = Tp * r + d_tap(2); Tp = Tp * r + d_tap(1); Tp = Tp * r + d_tap(0);
    // the LEGACY path's kernel is what FixQEqSam::calc_Hval() returns -- Taper·qqrd2e/∛(r³+shld)
    // for cbrt and Taper·qqrd2e·J_slater(r) for slater; cbrt keeps the pre-existing expression (r*r*r
    // matches the host's `r*r*r` in calculate_H exactly; it was r2*r before, a ~1 ulp deviation).
    // ★ The host's gas-route Gaussian (`shield gaussian`) is Taper·qqrd2e·shielded_coulomb(),
    // i.e. dev_Jshield()'s Gaussian branch (d_gamma = Rc, s8_lambda; uploaded by upload_kernel_state() in
    // validate_matvecH and upload_device_state before any launch). (Previously both sides evaluated cbrt with
    // gamma := Rc.) The options device_kernel_ok() rejects never reach here; shieldpair is refused under Kokkos at init
    // (push_shield_pairs), so dev_Jshield's lack of a per-pair radius cannot diverge from the host.
    double Hval;
    if (s8_shield == SHIELD_SLATER) {
      double J, dJdr; slater_eval(ti, d_type(j), r, J, dJdr);
      Hval = Tp * s1_qqrd2e * J;
    } else if (s8_shield == SHIELD_GAUSSIAN) {
      Hval = Tp * s1_qqrd2e * dev_Jshield(ti, d_type(j), r);   // mirrors FixQEqSam::calc_Hval
    } else {
      Hval = Tp * s1_qqrd2e / pow(r * r * r + gamma, 1.0 / 3.0);
    }
    sum += Hval * d_xvec(j);
  }
  d_bH(i) = sum;
}

/* device functor: Ewald (lr_ewald=2/3) off-diagonal H-block. Mirrors FixQEqSam::compute_H (lr_alpha>0):
   H_ij = qqrd2e·(J_shield(r) − (1−erfc(αr))/r). Full-list sum (symmetric H ⇒ = half-list).
   J_shield comes from dev_Jshield() (fix_qeq_sam_kokkos.h) = the device mirror of the host
   shielded_coulomb() -- cbrt (default), PQEq Gaussian erf(α_ij r)/r, or the tabulated Slater J(r).
   Previously the cbrt form was inlined here unconditionally and every pqeq/slater deck fell back to
   the host solve. cbrt decks keep the identical expression tree.*/
template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void FixQEqSamKokkos<DeviceType>::operator()(TagSamMatvecHErfc, const int &ii) const
{
  const int i = d_ilist_f(ii);
  if (!(d_mask(i) & s1_gbit)) { d_bH(i) = 0.0; return; }
  const int ti = d_type(i);
  const double xi = d_x(i, 0), yi = d_x(i, 1), zi = d_x(i, 2);
  const int jnum = d_numneigh_f(i);
  const double swb2 = s1_swb * s1_swb;
  const double a = s8_alpha;
  double sum = 0.0;
  for (int jj = 0; jj < jnum; jj++) {
    int j = d_neighbors_f(i, jj) & NEIGHMASK;
    if (!(d_mask(j) & s1_gbit)) continue;   // COLUMN group test: see TagSamMatvecH above
    const double dx = d_x(j, 0) - xi, dy = d_x(j, 1) - yi, dz = d_x(j, 2) - zi;
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 > swb2) continue;
    const double r = sqrt(r2);
    const double shielded = dev_Jshield(ti, d_type(j), r);
    const double Hij = s1_qqrd2e * (shielded - (1.0 - erfc(a * r)) / r);
    sum += Hij * d_xvec(j);
  }
  d_bH(i) = sum;
}

/* ---- build the Ewald H-block ONCE per solve (see the header for why) ----*/
/* (TagSamBuildHErfc / TagSamSpMV live in SamBuildHFunctor / SamSpMVFunctor in the header —
   they must NOT be members, so that a launch does not copy the fix's std::vector members.)*/

/* ---- one-time warning when a device kernel path is skipped/redirected to host because the device H
   functors do not implement the host's ACTIVE operator. All three shielding kernels have a device form
   (dev_Jshield()); what remains is the kernel modifier the host applies after the branch inside
   shielded_coulomb() -- iondamp (Tang-Toennies) -- which has no device form. Shared latch across the
   device self-checks: they all fire in the same setup step, so one message covers all of them.
   Every caller is guarded by !device_kernel_ok(), i.e. lr_iondamp != 0. ----*/
template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::warn_shield_kk_once()
{
  if (shield_kk_warn_done) return;
  shield_kk_warn_done = true;
  if (comm->me == 0)
    utils::logmesg(lmp, "samqeq/kk: {} has no device form -- the device self-checks skip and "
                        "production device_eligible()/device_qcg_eligible() fall back to the host solve "
                        "(correct, just not accelerated).\n",
                   "iondamp (Tang-Toennies damped interionic kernel)");
}

/* ---- one-time warning when `devsolve on` cannot engage. The reasons mirror device_eligible() /
   device_qcg_eligible() term by term; keep them in sync. Eligibility is global state, so rank 0 speaks for all. ----*/
template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::warn_devsolve_fallback_once(bool qcg)
{
  if (devsolve_fallback_warn_done) return;
  devsolve_fallback_warn_done = true;
  if (comm->me != 0) return;
  std::string why;
  auto add = [&why](const char *r) { if (!why.empty()) why += ", "; why += r; };
  if (qcg) {
    if (lr_ewald != 2) add("lr_ewald != 2");
    if (!(nmol_ > 0 && molinv)) add("no molecule map");
    if (lr_alpha <= 0.0) add("lr_alpha <= 0");
    // the quartic and the per-atom ridge now ENGAGE on this route (fix_qeq_sam_kokkos.h at
    // device_qcg_eligible); what stays host-only is named here so the fallback is never silent.
    if (quartic_prox > 0.0) add("quartic_prox (wall-Newton bundle, host-only)");
    if (use_minres) add("solver minres (host-only)");
    if (lr_xl) add("XL charge dynamics (no BO solve to accelerate)");
  } else {
    if (lr_ewald != 0 && lr_ewald != 3) add("lr_ewald not 0/3");
    if (lr_alpha > 0.0) add("lr_alpha > 0 (DSF/Ewald-split H unported)");
    if (lr_etaloc) add("etaloc");
    if (lr_quartic) add("quartic (host-only on the gated/ACKS2 saddle: augmented diagonal is per-type)");
    if (ridge_local) add("per-atom ridge");
  }
  if (!list_full) add("no full neighbor list");
  if (gate_overlap != 0 || gate_frontier) add("non-default gate");
  if (lr_nrecip) add("nrecip");
  if (!device_kernel_ok()) add("iondamp");
  error->warning(FLERR, "samqeq/kk: devsolve on, but the device {} cannot engage ({}) -- every solve this run uses the "
                        "HOST solver (correct, not accelerated). The device q-direct CG (lr_ewald 2) serves the on-site "
                        "quartic (Picard/Newton, staircase, qref, q0 shift, rescue) and the per-atom ridge; "
                        "still host-only: quartic_prox, solver minres, and "
                        "the quartic on the lr_ewald 3 gated saddle", qcg ? "q-direct CG" : "BiCGStab",
                 why.empty() ? "unknown" : why);
}

/* ---- one-time validation: device functor vs the fix's REAL host per-pair H value ----
   the host reference below now calls FixQEqSam::calc_Hval() — the very function the inherited
   FixQEqBaseSam::compute_H() uses — instead of re-implementing calculate_H(r, shld[ti][tj]) inline.
   That re-implementation was the reason this check could never fail for a kernel mismatch: it was a
   copy of the device functor's own formula, so it compared cbrt-vs-cbrt no matter what kernel the
   host was actually assembling (the note spotted this for shield modes; it is equally blind to
   the DSF/Ewald forms). With calc_Hval() the check finally tests the thing it is named for.
   ★ lr_alpha > 0 SKIP: this functor mirrors the LEGACY tapered short-range H, which the host uses
   only when lr_alpha <= 0 (FixQEqSam::compute_H delegates to the base in that case). With lr_alpha > 0
   the host builds DSF or Ewald-split H instead — unported here — so comparing would report a large,
   correct-but-useless difference. device_eligible() carries the matching guard. ----*/

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::validate_matvecH()
{
  if (s1_done || (lr_ewald != 0 && lr_ewald != 3) || !list_full) return;
  s1_done = true;
  if (!device_kernel_ok()) { warn_shield_kk_once(); return; }
  if (lr_alpha > 0.0) {
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq/kk H-block self-check: lr_alpha={:.4g} > 0 (DSF/Ewald H) — the device H-block functor "
                          "implements the legacy tapered form only; skipping self-check (the device solve "
                          "is likewise excluded, see device_eligible()).\n", lr_alpha);
    return;
  }
  upload_kernel_state();   // gamma/mode (+ Slater tables) the device functor's slater branch reads

  auto *kkf = static_cast<NeighListKokkos<DeviceType> *>(list_full);
  const int inum = list_full->inum;
  const int nmax = atom->nmax;
  const int nt = atom->ntypes;
  s1_ntp1 = nt + 1; s1_gbit = groupbit; s1_swb = swb; s1_qqrd2e = force->qqrd2e;

  // upload taper coeffs + flattened shielding to device
  d_tap = Kokkos::View<double *, DeviceType>("s1:tap", 8);
  auto h_tap = Kokkos::create_mirror_view(d_tap);
  for (int k = 0; k < 8; k++) h_tap(k) = Tap[k];
  Kokkos::deep_copy(d_tap, h_tap);
  d_shld = Kokkos::View<double *, DeviceType>("s1:shld", s1_ntp1 * s1_ntp1);
  auto h_shld = Kokkos::create_mirror_view(d_shld);
  for (int a = 0; a < s1_ntp1; a++)
    for (int b = 0; b < s1_ntp1; b++)
      h_shld(a * s1_ntp1 + b) = (a >= 1 && b >= 1) ? shld[a][b] : 0.0;
  Kokkos::deep_copy(d_shld, h_shld);

  // atom data + the test vector x = q (synced to device, ghosts valid)
  atomKK->sync(ExecutionSpaceFromDevice<DeviceType>::space,
               X_MASK | TYPE_MASK | MASK_MASK | Q_MASK);
  d_x = atomKK->k_x.template view<DeviceType>();
  d_type = atomKK->k_type.template view<DeviceType>();
  d_mask = atomKK->k_mask.template view<DeviceType>();
  d_xvec = Kokkos::View<double *, DeviceType>("s1:x", nmax);
  Kokkos::deep_copy(d_xvec, atomKK->k_q.template view<DeviceType>());
  d_bH = Kokkos::View<double *, DeviceType>("s1:bH", nmax);
  d_ilist_f = kkf->d_ilist;
  d_numneigh_f = kkf->d_numneigh;
  d_neighbors_f = kkf->d_neighbors;

  // Kokkos copies *this by value for the functor; copymode=1 makes the copy's destructor
  // chain (~FixQEqSam/ACKS2/Base all check copymode) skip freeing our shared raw pointers
  // (shld/qsave/...). Without this the functor-copy dtor frees them -> use-after-free.
  copymode = 1;
  Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagSamMatvecH>(0, inum), *this);
  Kokkos::fence();
  copymode = 0;

  // host reference: same full-list sum using the host neighbor mirror + host atom data
  auto h_bH = Kokkos::create_mirror_view_and_copy(LMPHostType(), d_bH);
  auto h_il = Kokkos::create_mirror_view_and_copy(LMPHostType(), kkf->d_ilist);
  auto h_nn = Kokkos::create_mirror_view_and_copy(LMPHostType(), kkf->d_numneigh);
  auto h_nb = Kokkos::create_mirror_view_and_copy(LMPHostType(), kkf->d_neighbors);
  double **x = atom->x; double *q = atom->q; int *type = atom->type; int *mask = atom->mask;
  const double swb2 = swb * swb;
  double maxdiff = 0.0;
  for (int ii = 0; ii < inum; ii++) {
    const int i = h_il(ii);
    if (!(mask[i] & groupbit)) continue;
    double sum = 0.0;
    const int jnum = h_nn(i);
    for (int jj = 0; jj < jnum; jj++) {
      int j = h_nb(i, jj) & NEIGHMASK;
      const double dx = x[j][0]-x[i][0], dy = x[j][1]-x[i][1], dz = x[j][2]-x[i][2];
      const double r2 = dx*dx + dy*dy + dz*dz;
      if (r2 > swb2) continue;
      sum += calc_Hval(sqrt(r2), type[i], type[j]) * q[j];   // the fix's REAL host kernel
    }
    const double d = fabs(sum - h_bH(i));
    if (d > maxdiff) maxdiff = d;
  }
  if (comm->me == 0)
    utils::logmesg(lmp, "samqeq/kk self-check, device H-block matvec: max|device-host| = {:.3e} "
                        "(inum={}, want ~0)\n", maxdiff, inum);
}

/* ----------------------------------------------------------------------
   matrix-free device matvec of the GATED ACKS2 X-block (default gate cfg).
   X-block = graph Laplacian of the gate weights w_ij:
     b_X[i] = X_diag[i]*u[i] + sum_{full nbrs j} w_ij*u[j], X_diag[i] = -(xreg+ridge) - sum_j w_ij.
   w_ij = calc_w default path: intra -> kappa_bond*exp(-r^2/r_ov^2); inter -> exp(-r^2/r_ov^2) *
   gamma_align/(d^2+gamma_align^2), d = max(0, (eta_loc_i+eta_loc_j)/2 - |chi_i-chi_j|).
-------------------------------------------------------------------------*/

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
double FixQEqSamKokkos<DeviceType>::s2_calc_w(int i, int j, int ti, int tj, double r) const
{
  const double Omega = exp(-(r * r) / (s2_rov * s2_rov));
  if (d_mol(i) != 0 && d_mol(i) == d_mol(j)) return s2_kappa * Omega;   // intra bond softness
  const double dchi = fabs(d_chi(ti) - d_chi(tj));
  double dd = 0.5 * (d_etaloc(i) + d_etaloc(j)) - dchi;
  if (dd < 0.0) dd = 0.0;
  return Omega * (s2_gamma / (dd * dd + s2_gamma * s2_gamma));          // Lorentzian alignment gate
}

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void FixQEqSamKokkos<DeviceType>::operator()(TagSamMatvecX, const int &ii) const
{
  const int i = d_ilist_f(ii);
  if (!(d_mask(i) & s1_gbit)) { d_bX(i) = 0.0; return; }
  const int ti = d_type(i);
  const double xi = d_x(i, 0), yi = d_x(i, 1), zi = d_x(i, 2);
  const int jnum = d_numneigh_f(i);
  const double swb2 = s1_swb * s1_swb;
  double diag = -(s2_xreg + s2_ridge);
  double sum = 0.0;
  for (int jj = 0; jj < jnum; jj++) {
    int j = d_neighbors_f(i, jj);
    j &= NEIGHMASK;
    if (!(d_mask(j) & s1_gbit)) continue;
    const double dx = d_x(j, 0) - xi, dy = d_x(j, 1) - yi, dz = d_x(j, 2) - zi;
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 > swb2) continue;
    const double w = s2_calc_w(i, j, ti, d_type(j), sqrt(r2));
    if (w == 0.0) continue;
    diag -= w;
    sum += w * d_uvec(j);
  }
  d_bX(i) = diag * d_uvec(i) + sum;
}

/* ---- one-time validation: device gated X-block vs the same host computation ----*/

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::validate_matvecX()
{
  if (s2_done || (lr_ewald != 0 && lr_ewald != 3) || !list_full) return;
  s2_done = true;
  if (gate_overlap != 0 || gate_frontier) {   // the device X-block supports the default gate cfg only
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq/kk X-block self-check: non-default gate cfg (overlap/frontier) — device "
                          "X-block not ported yet; skipping self-check\n");
    return;
  }

  auto *kkf = static_cast<NeighListKokkos<DeviceType> *>(list_full);
  const int inum = list_full->inum;
  const int nmax = atom->nmax;
  s2_kappa = kappa_bond; s2_rov = r_ov; s2_gamma = gamma_align; s2_xreg = xreg; s2_ridge = lr_ridge;

  // per-type chi
  d_chi = Kokkos::View<double *, DeviceType>("s2:chi", s1_ntp1);
  auto h_chi = Kokkos::create_mirror_view(d_chi);
  for (int t = 0; t < s1_ntp1; t++) h_chi(t) = (t >= 1) ? chi[t] + (chi_frontier ? chi_molshift[t] : 0.0) : 0.0;   // per-type rigid shift rides along
  Kokkos::deep_copy(d_chi, h_chi);
  // per-atom eta_loc (host-computed by compute_local_levels; ghosts forward-comm'd)
  d_etaloc = Kokkos::View<double *, DeviceType>("s2:etaloc", nmax);
  auto h_el = Kokkos::create_mirror_view(d_etaloc);
  for (int k = 0; k < nmax; k++) h_el(k) = eta_loc ? eta_loc[k] : 0.0;
  Kokkos::deep_copy(d_etaloc, h_el);
  // per-atom SOLVE diagonal (host etaloc_diag_of) for the q-direct device matvec -- separate from d_etaloc
  d_diag = Kokkos::View<double *, DeviceType>("s2:diag", nmax);
  { auto h_dg = Kokkos::create_mirror_view(d_diag); fill_h_diag(h_dg, nmax); Kokkos::deep_copy(d_diag, h_dg); }

  atomKK->sync(ExecutionSpaceFromDevice<DeviceType>::space,
               X_MASK | TYPE_MASK | MASK_MASK | Q_MASK | MOLECULE_MASK);
  d_x = atomKK->k_x.template view<DeviceType>();
  d_type = atomKK->k_type.template view<DeviceType>();
  d_mask = atomKK->k_mask.template view<DeviceType>();
  d_mol = atomKK->k_molecule.template view<DeviceType>();
  d_uvec = Kokkos::View<double *, DeviceType>("s2:u", nmax);
  Kokkos::deep_copy(d_uvec, atomKK->k_q.template view<DeviceType>());   // test vector u := q
  d_bX = Kokkos::View<double *, DeviceType>("s2:bX", nmax);
  d_ilist_f = kkf->d_ilist; d_numneigh_f = kkf->d_numneigh; d_neighbors_f = kkf->d_neighbors;

  copymode = 1;
  Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagSamMatvecX>(0, inum), *this);
  Kokkos::fence();
  copymode = 0;

  // host reference: same X-block via the real host calc_w (default path for this cfg)
  auto h_bX = Kokkos::create_mirror_view_and_copy(LMPHostType(), d_bX);
  auto h_il = Kokkos::create_mirror_view_and_copy(LMPHostType(), kkf->d_ilist);
  auto h_nn = Kokkos::create_mirror_view_and_copy(LMPHostType(), kkf->d_numneigh);
  auto h_nb = Kokkos::create_mirror_view_and_copy(LMPHostType(), kkf->d_neighbors);
  double **x = atom->x; double *q = atom->q; int *mask = atom->mask;
  const double swb2 = swb * swb;
  double maxdiff = 0.0;
  for (int ii = 0; ii < inum; ii++) {
    const int i = h_il(ii);
    if (!(mask[i] & groupbit)) continue;
    double diag = -(xreg + lr_ridge), sum = 0.0;
    const int jnum = h_nn(i);
    for (int jj = 0; jj < jnum; jj++) {
      int j = h_nb(i, jj) & NEIGHMASK;
      if (!(mask[j] & groupbit)) continue;
      const double dx = x[j][0]-x[i][0], dy = x[j][1]-x[i][1], dz = x[j][2]-x[i][2];
      const double r2 = dx*dx + dy*dy + dz*dz;
      if (r2 > swb2) continue;
      const double w = calc_w(i, j, sqrt(r2));
      if (w == 0.0) continue;
      diag -= w; sum += w * q[j];
    }
    const double d = fabs((diag * q[i] + sum) - h_bX(i));
    if (d > maxdiff) maxdiff = d;
  }
  if (comm->me == 0)
    utils::logmesg(lmp, "samqeq/kk self-check, device X-block matvec: max|device-host| = {:.3e} "
                        "(inum={}, want ~0)\n", maxdiff, inum);
}

/* ----------------------------------------------------------------------
   full augmented ACKS2 matvec on device (per-atom s/u blocks), combining the
   H-block + X-block + s-diagonal (eta+ridge) + X-diagonal + identity couplings
   (s<->u) + the two constraint scalars. Augmented vector layout: [0,NN)=s, [NN,2NN)=u,
   2NN=second-to-last, 2NN+1=last. b[i] (s) and b[NN+i] (u) for local i; the two
   constraint ROWS (b[2NN]=sum u, b[2NN+1]=sum s) are trivial reductions done host-side
   in the self-check. H-block sums ALL neighbors (Coulomb); X-block only group neighbors.
-------------------------------------------------------------------------*/

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void FixQEqSamKokkos<DeviceType>::operator()(TagSamMatvecFull, const int &ii) const
{
  const int NN = s3_NN;
  const int i = d_ilist_f(ii);
  if (!(d_mask(i) & s1_gbit)) { d_baug(i) = 0.0; d_baug(NN + i) = 0.0; return; }
  const int ti = d_type(i);
  const double xi = d_x(i, 0), yi = d_x(i, 1), zi = d_x(i, 2);
  const double xs_i = d_xaug(i), xu_i = d_xaug(NN + i);
  double bH = (d_eta(ti) + s2_ridge) * xs_i;     // s-block diagonal (eta + Tikhonov ridge)
  double bX = -(s2_xreg + s2_ridge) * xu_i;      // u-block X_diag base (rest accrues -w below)
  const int jnum = d_numneigh_f(i);
  const double swb2 = s1_swb * s1_swb;
  for (int jj = 0; jj < jnum; jj++) {
    int j = d_neighbors_f(i, jj);
    j &= NEIGHMASK;
    if (!(d_mask(j) & s1_gbit)) continue;   // COLUMN group test: d_xaug(j) is the
                                            // SOLVE vector; see TagSamMatvecH above.
    const double dx = d_x(j, 0) - xi, dy = d_x(j, 1) - yi, dz = d_x(j, 2) - zi;
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 > swb2) continue;
    const double r = sqrt(r2);
    const double gamma = d_shld(ti * s1_ntp1 + d_type(j));   // H-block (all neighbors)
    double Tp = d_tap(7) * r + d_tap(6);
    Tp = Tp * r + d_tap(5); Tp = Tp * r + d_tap(4); Tp = Tp * r + d_tap(3);
    Tp = Tp * r + d_tap(2); Tp = Tp * r + d_tap(1); Tp = Tp * r + d_tap(0);
    double Hval;                                             // slater branch (see TagSamMatvecH)
    if (s8_shield == SHIELD_SLATER) {
      double J, dJdr; slater_eval(ti, d_type(j), r, J, dJdr);
      Hval = Tp * s1_qqrd2e * J;
    } else if (s8_shield == SHIELD_GAUSSIAN) {
      Hval = Tp * s1_qqrd2e * dev_Jshield(ti, d_type(j), r);   // see TagSamMatvecH
    } else {
      Hval = Tp * s1_qqrd2e / pow(r * r * r + gamma, 1.0 / 3.0);
    }
    bH += Hval * d_xaug(j);
    if (d_mask(j) & s1_gbit) {                              // X-block (group neighbors only)
      const double w = s2_calc_w(i, j, ti, d_type(j), r);
      if (w != 0.0) bX += w * (d_xaug(NN + j) - xu_i);
    }
  }
  bH += xu_i + d_xaug(2 * NN + 1);   // identity (s<-u) + last-row coupling
  bX += xs_i + d_xaug(2 * NN);       // identity (u<-s) + second-to-last-row coupling
  d_baug(i) = bH;
  d_baug(NN + i) = bX;
}

/* ---- one-time validation: device full matvec vs host (full-list formula) ----*/

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::validate_matvecFull()
{
  if (s3_done || (lr_ewald != 0 && lr_ewald != 3) || !list_full) return;
  s3_done = true;
  if (!device_kernel_ok()) { warn_shield_kk_once(); return; }
  if (gate_overlap != 0 || gate_frontier) return;   // default gate cfg only (the X-block guard)
  if (lr_alpha > 0.0) {   // legacy-form functor only — same rationale as the skip above
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq/kk augmented-matvec self-check: lr_alpha={:.4g} > 0 (DSF/Ewald H) — the device augmented functor "
                          "implements the legacy tapered H-block only; skipping self-check (the device "
                          "solve is likewise excluded, see device_eligible()).\n", lr_alpha);
    return;
  }
  upload_kernel_state();   // gamma/mode (+ Slater tables) for the functor's slater branch

  auto *kkf = static_cast<NeighListKokkos<DeviceType> *>(list_full);
  const int inum = list_full->inum;
  const int NN = atom->nlocal + atom->nghost;
  const int nmax = atom->nmax;
  s3_NN = NN;
  // reuse uploaded params (d_tap/d_shld/d_etaloc/d_chi/d_mol already set this step);
  // add per-type eta
  d_eta = Kokkos::View<double *, DeviceType>("s3:eta", s1_ntp1);
  auto h_eta = Kokkos::create_mirror_view(d_eta);
  for (int t = 0; t < s1_ntp1; t++) h_eta(t) = (t >= 1) ? eta[t] : 0.0;
  Kokkos::deep_copy(d_eta, h_eta);

  // build a deterministic test augmented vector on host: s=q, u=0.37q+0.1, scalars 0.7/1.3
  double *q = atom->q;
  std::vector<double> hx(2 * NN + 2, 0.0);
  for (int k = 0; k < NN; k++) { hx[k] = q[k]; hx[NN + k] = 0.37 * q[k] + 0.1; }
  hx[2 * NN] = 0.7; hx[2 * NN + 1] = 1.3;
  d_xaug = Kokkos::View<double *, DeviceType>("s3:xaug", 2 * NN + 2);
  auto h_xaug = Kokkos::create_mirror_view(d_xaug);
  for (int k = 0; k < 2 * NN + 2; k++) h_xaug(k) = hx[k];
  Kokkos::deep_copy(d_xaug, h_xaug);
  d_baug = Kokkos::View<double *, DeviceType>("s3:baug", 2 * NN + 2);

  atomKK->sync(ExecutionSpaceFromDevice<DeviceType>::space,
               X_MASK | TYPE_MASK | MASK_MASK | MOLECULE_MASK);
  d_x = atomKK->k_x.template view<DeviceType>();
  d_type = atomKK->k_type.template view<DeviceType>();
  d_mask = atomKK->k_mask.template view<DeviceType>();
  d_mol = atomKK->k_molecule.template view<DeviceType>();
  d_ilist_f = kkf->d_ilist; d_numneigh_f = kkf->d_numneigh; d_neighbors_f = kkf->d_neighbors;
  (void) nmax;

  copymode = 1;
  Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagSamMatvecFull>(0, inum), *this);
  Kokkos::fence();
  copymode = 0;

  // host reference (same full-list augmented matvec)
  auto h_b = Kokkos::create_mirror_view_and_copy(LMPHostType(), d_baug);
  auto h_il = Kokkos::create_mirror_view_and_copy(LMPHostType(), kkf->d_ilist);
  auto h_nn = Kokkos::create_mirror_view_and_copy(LMPHostType(), kkf->d_numneigh);
  auto h_nb = Kokkos::create_mirror_view_and_copy(LMPHostType(), kkf->d_neighbors);
  double **x = atom->x; int *type = atom->type; int *mask = atom->mask;
  const double swb2 = swb * swb;
  double maxdiff = 0.0;
  for (int ii = 0; ii < inum; ii++) {
    const int i = h_il(ii);
    if (!(mask[i] & groupbit)) continue;
    const int ti = type[i];
    double bH = (eta[ti] + lr_ridge) * hx[i];
    double bX = -(xreg + lr_ridge) * hx[NN + i];
    const int jnum = h_nn(i);
    for (int jj = 0; jj < jnum; jj++) {
      int j = h_nb(i, jj) & NEIGHMASK;
      const double dx = x[j][0]-x[i][0], dy = x[j][1]-x[i][1], dz = x[j][2]-x[i][2];
      const double r2 = dx*dx + dy*dy + dz*dz;
      if (r2 > swb2) continue;
      const double r = sqrt(r2);
      bH += calc_Hval(r, ti, type[j]) * hx[j];   // the fix's REAL host kernel (see validate_matvecH)
      if (mask[j] & groupbit) {
        const double w = calc_w(i, j, r);
        if (w != 0.0) bX += w * (hx[NN + j] - hx[NN + i]);
      }
    }
    bH += hx[NN + i] + hx[2 * NN + 1];
    bX += hx[i] + hx[2 * NN];
    const double ds = fabs(bH - h_b(i)), du = fabs(bX - h_b(NN + i));
    if (ds > maxdiff) maxdiff = ds;
    if (du > maxdiff) maxdiff = du;
  }
  if (comm->me == 0)
    utils::logmesg(lmp, "samqeq/kk self-check, device full augmented matvec: max|device-host| = {:.3e} "
                        "(inum={}, want ~0)\n", maxdiff, inum);
}

/* ----------------------------------------------------------------------
   upload the SHIELDING-KERNEL state the device H functors read — the per-type gamma column
   (γ for cbrt, Rc for pqeq, ζ for slater — the host reinterprets the same param column per mode),
   the PQEq λ, the mode itself, and in SLATER mode the per-type-pair J(r)/dJ(r) tables.

   The tables are copied FROM the host's slater_tabs, which FixQEqSam::init() rebuilds every run
   setup via build_slater_tables() — so this must run after init(), which it does (every caller is
   a setup_pre_force-or-later path). They are rebuilt here only when the grid/mode changed, since a
   full [nt+1][nt+1][npts] deep_copy per matvec would be pure waste (the tables are run constants).
   Everything else is a handful of scalars/one nt-length copy per call, matching how the rest of
   upload_device_state() treats per-type state.

   Mirrors PairCoulShieldIntraKokkos::init_style()'s upload so the fix and the pair evaluate
   the IDENTICAL table with the IDENTICAL interpolation — the force<->solve consistency that
   slater_jtable.h exists to guarantee.
-------------------------------------------------------------------------*/
template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::upload_kernel_state()
{
  const int nt = atom->ntypes;
  const int ntp1 = nt + 1;
  // perf: gamma/lambda/mode are RUN constants (they change only via a fix_modify between runs,
  // which is always followed by init()), so this whole function is a no-op after the first call of a
  // run. It used to run on every matvec.
  if (!kernel_dev_stale && (int) d_gamma.extent(0) >= ntp1) return;
  kernel_dev_stale = false;
  s8_shield = shield_gauss;
  s8_lambda = shield_lambda;

  if ((int) d_gamma.extent(0) < ntp1) d_gamma = Kokkos::View<double *, DeviceType>("kk:gamma", ntp1);
  { auto h = Kokkos::create_mirror_view(d_gamma);
    for (int t = 0; t < ntp1; t++) h(t) = (t >= 1) ? gamma[t] : 0.0;
    Kokkos::deep_copy(d_gamma, h); }

  if (shield_gauss != SHIELD_SLATER || slater_tabs.empty()) return;

  const int npts = slater_tabs[0].npts;
  slater_npts = npts;
  slater_rmin = slater_tabs[0].rmin;
  slater_dr   = slater_tabs[0].dr;
  // Rebuild exactly once per run setup, keyed on the same event the HOST tables are keyed on:
  // FixQEqSam::init() calls build_slater_tables() unconditionally while slater is active (see the
  // rationale there), so init() is when the device copy goes stale. Keying on (npts,dr,extent)
  // instead would silently keep a stale table when only the VALUES change (a `fix_modify shield
  // slater 2s ...` or a param reload between runs leaves the grid identical).
  if (!slater_dev_stale && (int) d_slater_J.extent(0) == ntp1) return;
  slater_dev_stale = false;

  d_slater_J  = t_slater_tab_kk("kk:slater_J",  ntp1, ntp1, npts > 0 ? npts : 1);
  d_slater_dJ = t_slater_tab_kk("kk:slater_dJ", ntp1, ntp1, npts > 0 ? npts : 1);
  auto h_J  = Kokkos::create_mirror_view(d_slater_J);
  auto h_dJ = Kokkos::create_mirror_view(d_slater_dJ);
  for (int ti = 1; ti <= nt; ti++)
    for (int tj = 1; tj <= nt; tj++) {
      const SlaterJTable &tab = slater_tabs[slater_tri_index(ti, tj, nt)];
      for (int n = 0; n < npts; n++) { h_J(ti, tj, n) = tab.Jv[n]; h_dJ(ti, tj, n) = tab.dJv[n]; }
    }
  Kokkos::deep_copy(d_slater_J, h_J);
  Kokkos::deep_copy(d_slater_dJ, h_dJ);
}

// The device matvec diagonal must be the HOST solve diagonal, not raw eta_loc: etaloc_diag_of folds gself
// (eta[t] + (eta_loc - eta0)). Uploading raw eta_loc
// dropped E_self under `etaloc diagonal on` + gself: the q-direct matvec self-check read max|M_dev-M_host| 3.67,
// dq 1.68 e -- the device solved the gself-free operator. Only local in-group rows are consumed
// (the diagonal is applied on ilist ∩ group), so ghosts and out-of-group rows get 0 (their eta_loc may be unset).
// under ridge_local the host diagonal is etaloc_diag_of(i) + ridge_atom[i] (qeq_matvec's
// `ridge_local ? ridge_atom[i] : ridge_cur`, and the Hdia_inv fill); fold the per-atom ridge in here and let the
// matvec's scalar term go to 0 (qeq_matvec_device), so the mode-3 / escalation re-solves stay on device. ridge_local
// is rank-uniform (decided on the Allreduced max|q|), and the override's upload_device_state() runs before every CG.
template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::fill_h_diag(typename Kokkos::View<double *, DeviceType>::host_mirror_type &h, int nmax_)
{
  const int nlocal = atom->nlocal;
  int *mask = atom->mask;
  const bool rl = ridge_local && ridge_atom;
  for (int k = 0; k < nmax_; k++)
    h(k) = (k < nlocal && (mask[k] & groupbit)) ? etaloc_diag_of(k) + (rl ? ridge_atom[k] : 0.0) : 0.0;
}

/* ----------------------------------------------------------------------
   upload all device state the matvec/solve reads — the union of what the
   matvec self-checks upload. Per-type/coeff state (tap/shld/eta/chi + scalars) is static
   per run; the per-atom data (x/type/mask/mol/eta_loc) and the full neighbor list are
   refreshed every call (positions move, lists rebuild). eta_loc is host-computed by
   compute_local_levels in init_matvec and forward-comm'd to ghosts there.
-------------------------------------------------------------------------*/
template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::upload_device_state()
{
  auto *kkf = static_cast<NeighListKokkos<DeviceType> *>(list_full);
  const int nmax = atom->nmax;
  const int nt = atom->ntypes;
  s1_ntp1 = nt + 1; s1_gbit = groupbit; s1_swb = swb; s1_qqrd2e = force->qqrd2e;
  s2_kappa = kappa_bond; s2_rov = r_ov; s2_gamma = gamma_align; s2_xreg = xreg; s2_ridge = lr_ridge;
  s3_NN = atom->nlocal + atom->nghost;

  // per-TYPE arrays are run constants — upload once per run, not once per solve.
  if (!uds_types_done) {
    uds_types_done = true;
    d_tap = Kokkos::View<double *, DeviceType>("kk:tap", 8);
    { auto h = Kokkos::create_mirror_view(d_tap); for (int k=0;k<8;k++) h(k)=Tap[k]; Kokkos::deep_copy(d_tap,h); }
    d_shld = Kokkos::View<double *, DeviceType>("kk:shld", s1_ntp1*s1_ntp1);
    { auto h = Kokkos::create_mirror_view(d_shld);
      for (int a=0;a<s1_ntp1;a++) for (int b=0;b<s1_ntp1;b++) h(a*s1_ntp1+b)=(a>=1&&b>=1)?shld[a][b]:0.0;
      Kokkos::deep_copy(d_shld,h); }
    d_eta = Kokkos::View<double *, DeviceType>("kk:eta", s1_ntp1);
    { auto h = Kokkos::create_mirror_view(d_eta); for (int t=0;t<s1_ntp1;t++) h(t)=(t>=1)?eta[t]:0.0; Kokkos::deep_copy(d_eta,h); }
    d_chi = Kokkos::View<double *, DeviceType>("kk:chi", s1_ntp1);
    { auto h = Kokkos::create_mirror_view(d_chi); for (int t=0;t<s1_ntp1;t++) h(t)=(t>=1)?chi[t]+(chi_frontier?chi_molshift[t]:0.0):0.0; Kokkos::deep_copy(d_chi,h); }   
  }
  // per-ATOM state: values change every solve, the buffers do not — resize only on nmax growth.
  if (uds_cap < nmax) {
    d_etaloc = Kokkos::View<double *, DeviceType>("kk:etaloc", nmax);
    d_diag   = Kokkos::View<double *, DeviceType>("kk:diag", nmax);
    d_cmol   = Kokkos::View<int *, DeviceType>("kk:cmol", nmax);
    h_etaloc_ = Kokkos::create_mirror_view(d_etaloc);
    h_diag_   = Kokkos::create_mirror_view(d_diag);
    h_cmol_   = Kokkos::create_mirror_view(d_cmol);
    uds_cap = nmax;
  }
  { for (int k=0;k<nmax;k++) h_etaloc_(k) = eta_loc ? eta_loc[k] : 0.0; Kokkos::deep_copy(d_etaloc, h_etaloc_); }
  { fill_h_diag(h_diag_, nmax); Kokkos::deep_copy(d_diag, h_diag_); }
  // per-atom COMPACT molecule slot (mirrors the host cmol built in build_molinv), the device index
  // for d_molinv/d_molsum in project_neutral_device. Only meaningful once a host solve has run (nmol_>0,
  // guarded by device_qcg_eligible()); harmless (all-0) uploads before that, same as eta_loc above.
  { for (int k=0;k<nmax;k++) h_cmol_(k) = cmol ? cmol[k] : 0; Kokkos::deep_copy(d_cmol, h_cmol_); }
  upload_kernel_state();   // gamma/lambda/shield mode (+ Slater tables) for dev_Jshield()
  // resolve the DEVICE kspace once per solve. Null when the deck runs the host
  // pppm/samqeq (e.g. deliberately, or pre- as the workaround) -> the reciprocal falls back
  // to the host round trip, which stays correct, just slower.
  if (eksp) eksp_kk = dynamic_cast<PPPMSamqeqKokkos<DeviceType> *>(eksp);
  molinv_dev_stale = true;   // build_molinv() ran on the host for THIS solve -> refresh once, in
                             // project_neutral_device, rather than on every projection
  { const bigint st = (bigint) update->ntimestep;      // one H build per STEP (see header)
    // key the stored H on everything it depends on, not on the step alone: the neighbour-list build (slot
    // layout; Neighbor::ncalls bumps on every perpetual-list build, including each run setup), the minimizer
    // evaluation (line-search points move atoms at a fixed step), and the Ewald split (lr_alpha <- g_ewald). In
    // dynamics every list rebuild coincides with a new step, so the build count on the normal path is unchanged; and
    // a rebuild from unchanged inputs reproduces d_Hval bit for bit, so an extra build can never move a number.
    const bigint nb = neighbor->ncalls;
    const bigint ev = (update->whichflag == 2 && update->minimize) ? (bigint) update->minimize->neval : -1;
    if (hmat_step != st || hmat_nbuild != nb || hmat_neval != ev || hmat_alpha != lr_alpha) {
      hmat_stale = true; hmat_step = st; hmat_nbuild = nb; hmat_neval = ev; hmat_alpha = lr_alpha;
    } }

  atomKK->sync(ExecutionSpaceFromDevice<DeviceType>::space, X_MASK|TYPE_MASK|MASK_MASK|MOLECULE_MASK);
  d_x = atomKK->k_x.template view<DeviceType>();
  d_type = atomKK->k_type.template view<DeviceType>();
  d_mask = atomKK->k_mask.template view<DeviceType>();
  d_mol = atomKK->k_molecule.template view<DeviceType>();
  d_ilist_f = kkf->d_ilist; d_numneigh_f = kkf->d_numneigh; d_neighbors_f = kkf->d_neighbors;
}

/* ----------------------------------------------------------------------
   device add_reciprocal — out_s[i] += qqrd2e*(prec_i(in_s) - lr_self_meas*in_s[i])
   for local group atoms, mirroring FixQEqSam::add_reciprocal but on device. Stashes device
   atom-q, feeds the input s-block charges, runs the device pppm/samqeq/kk compute_vector_device,
   adds the (grid-self-removed) reciprocal potential, restores q. Engaged only for lr_ewald==3.
-------------------------------------------------------------------------*/
template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::device_add_reciprocal(
    Kokkos::View<double *, DeviceType> in, Kokkos::View<double *, DeviceType> out)
{
  if (!eksp) return;   // no kspace -> caller falls back to host
  const int nloc = atom->nlocal;
  const int nmax = atom->nmax;
  AtomKokkos *atomKK = (AtomKokkos *) atom;
  const double pref = force->qqrd2e, selfc = lr_self_meas;
  if (eksp) eksp->set_operator_self(selfc, nullptr, 0, groupbit);   // as the host add_reciprocal

  /* ---- ALL-DEVICE path. -----------------------------------------------------------
     This was written once before and abandoned ("the bespoke device-q stash produced a wrong
     reciprocal -- 3b-DIAG 0.42"), which is why the host round trip below existed. That verdict was
     a casualty of compute_vector_device gave q a flag-respecting sync, so it pushed the HOST's
     physical charges straight over the device stash. With the q_on_device contract in place the
     stash is sound, and this removes the last per-matvec host round trip from the q-direct solve.
     Falls back to the host path when the kspace is not the device style (e.g. a deck that hosts
     pppm/samqeq deliberately) -- eksp_kk is null there.
     NOTE ON FLAGS: we stash device q, overwrite it, and restore it, so the device ends the call
     holding exactly what it started with. Nothing is therefore marked modified in either space --
     marking would only invite a "sync would discard modifications" clash with the host-side flags
     the fix sets around the solve. ------------------------------------------------------------*/
  if (eksp_kk) {
    atomKK->sync(ExecutionSpaceFromDevice<DeviceType>::space, Q_MASK);   // device q := current physical q
    auto d_q = atomKK->k_q.template view<DeviceType>();
    if ((int) d_qsave.extent(0) < nmax) d_qsave = typename AT::t_kkfloat_1d("kk:qsave", nmax);
    if ((int) d_prec.extent(0) < nmax)  d_prec  = typename AT::t_kkfloat_1d("kk:prec", nmax);
    auto qs = d_qsave; auto pr = d_prec;          // separate declarations: these are four
    auto il = d_ilist_f; auto mk = d_mask;        // DIFFERENT View types (double/double/int/int)
    const int g = s1_gbit, inum = list_full->inum;
    Kokkos::parallel_for(inum, KOKKOS_LAMBDA(const int ii) {      // stash + feed the input charges
      const int i = il(ii);
      if (mk(i) & g) { qs(i) = d_q(i); d_q(i) = in(i); } });
    Kokkos::deep_copy(d_prec, 0.0);                               // compute_vector ACCUMULATES
    eksp_kk->compute_vector_device(d_prec, groupbit, groupbit, false, /*q_on_device=*/true);
    Kokkos::parallel_for(inum, KOKKOS_LAMBDA(const int ii) {      // add, then restore physical q
      const int i = il(ii);
      if (mk(i) & g) { out(i) += pref * (pr(i) - selfc * in(i)); d_q(i) = qs(i); } });
    return;
  }

  // Host round-trip fallback = FixQEqSam::add_reciprocal applied to the device in/out, through the
  // 3a-validated eksp->compute_vector wrapper. Used when the kspace is the HOST pppm/samqeq.
  auto h_in = Kokkos::create_mirror_view(in);   Kokkos::deep_copy(h_in, in);
  auto h_out = Kokkos::create_mirror_view(out);  Kokkos::deep_copy(h_out, out);

  atomKK->sync(Host, Q_MASK);
  double *q = atom->q; int *mask = atom->mask;
  for (int i = 0; i < nloc; i++) if (mask[i] & groupbit) { qsave[i] = q[i]; q[i] = h_in(i); }
  atomKK->modified(Host, Q_MASK);
  for (int i = 0; i < atom->nmax; i++) prec[i] = 0.0;
  eksp->compute_vector(prec, groupbit, groupbit, false);     // raw reciprocal potential (validated)
  for (int i = 0; i < nloc; i++) if (mask[i] & groupbit) {
    h_out(i) += pref * (prec[i] - selfc * h_in(i));
    q[i] = qsave[i];                                          // restore physical q
  }
  atomKK->modified(Host, Q_MASK);
  Kokkos::deep_copy(out, h_out);                              // reciprocal-augmented s-block -> device
}

/* ----------------------------------------------------------------------
   device BiCGStab solving the augmented gated-ACKS2 system on device.
   The augmented (s,u) input is forward-communicated to ghosts each matvec through
   the HOST comm framework (pack_flag SAMKK_FWD, kk_sv scratch) and the 2 constraint
   scalars are MPI bcast/reduced exactly as FixACKS2Sam::more_forward/reverse_comm —
   mirroring fix_acks2_reaxff_kokkos, which likewise host-round-trips the augmented
   vector. The matvec, dot/norm, vector ops and diagonal preconditioner stay on
   device, with the CPU masked-local + NN-offset + scalar-row semantics. Length
   L = 2*NN+2, NN = nlocal+nghost. Assumes upload_device_state() already ran +
   Hdia_inv/Xdia_inv ready (from the CPU init_matvec).
     x_out != null -> write the converged augmented vector there (production; x_out=s,
                       the host calculate_Q then sets q + history). Returns iteration count.
     x_out == null -> self-check: compare the s-block to the CPU s + log. (Does NOT
                       touch s, so the host solve stays byte-identical.)
-------------------------------------------------------------------------*/
template<class DeviceType>
int FixQEqSamKokkos<DeviceType>::run_device_bicgstab(double *b_host, double *x_out)
{
  using V = Kokkos::View<double *, DeviceType>;
  const int NN = s3_NN;            // nlocal + nghost
  const int nloc = atom->nlocal;
  const int L = 2 * NN + 2;
  const int N2 = 2 * NN;
  const int inum = list_full->inum;
  const int gb = s1_gbit;
  const bool lrf = (last_rows_flag != 0);   // this rank owns the 2 constraint scalars
  // resolve the device kspace here (both validate_solve and the BiCGStab override call us, but only the
  // override set eksp_kk -> validate_solve crashed on null). lr_ewald==3 needs it for device_add_reciprocal.
  if (lr_ewald == 3) eksp_kk = dynamic_cast<PPPMSamqeqKokkos<DeviceType> *>(eksp);

  // upload diagonal preconditioner (length nlocal) + RHS from the CPU init_matvec
  // persistent, grow-only (was 14 cudaMalloc + 14 cudaFree per solve). hdi/xdi are read on
  // ilist ∩ group (< nloc) only, so their tail needs no fill; b is filled over [0,L) as before.
  ensure_solve_scratch_aug(L, nloc);
  V d_hdiainv = d_bcg_hdi, d_xdiainv = d_bcg_xdi, d_b = d_bcg_b;
  { auto h = h_bcg_hdi; for (int i=0;i<nloc;i++) h(i)=Hdia_inv[i]; Kokkos::deep_copy(d_hdiainv,h); }
  { auto h = h_bcg_xdi; for (int i=0;i<nloc;i++) h(i)=Xdia_inv[i]; Kokkos::deep_copy(d_xdiainv,h); }
  { auto h = h_bcg_b;   for (int k=0;k<L;k++) h(k)=b_host[k];       Kokkos::deep_copy(d_b,h); }

  V vx=d_bcg_x, vr=d_bcg_r, vrh=d_bcg_rh, vp=d_bcg_p, vq=d_bcg_q,
    vz=d_bcg_z, vqh=d_bcg_qh, vy=d_bcg_y, vg=d_bcg_g, vd=d_bcg_d;
  // Fresh-View state for every per-solve vector (a fresh View was zero-initialised): the solver writes them on
  // ilist ∩ group + the 2 scalar rows only, but matvec() pulls its INPUT over the full [0,L) for the ghost comm,
  // so a slot whose owner or group changed since the last solve would otherwise leak. 10 fills, tens of us.
  for (V v : {vx, vr, vrh, vp, vq, vz, vqh, vy, vg, vd}) Kokkos::deep_copy(v, 0.0);   // vx: initial guess 0

  kk_sv.assign(L, 0.0);                           // host comm scratch (std::vector: no realloc once grown)
  // independent host staging buffer (NOT create_mirror_view(vx): on a Host backend that
  // aliases vx and deep_copy(hbuf,in) would clobber it). cross-space deep_copy on GPU. Persistent.
  auto hbuf = h_bcg_buf;
  std::vector<double> s_cpu;                      // snapshot CPU solution (s is the warmstart guess; do NOT clobber)
  if (!x_out) s_cpu.assign(s, s + L);             // validate mode only: production never reads it

  auto il = d_ilist_f; auto mk = d_mask;
  // inner product over LOCAL atoms (s + u) + the 2 scalar rows on the owning rank, MPI-summed
  auto dot = [&](V a, V b)->double {
    double loc=0; V aa=a,bb=b; auto ill=il, mkk=mk; const int N=NN, g=gb;
    Kokkos::parallel_reduce(inum, KOKKOS_LAMBDA(const int ii,double&t){
      const int i=ill(ii); if(mkk(i)&g) t += aa(i)*bb(i) + aa(N+i)*bb(N+i); }, loc);
    if (lrf) { double sc=0; const int n2=N2;
      Kokkos::parallel_reduce(1, KOKKOS_LAMBDA(const int,double&t){ t += aa(n2)*bb(n2) + aa(n2+1)*bb(n2+1); }, sc);
      loc += sc; }
    double res=loc; if (comm->nprocs>1) MPI_Allreduce(&loc,&res,1,MPI_DOUBLE,MPI_SUM,world);
    return res; };
  auto nrm = [&](V a)->double { return sqrt(dot(a,a)); };
  // y = a*X + b*Z on local s+u + scalars (ghosts untouched)
  auto sum2 = [&](V y,double a,V X,double b,V Z){ V yy=y,xx=X,zz=Z; auto ill=il, mkk=mk; const int N=NN, g=gb;
    Kokkos::parallel_for(inum, KOKKOS_LAMBDA(const int ii){ const int i=ill(ii);
      if(mkk(i)&g){ yy(i)=a*xx(i)+b*zz(i); yy(N+i)=a*xx(N+i)+b*zz(N+i);} });
    if (lrf){ const int n2=N2; Kokkos::parallel_for(1, KOKKOS_LAMBDA(const int){ yy(n2)=a*xx(n2)+b*zz(n2); yy(n2+1)=a*xx(n2+1)+b*zz(n2+1); }); } };
  auto add = [&](V y,double a,V X){ V yy=y,xx=X; auto ill=il, mkk=mk; const int N=NN, g=gb;
    Kokkos::parallel_for(inum, KOKKOS_LAMBDA(const int ii){ const int i=ill(ii);
      if(mkk(i)&g){ yy(i)+=a*xx(i); yy(N+i)+=a*xx(N+i);} });
    if (lrf){ const int n2=N2; Kokkos::parallel_for(1, KOKKOS_LAMBDA(const int){ yy(n2)+=a*xx(n2); yy(n2+1)+=a*xx(n2+1); }); } };
  auto precond = [&](V in, V out){ Kokkos::deep_copy(out,in);   // identity on scalar rows + non-group passthrough
    V inv=in, ov=out, hi=d_hdiainv, xi=d_xdiainv; auto ill=il, mkk=mk; const int N=NN, g=gb;
    Kokkos::parallel_for(inum, KOKKOS_LAMBDA(const int ii){ const int i=ill(ii);
      if(mkk(i)&g){ ov(i)=hi(i)*inv(i); ov(N+i)=xi(i)*inv(N+i);} }); };
  // M*in -> out: forward-comm the augmented (s,u) input to ghosts (host), device functor,
  // then the constraint-scalar rows (local partial sums reduced to the owning rank).
  auto matvec = [&](V in, V out){
    Kokkos::deep_copy(Kokkos::subview(hbuf, std::make_pair(0, L)),          // device -> host (local + scalars);
                      Kokkos::subview(in,   std::make_pair(0, L)));         // [0,L): the buffers are L_cap-sized
    for (int k=0;k<L;k++) kk_sv[k]=hbuf(k);
    pack_flag = SAMKK_FWD; comm->forward_comm(this);          // host: fill kk_sv ghost s,u
    if (comm->nprocs>1) MPI_Bcast(&kk_sv[N2],2,MPI_DOUBLE,last_rows_rank,world);   // scalars to all ranks
    for (int k=0;k<L;k++) hbuf(k)=kk_sv[k];
    Kokkos::deep_copy(Kokkos::subview(d_xaug, std::make_pair(0, L)),        // host -> device padded input WITH ghosts
                      Kokkos::subview(hbuf,   std::make_pair(0, L)));
    d_baug = out; copymode=1;
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType,TagSamMatvecFull>(0,inum), *this);
    double su=0, ss=0; V xa=in; auto ill=il, mkk=mk; const int N=NN, g=gb;
    Kokkos::parallel_reduce(inum, KOKKOS_LAMBDA(const int ii,double&t){const int i=ill(ii); if(mkk(i)&g) t+=xa(N+i);}, su);
    Kokkos::parallel_reduce(inum, KOKKOS_LAMBDA(const int ii,double&t){const int i=ill(ii); if(mkk(i)&g) t+=xa(i);}, ss);
    if (comm->nprocs>1){ double sc_in[2]={su,ss}, sc_out[2]={0,0};
      MPI_Reduce(sc_in,sc_out,2,MPI_DOUBLE,MPI_SUM,last_rows_rank,world); su=sc_out[0]; ss=sc_out[1]; }
    if (lrf){ V ob=out; const double SU=su, SS=ss; const int n2=N2;
      Kokkos::parallel_for(1, KOKKOS_LAMBDA(const int){ ob(n2)=SU; ob(n2+1)=SS; }); }
    copymode=0;
    if (lr_ewald == 3) device_add_reciprocal(in, out);   // gated Ewald: + PPPM reciprocal on s-block
    };

  matvec(vx, vd);
  sum2(vr, 1.0, d_b, -1.0, vd);          // r = b - M x
  double bnorm = nrm(d_b); if (bnorm==0.0) bnorm=1.0;
  // 3b localizer (validate mode): residual of the HOST solution s_cpu under the DEVICE operator.
  // ~0 => device matvec == host matvec (bug is the solver); large => device reciprocal-in-matvec is wrong.
  if (!x_out && lr_ewald == 3) {
    V vsc("dbg:sc",L), vmsc("dbg:msc",L), vrs("dbg:rs",L);
    { auto h=Kokkos::create_mirror_view(vsc); for(int k=0;k<L;k++) h(k)=s_cpu[k]; Kokkos::deep_copy(vsc,h); }
    matvec(vsc, vmsc); sum2(vrs, 1.0, vmsc, -1.0, d_b);
    if (comm->me==0) utils::logmesg(lmp, "samqeq/kk 3b-DIAG: ||M_dev(s_host)-b||/||b|| = {:.3e} "
                                   "(~0 => device op == host op)\n", nrm(vrs)/bnorm);
  }
  double rnorm = nrm(vr);
  // The host solvers publish their solve quality in acks2_relresid/_relresid0 and the
  // ASPC accept gate reads them. This device override did not, so the residual half of the gate silently read
  // the 0.0 initialiser -- i.e. it was DEAD, leaving only the max|dq| bound. Measured shape of that failure:
  // rc=0, no guard, T 295 -> 8578 K. Latent today (device_eligible() excludes lr_alpha>0, so every real
  // lr_ewald=3 deck falls back to the host) but live the moment the device Ewald functor lands.
  acks2_relresid0 = rnorm / bnorm;
  Kokkos::deep_copy(vrh, vr);
  double omega=1.0, rho=1.0, rho_old=1.0, alpha=1.0;
  int nrestart=0; const int maxrestart=8; bool fresh=true; int it=1;
  // certify a converged exit against the true residual + residual replacement, as the host BiCGStab.
  int nreplace=0; const int maxreplace=3; bool moved=false; acks2_relresid_rec=-1.0;
  const double tstop = acks2_stopscale * tolerance;   // stop at stopscale*tol, as the host BiCGStab
  double prev_true = -1.0;                              // audit: floor guard, as the host BiCGStab
  for (;;) {
  for (; it<imax && rnorm/bnorm>tstop; ++it) {
    moved = true;
    rho = dot(vrh, vr);
    if (rho==0.0) { if (nrestart++<maxrestart){ Kokkos::deep_copy(vrh,vr); omega=1.0; fresh=true; continue;} break; }
    if (!fresh) { double beta=(rho/rho_old)*(alpha/omega);
      sum2(vq, 1.0, vp, -omega, vz); sum2(vp, 1.0, vr, beta, vq); }
    else { Kokkos::deep_copy(vp, vr); fresh=false; }
    precond(vp, vd);
    matvec(vd, vz);
    alpha = rho / dot(vrh, vz);
    sum2(vq, 1.0, vr, -alpha, vz);
    // same relative early-exit test as the host BiCGStab (fix_acks2_sam.cpp), and rnorm refreshed so
    // the published resid/b is the returned iterate's. Was `dot(vq,vq) < tolerance` (absolute, squared, stale rnorm).
    { const double qn = sqrt(dot(vq,vq)); if (qn / bnorm <= tstop) { add(vx, alpha, vd); rnorm = qn; break; } }
    precond(vq, vqh);
    matvec(vqh, vy);
    double sigma=dot(vy,vq), yy=dot(vy,vy); omega=sigma/yy;
    sum2(vg, alpha, vd, omega, vqh); add(vx, 1.0, vg); sum2(vr, 1.0, vq, -omega, vy);
    rnorm = nrm(vr);
    if (omega==0.0) { if (nrestart++<maxrestart){ Kokkos::deep_copy(vrh,vr); rho=1.0; fresh=true; continue;} break; }
    rho_old = rho;
  }
  if (!moved || rnorm/bnorm > tolerance) break;      // no new iterate, or budget/breakdown: nothing to certify
  acks2_relresid_rec = rnorm / bnorm;
  matvec(vx, vd); sum2(vr, 1.0, d_b, -1.0, vd);      // true r = b - M x
  rnorm = nrm(vr); moved = false;
  if (rnorm/bnorm <= tstop || it >= imax || nreplace >= maxreplace) break;
  if (rnorm/bnorm <= tolerance && prev_true >= 0.0 && rnorm >= prev_true) break;   // at the floor, tol met
  prev_true = rnorm;
  nreplace++; if (x_out) acks2_nreplace++;               // the self-check (x_out null) does not count
  Kokkos::deep_copy(vrh, vr); omega=1.0; rho=1.0; fresh=true;
  }

  acks2_relresid = rnorm / bnorm;   // publish the final device residual for the ASPC accept gate
  if (x_out && !acks2_capped && acks2_relresid > tolerance) acks2_nonconv++;   // same counter as the host solve

  pack_flag = 0;   // leave the comm flag in the base default (our SAMKK_FWD only fits during the solve)

  auto h_x = h_bcg_x; Kokkos::deep_copy(h_x, vx);   // persistent mirror (a self-copy on a host backend)
  if (x_out) {
    // production: write the converged augmented vector (s + u + scalars); the host
    // calculate_Q forward-comms s to ghosts itself, so only the local block must be right.
    for (int k=0;k<L;k++) x_out[k] = h_x(k);
  } else {
    // self-check: true device residual + s-block diff vs the CPU solution in s
    matvec(vx, vd); sum2(vr, 1.0, d_b, -1.0, vd);
    const double res = nrm(vr) / bnorm;
    double maxdiff=0.0; int *mask=atom->mask;
    for (int i=0;i<nloc;i++) if (mask[i]&groupbit) { double d=fabs(h_x(i)-s_cpu[i]); if(d>maxdiff) maxdiff=d; }
    if (comm->me==0)
      utils::logmesg(lmp, "samqeq/kk self-check, device BiCGStab (nghost={}): {} iters, final ||Mx-b||/||b|| = {:.3e} "
                          "(tol={:.1e}), max|s_dev-s_cpu| = {:.3e}\n", atom->nghost, it, res, tolerance, maxdiff);
  }
  return it;
}

/* ---- one-time self-check: device solve vs CPU (no write-back) ----*/

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::validate_solve()
{
  if (s4_done || !device_eligible()) return;
  s4_done = true;
  upload_device_state();
  // The validate-mode BiCGStab also publishes its residuals (acks2_relresid/_relresid0/_relresid_rec, the
  // ASPC accept gate's inputs) over the setup solve's. Every reader follows a fresh solve today (latent), but a self-check
  // must leave the solver's state as it found it: save and restore. (nonconv/nreplace are already x_out-guarded.)
  const double rr = acks2_relresid, rr0 = acks2_relresid0, rrec = acks2_relresid_rec;
  run_device_bicgstab(b_s, nullptr);   // compares to CPU s + logs; does not touch s
  acks2_relresid = rr; acks2_relresid0 = rr0; acks2_relresid_rec = rrec;
}

/* ----------------------------------------------------------------------
   device per-molecule neutral projection P(v) = v - (per-molecule mean), mirroring
   FixQEqSam::project_neutral. This is the one device primitive
   missing for a q-direct device qeq_cg (the validated lr_ewald=2 ASPC path): the H matvec
   (TagSamMatvecH) and the reciprocal (device_add_reciprocal) already exist; project_neutral did
   not. Only the small nmol_-length per-molecule sum is host-bounced for the MPI reduce.
   nmol_ = nactive (compact fragment count) and d_molinv/d_molsum are COMPACT-indexed, mirroring
   the host molinv/molsum -- indexed by the per-atom COMPACT slot d_cmol (uploaded in
   upload_device_state from the host cmol built in build_molinv), NOT the raw d_mol.
-------------------------------------------------------------------------*/
template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::project_neutral_device(Kokkos::View<double *, DeviceType> v)
{
  const int nmol = nmol_;
  if (nmol <= 0) return;
  if (s7_nmol != nmol) {
    d_molinv = Kokkos::View<double *, DeviceType>("kk:molinv", nmol);
    d_molsum = Kokkos::View<double *, DeviceType>("kk:molsum", nmol);
    h_molsum_ = Kokkos::create_mirror_view(d_molsum);   // sized with d_molsum, reused per MPI bounce
    s7_nmol = nmol;
    molinv_dev_stale = true;
  }
  // upload per-molecule 1/count. perf: molinv is rebuilt by build_molinv ONCE PER SOLVE on the host,
  // not per matvec, so upload it per solve (upload_device_state marks it stale) instead of on every one
  // of the ~2 projections per CG iteration.
  if (molinv_dev_stale) {
    auto h = Kokkos::create_mirror_view(d_molinv);
    for (int m = 0; m < nmol; m++) h(m) = molinv[m];
    Kokkos::deep_copy(d_molinv, h);
    molinv_dev_stale = false;
  }
  Kokkos::deep_copy(d_molsum, 0.0);
  auto ms = d_molsum; auto minv = d_molinv; auto cml = d_cmol; auto mask = d_mask; auto il = d_ilist_f;
  const int inum = list_full->inum; const int g = s1_gbit;
  // 1) per-molecule sum of v over in-group LOCAL atoms (atomic scatter into the COMPACT molecule slot)
  Kokkos::parallel_for(inum, KOKKOS_LAMBDA(const int ii){ const int i=il(ii);
    if (mask(i)&g) Kokkos::atomic_add(&ms(cml(i)), v(i)); });
  // 2) MPI-reduce the per-molecule sums across ranks (host bounce; nmol doubles)
  if (comm->nprocs > 1) {
    auto h_ms = h_molsum_; Kokkos::deep_copy(h_ms, d_molsum);
    MPI_Allreduce(MPI_IN_PLACE, h_ms.data(), nmol, MPI_DOUBLE, MPI_SUM, world);
    Kokkos::deep_copy(d_molsum, h_ms);
  }
  // 3) subtract the per-molecule mean: v[i] -= sum(cmol(i)) * molinv(cmol(i))
  Kokkos::parallel_for(inum, KOKKOS_LAMBDA(const int ii){ const int i=il(ii);
    if (mask(i)&g) v(i) -= ms(cml(i)) * minv(cml(i)); });
}

/* ---- one-time self-check: device project_neutral vs an independent host reference ----*/
template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::validate_project_neutral()
{
  // Runs whenever the per-molecule projector is live (the q-direct lr_ewald=2 path builds molinv), default
  // default route only. NOT gated on device_eligible() — that is the s/t BiCGStab path (lr_ewald 0/3), which does
  // NOT use project_neutral, so it would early-return and never exercise this primitive.
  if (s7_done || nmol_ <= 0 || !molinv || !list_full) return;
  if (update->ntimestep > 0 && !setup_force_solve) return;   /* = setup_resolve, which FixQEqSam::setup_pre_force has already reset to 0 here*/   // no host H/solve on a skipped boundary setup (see validate_qeq_matvec)
  s7_done = true;
  upload_device_state();
  const int nloc = atom->nlocal;
  int *mask = atom->mask; tagint *tag = atom->tag;
  // deterministic, NON-neutral test vector over local in-group atoms
  std::vector<double> hv(nloc, 0.0);
  for (int i=0;i<nloc;i++) if (mask[i]&groupbit) hv[i] = 0.13*(double)(tag[i] % 7) - 0.37;
  // independent host reference = the DEFAULT projector (same math as FixQEqSam::project_neutral, skip=0).
  // indexed by the per-atom COMPACT slot cmol[i] (built in build_molinv), not the raw atom->molecule[i].
  std::vector<double> hsum(nmol_, 0.0);
  for (int i=0;i<nloc;i++) if (mask[i]&groupbit) hsum[cmol[i]] += hv[i];
  if (comm->nprocs > 1) MPI_Allreduce(MPI_IN_PLACE, hsum.data(), nmol_, MPI_DOUBLE, MPI_SUM, world);
  std::vector<double> href(hv);
  for (int i=0;i<nloc;i++) if (mask[i]&groupbit) href[i] -= hsum[cmol[i]] * molinv[cmol[i]];
  // device path
  Kokkos::View<double *, DeviceType> dv("kk:s7v", nloc);
  { auto h=Kokkos::create_mirror_view(dv); for(int i=0;i<nloc;i++) h(i)=hv[i]; Kokkos::deep_copy(dv,h); }
  project_neutral_device(dv);
  auto h_dv = Kokkos::create_mirror_view_and_copy(LMPHostType(), dv);
  double maxdiff=0.0; for (int i=0;i<nloc;i++) if (mask[i]&groupbit){ double d=fabs(h_dv(i)-href[i]); if(d>maxdiff) maxdiff=d; }
  double gmax=maxdiff; if (comm->nprocs>1) MPI_Allreduce(&maxdiff,&gmax,1,MPI_DOUBLE,MPI_MAX,world);
  if (comm->me==0)
    utils::logmesg(lmp, "samqeq/kk self-check, device project_neutral: max|P_dev - P_host| = {:.3e} "
                        "(default path; ~0 => primitive correct)\n", gmax);
}

/* ----------------------------------------------------------------------
   device q-direct matvec out = P(η·x + H·x + reciprocal·x), mirroring FixQEqSam::qeq_matvec.
   Assembles the validated pieces: device diagonal (η_i+ridge)·x + off-diagonal H (TagSamMatvecH) +
   the reciprocal via a HOST add_reciprocal bounce (correctness-first) or the device reciprocal when the
   kspace is pppm/samqeq/kk + project_neutral_device. x's ghosts are filled by a host forward_comm
   (pack_flag=6 delegates to FixQEqSam). DEFAULT path: scalar ridge (ridge_local not handled here).
-------------------------------------------------------------------------*/
/* perf: (re)size the persistent per-matvec scratch. The old code built two std::vectors and four
   Kokkos mirror views inside every matvec; at ~7 matvecs/step that showed up in nsys as 590
   cudaMalloc/cudaFree pairs and 1365 synchronous cudaMemcpy calls for a 2-step run (767 ms in
   cudaMemcpy, 530 ms in cudaDeviceSynchronize). Nothing here depends on the iterate, only on nmax.*/
template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::ensure_matvec_scratch(int nmax)
{
  if (mv_cap >= nmax) return;
  mv_hx.assign(nmax, 0.0);
  mv_ov.assign(nmax, 0.0);
  // host_mirror_type is itself a View type -> construct it directly (no device-side probe
  // allocation). NB Kokkos 5 removed the old `HostMirror` spelling (deprecated -> unavailable here).
  // On a host-backed DeviceType this is the same type as the device view, which is exactly right:
  // the deep_copies below then degenerate to host-to-host copies.
  mv_hxvec = typename Kokkos::View<double *, DeviceType>::host_mirror_type("kk:mv_hx", nmax);
  mv_hout  = typename Kokkos::View<double *, DeviceType>::host_mirror_type("kk:mv_hout", nmax);
  mv_cap = nmax;
}

/* ---- persistent per-solve vectors, grow-only, keyed on the Views' own extents (see the header).
   Each group is (re)allocated as a whole so one extent speaks for all of it, and the device View and its host
   mirror are always created together (whole-View deep_copy needs equal extents). nmax never shrinks, so after a
   reallocation extent == nmax and the callers' full-extent fills cover every slot. ----*/
template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::ensure_solve_scratch_nmax(int nmax)
{
  if ((int) d_qcg_b.extent(0) >= nmax) return;
  using V = Kokkos::View<double *, DeviceType>;
  d_cf_x    = V("kk:cf_x", nmax);   h_cf_x    = Kokkos::create_mirror_view(d_cf_x);
  d_cf_out  = V("kk:cf_out", nmax); h_cf_out  = Kokkos::create_mirror_view(d_cf_out);
  d_qcg_b   = V("qcg:b", nmax);     h_qcg_b   = Kokkos::create_mirror_view(d_qcg_b);
  d_qcg_x   = V("qcg:x", nmax);     h_qcg_x   = Kokkos::create_mirror_view(d_qcg_x);
  d_qcg_hdi = V("qcg:hdi", nmax);   h_qcg_hdi = Kokkos::create_mirror_view(d_qcg_hdi);
  d_qcg_r = V("qcg:r", nmax); d_qcg_d = V("qcg:d", nmax); d_qcg_q = V("qcg:q", nmax); d_qcg_p = V("qcg:p", nmax);
}

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::ensure_solve_scratch_aug(int L, int nloc)
{
  using V = Kokkos::View<double *, DeviceType>;
  if ((int) d_bcg_hdi.extent(0) < nloc) {
    d_bcg_hdi = V("kk:Hdiainv", nloc); h_bcg_hdi = Kokkos::create_mirror_view(d_bcg_hdi);
    d_bcg_xdi = V("kk:Xdiainv", nloc); h_bcg_xdi = Kokkos::create_mirror_view(d_bcg_xdi);
  }
  // d_xaug is shared with validate_matvecFull (which creates it at its own 2*NN+2 once): grow it on L, never re-create
  if ((int) d_xaug.extent(0) < L) d_xaug = V("s5:xaug", L);
  if ((int) d_bcg_b.extent(0) >= L) return;
  d_bcg_b = V("kk:b", L); h_bcg_b = Kokkos::create_mirror_view(d_bcg_b);
  d_bcg_x = V("kk:x", L); h_bcg_x = Kokkos::create_mirror_view(d_bcg_x);
  d_bcg_r = V("kk:r", L); d_bcg_rh = V("kk:rh", L); d_bcg_p = V("kk:p", L); d_bcg_q = V("kk:q", L);
  d_bcg_z = V("s5:z", L); d_bcg_qh = V("s5:qh", L); d_bcg_y = V("s5:y", L); d_bcg_g = V("s5:g", L); d_bcg_d = V("s5:d", L);
  h_bcg_buf = Kokkos::View<double *, Kokkos::HostSpace>("s5:hbuf", L);
}

template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::qeq_matvec_device(Kokkos::View<double *, DeviceType> x,
                                                    Kokkos::View<double *, DeviceType> out,
                                                    bool with_diag, bool with_proj)
{
  const int inum = list_full->inum;
  const int nall = atom->nlocal + atom->nghost;
  const int nloc = atom->nlocal;
  const int nmax = atom->nmax;
  const int g = s1_gbit;
  ensure_matvec_scratch(nmax);   // perf: persistent host/mirror scratch (was: 2 vectors + 4 mirror
                                 // views allocated PER MATVEC — see ensure_matvec_scratch)
  if (tm_on < 0) { const char *e = getenv("SAMQEQ_KK_TIME"); tm_on = (e && atoi(e)) ? 1 : 0; }
  const bool tmon = (tm_on == 1);
  double t0 = 0.0;
  if (tmon) { Kokkos::fence(); t0 = platform::walltime(); tm_calls++; }
  // Copy only [0,nall) and through a SUBVIEW pair, so the transfers never depend on the caller's view
  // extent matching the scratch's (deep_copy of whole views requires exact extents; the CG's vectors
  // are nmax-sized today, but a size assumption that aborts at runtime is not worth taking).
  auto pull = [&](Kokkos::View<double *, DeviceType> d,
                  typename Kokkos::View<double *, DeviceType>::host_mirror_type h, int n) {
    Kokkos::deep_copy(Kokkos::subview(h, std::make_pair(0, n)),
                      Kokkos::subview(d, std::make_pair(0, n)));
  };
  auto push = [&](typename Kokkos::View<double *, DeviceType>::host_mirror_type h,
                  Kokkos::View<double *, DeviceType> d, int n) {
    Kokkos::deep_copy(Kokkos::subview(d, std::make_pair(0, n)),
                      Kokkos::subview(h, std::make_pair(0, n)));
  };
  // 1) forward-comm x to ghosts. The device fix-comm path is not open to us: CommKokkos::forward_comm
  //    (Fix*) takes the legacy host route for any fix with execution_space == Host, and ours is Host
  //    deliberately (see the constructor — Device would let the framework mark atom:q device-modified
  //    while the host solve marks it host-modified, which trips DualView's concurrent-modification
  //    check). So the round trip stays, but it carries only what it must:
  //      - pull only [0,nlocal): the ghost entries are the comm's OUTPUT, not its input
  //      - pack straight out of the mirror (comm_v = its data) instead of copying through mv_hx
  //      - push back only [nlocal,nall): the local half is already correct on device
  //    With nghost ~ 4x nlocal on these cells that is ~10N bytes of traffic down to ~5N, and two
  //    O(nall) host loops removed.
  if ((int)d_xvec.extent(0) < nmax) d_xvec = Kokkos::View<double *, DeviceType>("kk:qx", nmax);
  pull(x, mv_hxvec, nloc);
  comm_v = mv_hxvec.data(); pack_flag = 6; comm->forward_comm(this); pack_flag = 0;
  { const int nghost = nall - nloc;
    if (nghost > 0) {
      Kokkos::deep_copy(Kokkos::subview(d_xvec, std::make_pair(nloc, nall)),
                        Kokkos::subview(mv_hxvec, std::make_pair(nloc, nall)));
    }
    // the local half never left the device: copy it straight across (device-to-device)
    Kokkos::deep_copy(Kokkos::subview(d_xvec, std::make_pair(0, nloc)),
                      Kokkos::subview(x, std::make_pair(0, nloc)));
  }
  double *hx = mv_hxvec.data();   // the reciprocal's host bounce reads the comm'd vector from here
  if (tmon) { Kokkos::fence(); const double t = platform::walltime(); tm_comm += t - t0; t0 = t; }
  // 2) off-diagonal H·x -> d_bH. Ewald (lr_ewald 2/3) uses the erfc J_shield functor; lr_ewald=0 (DSF) the taper.
  if ((int)d_bH.extent(0) < nmax) d_bH = Kokkos::View<double *, DeviceType>("kk:bH", nmax);
  upload_kernel_state();   // gamma + PQEq lambda + shield mode (+ Slater tables) for dev_Jshield()
  s8_alpha = lr_alpha;
  copymode = 1;
  if (lr_ewald == 2 || lr_ewald == 3) {
    // stored-H when it fits — evaluate every pair's kernel once per SOLVE, then stream it
    // per CG iteration (see the functors' header comment). One allocation attempt; on failure the
    // matrix-free functor stays, so a system too large for the matrix still runs, just slower.
    const int maxn = (int) d_neighbors_f.extent(1);
    if (hmat_ok && ((int) d_Hval.extent(0) < inum || (int) d_Hval.extent(1) < maxn)) {
      copymode = 0;
      try {
        d_Hval = t_hval_2d("kk:Hval", inum, maxn);
      } catch (std::exception &e) {
        hmat_ok = false;
        if (comm->me == 0)
          error->warning(FLERR, "samqeq/kk: stored-H needs {:.2f} GB and the allocation failed ({}) "
                                "— falling back to the matrix-free matvec, which re-evaluates every "
                                "pair kernel on every CG iteration",
                         (double) inum * maxn * 8.0 / 1073741824.0, e.what());
      }
      hmat_stale = true;
      copymode = 1;
    }
    if (hmat_ok && !hmat_msg && comm->me == 0) {
      hmat_msg = true;
      utils::logmesg(lmp, "samqeq/kk: stored-H device matvec active ({} x {} slots, {:.2f} GB) — the "
                          "pair kernels are evaluated once per solve instead of once per CG iteration\n",
                     inum, maxn, (double) inum * maxn * 8.0 / 1073741824.0);
    }
    if (hmat_ok) {
      // ★ launch SMALL functors, never *this — the fix carries ~141 MB of host-mirrored neighbour
      // lists in std::vectors, and Kokkos copies the functor by value on every launch (see the
      // header). That copy, not the arithmetic, was 97% of the device solve.
      const int lsz = (inum + spmv_teamsize - 1) / spmv_teamsize;
      SamShieldKernel<DeviceType> Jsh;
      Jsh.gamma = d_gamma; Jsh.J = d_slater_J; Jsh.dJ = d_slater_dJ;
      Jsh.lambda = s8_lambda; Jsh.rmin = slater_rmin; Jsh.dr = slater_dr;
      Jsh.mode = s8_shield; Jsh.npts = slater_npts;
      if (hmat_stale) {
        SamBuildHFunctor<DeviceType> bf;
        bf.Hval = d_Hval; bf.x = d_x; bf.type = d_type; bf.mask = d_mask;
        bf.ilist = d_ilist_f; bf.numneigh = d_numneigh_f; bf.neighbors = d_neighbors_f;
        bf.Jsh = Jsh; bf.inum = inum; bf.gbit = g;
        bf.swb2 = s1_swb * s1_swb; bf.qqrd2e = s1_qqrd2e; bf.alpha = lr_alpha;
        Kokkos::parallel_for(Kokkos::TeamPolicy<DeviceType>(lsz, spmv_teamsize, spmv_vectorsize), bf);
        hmat_stale = false;
        if (tmon) { Kokkos::fence(); const double t = platform::walltime(); tm_hbuild += t - t0; t0 = t; tm_builds++; }
      }
      SamSpMVFunctor<DeviceType> mf;
      mf.Hval = d_Hval; mf.xvec = d_xvec; mf.bH = d_bH; mf.mask = d_mask;
      mf.ilist = d_ilist_f; mf.numneigh = d_numneigh_f; mf.neighbors = d_neighbors_f;
      mf.inum = inum; mf.gbit = g;
      Kokkos::parallel_for(Kokkos::TeamPolicy<DeviceType>(lsz, spmv_teamsize, spmv_vectorsize), mf);
    } else {
      Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagSamMatvecHErfc>(0, inum), *this);
    }
  } else {
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagSamMatvecH>(0, inum), *this);
  }
  copymode = 0;
  // 3) diagonal: out(i) = bH(i) + (eta_i + ridge)*x(i) for group atoms (ghost rows zeroed)
  auto bH=d_bH; auto xv=d_xvec; auto dg=d_diag; auto mk=d_mask; auto il=d_ilist_f;
  // diagonal = the host solve diagonal etaloc_diag_of(i), uploaded per solve (fill_h_diag): eta[t] (gself-folded)
  // on the plain path, eta[t] + (eta_loc - eta0) under etaloc/quartic. It was
  // `(lr_etaloc||lr_quartic) ? eta_loc : eta[t]`, an earlier host form, which dropped gself under etaloc
  // (self-check 3.67, dq 1.68 e -- the device solved the gself-free operator).
  // The per-atom ridge rides in d_diag (fill_h_diag adds ridge_atom[i] under ridge_local), so the scalar term below is
  // ridge_cur only when the ridge is scalar -- the exact mirror of the host `ridge_local ? ridge_atom[i] : ridge_cur`.
  if (tmon) { Kokkos::fence(); const double t = platform::walltime(); tm_spmv += t - t0; t0 = t; }
  const double rc = ridge_local ? 0.0 : ridge_cur;
  Kokkos::deep_copy(out, 0.0);
  const bool wdiag = with_diag;   // coulomb_field wants the off-diagonal operator only
  Kokkos::parallel_for(inum, KOKKOS_LAMBDA(const int ii){ const int i=il(ii);
    if (mk(i)&g){ const double eta_i = dg(i);
                  out(i) = wdiag ? bH(i) + (eta_i + rc)*xv(i) : bH(i); } });
  // 4) reciprocal (lr_ewald 2/3): host bounce through FixQEqSam::add_reciprocal (feeds the input charges to PPPM).
  //    ⚠ THE remaining per-matvec host round trip. Removing it needs the reciprocal itself on device
  //    (eksp_kk->compute_vector_device, the path used by lr_ewald=3), which runs below when the
  //    kspace is pppm/samqeq/kk.
  if (tmon) { Kokkos::fence(); const double t = platform::walltime(); tm_diag += t - t0; t0 = t; }
  if (lr_ewald == 2 || lr_ewald == 3) {
    if (eksp_kk) {
      // all-device — d_xvec already holds the comm'd input charges, and
      // device_add_reciprocal stashes/feeds/restores the DEVICE q around a device compute_vector.
      // No host round trip, no per-matvec nmax copies.
      device_add_reciprocal(d_xvec, out);
    } else {
      double *ov = mv_ov.data();            // host kspace -> the (correct, slower) round trip
      pull(out, mv_hout, nall);
      for (int i = 0; i < nall; i++) ov[i] = mv_hout(i);
      add_reciprocal(hx, ov);               // hx = comm'd input charges; ov += (grid-self-removed) reciprocal
      for (int i = 0; i < nall; i++) mv_hout(i) = ov[i];
      push(mv_hout, out, nall);
    }
  }
  if (tmon) { Kokkos::fence(); const double t = platform::walltime(); tm_recip += t - t0; t0 = t; }
  // 5) projection onto the per-molecule-neutral subspace
  if (with_proj) project_neutral_device(out);
  if (tmon) { Kokkos::fence(); tm_proj += platform::walltime() - t0; }
}

/* where the device matvec's time actually goes. Enabled by SAMQEQ_KK_TIME=1.*/
template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::post_run()
{
  atomKK->sync(Host, X_MASK | IMAGE_MASK);   // the base post_run reads host x/image (position signature)
  FixQEqSam::post_run();   // host-side phase table (SAMQEQ_HOST_TIME=1)
  // always say how many HOST CSR matvecs ran after the setup self-checks when devsolve is on -- 0 is the
  // proof that every H consumer stayed on device (the kk arm's kk_log.txt expectation); the counter is zeroed at the
  // end of setup_pre_force, after the host references.
  if (device_solve_on && comm->me == 0)
    utils::logmesg(lmp, "samqeq/kk: host csr matvec ran {} times after the setup self-checks (0 = every H consumer stayed "
                        "on device)\n", host_mv_calls);
  if (tm_on != 1 || comm->me != 0 || tm_calls == 0) return;
  const double tot = tm_comm + tm_hbuild + tm_spmv + tm_diag + tm_recip + tm_proj;
  utils::logmesg(lmp, "samqeq/kk TIMING: host csr matvec ran {} times after the setup self-checks\n", host_mv_calls);
  utils::logmesg(lmp, "samqeq/kk TIMING over {} device matvecs ({} H builds), total {:.3f} s\n"
                      "   ghost comm of x (host round trip) {:8.3f} s  {:5.1f}%\n"
                      "   H build (once per solve)          {:8.3f} s  {:5.1f}%\n"
                      "   H apply (SpMV per iteration)      {:8.3f} s  {:5.1f}%\n"
                      "   diagonal                          {:8.3f} s  {:5.1f}%\n"
                      "   reciprocal                        {:8.3f} s  {:5.1f}%\n"
                      "   project_neutral                   {:8.3f} s  {:5.1f}%\n",
                 tm_calls, tm_builds, tot,
                 tm_comm, 100*tm_comm/tot, tm_hbuild, 100*tm_hbuild/tot, tm_spmv, 100*tm_spmv/tot,
                 tm_diag, 100*tm_diag/tot, tm_recip, 100*tm_recip/tot, tm_proj, 100*tm_proj/tot);
  if (eksp_kk && eksp_kk->tk_calls > 0) {   // what the reciprocal is actually made of
    const double r = eksp_kk->tk_rho + eksp_kk->tk_b2fft + eksp_kk->tk_fft + eksp_kk->tk_ucomm + eksp_kk->tk_proj;
    utils::logmesg(lmp, "   reciprocal split over {} calls, {:.3f} s\n"
                        "      masked make_rho      {:8.3f} s  {:5.1f}%\n"
                        "      brick2fft + rev comm {:8.3f} s  {:5.1f}%\n"
                        "      FFT x2 + greens      {:8.3f} s  {:5.1f}%\n"
                        "      u_brick fwd comm     {:8.3f} s  {:5.1f}%\n"
                        "      project to atoms     {:8.3f} s  {:5.1f}%\n",
                   eksp_kk->tk_calls, r,
                   eksp_kk->tk_rho, 100*eksp_kk->tk_rho/r, eksp_kk->tk_b2fft, 100*eksp_kk->tk_b2fft/r,
                   eksp_kk->tk_fft, 100*eksp_kk->tk_fft/r, eksp_kk->tk_ucomm, 100*eksp_kk->tk_ucomm/r,
                   eksp_kk->tk_proj, 100*eksp_kk->tk_proj/r);
  }
}

/* ---- coulomb_field on device — see the header. Same operator as the host version,
   P(H·x + reciprocal·x), minus the η diagonal. ----*/
template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::coulomb_field(double *x, double *out, bool project)
{
  if (host_H_needed()) { FixQEqSam::coulomb_field(x, out, project); return; }   // same predicate: if the
                          // host H is being built, use it; if it is not, this must not read it
  const int nmax = atom->nmax, nloc = atom->nlocal;
  upload_device_state();          // positions/lists for THIS step (also re-arms the stored-H build)
  ensure_solve_scratch_nmax(nmax);   // persistent, grow-only (was 2 cudaMalloc + 2 cudaFree per call)
  auto dx = d_cf_x, dout = d_cf_out;
  { auto h = h_cf_x;
    for (int i = 0; i < nmax; i++) h(i) = (i < nloc) ? x[i] : 0.0;   // FULL extent (== nmax): the ghost tail is
    Kokkos::deep_copy(dx, h); }                                        // re-zeroed exactly as the fresh View was
  qeq_matvec_device(dx, dout, /*with_diag=*/false, /*with_proj=*/project);   // dout: deep_copy(out,0.0) inside
  { auto h = h_cf_out; Kokkos::deep_copy(h, dout);
    for (int i = 0; i < nmax; i++) out[i] = (i < nloc) ? h(i) : 0.0;   // ghosts: the host version leaves
  }                                                                    // them assembled-away; callers read locals
}

/* ---- the full solve operator for host consumers outside qeq_cg -- see the header. The coulomb_field
   wrapper with the diagonal on: P((eta_i [+ ridge]) x_i + H·x + recip·x). Under an engaged device solve the host CSR H
   is stale (host_H_needed() false => no compute_H since setup), which is what `ridge eig ... stride` hit at its first
   stride. ridge_cur is whatever the caller set (estimate_lambda_min zeroes it for the BARE operator and
   restores it after), ridge_atom rides in d_diag under ridge_local -- the same diagonal the host qeq_matvec applies. ----*/
template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::lanczos_matvec(double *x, double *out)
{
  if (host_H_needed()) { FixQEqSam::lanczos_matvec(x, out); return; }   // host H maintained -> the host matvec (byte-identical)
  const int nmax = atom->nmax, nloc = atom->nlocal;
  upload_device_state();          // this Picard iteration's diagonal (eta_loc, ridge_atom) + positions/lists; stored-H stamp per step
  ensure_solve_scratch_nmax(nmax);
  auto dx = d_cf_x, dout = d_cf_out;
  { auto h = h_cf_x;
    for (int i = 0; i < nmax; i++) h(i) = (i < nloc) ? x[i] : 0.0;   // full extent: ghosts are filled by the device
    Kokkos::deep_copy(dx, h); }                                        // matvec's own forward comm
  qeq_matvec_device(dx, dout, /*with_diag=*/true, /*with_proj=*/true);
  { auto h = h_cf_out; Kokkos::deep_copy(h, dout);
    for (int i = 0; i < nmax; i++) out[i] = (i < nloc) ? h(i) : 0.0;   // callers read local in-group rows only
  }
}

/* ---- one-time self-check: device qeq_matvec vs host FixQEqSam::qeq_matvec ----*/
template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::validate_qeq_matvec()
{
  if (s8_done || nmol_ <= 0 || !molinv || !list_full) return;
  // a run-BOUNDARY setup that skips the solve never builds the host H (CSR) this check multiplies by.
  // Before setup_refresh_caches() rebuilt molinv there, the `!molinv` test above returned early on that path; it no
  // longer does, so test the skip itself -- as ntimestep > 0 && !setup_force_solve, because setup_resolve is reset to 0 before
  // FixQEqSam::setup_pre_force returns (fix_qeq_sam.cpp:488) (s8_done stays false, exactly as before) -- restart_roundtrip segfaulted in
  // csr_matvec_add under -sf kk without this.
  if (update->ntimestep > 0 && !setup_force_solve) return;   /* = setup_resolve, which FixQEqSam::setup_pre_force has already reset to 0 here*/
  s8_done = true;
  if (!device_kernel_ok()) { warn_shield_kk_once(); return; }
  upload_device_state();
  const int nmax = atom->nmax;
  const int nloc = atom->nlocal;
  int *mask = atom->mask; tagint *tag = atom->tag;
  // deterministic test vector on local in-group atoms
  std::vector<double> xh(nmax, 0.0);
  for (int i=0;i<nloc;i++) if (mask[i]&groupbit) xh[i] = 0.11*(double)(tag[i] % 5) - 0.2;
  // host reference: ref = P(η·x + H·x + recip·x). qeq_matvec forward-comms its input in place.
  std::vector<double> xhost(xh), ref(nmax, 0.0);
  FixQEqSam::qeq_matvec(xhost.data(), ref.data());   // explicit host reference (qeq_matvec itself is not virtual; the
                                                     // hook lanczos_matvec is, and it would route to the device)
  // device path on the SAME local input (qeq_matvec_device does its own forward_comm)
  Kokkos::View<double *, DeviceType> dx("s8:x", nmax), out("s8:out", nmax);
  { auto h=Kokkos::create_mirror_view(dx); for(int i=0;i<nmax;i++) h(i)=(i<nloc?xh[i]:0.0); Kokkos::deep_copy(dx,h); }
  qeq_matvec_device(dx, out);
  auto h_out = Kokkos::create_mirror_view_and_copy(LMPHostType(), out);
  double maxdiff=0.0, refmax=0.0;
  for (int i=0;i<nloc;i++) if (mask[i]&groupbit){ double d=fabs(h_out(i)-ref[i]); if(d>maxdiff) maxdiff=d;
                                                   if (fabs(ref[i])>refmax) refmax=fabs(ref[i]); }
  double gmax=maxdiff, grefmax=refmax;
  if (comm->nprocs>1) { MPI_Allreduce(&maxdiff,&gmax,1,MPI_DOUBLE,MPI_MAX,world);
                        MPI_Allreduce(&refmax,&grefmax,1,MPI_DOUBLE,MPI_MAX,world); }
  if (comm->me==0)
    utils::logmesg(lmp, "samqeq/kk self-check, device qeq_matvec (q-direct): max|M_dev - M_host| = {:.3e} "
                        "(eta+H+recip+project; ~0 => operator correct)\n", gmax);
  // This check used to only LOG: an etaloc+gself deck read 3.67 here and the device solve went ahead on the wrong
  // operator. A device operator that is not the host's must not solve. Collective decision
  // (gmax/grefmax are global), so every rank disables together.
  if (gmax > 1.0e-8 * (grefmax > 1.0 ? grefmax : 1.0)) {
    if (comm->me == 0)
      error->warning(FLERR, "samqeq/kk q-direct matvec self-check: device qeq_matvec differs from the host operator by {:.3e} -- device "
                            "solve DISABLED for this run (falling back to the host CG)", gmax);
    device_solve_on = false;
  }
}

/* ----------------------------------------------------------------------
   device q-direct projected CG, mirroring FixQEqSam::qeq_cg. Solves Ã·x=b on the per-molecule-neutral
   subspace (Ã=P·H SPD there) with the Jacobi preconditioner Hdia_inv, using qeq_matvec_device for Ã·v
   and project_neutral_device on the preconditioned directions. Device dot/axpy; same imax/tolerance as
   the host. b_host = projected RHS. NOTE: each matvec host-bounces the comm + reciprocal (correctness-first).
-------------------------------------------------------------------------*/
template<class DeviceType>
int FixQEqSamKokkos<DeviceType>::run_device_qcg(double *b_host, double *x_out)
{
  using V = Kokkos::View<double *, DeviceType>;
  const int nmax = atom->nmax, nloc = atom->nlocal, inum = list_full->inum, g = s1_gbit;
  ensure_solve_scratch_nmax(nmax);   // persistent, grow-only (was 7 cudaMalloc + 7 cudaFree per solve)
  V vb=d_qcg_b, vx=d_qcg_x, vr=d_qcg_r, vd=d_qcg_d, vq=d_qcg_q, vp=d_qcg_p, dhi=d_qcg_hdi;
  { auto h=h_qcg_b;   for(int i=0;i<nmax;i++) h(i)=(i<nloc?b_host[i]:0.0);   Kokkos::deep_copy(vb,h); }    // full extent,
  { auto h=h_qcg_hdi; for(int i=0;i<nmax;i++) h(i)=(i<nloc?Hdia_inv[i]:0.0);  Kokkos::deep_copy(dhi,h); }   // == fresh View
  // warm-start from x_out (the host qeq_cg uses x as the initial guess; ASPC passes the predictor here). null=>0.
  { auto h=h_qcg_x;   for(int i=0;i<nmax;i++) h(i)=(x_out&&i<nloc)?x_out[i]:0.0; Kokkos::deep_copy(vx,h); }
  // The CG writes r/d/q/p on ilist ∩ group only. A fresh View was zero everywhere else, and d is a matvec INPUT
  // (pulled over [0,nlocal) and forward-comm'd), so a slot whose owner or group changed since the last solve
  // would otherwise leak its stale value into the operator. Restore the fresh-View state: 4 fills, ~10 us.
  Kokkos::deep_copy(vr, 0.0); Kokkos::deep_copy(vd, 0.0); Kokkos::deep_copy(vq, 0.0); Kokkos::deep_copy(vp, 0.0);
  auto il=d_ilist_f, mk=d_mask;
  auto dot=[&](V a,V b)->double{ double loc=0; V aa=a,bb=b; auto ill=il,mkk=mk; const int gg=g;
    Kokkos::parallel_reduce(inum, KOKKOS_LAMBDA(const int ii,double&t){ const int i=ill(ii); if(mkk(i)&gg) t+=aa(i)*bb(i); }, loc);
    double res=loc; if(comm->nprocs>1) MPI_Allreduce(&loc,&res,1,MPI_DOUBLE,MPI_SUM,world); return res; };
  auto axpby=[&](V y,double a,V X,double b,V Z){ V yy=y,xx=X,zz=Z; auto ill=il,mkk=mk; const int gg=g;
    Kokkos::parallel_for(inum, KOKKOS_LAMBDA(const int ii){ const int i=ill(ii); if(mkk(i)&gg) yy(i)=a*xx(i)+b*zz(i); }); };
  auto axpy=[&](V y,double a,V X){ V yy=y,xx=X; auto ill=il,mkk=mk; const int gg=g;
    Kokkos::parallel_for(inum, KOKKOS_LAMBDA(const int ii){ const int i=ill(ii); if(mkk(i)&gg) yy(i)+=a*xx(i); }); };
  auto precond=[&](V r,V p){ V rr=r,pp=p,hh=dhi; auto ill=il,mkk=mk; const int gg=g;
    Kokkos::parallel_for(inum, KOKKOS_LAMBDA(const int ii){ const int i=ill(ii); if(mkk(i)&gg) pp(i)=hh(i)*rr(i); }); };
  // r = b - Ã·x ; d = M^-1 r ; project(d)
  qeq_matvec_device(vx, vq);
  axpby(vr, 1.0, vb, -1.0, vq);
  precond(vr, vd); project_neutral_device(vd);
  // the host's units fallback 1.0*ev_scale (lr.cpp at `bnorm==0.0`) -- exact *1.0 in metal.
  double bnorm=sqrt(dot(vb,vb)); if(bnorm==0.0) bnorm=1.0*ev_scale;
  // mirror of the host qeq_cg's shift-free reference (fix_qeq_sam.h at cg_bnorm_ref) -- the host fills it from
  // the host RHS before this virtual call; consumed here exactly as on the host, so a Newton-shifted RHS gets the same
  // stopping scale on the device. bref_this outlives the block: cg_finish prints it.
  const double bref_this = cg_bnorm_ref;
  if (cg_bref_use && cg_bnorm_ref > 0.0) bnorm = cg_bnorm_ref;
  cg_bnorm_ref = 0.0; cg_bref_use = 0; cg_bnorm_raw = sqrt(dot(vb,vb)); cg_bnorm_refl = bref_this;
  double signew=dot(vr, vd);
  if (cg_rhs_raw > 0.0 && sqrt(dot(vb,vb)) <= 1.0e-12*cg_rhs_raw) {   // zero-RHS guard: mirror of FixQEqSam::qeq_cg (x = r = d = 0, loop skipped)
    axpby(vx, 0.0, vx, 0.0, vx); axpby(vr, 0.0, vr, 0.0, vr); axpby(vd, 0.0, vd, 0.0, vd); signew = 0.0; cg_zero_rhs++;
  }
  // the HOST stopping criterion (lr.cpp): sqrt(sig)/|b| carries e/sqrt(E) units, so the raw
  // `tolerance` was sqrt(ev_scale) = 4.8x LOOSER here than on the host in `units real` (a q-direct CG self-check line "host 29 /
  // device 26 iterations" was this gap; it also raised the chatter-stall rate under the quartic). Exact /1.0 in metal
  // -> every metal-units device result is unchanged bit-for-bit; real-units device results tighten to the host's.
  const double tol_eff = tolerance / sqrt(ev_scale);
  int it=1;
  for(; it<imax && sqrt(fabs(signew))/bnorm>tol_eff; ++it){
    qeq_matvec_device(vd, vq);
    double alpha=signew/dot(vd,vq);
    axpy(vx,  alpha, vd);
    axpy(vr, -alpha, vq);
    precond(vr, vp); project_neutral_device(vp);
    double sigold=signew; signew=dot(vr,vp);
    double beta=signew/sigold;
    axpby(vd, 1.0, vp, beta, vd);
    // the host qeq_cg's in-CG RUNAWAY EXIT (lr.cpp at CG_XRUN), mirrored on the device -- same
    // cadence, threshold, position in the loop (after the d update), metric (max|x| over ilist ∩ group, non-finite =
    // 1e30), shared report/counter, and `++it; break` so the caller sees the same `it`. One device max-reduction + one
    // Allreduce every CG_XRUN_EVERY iterations; it reads vx only and writes nothing => byte-identical when it does not
    // fire. `a <= big` (big = DBL_MAX) is false exactly for inf/NaN, i.e. the host's std::isfinite on fabs(x).
    if (it % CG_XRUN_EVERY == 0) {
      double xm = 0.0;
      { V xx=vx; auto ill=il,mkk=mk; const int gg=g; const double big=DBL_MAX;
        Kokkos::parallel_reduce(inum, KOKKOS_LAMBDA(const int ii, double &m){ const int i=ill(ii); if(!(mkk(i)&gg)) return;
            const double a=fabs(xx(i)); const double v=(a<=big)?a:1.0e30; if(v>m) m=v; }, Kokkos::Max<double>(xm)); }
      if (comm->nprocs > 1) MPI_Allreduce(MPI_IN_PLACE, &xm, 1, MPI_DOUBLE, MPI_MAX, world);
      if (xm > CG_XRUN) {
        cg_runaway_report(xm, it, sqrt(fabs(signew))/bnorm);
        ++it;
        break;
      }
    }
  }
  { auto hx=h_qcg_x; Kokkos::deep_copy(hx, vx);   // persistent mirror (a self-copy on a host backend)
    if(x_out) for(int i=0;i<nloc;i++) x_out[i]=hx(i); }
  // publish exactly what the host CG publishes -- cg_relresid (the ASPC accept gate read a STALE host
  // value here before), cg_bnorm, the budgeted non-convergence warning + cg_nonconv, and the SOLVER-DIAG line, through the
  // shared FixQEqSam::cg_finish so the format is the host's own (logcheck parses `nonconv=`; log parsers
  // reads "CG it/solve" from it). bnorm_raw = cg_bnorm_raw, the |b| of the RHS as passed.
  cg_finish(it, signew, bnorm, cg_bnorm_raw, bref_this, tol_eff);
  return it;
}

/* ---- one-time self-check: device q-direct CG vs host qeq_cg on the same projected RHS ----*/
template<class DeviceType>
void FixQEqSamKokkos<DeviceType>::validate_qcg()
{
  if (s9_done || nmol_<=0 || !molinv || !list_full || lr_ewald!=2) return;   // q-direct lr_ewald=2 only
  if (update->ntimestep > 0 && !setup_force_solve) return;   /* = setup_resolve, which FixQEqSam::setup_pre_force has already reset to 0 here*/   // no host H/solve on a skipped boundary setup (see validate_qeq_matvec)
  s9_done = true;
  if (!device_kernel_ok()) { warn_shield_kk_once(); return; }
  upload_device_state();
  const int nmax=atom->nmax, nloc=atom->nlocal;
  int *mask=atom->mask; tagint *tag=atom->tag;
  // deterministic RHS, projected to the per-molecule-neutral subspace (a valid CG RHS)
  std::vector<double> b(nmax,0.0);
  for(int i=0;i<nloc;i++) if(mask[i]&groupbit) b[i]=0.07*(double)(tag[i]%6)-0.17;
  project_neutral(b.data());
  // host CG and device CG on the SAME b. Call FixQEqSam::qeq_cg explicitly: qeq_cg is now virtual+overridden,
  // so a plain qeq_cg() would dispatch to the device override (=> device-vs-device) when devsolve is on.
  std::vector<double> xh(nmax,0.0), xd(nmax,0.0);
  // these two solves are a SELF-CHECK on a synthetic RHS, run after the real setup solve. Both end in
  // FixQEqSam::cg_finish, which published their residual/|b| over the setup solve's (cg_relresid, cg_bnorm), could count a
  // non-convergence into the per-run cg_nonconv, and printed two extra step-0 SOLVER-DIAG lines (|b| 1.584 vs the real
  // 14.84 on aspc_corrector). cg_quiet silences cg_finish; every other member the two calls write is saved and restored
  // (the |b| bookkeeping and the zero-RHS guard state; cg_rhs_raw is 0 here = guard inert, as before). RAII: an error
  // thrown inside (library mode) must not leave the fix quiet.
  struct S9State {
    FixQEqSamKokkos *f; double relresid, bnorm, braw, brefl, bref, rhsraw; int brefuse, zlog; bigint nonconv, zero, runaway;
    explicit S9State(FixQEqSamKokkos *p) : f(p), relresid(p->cg_relresid), bnorm(p->cg_bnorm), braw(p->cg_bnorm_raw),
      brefl(p->cg_bnorm_refl), bref(p->cg_bnorm_ref), rhsraw(p->cg_rhs_raw), brefuse(p->cg_bref_use),
      zlog(p->cg_zero_rhs_logged), nonconv(p->cg_nonconv), zero(p->cg_zero_rhs), runaway(p->cg_runaway) { p->cg_quiet = true; }
    ~S9State() { f->cg_quiet = false; f->cg_relresid = relresid; f->cg_bnorm = bnorm; f->cg_bnorm_raw = braw;
      f->cg_bnorm_refl = brefl; f->cg_bnorm_ref = bref; f->cg_rhs_raw = rhsraw; f->cg_bref_use = brefuse;
      f->cg_zero_rhs_logged = zlog; f->cg_nonconv = nonconv; f->cg_zero_rhs = zero;
      f->cg_runaway = runaway; }   // a self-check runaway (either CG) must not consume the run's warning budget
  };
  int ith = 0, itd = 0;
  { S9State keep(this);
    ith = FixQEqSam::qeq_cg(b.data(), xh.data());
    itd = run_device_qcg(b.data(), xd.data()); }
  double maxdiff=0.0; for(int i=0;i<nloc;i++) if(mask[i]&groupbit){ double d=fabs(xd[i]-xh[i]); if(d>maxdiff) maxdiff=d; }
  double gmax=maxdiff; if(comm->nprocs>1) MPI_Allreduce(&maxdiff,&gmax,1,MPI_DOUBLE,MPI_MAX,world);
  if(comm->me==0)
    utils::logmesg(lmp, "samqeq/kk q-direct CG self-check: host {} iters / device {} iters, "
                        "max|x_dev - x_host| = {:.3e} (~tol => CG correct)\n", ith, itd, gmax);
}

/* ----------------------------------------------------------------------
   production: when `fix_modify devsolve on` + eligible, replace the host BiCGStab
   with the device solve. FixACKS2Sam::pre_force calls init_matvec() (host: compute_H +
   gate + Hdia_inv/Xdia_inv/b_s) -> BiCGStab(b_s,s) [this] -> calculate_Q() (host: s->q).
   We solve on device and write the augmented solution into x (=s); calculate_Q does the
   rest. Falls back to the host solve otherwise (lr_ewald!=0, non-default gate, or off).
   NOTE: GPU reductions are not bit-reproducible -> tolerance-accurate, hence opt-in.
-------------------------------------------------------------------------*/
template<class DeviceType>
int FixQEqSamKokkos<DeviceType>::BiCGStab(double *b, double *x)
{
  if (device_solve_on && lr_ewald != 2 && !device_eligible()) warn_devsolve_fallback_once(false);
  if (device_solve_on && device_eligible()) {
    if (lr_ewald == 3) {   // gated Ewald: need the device pppm/samqeq/kk for the on-device reciprocal
      eksp_kk = dynamic_cast<PPPMSamqeqKokkos<DeviceType> *>(eksp);
      if (!eksp_kk) return FixACKS2Sam::BiCGStab(b, x);   // host kspace -> host solve (3a still device-recip)
    }
    upload_device_state();
    return run_device_bicgstab(b, x);
  }
  return FixACKS2Sam::BiCGStab(b, x);   // host fallback (byte-identical)
}

/* ----------------------------------------------------------------------
   Stage 3: route the q-direct CG (lr_ewald=2) to the device when `devsolve on` + eligible. This is the
   hook the host ASPC corrector uses (it calls qeq_cg(qb,qs) with qs warm-started + imax capped to n_corr) —
   so engaging it gives device ASPC for free, the host predictor/omega/store wrapping the device CG. Also
   serves the plain BO solve (qeq_solve -> qeq_cg). Default OFF -> host qeq_cg (byte-identical). The self-
   check already proved run_device_qcg == host qeq_cg to machine eps, so this routing is correct by construction.
-------------------------------------------------------------------------*/
template<class DeviceType>
int FixQEqSamKokkos<DeviceType>::qeq_cg(double *b, double *x)
{
  if (device_solve_on && lr_ewald == 2 && !device_qcg_eligible()) warn_devsolve_fallback_once(true);
  if (device_solve_on && device_qcg_eligible()) {
    upload_device_state();                 // atoms moved this step -> refresh device positions/lists/params
                                           // (under the quartic this is one call per Picard/Newton iteration --
                                           //  the diagonal eta_loc/ridge_atom moves, the stored H is rebuilt once per step)
    if (devtest_stale_h && update->ntimestep > 0)   // TEST HOOK (header): a mis-routed host matvec on the
      FixQEqSam::qeq_matvec(b, q_q);                // CSR this engaged solve no longer maintains -> the tripwire must stop it
    return run_device_qcg(b, x);           // x is the warm-start (predictor) + the output (qs)
  }
  return FixQEqSam::qeq_cg(b, x);          // host fallback (default; byte-identical)
}

/* ---- fix_modify <id> devsolve on|off : engage the device solve (default off) ----*/

template<class DeviceType>
int FixQEqSamKokkos<DeviceType>::modify_param(int narg, char **arg)
{
  if (narg >= 2 && strcmp(arg[0], "devsolve") == 0) {
    device_solve_on = (strcmp(arg[1],"on")==0 || strcmp(arg[1],"yes")==0 || strcmp(arg[1],"1")==0);
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq/kk: device solve {} (engages the lr_ewald 0/3 BiCGStab or the lr_ewald 2 q-direct CG "
                          "with the default gate; the q-direct CG also serves the on-site quartic and the per-atom "
                          "ridge -- quartic_prox and solver minres stay on the host, with a one-time WARNING)\n",
                     device_solve_on ? "ENABLED" : "disabled");
    return 2;
  }
  if (narg >= 2 && strcmp(arg[0], "devtest") == 0) {   // TEST HOOK -- suite probes only (header at devtest_stale_h)
    if (strcmp(arg[1], "stale_h") == 0) devtest_stale_h = 1;
    else error->all(FLERR, "fix_modify devtest: unknown probe {} (use stale_h)", arg[1]);
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq/kk: devtest stale_h ARMED -- TEST HOOK: one host CSR matvec is mis-routed before every "
                          "engaged device CG at step > 0; the run must stop on 'stale H'. Never use in production.\n");
    return 2;
  }
  return FixQEqSam::modify_param(narg, arg);
}

/* ----------------------------------------------------------------------*/

namespace LAMMPS_NS {
template class FixQEqSamKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class FixQEqSamKokkos<LMPHostType>;
#endif
}

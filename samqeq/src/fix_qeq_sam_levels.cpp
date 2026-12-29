// clang-format off
/* ----------------------------------------------------------------------
   samQEq (fix qeq/sam): per-atom local frontier levels + cyclic-Jacobi eigensolver.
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
#include "neighbor.h"
#include "neigh_list.h"
#include "update.h"
#include "utils.h"
#include "kspace.h"
#include "pppm_samqeq.h"
#include "math_const.h"
#include "molecule.h"

#include <cmath>
#include <cstring>
#include <vector>
#include <map>
#include <algorithm>
#if defined(_OPENMP)
#include <omp.h>
#endif

using namespace LAMMPS_NS;
using namespace FixConst;
using MathConst::MY_PIS;
using MathConst::MY_PI;

// smooth taper of a cluster atom's screening contribution over the outer SW_FRAC of
// r_loc -> contribution is C1 and vanishes AT r_loc. S(0)=1; in all single-point tests every cluster atom sits inside
// r_on so S=1 and results are unchanged. ⚠ With the legacy `etaloc taper bond` this does NOT keep eta_loc
// continuous for a BONDED environment pair (same molecule) straddling r_loc: the taper scales the bond weight,
// L+ ~ 1/w diverges, and eta_scr jumps (+2.7 eV/e^2 on the demo). The default `etaloc taper soft` makes the bond
// transparent instead (w/S), which is continuous. Membership changes of the MAXC cap,
// the graph-edge distance test (`etaloc edges distance`) and the molcharge constraint switch remain discontinuous.
static constexpr double SW_FRAC = 0.15;

/* ----------------------------------------------------------------------
   per-atom LOCAL hardness η_loc,i = 1/(η_eff^local⁻¹)_ii (relaxed self-hardness /
   Schur complement of a small intra-fragment cluster). Size-stable (locality test) ⇒ fixes the
   whole-fragment η_mol over-softening. η_eff^local = η_e(eta diag + shielded Coulomb) + 𝓛(W)⁺,
   W_ab = kappa_bond·exp(−(r_ab/r_ov)²) on the cluster's intra bonds. Then forward-comm to ghosts.
-------------------------------------------------------------------------*/
void FixQEqSam::compute_local_levels()
{
  // reneighbor caching (opt-in; default off ⇒ this guard is never taken and the field is rebuilt every
  // solve, byte-identical to before). When ON, reuse the cached per-atom + ghost eta_loc on steps where the
  // neighbor list was NOT rebuilt (neighbor->lastcall < current step); the cluster geometry has moved less
  // than skin/2, so eta_loc — a smooth screening width feeding the gate — is stale within the same tolerance
  // as the neighbor list itself. Reneighbor steps (lastcall == ntimestep) and the first solve always recompute.
  if (etaloc_cache && etaloc_valid && neighbor->lastcall != update->ntimestep) return;
  // topology edges: 1-2 partner tags for locals AND ghosts (special lives on owners only), once per list build
  if (((etaloc_edges_eff == 1 && graph_hop_max > 0) || etaloc_gself_rule_on()) && atom->molecular == Atom::MOLECULAR &&
      (b12_lastcall != neighbor->lastcall || b12_nmax < atom->nmax))
    etaloc_build_b12();
  const EtalocComp *ecp = etaloc_comp_prepare(); etaloc_gself_note(); const bool edge_tally = (etaloc_edges_eff == 1 && graph_hop_max > 0 && !edges_logged);
  const int nth_t = comm->nthreads > 0 ? comm->nthreads : 1;
  std::vector<long> tally_pairs(edge_tally ? nth_t : 0, 0L), tally_diff(edge_tally ? nth_t : 0, 0L);
  std::vector<long> kmax_hits_t(etaloc_taper == 2 ? nth_t : 0, 0L); std::vector<long> cap_sites_t(nth_t, 0L), cap_trunc_t(nth_t, 0L); std::vector<int> cap_maxn_t(nth_t, 0); std::vector<long> cap_is_t(nth_t, 0L), cap_isub_t(nth_t, 0L); const bool kc_on = (!etaloc_knote_done && etaloc_kernel_nongram() != 0); std::vector<EtalocKCensus> kc_t(kc_on ? nth_t : 0); const bool es_on = (!etaloc_esnote_done && etaloc_envself_any()); std::vector<long> es_t(es_on ? 2*nth_t : 0, 0L); std::vector<int> es_last(es_on ? nth_t : 0, -1);   // first-pass census of D-carrying env rows / sites; v2: per-thread KMAX overflow counts; per-thread cap census (+ interp subset path); non-Gram kernel census (first pass, cbrt decks only)
  // Floor: per-thread x slot x per-type tallies of this pass, slots 0 band, 1 plateau,
  // 2 unused, 3 exempt `exclude`, 4 exempt monatomic; plus the sites that reached the floor decision.
  const bool floor_on = (lr_etaloc && etaloc_floor > 0.0);
  const int  floor_ntp = atom->ntypes + 1;
  std::vector<long> floor_tally_t(floor_on ? (size_t) nth_t * 5 * floor_ntp : 0, 0L);
  std::vector<long> floor_nseen_t(floor_on ? nth_t : 0, 0L);
  // One census line per run for the reservoir branch -- the positive
  // check that it is exercised at all (sites with >= 1 penalised molecule, and the mean eta_res).
  const bool pen_census = (lr_etaloc && etaloc_molq == 1 && !etaloc_molres_census);
  std::vector<long>   pen_sites_t(pen_census ? nth_t : 0, 0L), pen_nmol_t(pen_census ? nth_t : 0, 0L);
  std::vector<double> pen_eres_t(pen_census ? nth_t : 0, 0.0);
  // A single-atom fragment keeps the raw Schur hardness (the ion=metal readout). The
  // fragment is the projector's: in-group count 1 in molinv (MPI-exact), or key 0 (the pooled bare-ion / metal
  // convention). build_molinv() is collective and rank-uniform here; on a cache hit it only refills cmol.
  const bool floor_mono = (floor_on && !etaloc_floor_ions);
  if (floor_mono) build_molinv();
  // Refresh the per-molecule reservoir table. The verdict is
  // Allreduce(MAX)'d: etaloc_molres_valid is RANK-LOCAL (a single rank can regrow and drop its table), and gating a
  // collective on a rank-local flag is exactly the deadlock (fix_qeq_sam.h molinv_valid note). Under
  // `envdiag bare` the contents only follow membership, so the natoms guard plus the explicit clears are enough;
  // under `envdiag scr|quartic` the diagonals move every pass, so the table is refilled every pass.
  if (etaloc_molq == 1 && atom->molecule) {
    int need = (!etaloc_molres_valid || etaloc_molres_natoms != atom->natoms ||
                (etaloc_envdiag != 0 && etaloc_molres_step != update->ntimestep)) ? 1 : 0;
    int need_any = need;
    MPI_Allreduce(&need, &need_any, 1, MPI_INT, MPI_MAX, world);
    if (need_any) etaloc_build_molres();
  }
  const tagint *fl_molk = atom->molecule;
  const bool fl_have_key = floor_mono && (fl_molk != nullptr);
  // OPTION-B envdiag=scr: snapshot the PREVIOUS solve's eta_scr and ship to ghosts,
  // so every env row reads a lagged, decomposition-independent value. First solve: bare fallback.
  if (etaloc_envdiag == 1) {
    int *mask0 = atom->mask; int *type0 = atom->type;
    if (etaloc_valid) {
      const double mx = etaloc_scrmix;   // damped fixed-point (mix new into the standing lag)
      for (int i = 0; i < atom->nlocal; i++) {
        const double nv = (mask0[i] & groupbit) && eta_scr[i] > 0.0 ? (etaloc_envself_on(type0[i]) ? eta_scr[i] + (eta[type0[i]] - eta0[type0[i]]) : eta_scr[i]) : eta[type0[i]];   // under envself solve a gself type's lag is in the D convention
        eta_scr_lag[i] = mx*nv + (1.0-mx)*eta_scr_lag[i];
      }
    } else {
      for (int i = 0; i < atom->nlocal; i++) eta_scr_lag[i] = eta[type0[i]];
    }
    pack_flag = 12; comm->forward_comm(this);
  }
  int *type = atom->type; double **x = atom->x; int *mask = atom->mask; tagint *mol = atom->molecule;
  // Use the FULL neighbor list (id 1): each atom's r_loc cluster must be COMPLETE and
  // decomposition-independent. The base half list (member `list`) carries only the pairs
  // assigned to atom i -> incomplete + proc-dependent eta_loc. Fall back to `list` only if the
  // full list is somehow absent (defensive; init() always requests it).
  NeighList *L = list_full ? list_full : list;
  int *ilist = L->ilist, *numneigh = L->numneigh, **firstneigh = L->firstneigh;
  const int ninner = L->inum;
  double rloc2 = r_loc*r_loc, rov2 = r_ov*r_ov;
  const double ELOC_MIN = 1.0e-3*ev_scale;   // eta_loc lower clamp (paired with the PD eigenvalue
                                             // floor). eV-anchored -> deck units (matches cross_gap)

  // one-time guard: if r_loc exceeds the neighbor cutoff the cluster is silently truncated.
  if (!rloc_warned && r_loc > neighbor->cutneighmax) {
    rloc_warned = 1;
    if (comm->me == 0)
      error->warning(FLERR, "samqeq: r_loc ({:.2f}) > neighbor cutoff ({:.2f}); local-level "
                            "clusters are truncated -> increase the pair cutoff or skin", r_loc,
                     neighbor->cutneighmax);
  }

  // OMP: the per-atom body is factored into a lambda so the THREADED and SERIAL drivers below call the
  // EXACT SAME code (no duplicated/divergent copy to keep in sync) -- each ii is fully independent (own per-thread
  // scratch: idx/idr2/Lap/He/wL/VL/Hr/wR/VR live in a thread_local EtalocScratch sized N), reading
  // shared read-only state (x, type, mask, mol, eta, gamma, ...) and writing only its own eta_loc[i]/eta_scr[i]
  // -- embarrassingly parallel, no race, no reduction. `continue` in the original serial loop becomes `return`
  // from the lambda (skip this ii's remaining body; behaviorally identical).
  // etaloc position force: cache d eta_scr_i/dR_k for every site whose screened hardness enters the energy
  // (unmasked, unclamped), for add_etaloc_forces() after the solve. Off (etaloc off, or `etaloc force off`) => not
  // a single new operation below (byte-identical).
  // The gate's eta_loc(R) chain term (add_gate_forces) contracts the SAME cache, so it is built on every gated
  // deck with the chain on (gate-only decks included). The gradient block adds no operation to the
  // VALUE path (the shielded_coulomb overloads compute J with the same operations; gWexp/gWt/dSsw feed the gradient only),
  // so charges/pe at a fixed geometry are bitwise those of a chain-off binary.
  const bool grad_etaloc = (lr_etaloc && etaloc_force), grad_gate = gate_chain_want();
  const bool want_grad = grad_etaloc || grad_gate;
  const int nth_g = comm->nthreads > 0 ? comm->nthreads : 1; const int Nc = etaloc_maxc; etaloc_maxc_guard(want_grad);   // runtime cluster cap (+ the interp-gradient memory guard)
  if (want_grad) {
    if (r_loc > neighbor->cutneighmax)    // a truncated cluster changes with the list -> force jumps
      error->all(FLERR, "samqeq: r_loc ({:.2f}) > neighbor cutoff ({:.2f}) with a position force that needs d eta_loc/dR "
                        "on ({}{}{}) -- the clusters are truncated and change with every list build; increase the pair "
                        "cutoff or skin, or turn the force off ({}{}{})", r_loc, neighbor->cutneighmax,
                 grad_etaloc ? "etaloc force" : "", (grad_etaloc && grad_gate) ? " + " : "",
                 grad_gate ? "gate chain term" : "",
                 grad_etaloc ? fmt::format("`fix_modify {} etaloc force off`", id) : "",
                 (grad_etaloc && grad_gate) ? "; " : "",
                 grad_gate ? fmt::format("`fix_modify {} gatechain off`", id) : "");
    if (!etaloc_gbuf) etaloc_gbuf = new std::vector<std::vector<EtalocGrad>>();
    if ((int) etaloc_gbuf->size() != nth_g) etaloc_gbuf->assign(nth_g, std::vector<EtalocGrad>());
    for (auto &v : *etaloc_gbuf) v.clear();                 // keep capacity
  }
  auto per_atom = [&](int ii) {
    int i = ilist[ii];
    // eta_scr always mirrors the PURE screened eta_loc value from this actual computation (never the
    // post-quartic apply_quartic_eta() overwrite) -- so the lr.cpp Phase-A merge can read a clean cached
    // screened base on `etaloc_cache` hit steps (see the early-return above) instead of re-copying eta_loc,
    // which on a cache hit already holds LAST step's stiffened value and would compound the quartic every step.
    if (!(mask[i] & groupbit)) { eta_loc[i] = 0.0; eta_scr[i] = 0.0; return; }

    // gather cluster = central atom i + IN-GROUP neighbors within r_loc (any fragment).
    // The polarizable ENVIRONMENT (metal, neighbor molecules) screens the charging energy of i ⇒
    // image-charge gap renormalization (Neaton). Bond-softness stays intra-only (below).
    // NON-GROUP atoms (uncharged sites that don't take part in the solve, e.g. the TIP4P O sitting
    // 0.15 Å from the M-site) are SKIPPED: they carry no charge so they don't screen, and the toxic
    // short-range M–O Coulomb would otherwise corrupt η_loc.
    // keep the NEAREST (N-1) neighbors (N = etaloc_maxc) by (distance, then tag) — deterministic & proc-independent
    // (avoids the proc-dependent truncation noise of gathering in neighbor-list order)
    tagint *tag = atom->tag;
    static thread_local EtalocScratch esc; esc.ensure(Nc); int *idx = esc.idx.data(); double *idr2 = esc.idr2.data(); int m = 0, ncand = 0;
    idx[0] = i; idr2[0] = 0.0; m = 1;
    int *jl = firstneigh[i]; int jnum = numneigh[i];
    for (int jj = 0; jj < jnum; jj++) {
      int j = jl[jj] & NEIGHMASK;
      if (!(mask[j] & groupbit)) continue;            // only in-group (charge-bearing) atoms screen
      double dx=x[j][0]-x[i][0], dy=x[j][1]-x[i][1], dz=x[j][2]-x[i][2];
      double rsq = dx*dx+dy*dy+dz*dz;
      if (rsq > rloc2) continue;                       // (exclusion is done by graph BFS below)
      int p; ncand++;                                  // ncand = the uncapped cluster size - 1
      if (m < Nc) { p = m; idx[p] = j; idr2[p] = rsq; m++; }
      else {                                  // cluster full: replace farthest iff this is nearer
        if (rsq > idr2[Nc-1] || (rsq == idr2[Nc-1] && tag[j] >= tag[idx[Nc-1]])) continue;
        p = Nc-1; idx[p] = j; idr2[p] = rsq;
      }
      while (p > 1 && (idr2[p] < idr2[p-1] ||
                       (idr2[p] == idr2[p-1] && tag[idx[p]] < tag[idx[p-1]]))) {
        double tr = idr2[p]; idr2[p] = idr2[p-1]; idr2[p-1] = tr;
        int tj = idx[p]; idx[p] = idx[p-1]; idx[p-1] = tj; p--;
      }
    }
    { const int tc = etaloc_thread_id(); cap_sites_t[tc]++; if (ncand + 1 > Nc) cap_trunc_t[tc]++; if (ncand + 1 > cap_maxn_t[tc]) cap_maxn_t[tc] = ncand + 1; }   // cap census (integers only)
    // GRAPH exclusion: classify cluster atoms as 1-2/1-3/1-4 by HOP distance along same-fragment
    // W-edges — the ACKS2 X bond-softness IS a weighted graph Laplacian, so its edge set is the bond
    // topology. Edge (a,b) iff same fragment AND W=κ·exp(−r²/r_ov²) > graph_wedge. Drop hops
    // 1..graph_hop_max (their charge response is in X). A metal's weak NN (W<graph_wedge) is no edge
    // -> 0 hops -> never dropped -> self-screens. Resolves the covalent-1-4 (2.8 Å) vs metallic-NN
    // (2.88 Å) distance coincidence via connectivity. (No taper on the W-edge test: pure topology.)
    if (m > 1 && ecp && mol && mol[i] != 0 && !ecp->ext[i]) m = etaloc_comp_prune(ecp, i, idx, idr2, m); else if (m > 1 && graph_hop_max > 0) {   // a FINITE molecule's site drops its whole molecule; else the hop rule
      unsigned char *adj = esc.adj.data();            // same-fragment W-edge adjacency (per-thread scratch, stride m)
      for (int a=0;a<m;a++) for (int b=0;b<m;b++) adj[a*m+b]=0;
      for (int a=0;a<m;a++) for (int b=a+1;b<m;b++) {
        int ia=idx[a], ib=idx[b];
        if (!mol || mol[ia]==0 || mol[ia]!=mol[ib] || etaloc_gself_noedge(ia, ib)) continue;   // molecule-free ⇒ no intra edges; no gself-gself edge
        bool edge;
        if (etaloc_edges_eff == 1) {                  // 1-2 partners from the bond topology (never toggles)
          edge = etaloc_edge12(ia, ib);
          if (edge_tally) {                           // one-shot: how often the two criteria disagree
            double dx=x[ib][0]-x[ia][0], dy=x[ib][1]-x[ia][1], dz=x[ib][2]-x[ia][2];
            const bool dedge = kappa_bond*exp(-(dx*dx+dy*dy+dz*dz)/rov2) > graph_wedge;
#if defined(_OPENMP)
            const int tt = omp_in_parallel() ? omp_get_thread_num() : 0;
#else
            const int tt = 0;
#endif
            tally_pairs[tt]++; if (dedge != edge) tally_diff[tt]++;
          }
        } else {
          double dx=x[ib][0]-x[ia][0], dy=x[ib][1]-x[ia][1], dz=x[ib][2]-x[ia][2];
          edge = kappa_bond*exp(-(dx*dx+dy*dy+dz*dz)/rov2) > graph_wedge;
        }
        if (edge) { adj[a*m+b]=adj[b*m+a]=1; }
      }
      int *hop = esc.hop.data(); for (int a=0;a<m;a++) hop[a]=99; hop[0]=0;
      int *q = esc.bq.data(), qh=0, qt=0; q[qt++]=0;  // BFS from the central atom
      while (qh < qt) { int u=q[qh++];
        for (int v=0;v<m;v++) if (adj[u*m+v] && hop[v]>hop[u]+1) { hop[v]=hop[u]+1; q[qt++]=v; } }
      int mm=1;                                       // keep central + atoms NOT in hops 1..hop_max
      for (int a=1;a<m;a++) if (hop[a] < 1 || hop[a] > graph_hop_max) { idx[mm]=idx[a]; idr2[mm]=idr2[a]; mm++; }
      m = mm;
    }
    // CENTRAL row = the chemical (gas) η, eta0: the screening term does not contain H_00 and every consumer takes eta_loc - eta0, so D there would only offset the output.
    // ENVIRONMENT rows of gself types: by default (`etaloc envself solve`) the solve's own diagonal D = eta = eta0 + E_self (etaloc_env_base), so the block is the Schur
    // complement of the functional the solve minimises (test charge: block/solve 0.96-1.00, gas eta 1.16-1.43); `envself gas` restores eta0. An earlier "2.4x ABOVE bare η" reading was
    // measured with gself GLOBAL (before the `types` scoping) against the wrong baseline: 0.92x its own diagonal D, no Schur violation. eta0 == eta when gself is off.
    const double *eta_gas = eta0 ? eta0 : eta;
    if (m == 1) { eta_loc[i] = eta_gas[type[i]]; eta_scr[i] = eta_loc[i]; return; }   // truly isolated -> gas-phase atomic hardness

    // smooth screening taper S(r) on distance-to-center: a cluster atom's couplings are
    // scaled by S_a·S_b so an atom leaving (r->r_loc, S->0) decouples continuously ->
    // eta_loc has no jump at the cutoff. Central atom (a=0, r=0) keeps S=1.
    double *Ssw = esc.Ssw.data(), *dSsw = esc.dSsw.data();
    const double r_on = (1.0 - SW_FRAC) * r_loc;
    for (int a = 0; a < m; a++) {
      double r = sqrt(idr2[a]);
      dSsw[a] = 0.0;
      if (r <= r_on) Ssw[a] = 1.0;
      else {
        Ssw[a] = 0.5 * (1.0 + cos(MY_PI * (r - r_on) / (r_loc - r_on)));
        if (want_grad) dSsw[a] = -0.5 * MY_PI / (r_loc - r_on) * sin(MY_PI * (r - r_on) / (r_loc - r_on));
      }
    }
    // gradient scratch (per thread, allocated once): pair kernel K and dK/dr (without qqrd2e), the untapered
    // bond weight of intra-fragment env pairs (0 = not bonded), and the environment L+ kept apart from He.
    static thread_local std::vector<double> gKv, gdKv, gWexp, gLp, gWt;
    const bool interp_mode = (etaloc_taper == 2);   // interp: gWexp is needed by the interp assembly with or without the force
    if ((want_grad || interp_mode) && gKv.size() < (size_t) Nc*Nc) {
      gKv.assign((size_t) Nc*Nc, 0.0); gdKv.assign((size_t) Nc*Nc, 0.0); gWexp.assign((size_t) Nc*Nc, 0.0); gLp.assign((size_t) Nc*Nc, 0.0);
      gWt.assign((size_t) Nc*Nc, 0.0);
    }

    double *Lap = esc.Lap.data(), *He = esc.He.data();
    for (int a=0;a<m*m;a++) { Lap[a]=0.0; He[a]=0.0; }
    bool any_tb = false;   // interp: some same-molecule environment pair has a member inside the taper window
    for (int a=0;a<m;a++) {
      { // OPTION-B envdiag: env rows may carry a renormalized diagonal; the CENTRAL
        // row (a==0) always stays bare — it is the self-hardness being screened.
        const int ia0 = idx[a];
        double dd = a ? etaloc_env_base(type[ia0]) : eta_gas[type[ia0]]; if (es_on && a && etaloc_envself_on(type[ia0])) { const int et = etaloc_thread_id(); es_t[2*et]++; if (es_last[et] != i) { es_last[et] = i; es_t[2*et+1]++; } }   // env rows D on gself types (envself solve, default) or eta0; first-pass census
        if (a != 0) {
          if (etaloc_envdiag == 1)      dd = eta_scr_lag[ia0];
          else if (etaloc_envdiag == 2) { double e2 = dd;
            (void)anh_secant_add(e2, atom->q[ia0], type[ia0], mask[ia0] & quartic_groupbit, 1.0);
            dd = e2; }
        }
        He[a*m+a] = dd;
      }
      for (int b=a+1;b<m;b++) {
        int ia=idx[a], ib=idx[b];
        double dx=x[ib][0]-x[ia][0], dy=x[ib][1]-x[ia][1], dz=x[ib][2]-x[ia][2];
        double r = sqrt(dx*dx+dy*dy+dz*dz);
        double sij = Ssw[a] * Ssw[b];                          // smooth boundary taper (1 inside r_on)
        // bond-softness 𝓛(W) ONLY for intra-fragment pairs (don't weld fragments together), and
        // ONLY among ENVIRONMENT atoms (a!=0): the CENTRAL atom's own bond-softness response is carried
        // by X (the actual gated solve), NOT by its eta_loc self-hardness — eta_loc is the central's
        // BARE η screened by the polarizable environment. Including a central–neighbor bond here adds a
        // spurious L⁺ self-term to He00 (e.g. a small molecule's leftover hop>hop_max straggler forms an
        // isolated 2-node component whose pseudo-inverse inflates He00 well above η_gas -> the Schur el
        // can exceed η_gas -> clamp, no renormalization). The NumPy reference excludes it ("a and b").
        if (want_grad || interp_mode) gWexp[a*m+b] = gWexp[b*m+a] = 0.0;
        if (want_grad) gWt[a*m+b] = gWt[b*m+a] = 0.0;
        if (mol && mol[ia] != 0 && mol[ia] == mol[ib] && a != 0) {   // molecule-free ⇒ Coulomb screening only
          double w; bool capped = false;
          if (interp_mode) {                         // INTERP: L+ is assembled per
            w = kappa_bond * exp(-(r*r)/rov2);       // molecule from the UNtapered weights below. The whole-cluster Lap
            gWexp[a*m+b] = gWexp[b*m+a] = w;         // still gets them: with every S = 1 (no tapered bonded pair) the
            if (sij < 1.0) any_tb = true;            // existing path runs and is bit-identical to bond and soft.
          } else if (etaloc_taper == 1) {                   // SOFT taper: a leaving atom's bonds become TRANSPARENT (w/S), so
            const double we = kappa_bond * exp(-(r*r)/rov2);   // its L+ footprint vanishes with its couplings -> no jump
            const double sd = sij > ETALOC_SMIN ? sij : ETALOC_SMIN;   // at r_loc
            w = we / sd; capped = !(sij > ETALOC_SMIN);
          } else w = kappa_bond * exp(-(r*r)/rov2) * sij;   // legacy weight taper (w S_a S_b): L+ ~ 1/w diverges as S -> 0
          Lap[a*m+b] = Lap[b*m+a] = -w;
          Lap[a*m+a] += w; Lap[b*m+b] += w;                    // 𝓛 = D - W
          if (want_grad) { gWexp[a*m+b] = gWexp[b*m+a] = kappa_bond * exp(-(r*r)/rov2);   // > 0 marks a bonded pair
                           gWt[a*m+b] = gWt[b*m+a] = capped ? -w : w; }   // weight used; < 0 => cap active (flat in S)
        }
        // Coulomb screening for ALL cluster pairs (incl cross-fragment) -> image-charge renormalization
        // OPTION-B kernel (/133): the cluster J is now an EXPLICIT screening-model
        // kernel — the default is 2 = `match` (fix_qeq_sam.h), NOT the legacy cbrt.
        double Jij;
        if (etaloc_kernel == 2) {  // REGULARIZATION: match the solve — the exact
                                   // operator compute_H assembles (mode+col4+λ+iondamp+taper), via the
                                   // single source of truth. Unsplit by design (a local model has no
                                   // reciprocal complement).
          if (want_grad) {         // same kernel + dK/dr (the energy-only call stays on the no-force path)
            double dK; const double K = shielded_coulomb(type[ia], type[ib], r, dK);
            gKv[a*m+b] = gKv[b*m+a] = K; gdKv[a*m+b] = gdKv[b*m+a] = dK;
            Jij = sij * force->qqrd2e * K;
          } else
          Jij = sij * force->qqrd2e * shielded_coulomb(type[ia], type[ib], r);
        } else if (etaloc_kernel == 1) {   // pqeq-Gaussian cluster kernel (solve-matching erf form, scaled width)
          double gi = etaloc_wscale*gamma[type[ia]], gj = etaloc_wscale*gamma[type[ib]];
          double ai = shield_lambda*0.5/(gi*gi), aj = shield_lambda*0.5/(gj*gj);
          double aij = sqrt(ai*aj/(ai+aj));
          Jij = sij * force->qqrd2e * erf(aij*r)/r;
          if (want_grad) {
            const double K = erf(aij*r)/r;
            gKv[a*m+b] = gKv[b*m+a] = K;
            gdKv[a*m+b] = gdKv[b*m+a] = (2.0*aij/MY_PIS)*exp(-aij*aij*r*r)/r - K/r;
          }
        } else {                    // legacy cbrt
          double gij = etaloc_wscale*sqrt(gamma[type[ia]]*gamma[type[ib]]);
          Jij = sij * force->qqrd2e / cbrt(r*r*r + 1.0/(gij*gij*gij));
          if (want_grad) {
            const double K = 1.0 / cbrt(r*r*r + 1.0/(gij*gij*gij));
            gKv[a*m+b] = gKv[b*m+a] = K;
            gdKv[a*m+b] = gdKv[b*m+a] = -r*r*K*K*K*K;
          }
        }
        He[a*m+b] = He[b*m+a] = Jij;
      }
    }
    // 𝓛⁺ via eigen(𝓛); add to He -> eta_eff
    double *wL = esc.wL.data(), *VL = esc.VL.data();
    const bool interp_active = interp_mode && any_tb; if (interp_active) cap_is_t[etaloc_thread_id()]++;   // interp-path census
    // interp per-subset terms kept for the gradient: nodes (cluster indices), the subset L+ (k x k), its weight, and
    // the group's tapered list with the subset's presence mask.
    struct ITerm { int k, noff, loff, toff, tlen; unsigned mask; double omega; };
    static thread_local std::vector<ITerm> iTerms;
    static thread_local std::vector<int> iNodes, iTl;
    static thread_local std::vector<double> iLp, iLk, iVk, iPk;
    if (interp_active) {
      // INTERP: per molecule group g of environment atoms, T_g = members inside the taper window. For every
      // subset U of T_g, L+_U is the pseudo-inverse of the UNtapered Laplacian on G_U = (g minus T_g) + U, weighted by
      // omega_U = prod_{b in U} S_b prod_{b in T_g minus U} (1 - S_b). Multilinear in S: the full molecule's L+ at
      // S = 1, the L+ of the molecule WITHOUT the leavers at S = 0 (where their h and J rows vanish too), so a leaving
      // atom is exactly absent at r_loc for every graph position -- terminal, hub or sole link. No cap, no rank change
      // with S. (bond and soft limits both fail for a hub.)
      if (want_grad) { iTerms.clear(); iNodes.clear(); iTl.clear(); iLp.clear(); }
      if (iLk.size() < (size_t) Nc*Nc) { iLk.assign((size_t) Nc*Nc, 0.0); iVk.assign((size_t) Nc*Nc, 0.0); iPk.assign((size_t) Nc*Nc, 0.0); }
      int *gid = esc.gid.data(); tagint *gmol = esc.gmol.data(); int ng = 0;
      for (int a=0;a<m;a++) gid[a] = -1;
      for (int a=1;a<m;a++) {
        const tagint ma = mol ? mol[idx[a]] : 0;
        if (ma == 0) continue;
        int g = -1;
        for (int k=0;k<ng;k++) if (gmol[k] == ma) { g = k; break; }
        if (g < 0) { g = ng++; gmol[g] = ma; }
        gid[a] = g;
      }
      for (int g=0; g<ng; g++) {
        int *Tl = esc.Tl.data(), *Fl = esc.Fl.data(), nT = 0, nF = 0;
        for (int a=1;a<m;a++) if (gid[a] == g) { if (Ssw[a] < 1.0) Tl[nT++] = a; else Fl[nF++] = a; }
        if (nT + nF < 2) continue;
        if (nT > ETALOC_KMAX) {                      // pathological: keep the KMAX smallest-S atoms tapered, the rest
          for (int p=1;p<nT;p++) {                   // count as present (a jump only there; tallied and warned once)
            const int v = Tl[p]; int q = p-1;
            while (q >= 0 && (Ssw[Tl[q]] > Ssw[v] || (Ssw[Tl[q]] == Ssw[v] && Tl[q] > v))) { Tl[q+1] = Tl[q]; q--; }
            Tl[q+1] = v;
          }
          for (int p=ETALOC_KMAX;p<nT;p++) Fl[nF++] = Tl[p];
          nT = ETALOC_KMAX;
#if defined(_OPENMP)
          kmax_hits_t[omp_in_parallel() ? omp_get_thread_num() : 0]++;
#else
          kmax_hits_t[0]++;
#endif
        }
        const int toff = want_grad ? (int) iTl.size() : 0; cap_isub_t[etaloc_thread_id()] += (1L << nT);   // subset solves
        if (want_grad) for (int t=0;t<nT;t++) iTl.push_back(Tl[t]);
        for (unsigned mask = 0; mask < (1u << nT); mask++) {
          int *nodes = esc.nodes.data(), k = 0;
          double omega = 1.0;
          for (int f=0;f<nF;f++) nodes[k++] = Fl[f];
          for (int t=0;t<nT;t++) {
            if ((mask >> t) & 1u) { omega *= Ssw[Tl[t]]; nodes[k++] = Tl[t]; }
            else omega *= (1.0 - Ssw[Tl[t]]);
          }
          double *Lk = iLk.data(), *Vk = iVk.data(), *Pk = iPk.data();
          for (int p=0;p<k*k;p++) { Lk[p] = 0.0; Pk[p] = 0.0; }
          if (k >= 2) {
            for (int p=0;p<k;p++) for (int q=p+1;q<k;q++) {
              const double w = gWexp[nodes[p]*m + nodes[q]];
              Lk[p*k+q] = Lk[q*k+p] = -w; Lk[p*k+p] += w; Lk[q*k+q] += w;
            }
            jacobi_sym(k, Lk, wL, Vk);
            double lmk = 0.0; for (int l=0;l<k;l++) if (wL[l] > lmk) lmk = wL[l];
            const double tolk = 1e-9 * (lmk > 0.0 ? lmk : 1.0*ev_scale);   // the same relative rank cut
            for (int p=0;p<k;p++) for (int q=p;q<k;q++) {
              double sv = 0.0;
              for (int l=0;l<k;l++) if (wL[l] > tolk) sv += Vk[p*k+l]*Vk[q*k+l]/wL[l];
              Pk[p*k+q] = Pk[q*k+p] = sv;
            }
            for (int p=0;p<k;p++) for (int q=0;q<k;q++) He[nodes[p]*m + nodes[q]] += omega*Pk[p*k+q];
          }
          if (want_grad) {
            ITerm tm; tm.k = k; tm.noff = (int) iNodes.size(); tm.loff = (int) iLp.size();
            tm.toff = toff; tm.tlen = nT; tm.mask = mask; tm.omega = omega;
            for (int p=0;p<k;p++) iNodes.push_back(nodes[p]);
            for (int p=0;p<k*k;p++) iLp.push_back(Pk[p]);
            iTerms.push_back(tm);
          }
        }
      }
    } else {
    jacobi_sym(m, Lap, wL, VL);
    double lmax = 0.0; for (int k=0;k<m;k++) if (wL[k]>lmax) lmax=wL[k];
    // 1e-9 = relative pseudo-inverse rank cut (dimensionless); the 1.0 fallback stands in for an
    // energy-family eigenvalue scale (Laplacian of kappa_bond-scale W-edges) -> *ev_scale.
    double tol = 1e-9 * (lmax>0.0 ? lmax : 1.0*ev_scale);
    for (int a=0;a<m;a++) for (int b=a;b<m;b++) {
      double s=0.0;
      for (int k=0;k<m;k++) if (wL[k]>tol) s += VL[a*m+k]*VL[b*m+k]/wL[k];
      He[a*m+b] += s; He[b*m+a] = He[a*m+b];
      if (want_grad) gLp[a*m+b] = gLp[b*m+a] = s;
    }
    }   // end of the whole-cluster (bond / soft / interp-with-no-tapered-bond) L+ path
    // eta_loc,i = relaxed self-hardness via the EXPLICIT SCHUR COMPLEMENT of the central atom through
    // the ENVIRONMENT block: eta_loc = He00 − hᵀ (H_rest)⁻¹ h, where H_rest = He[1:,1:] (the cluster
    // minus the central row/col) is PD-floored at pd_lam_min. This GUARANTEES the screening term
    // hᵀ(H_rest_PD)⁻¹h ≥ 0 ⇒ eta_loc ≤ He00 ≤ η_gas (physical: coupling to a polarizable environment
    // can only LOWER the self-hardness) — so NO anti-screening artifact and NO clamp-to-η_gas for a
    // weakly-coupled molecule. The old form 1/(floor(He)⁻¹)00 floored the FULL matrix (incl. the
    // central row) and did NOT bound eta_loc ≤ η_gas: a molecule far above a dense substrate projected
    // onto the substrate's stiff Coulomb modes → el>η_gas → clamp (no renormalization). pd_lam_min
    // regularizes ONLY the environment (the near-singular metal block); the metal limit → ELOC_MIN
    // (perfect screening, gate fully open), no longer pinned at ~lam.
    double eg = eta_gas[type[i]];
    double H00 = He[0];                              // He[0*m+0] = bare η_gas (central excluded from L⁺
                                                     // above -> isolated Laplacian node -> no L⁺ self-term)
    int mr = m - 1; esc.nc = 0;                                  // environment block size (m>1 guaranteed above)
    double *Hr = esc.Hr.data();
    for (int a=0;a<mr;a++) for (int b=0;b<mr;b++) Hr[a*mr+b] = He[(a+1)*m + (b+1)];
    double *hvec = esc.hvec.data();
    for (int a=0;a<mr;a++) hvec[a] = He[a+1];        // h[a] = He[0*m+(a+1)]

    // ★ molcharge (opt-in, `fix_modify <id> etaloc molcharge on`): project the environment response
    // onto the per-molecule ZERO-NET-CHARGE subspace before the Schur inverse. Unconstrained, the
    // environment block lets neighbouring molecules absorb NET charge (grand-canonical/metallic) --
    // correct for the metal image-charge limit eta_loc was validated on, WRONG for a molecular
    // liquid where project_neutral pins Sum q per fragment. Constrained here: molecules with >=2
    // cluster atoms and mol != 0 (mol-0 = pooled metal/bare-ion fragment keeps the grand-canonical
    // response deliberately; a TRUNCATED multi-atom molecule with a single atom in the cluster was NOT
    // constrained, on the grounds that the compensating redistribution is unrepresentable and freezing
    // the atom would over-stiffen — but (/123) a GENUINELY monatomic fragment IS
    // constrained; see the cnt<2 discriminator in the `legacy` branch below).
    // ★ That "unrepresentable" reasoning was WRONG, and the
    // skip/constrain switch it justified is a discontinuity — the redistribution IS representable, as a
    // reservoir carrying the outside atoms' parallel hardness, and representing it is what makes the block
    // continuous. `molcharge on` now does exactly that; the old behaviour lives
    // on as `molcharge legacy` for reproduction only.
    // Default off => this block is skipped => byte-identical.
    // `mr >= 1`, was `mr > 1`. The old guard skipped the whole block when the
    // environment held ONE atom, so a lone monatomic ion (the case-(b) pin below) screened grand-canonically with its
    // bare eta and stopped the moment a second atom entered -- a 5-6 eV jump of the diagonal. Topology pruning makes
    // that geometry common (an H whose own molecule is pruned, one Li+ at 1.8 A): +49 eV/ps and an eta_scr -> 0
    // detonation on one electrolyte. For mr == 1 the loop below does the same as for mr >= 2: a truncated
    // molecule's lone atom is skipped, a monatomic fragment is pinned (h, Hr projected to exactly 0 => no screening,
    // no gradient). Byte-identical wherever mr >= 2.
    if (etaloc_molq && mr >= 1) {
      double *C = esc.C.data(); int nc = 0;          // orthonormalised constraint vectors (columns)
      int pen_nmol = 0; double pen_eres = 0.0;       // census: penalised molecules at THIS site
      for (int a=0;a<mr;a++) {
        tagint ma = mol[idx[a+1]];
        if (ma == 0) continue;
        int seen = 0, cnt = 0;
        for (int b=0;b<a;b++) if (mol[idx[b+1]] == ma) { seen = 1; break; }
        if (seen) continue;                          // molecule already handled
        for (int b=0;b<mr;b++) if (mol[idx[b+1]] == ma) cnt++;
        // ★ The RESERVOIR branch.
        // The taper scales a member's couplings (h_b = S_b K, J_ab = S_a S_b K) but NOT its diagonal and NOT its
        // constraint entry, so a member at S = 0 is an uncoupled charge reservoir of hardness eta_b wired into its
        // molecule's Sum dq = 0 -- and the constraint's SUPPORT therefore changes at every n->n+1 crossing (measured
        // +0.346 eV/e^2 at 1->2, -0.421 at 2->3; +7.1 eV/ps of NVE drift at r_loc 3.5 A). The cure is not a weight
        // on the entering atom but the REST of its molecule, which the true constraint includes and the cluster
        // truncation drops: represent the molecule's OUTSIDE in-group atoms (beyond r_loc, MAXC-capped, hop-pruned
        // or env-excluded alike) as one uncoupled reservoir row of hardness 1/eta_res = sum_out 1/eta_j
        // and eliminate it exactly. That turns the hard projection into a rank-1 penalty eta_res * 1 1^T on the
        // molecule's member block, and "member at S = 0" becomes identical to "outside" -- continuous in value and
        // first derivative by construction, not by tuning (the springs-in-series lemma).
        // A molecule with nothing outside (wholly inside, or a genuinely monatomic fragment) keeps the hard
        // projection below, so the ion pin and the `mr >= 1` lone-ion fix are untouched.
        const bool own_ma = (mol[i] == ma);
        if (etaloc_molq == 1) {
          const int nmol_tot = (etaloc_molres_valid && ma < (tagint) etaloc_molres_cap) ? etaloc_molres_n[ma] : 0;
          const int n_out = nmol_tot - cnt - (own_ma ? 1 : 0);
          if (n_out > 0) {
            // 1/eta_res = (the molecule's total compliance) - (its members' own) - (the centre's, if it belongs)
            double rem = etaloc_molres_s[ma] - (own_ma ? 1.0/etaloc_env_diag(i) : 0.0);
            // ⚠ the member term MUST use etaloc_env_diag(), i.e. the rule the table summed -- NOT He's diagonal.
            // Note that it may look as if `He[(b+1)*m+(b+1)]` "is exactly the dd used above; it is not.
            // Both L+ assembly paths (the interp subsets and the whole-cluster pseudo-inverse) ADD the
            // intramolecular bond-softness self-term to He's DIAGONAL, so for any molecule with >= 2 members --
            // precisely the ones this branch exists for -- He[b,b] = dd + L+_bb. Subtracting that broke the exact
            // cancellation: measured prototype-vs-binary 6.2e-2 at r_loc 3.5 A and a residual 3e-7 jump at the
            // crossings.
            for (int b=0;b<mr;b++) if (mol[idx[b+1]] == ma) rem -= 1.0/etaloc_env_diag(idx[b+1]);
            if (rem > 0.0) {                         // rem <= 0 cannot happen for n_out > 0 (it would be a stale
              const double eres = 1.0/rem;           // table); fall through to the hard projection if it ever does
              for (int b=0;b<mr;b++) if (mol[idx[b+1]] == ma)
                for (int c2=0;c2<mr;c2++) if (mol[idx[c2+1]] == ma) Hr[b*mr+c2] += eres;
              pen_nmol++; pen_eres += eres;          // census: molecules penalised at this site
              continue;                              // penalised, NOT projected
            }
          } else if (own_ma && cnt == 1) continue;   // diatomic centre: the partner stays free (today's
                                                     // line below, and no crossing can reach this branch)
          // n_out == 0: the whole molecule is inside -> hard projection, exactly as before (byte-identical)
        } else if (cnt < 2) {                        // etaloc_molq == 2: LEGACY skip/pin switch
          // ★: cnt==1 is TWO distinct cases and only one deserves the skip.
          //  (a) TRUNCATED multi-atom molecule — a partner exists beyond r_loc or was dropped by the
          //      MAXC nearest-neighbor cap. Freezing one atom of it would over-stiffen (the original
          //      justification above): KEEP the skip.
          //  (b) GENUINELY MONATOMIC fragment (Cl⁻, Li⁺, Zn²⁺) — Σq is a single row, the pin is
          //      exactly representable, and project_neutral imposes it in the REAL solve. Skipping it
          //      here let every ion screen grand-canonically: the 2.3× over-screen channel
          //      cured for molecules and never for ions. CONSTRAIN.
          // Detector for (a): any OTHER atom of molecule ma among the central atom's FULL neighbor
          // list (cutoff ≫ r_loc + bond length; ghosts included; existence test ⇒ list-order-
          // independent), or the central atom itself belonging to ma. A bonded partner of a cluster
          // member sits ≤ r_loc + ~2 Å from the central atom, well inside the list cutoff.
          if (mol[i] == ma) continue;                        // central atom is ma's partner: case (a)
          int jsing = -1;
          for (int b=0;b<mr;b++) if (mol[idx[b+1]] == ma) { jsing = idx[b+1]; break; }
          bool matrunc = false;
          int *jfl = firstneigh[i]; const int jfn = numneigh[i];
          for (int jj2 = 0; jj2 < jfn; jj2++) {
            int kk2 = jfl[jj2] & NEIGHMASK;
            if (kk2 != jsing && mol[kk2] == ma) { matrunc = true; break; }
          }
          if (matrunc) continue;                             // case (a): pre-fix behavior
          // case (b): fall through — the 1-hot constraint vector pins the ion's row (Δq = 0)
        }
        double *v = esc.v.data();
        for (int b=0;b<mr;b++) v[b] = (mol[idx[b+1]] == ma) ? 1.0 : 0.0;
        for (int j=0;j<nc;j++) {                     // Gram-Schmidt against accepted constraints
          double d = 0.0;
          for (int b=0;b<mr;b++) d += v[b]*C[j*mr+b];
          for (int b=0;b<mr;b++) v[b] -= d*C[j*mr+b];
        }
        double nn = 0.0; for (int b=0;b<mr;b++) nn += v[b]*v[b];
        if (nn < 1.0e-12) continue;
        nn = 1.0/sqrt(nn);
        for (int b=0;b<mr;b++) C[nc*mr+b] = v[b]*nn;
        nc++;
      }
      esc.nc = nc; if (nc > 0) {
        // h <- P h
        for (int j=0;j<nc;j++) {
          double d = 0.0; for (int b=0;b<mr;b++) d += hvec[b]*C[j*mr+b];
          for (int b=0;b<mr;b++) hvec[b] -= d*C[j*mr+b];
        }
        // Hr <- P Hr P (columns then rows; Hr stays symmetric)
        for (int j=0;j<nc;j++) {
          for (int col=0; col<mr; col++) {
            double d = 0.0; for (int b=0;b<mr;b++) d += Hr[b*mr+col]*C[j*mr+b];
            for (int b=0;b<mr;b++) Hr[b*mr+col] -= d*C[j*mr+b];
          }
          for (int row=0; row<mr; row++) {
            double d = 0.0; for (int b=0;b<mr;b++) d += Hr[row*mr+b]*C[j*mr+b];
            for (int b=0;b<mr;b++) Hr[row*mr+b] -= d*C[j*mr+b];
          }
        }
      }
      if (pen_census && pen_nmol) {                  // census (one line per run; off afterwards)
#if defined(_OPENMP)
        const int tp = omp_in_parallel() ? omp_get_thread_num() : 0;
#else
        const int tp = 0;
#endif
        pen_sites_t[tp]++; pen_nmol_t[tp] += pen_nmol; pen_eres_t[tp] += pen_eres;
      }
    }

    double *wR = esc.wR.data(), *VR = esc.VR.data();
    jacobi_sym(mr, Hr, wR, VR);
    double screen = 0.0;                             // hᵀ (H_rest_PD)⁻¹ h = Σ_k (h·v_k)² / max(w_k,lam)
    for (int k=0;k<mr;k++) {
      double hv = 0.0;
      for (int a=0;a<mr;a++) hv += hvec[a] * VR[a*mr+k];
      double w = wR[k] > pd_lam_min ? wR[k] : pd_lam_min;
      screen += hv*hv / w;                           // constrained null modes carry hv~0 => no contribution
    }
    double el = H00 - screen; if (kc_on) etaloc_kc_site(kc_t[etaloc_thread_id()], wR, mr, esc.nc);   // reads wR only
    eta_loc[i] = el < ELOC_MIN ? ELOC_MIN : (el > eg ? eg : el);
    // floor: on the CLAMPED value, against the chemical hardness eg. Metal and `exclude` sites keep the raw
    // Schur value (the Thomas-Fermi limit). Exact above the band; phi' scales this site's gradient below.
    double fl_dphi = 1.0; int fl_state = 0;
    if (floor_on) {
#if defined(_OPENMP)
      const int tf = omp_in_parallel() ? omp_get_thread_num() : 0;
#else
      const int tf = 0;
#endif
      // exemption order: `exclude` -> monatomic (unless `ions on`); the census names the first reason
      int why = -1;
      if (etaloc_floor_xbit && (mask[i] & etaloc_floor_xbit)) why = 3;
      else if (fl_have_key) {
        const tagint key = fl_molk[i];
        if (key == 0 || (cmol[i] >= 0 && molinv[cmol[i]] == 1.0)) why = 4;
      }
      floor_nseen_t[tf]++;
      if (why < 0) {
        eta_loc[i] = floor_phi(eta_loc[i], etaloc_floor * eg, etaloc_fband * eg, fl_dphi, fl_state);
        if (fl_state) floor_tally_t[((size_t) tf * 5 + (fl_state - 1)) * floor_ntp + type[i]]++;
      } else {
        floor_tally_t[((size_t) tf * 5 + why) * floor_ntp + type[i]]++;
      }
    }
    eta_scr[i] = eta_loc[i];   // screened base, saved BEFORE apply_quartic_eta ever touches eta_loc

    // ---- Analytic d eta_scr_i / dR over the cluster (an independent numpy implementation agrees
    // with this construction to rounding). With C the (projected)
    // environment block, h the centre's couplings, u = V^T h, y = u / max(w,lam), x = V y:
    //   d eta = -2 x^T dh + tr(G dC), G = V [(y y^T) o Phi'] V^T (Loewner matrix of the pd_lam_min floor;
    //   G = x x^T when nothing is floored), tr(G dL+) = -sum_{a<b bonded} dw_ab (M_aa + M_bb - 2 M_ab),
    //   M = L+ G L+ (Golub-Pereyra, fixed null space). molcharge: x and G from the projected system, dh and dC
    //   unprojected (P x = x, P G P = G). Env diagonals (bare / lagged / quartic) are constants; clamped sites
    //   are flat. Every term is a central pair force.
    const bool clamped = (el < ELOC_MIN) || (el > eg) || (fl_state == 2);   // the floor's plateau is flat too
    if (want_grad && !clamped) {
      const double qqrd2e = force->qqrd2e;
      double *y = esc.y.data(), *xg = esc.xg.data(); char *above = esc.above.data(); bool anyfloor = false;
      for (int k=0;k<mr;k++) {
        double hv = 0.0; for (int a=0;a<mr;a++) hv += hvec[a]*VR[a*mr+k];
        const double w = wR[k] > pd_lam_min ? wR[k] : pd_lam_min;
        y[k] = hv / w; above[k] = wR[k] > pd_lam_min; if (!above[k]) anyfloor = true;
      }
      for (int a=0;a<mr;a++) { double v = 0.0; for (int k=0;k<mr;k++) v += VR[a*mr+k]*y[k]; xg[a] = v; }
      static thread_local std::vector<double> gG, gT, gM;
      if (gG.size() < (size_t) Nc*Nc) { gG.assign((size_t) Nc*Nc, 0.0); gT.assign((size_t) Nc*Nc, 0.0); gM.assign((size_t) Nc*Nc, 0.0); }
      double *G = gG.data(), *T = gT.data(), *M = gM.data();
      if (!anyfloor) {
        for (int a=0;a<mr;a++) for (int b=0;b<mr;b++) G[a*mr+b] = xg[a]*xg[b];
      } else {
        for (int k=0;k<mr;k++) for (int l=0;l<mr;l++) {             // T = (y y^T) o Phi'
          double phi;
          if (above[k] && above[l]) phi = 1.0;
          else if (!above[k] && !above[l]) phi = 0.0;
          else { const int hi = above[k] ? k : l, lo = above[k] ? l : k;
                 phi = (wR[hi] - pd_lam_min) / (wR[hi] - wR[lo]); }
          T[k*mr+l] = y[k]*y[l]*phi;
        }
        for (int a=0;a<mr;a++) for (int l=0;l<mr;l++) {             // M <- V T (scratch)
          double v = 0.0; for (int k=0;k<mr;k++) v += VR[a*mr+k]*T[k*mr+l]; M[a*mr+l] = v;
        }
        for (int a=0;a<mr;a++) for (int b=0;b<mr;b++) {              // G = (V T) V^T
          double v = 0.0; for (int l=0;l<mr;l++) v += M[a*mr+l]*VR[b*mr+l]; G[a*mr+b] = v;
        }
      }
      bool anybond = false;
      for (int a=1;a<m && !anybond;a++) for (int b=a+1;b<m;b++) if (gWexp[a*m+b] > 0.0) { anybond = true; break; }
      if (anybond && !interp_active) {                               // M = Lpe G Lpe, Lpe = L+[1:,1:]
        for (int a=0;a<mr;a++) for (int b=0;b<mr;b++) {              // T <- Lpe G (scratch)
          double v = 0.0; for (int c=0;c<mr;c++) v += gLp[(a+1)*m+(c+1)]*G[c*mr+b]; T[a*mr+b] = v;
        }
        for (int a=0;a<mr;a++) for (int b=0;b<mr;b++) {
          double v = 0.0; for (int c=0;c<mr;c++) v += T[a*mr+c]*gLp[(c+1)*m+(b+1)]; M[a*mr+b] = v;
        }
      }
      // Interp terms: for every stored subset U,
      //   r-terms -omega_U tr(M_U dL_U), M_U = L+_U G L+_U, dw = w (-2 r/r_ov^2) dr (untapered weights)
      //   S-terms tr(G L+_U) domega_U/dS_b S_b' for every tapered b of the group.
      static thread_local std::vector<double> ic0, icab, iMk, iTk;
      if (interp_active) {
        ic0.assign(m, 0.0); icab.assign((size_t) m*m, 0.0);
        if (iMk.size() < (size_t) Nc*Nc) { iMk.assign((size_t) Nc*Nc, 0.0); iTk.assign((size_t) Nc*Nc, 0.0); }
        for (const ITerm &tm : iTerms) {
          const int k = tm.k; const int *nd = iNodes.data() + tm.noff; const double *Pk = iLp.data() + tm.loff;
          double tGL = 0.0;
          for (int p=0;p<k;p++) for (int q=0;q<k;q++) tGL += G[(nd[p]-1)*mr + (nd[q]-1)] * Pk[p*k+q];
          if (tm.omega != 0.0 && k >= 2) {
            double *Tk = iTk.data(), *Mk = iMk.data();
            for (int p=0;p<k;p++) for (int q=0;q<k;q++) {
              double v = 0.0; for (int c=0;c<k;c++) v += Pk[p*k+c]*G[(nd[c]-1)*mr + (nd[q]-1)]; Tk[p*k+q] = v;
            }
            for (int p=0;p<k;p++) for (int q=0;q<k;q++) {
              double v = 0.0; for (int c=0;c<k;c++) v += Tk[p*k+c]*Pk[c*k+q]; Mk[p*k+q] = v;
            }
            for (int p=0;p<k;p++) for (int q=p+1;q<k;q++) {
              const int a = nd[p], b = nd[q];
              const double we = gWexp[a*m+b];
              if (!(we > 0.0)) continue;
              const int ia = idx[a], ib = idx[b];
              const double dx = x[ib][0]-x[ia][0], dy = x[ib][1]-x[ia][1], dz = x[ib][2]-x[ia][2];
              const double rab = sqrt(dx*dx+dy*dy+dz*dz);
              const double mm = Mk[p*k+p] + Mk[q*k+q] - 2.0*Mk[p*k+q];
              const int lo = a < b ? a : b, hi = a < b ? b : a;
              icab[lo*m+hi] -= tm.omega*mm*we*(-2.0*rab/rov2);
            }
          }
          if (tGL != 0.0) {
            for (int t=0;t<tm.tlen;t++) {
              const int b = iTl[tm.toff+t];
              double dom = 1.0;
              for (int c=0;c<tm.tlen;c++) {
                if (c == t) continue;
                const double Sc = Ssw[iTl[tm.toff+c]];
                dom *= ((tm.mask >> c) & 1u) ? Sc : (1.0 - Sc);
              }
              if (!((tm.mask >> t) & 1u)) dom = -dom;
              ic0[b] += tGL*dom*dSsw[b];
            }
          }
        }
      }
      double (*gacc)[3] = reinterpret_cast<double (*)[3]>(esc.gacc.data());
      for (int a=0;a<m;a++) gacc[a][0] = gacc[a][1] = gacc[a][2] = 0.0;
      auto add_pair = [&](int pa, int pb, double c) {                // coefficient c on r_{pa,pb}
        const int ia = idx[pa], ib = idx[pb];
        const double dx = x[ib][0]-x[ia][0], dy = x[ib][1]-x[ia][1], dz = x[ib][2]-x[ia][2];
        const double rinv = 1.0/sqrt(dx*dx+dy*dy+dz*dz);
        const double cx = c*dx*rinv, cy = c*dy*rinv, cz = c*dz*rinv;
        gacc[pb][0] += cx; gacc[pb][1] += cy; gacc[pb][2] += cz;
        gacc[pa][0] -= cx; gacc[pa][1] -= cy; gacc[pa][2] -= cz;
      };
      for (int a=1;a<m;a++) {
        const int e = a-1;
        // dh_a: row-0 coupling (S_0 = 1): -2 x_a qqrd2e [S_a K'(r_0a) + S_a' K(r_0a)]
        double c0 = -2.0*xg[e]*qqrd2e*(Ssw[a]*gdKv[0*m+a] + dSsw[a]*gKv[0*m+a]);
        if (dSsw[a] != 0.0) {
          for (int b=1;b<m;b++) {
            if (b == a) continue;
            const int eb = b-1;
            c0 += 2.0*G[e*mr+eb]*qqrd2e*gKv[a*m+b]*dSsw[a]*Ssw[b];                 // J taper term
            const double we = gWexp[a*m+b];
            if (we > 0.0 && !interp_active) {                                         // Lap taper term
              const double mm = M[e*mr+e] + M[eb*mr+eb] - 2.0*M[e*mr+eb];
              if (etaloc_taper == 1) { const double wt = gWt[a*m+b];                 // soft: dw~ = -w~ dS_a/S_a
                                       if (wt > 0.0) c0 += mm*wt*dSsw[a]/Ssw[a]; }   //   (flat when capped)
              else c0 -= mm*we*dSsw[a]*Ssw[b];                                        // bond: dw = we S_b dS_a
            }
          }
        }
        if (interp_active) c0 += ic0[a];
        if (c0 != 0.0) add_pair(0, a, c0);
        for (int b=a+1;b<m;b++) {
          const int eb = b-1;
          double cab = 2.0*G[e*mr+eb]*qqrd2e*Ssw[a]*Ssw[b]*gdKv[a*m+b];
          const double we = gWexp[a*m+b];
          if (we > 0.0 && !interp_active) {
            const int ia = idx[a], ib = idx[b];
            const double dx = x[ib][0]-x[ia][0], dy = x[ib][1]-x[ia][1], dz = x[ib][2]-x[ia][2];
            const double rab = sqrt(dx*dx+dy*dy+dz*dz);
            const double mm = M[e*mr+e] + M[eb*mr+eb] - 2.0*M[e*mr+eb];
            const double dwe = we*(-2.0*rab/rov2);                                     // d(untapered w)/dr
            if (etaloc_taper == 1) { const double wt = gWt[a*m+b];                   // soft: dw~/dr = w'/max(S_aS_b, smin)
                                     cab -= mm*dwe*(wt > 0.0 ? 1.0/(Ssw[a]*Ssw[b]) : 1.0/ETALOC_SMIN); }
            else cab -= mm*dwe*Ssw[a]*Ssw[b];
          }
          if (interp_active) cab += icab[a*m+b];
          if (cab != 0.0) add_pair(a, b, cab);
        }
      }
#if defined(_OPENMP)
      const int tid = omp_in_parallel() ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      std::vector<EtalocGrad> &buf = (*etaloc_gbuf)[tid];
      for (int a=0;a<m;a++) {
        if (gacc[a][0] == 0.0 && gacc[a][1] == 0.0 && gacc[a][2] == 0.0) continue;
        EtalocGrad gd; gd.site = i; gd.k = idx[a];     // d phi(el) = phi'(el) d el (fl_dphi == 1 off the band)
        gd.g[0] = fl_dphi * gacc[a][0]; gd.g[1] = fl_dphi * gacc[a][1]; gd.g[2] = fl_dphi * gacc[a][2];
        buf.push_back(gd);
      }
    }
  };

  int nth = comm->nthreads;
#if defined(_OPENMP)
  if (omp_go(nth, ninner)) {
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int ii = 0; ii < ninner; ii++) per_atom(ii);
  } else
#endif
  { for (int ii = 0; ii < ninner; ii++) per_atom(ii); }

  etaloc_cap_pass(cap_sites_t, cap_trunc_t, cap_maxn_t, cap_is_t, cap_isub_t); if (kc_on) etaloc_kernel_note(kc_t); if (es_on) etaloc_envself_note(es_t); if (etaloc_taper == 2) for (long h : kmax_hits_t) etaloc_kmax_hits += h;   // cap census (collective; prints the first pass only when binding or set)
  if (floor_on) {                     // per-type floor tallies (MPI), first-pass census, budgeted plateau warning
    const int ntp = floor_ntp;
    std::vector<double> loc(5 * ntp + 1, 0.0), tot(5 * ntp + 1, 0.0);
    for (int t = 0; t < nth_t; t++) {
      for (int k = 0; k < 5 * ntp; k++) loc[k] += (double) floor_tally_t[(size_t) t * 5 * ntp + k];
      loc[5 * ntp] += (double) floor_nseen_t[t];
    }
    MPI_Allreduce(loc.data(), tot.data(), 5 * ntp + 1, MPI_DOUBLE, MPI_SUM, world);
    if ((int) floor_band_run.size() != ntp) { floor_band_run.assign(ntp, 0); floor_plat_run.assign(ntp, 0); }
    double sum[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    for (int sl = 0; sl < 5; sl++) for (int k = 0; k < ntp; k++) sum[sl] += tot[sl * ntp + k];
    for (int k = 0; k < ntp; k++) { floor_band_run[k] += (bigint) tot[k]; floor_plat_run[k] += (bigint) tot[ntp + k]; }
    const bigint nb = (bigint) sum[0], np_ = (bigint) sum[1];
    floor_passes++; floor_site_band += nb; floor_site_plat += np_;
    auto per_type = [&](int sl) {
      std::string s;
      for (int k = 1; k < ntp; k++) if (tot[sl * ntp + k] > 0.0) s += fmt::format(" {}:{:.0f}", k, tot[sl * ntp + k]);
      return s.empty() ? std::string(" -") : s;
    };
    if (!floor_census_done) {
      floor_census_done = 1;
      if (comm->me == 0) {
        utils::logmesg(lmp, "samqeq: etaloc floor census step {}: {} site(s) in the band [{:.2f},{:.2f}) eta0 (per type:{}), "
                            "{} on the plateau (per type:{}); exempt: {:.0f} excluded, {:.0f} monatomic "
                            "(per type:{}) of {:.0f} sites with a cluster\n", update->ntimestep, nb,
                       etaloc_floor - etaloc_fband, etaloc_floor + etaloc_fband, per_type(0), np_, per_type(1),
                       sum[3], sum[4], per_type(4), tot[5 * ntp]);
        if (sum[4] > 0.0 && sum[3] + sum[4] >= tot[5 * ntp])
          error->warning(FLERR, "samqeq: etaloc floor exempts every site (all molecule IDs 0, or every fragment "
                                "monatomic): the floor is inactive -- assign molecule IDs, or `fix_modify {} etaloc "
                                "floor <frac> ions on`", id);
      }
    } else if (np_ > 0 && comm->me == 0 && warn_budget(nwarn_floor, 5, 100)) {
      error->warning(FLERR, "samqeq: etaloc floor engaged on the PLATEAU for {} site(s) at step {} (per type:{}) -- a "
                            "screened hardness would have fallen below {:.2f} eta0; the diagonal is held at {:.2f} eta0 "
                            "and the force is flat there [{} so far]", np_, update->ntimestep, per_type(1),
                     etaloc_floor - etaloc_fband, etaloc_floor, nwarn_floor);
    }
  }
  if (pen_census) {                   // one line per run -- is the reservoir branch exercised?
    double loc[3] = {0.0, 0.0, 0.0}, tot[3];
    for (int t = 0; t < nth_t; t++) { loc[0] += (double) pen_sites_t[t]; loc[1] += (double) pen_nmol_t[t]; loc[2] += pen_eres_t[t]; }
    MPI_Allreduce(loc, tot, 3, MPI_DOUBLE, MPI_SUM, world);
    etaloc_molres_census = 1;
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: etaloc molcharge census step {}: {:.0f} site(s) with >= 1 partly-included molecule "
                          "penalised through its outside-atom reservoir ({:.0f} molecule instances, mean eta_res "
                          "{:.4g} deck energy units/e^2); molecules wholly inside keep the hard Sum dq = 0 projection\n",
                     update->ntimestep, tot[0], tot[1], tot[1] > 0.0 ? tot[2]/tot[1] : 0.0);
  }
  if (etaloc_taper == 2 && !kmax_warned) {                    // interp: groups with more than KMAX tapered atoms
    double lh = (double) etaloc_kmax_hits, gh = 0.0;
    MPI_Allreduce(&lh, &gh, 1, MPI_DOUBLE, MPI_SUM, world);
    if (gh > 0.0) {
      kmax_warned = 1;
      if (comm->me == 0)
        error->warning(FLERR, "samqeq: etaloc taper interp: {:.0f} molecule group(s) had more than {} atoms in the taper "
                              "window; the extras were treated as present (eta_scr can jump there). Warned once.",
                       gh, (int) ETALOC_KMAX);
    }
  }
  if (edge_tally) {                                            // one-shot: topology vs distance criterion
    long lp = 0, ld = 0; for (int t = 0; t < nth_t; t++) { lp += tally_pairs[t]; ld += tally_diff[t]; }
    double buf[2] = {(double) lp, (double) ld}, tot[2];
    MPI_Allreduce(buf, tot, 2, MPI_DOUBLE, MPI_SUM, world);
    edges_logged = 1;
    if (comm->me == 0) {
      const double rstar = (kappa_bond > graph_wedge && graph_wedge > 0.0) ? r_ov*sqrt(log(kappa_bond/graph_wedge)) : 0.0;
      utils::logmesg(lmp, "samqeq: etaloc edges: {:.0f} of {:.0f} same-molecule cluster pairs differ between the topology "
                          "and the distance criterion (distance edge iff r < {:.3f} A)\n", tot[1], tot[0], rstar);
    }
  }
  etaloc_valid = 1;                                            // cache populated (locals done; ghosts next)
  if (want_grad) { etaloc_gbuf_step = update->ntimestep; etaloc_gbuf_lastcall = neighbor->lastcall; }   
  pack_flag = 5; comm->forward_comm(this);                     // eta_loc -> ghosts
}

/* cyclic Jacobi eigensolver for a small real-symmetric matrix (row-major, n<=etaloc_maxc).
   `a` is destroyed; eigenvalues -> w[k]; eigenvectors -> column k = v[a*n+k].*/
void FixQEqSam::jacobi_sym(int n, double *a, double *w, double *v)
{
  for (int i=0;i<n;i++) for (int j=0;j<n;j++) v[i*n+j] = (i==j)?1.0:0.0;
  for (int sweep=0; sweep<100; sweep++) {
    double off=0.0;
    for (int p=0;p<n;p++) for (int q=p+1;q<n;q++) off += a[p*n+q]*a[p*n+q];
    if (off < 1e-30) break;
    for (int p=0;p<n;p++) for (int q=p+1;q<n;q++) {
      double apq=a[p*n+q]; if (fabs(apq) < 1e-300) continue;
      double phi = 0.5*atan2(2.0*apq, a[q*n+q]-a[p*n+p]);
      double c=cos(phi), sphi=sin(phi);
      for (int k=0;k<n;k++) { double kp=a[k*n+p], kq=a[k*n+q]; a[k*n+p]=c*kp-sphi*kq; a[k*n+q]=sphi*kp+c*kq; }
      for (int k=0;k<n;k++) { double pk=a[p*n+k], qk=a[q*n+k]; a[p*n+k]=c*pk-sphi*qk; a[q*n+k]=sphi*pk+c*qk; }
      for (int k=0;k<n;k++) { double vp=v[k*n+p], vq=v[k*n+q]; v[k*n+p]=c*vp-sphi*vq; v[k*n+q]=sphi*vp+c*vq; }
    }
  }
  for (int k=0;k<n;k++) w[k]=a[k*n+k];
}

/* ----------------------------------------------------------------------
   step 2: per-fragment Hückel frontier-orbital amplitudes for the gate.
   Fills c_homo[i], c_lumo[i] = |frontier-orbital coefficient| on atom i (summed
   over a degenerate manifold), used by calc_w's gate_overlap==2 (orbital) branch
   as the UNSIGNED orbital-amplitude weight w_ij = gate · |c_i^HOMO||c_j^LUMO| · |β|.
   This concentrates inter-fragment CT on the frontier-orbital lobes (killing the
   spurious molecule-SIZE scaling of the isotropic per-atom sum). Signed interference is deliberately NOT used
   (prototype: hypersensitive / symmetry-forbidden / MD-fragile).

   π atoms = HEAVY atoms (mass≥3, i.e. exclude H); 1 p_z electron each ⇒ closed-shell
   nocc=n_π/2. On-site h_i=(χ_i−χ̄_frag)/HBETA (reuses the QEq χ — no new param; centred
   per fragment so a pure-C ring is topology-only). β=−1 for bonds < RBOND. CENTRALIZED:
   every rank gathers all group π atoms (Allgatherv), builds + diagonalizes each molecule's
   Hückel redundantly (small molecules), and assigns amplitudes to its LOCAL+GHOST atoms by
   tag (so calc_w sees ghost amplitudes with no extra comm). Recompute each solve (cheap;
   cache later if needed). n_π per molecule must be ≤ MAXC.
-------------------------------------------------------------------------*/
void FixQEqSam::compute_huckel_amps()
{
  const double HBETA = 2.7*ev_scale;   // Hückel hopping scale β (eV-anchored -> deck units) mapping
                                       // QEq χ-spread (native deck units) → DIMENSIONLESS on-site h
  const double RBOND = 1.8;     // π-bond cutoff (Å): aromatic C–C 1.40, C–N 1.34, single C–C 1.54
  const double DEGTOL = 1.0e-3; // frontier-manifold degeneracy tolerance (β units: dimensionless since
                                // H = χ/HBETA is unit-invariant once HBETA carries ev_scale)

  int nlocal = atom->nlocal, nall = nlocal + atom->nghost;
  double **x = atom->x; int *type = atom->type, *mask = atom->mask;
  tagint *moltag = atom->molecule, *tag = atom->tag;
  double *mass = atom->mass;

  // 1. pack LOCAL group π (heavy) atoms: tag, mol, type, x, y, z
  std::vector<double> sb;
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    if (mass && mass[type[i]] < 3.0) continue;        // exclude H
    sb.push_back((double)tag[i]); sb.push_back((double)moltag[i]); sb.push_back((double)type[i]);
    sb.push_back(x[i][0]); sb.push_back(x[i][1]); sb.push_back(x[i][2]);
  }
  // 2. Allgatherv to every rank
  int nprocs = comm->nprocs, myn = (int)sb.size();
  std::vector<int> counts(nprocs), displs(nprocs);
  MPI_Allgather(&myn, 1, MPI_INT, counts.data(), 1, MPI_INT, world);
  int tot = 0; for (int p = 0; p < nprocs; p++) { displs[p] = tot; tot += counts[p]; }
  std::vector<double> ab(tot > 0 ? tot : 1);
  MPI_Allgatherv(sb.data(), myn, MPI_DOUBLE, ab.data(), counts.data(), displs.data(), MPI_DOUBLE, world);
  int npi = tot / 6;

  // 3. group global π atoms by molecule
  std::map<tagint, std::vector<int>> bymol;          // mol -> indices into ab (atom k at ab[6k..])
  for (int k = 0; k < npi; k++) bymol[(tagint)(ab[6*k+1] + 0.5)].push_back(k);

  std::map<tagint, double> hmap, lmap;               // global tag -> |c^HOMO|, |c^LUMO|
  for (auto &kv : bymol) {
    std::vector<int> &mem = kv.second;
    int n = (int)mem.size();
    if (n < 2) continue;                             // need ≥2 π atoms for a HOMO/LUMO gap
    if (n > MAXC) { if (comm->me==0) error->warning(FLERR,"samqeq huckel: molecule π size {} > MAXC, skipped",n); continue; }
    // on-site h centred on the fragment-mean χ
    double chibar = 0.0;
    for (int a = 0; a < n; a++) chibar += chi[(int)(ab[6*mem[a]+2]+0.5)];
    chibar /= n;
    std::vector<double> H(n*n, 0.0), w(n), V(n*n);
    for (int a = 0; a < n; a++) {
      int ta = (int)(ab[6*mem[a]+2]+0.5);
      H[a*n+a] = (chi[ta] - chibar) / HBETA;
      double *xa = &ab[6*mem[a]+3];
      for (int b = a+1; b < n; b++) {
        double *xb = &ab[6*mem[b]+3];
        double dx=xa[0]-xb[0], dy=xa[1]-xb[1], dz=xa[2]-xb[2];
        if (dx*dx+dy*dy+dz*dz < RBOND*RBOND) { H[a*n+b] = H[b*n+a] = -1.0; }
      }
    }
    jacobi_sym(n, H.data(), w.data(), V.data());      // w[k] eigenvalue, V[i*n+k] component i of eigvec k
    // sort eigenvalue indices ascending
    std::vector<int> ord(n); for (int k=0;k<n;k++) ord[k]=k;
    std::sort(ord.begin(), ord.end(), [&w](int a,int b){ return w[a] < w[b]; });
    int nocc = n / 2;                                 // 1 e per π atom, closed shell
    double eH = w[ord[nocc-1]], eL = w[ord[nocc]];
    // amplitude on each atom = sqrt(Σ over degenerate frontier orbitals of c²)
    for (int a = 0; a < n; a++) {
      double sh=0.0, sl=0.0;
      for (int k = 0; k < n; k++) {
        double cak = V[a*n+ord[k]];
        if (fabs(w[ord[k]] - eH) < DEGTOL) sh += cak*cak;
        if (fabs(w[ord[k]] - eL) < DEGTOL) sl += cak*cak;
      }
      hmap[(tagint)(ab[6*mem[a]+0]+0.5)] = sqrt(sh);
      lmap[(tagint)(ab[6*mem[a]+0]+0.5)] = sqrt(sl);
    }
  }
  // 4. assign to LOCAL + GHOST atoms by tag (0 for H / non-group / non-π)
  for (int i = 0; i < nall; i++) {
    auto h = hmap.find(tag[i]); c_homo[i] = (h != hmap.end()) ? h->second : 0.0;
    auto l = lmap.find(tag[i]); c_lumo[i] = (l != lmap.end()) ? l->second : 0.0;
  }

  // one-shot validation dump (rank 0): per-molecule frontier amplitudes vs textbook Hückel
  static int dumped = 0;
  if (!dumped && comm->me == 0 && screen) {
    dumped = 1;
    utils::logmesg(lmp, "samqeq huckel (orbital gate): per-fragment frontier amplitudes |c^HOMO|/|c^LUMO|:\n");
    for (auto &kv : bymol) {
      utils::logmesg(lmp, "  mol {}: ", (long)kv.first);
      for (int a = 0; a < (int)kv.second.size(); a++) {
        tagint t = (tagint)(ab[6*kv.second[a]+0]+0.5);
        utils::logmesg(lmp, "[t{} h{:.3f} l{:.3f}] ", (long)t, hmap[t], lmap[t]);
      }
      utils::logmesg(lmp, "\n");
    }
  }
}

/* ----------------------------------------------------------------------
   (B) QUARTIC near-criticality cure: fill the per-atom solve diagonal eta_loc[i] from the LAGGED charge.
     eta_eff(q) = eta[type] + 1/6 c4 q^2 + 1/2 c q (atoms in quartic_groupbit), clamped >= quartic_etafloor;
     all other atoms keep the bare eta[type].
   Reproduces the true nonlinear on-site stationarity dE/dq = chi + eta_eff(q) q for
     E = chi q + 1/2 eta q^2 + 1/6 c q^3 + 1/24 c4 q^4
   under Picard iteration (quartic_scf). q-only => variational at the SCF minimum => NO position-force term.
   Local atoms only: the matvec/preconditioner diagonal reads eta_loc[i] for i in ilist (in-group, local).
-------------------------------------------------------------------------*/
void FixQEqSam::anh_rhs_alloc()
{
  if (atom->nmax > anh_rhs_cap) { memory->destroy(anh_rhs); memory->create(anh_rhs, atom->nmax, "samqeq:anh_rhs");
    memory->destroy(anh_bref); memory->create(anh_bref, atom->nmax, "samqeq:anh_bref");   // grown together
    anh_rhs_cap = atom->nmax; }
}

/* Arm the Picard q0 shift iff some row can need it -- a raw-q (q0 reference off) anharmonic term on a type with
   q0 != 0: a staircase type, or any q0 != 0 type while a quartic wall group is set. XL never reaches the quartic solve's RHS
   (it propagates charges with the exact anh_force_add), so it is excluded. Called from init().*/
void FixQEqSam::anh_q0shift_init()
{
  anh_q0shift = 0;
  if (!lr_quartic || quartic_q0ref || lr_xl || !q0) return;
  for (int t = 1; t <= atom->ntypes; t++) {
    if (q0[t] == 0.0) continue;
    if (c3_type[t] != 0.0 || c4_type[t] != 0.0 || quartic_groupbit) { anh_q0shift = 1; break; }
  }
}

void FixQEqSam::apply_quartic_eta()
{
  int *type = atom->type, *mask = atom->mask;
  double *qa = atom->q;
  const int nlocal = atom->nlocal;
  int nth = comm->nthreads;
  // each i writes only its own eta_loc[i]; anh_secant_add (fix_qeq_sam.h) is a pure inline function
  // (its `e` accumulator is this call's own local reference) -- embarrassingly parallel, no race, no reduction.
#if defined(_OPENMP)
  if (omp_go(nth, nlocal)) {
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int i = 0; i < nlocal; i++) {
      const int t = type[i];
      double e = lr_etaloc ? eta_scr[i] : (eta0 ? eta0[t] : eta[t]);   // chemical seed: see the serial branch
      const double qi = qa[i];
      const bool anh = anh_secant_add(e, qi, t, mask[i] & quartic_groupbit, quartic_gate[i]);
      const double gd = eta0 ? eta[t] - eta0[t] : 0.0;                  // floor the TOTAL diagonal (serial branch)
      if (anh && e + gd < quartic_etafloor) e = quartic_etafloor - gd;
      eta_loc[i] = e;
    }
  } else
#endif
  { for (int i = 0; i < nlocal; i++) {
    // PHASE A merged diagonal: η_eff = η_base·F_screen[env] + (c4_eff/6)q². When `etaloc diagonal on`
    // is also active the base is the Neaton-SCREENED self-hardness (saved in eta_scr by pre_force after
    // compute_local_levels); otherwise it is the bare CHEMICAL η0[type] (⇒ quartic-alone byte-identical with gself off).
    // Softens (env) then stiffens (field) — the two faces of the one floating diagonal, no longer mutually
    // exclusive. eta_scr already carries the per-atom screened value (ghosts irrelevant: diagonal is local).
    const int t = type[i];
    // gself (gself_energy_20260916): seed from the CHEMICAL eta0, not the folded eta[t]. etaloc_diag_of adds
    // (eta_loc - eta0) to eta[t], so a seed of eta[t] put E_self on the diagonal TWICE (FD closed only with
    // 2*E_self; charges 0.349 -> 0.303 e on a 7-atom probe). eta0 == eta bitwise when gself is off. The seed
    // is therefore always gself-free (eta0 or eta_scr), matching the etaloc case, and eta_loc -- also the
    // per-atom f_q readout and the LEVELS carrier -- is the chemical local hardness plus the secant.
    double e = lr_etaloc ? eta_scr[i] : (eta0 ? eta0[t] : eta[t]);
    const double qi = qa[i];
    // staircase + global gated quartic SECANT (dE_anh/dq)/q: the shared on-site anharmonic model
    // (fix_qeq_sam.h, Tier-A) — same E(q) as compute_scalar/xl_chargeforce, factored so that
    // dE/dq − χ = q·eta_eff under the Picard iteration (q-only ⇒ variational, no position-force term).
    const bool anh = anh_secant_add(e, qi, t, mask[i] & quartic_groupbit, quartic_gate[i]);
    // the floor bounds the TOTAL solve diagonal etaloc_diag_of = e + (eta[t] - eta0[t]), as the gated path
    // does (fix_qeq_sam.cpp compute_gated_onsite). With the gself-free seed a bare `e < floor` would clamp rows
    // whose total already clears it (a screened metal row, eta_scr ~0 + E_self 16.25, would be stiffened to
    // floor + E_self). gd == +0.0 exactly when gself is off => byte-identical.
    const double gd = eta0 ? eta[t] - eta0[t] : 0.0;
    if (anh && e + gd < quartic_etafloor) e = quartic_etafloor - gd;
    eta_loc[i] = e;
  } }
  // NEWTON pass, quartic_scf's `quartic_solver newton` only. Replace the secant by the tangent E''(q_k)
  // (floored like the secant) and store the RHS shift D·qs_k − E'(q_k), qs = q − q0 − Δ_p (the solve variable), so the
  // linear solve is one Newton step on the exact nonlinear gradient. Default: anh_newton_now == 0, nothing runs.
  // Picard q0 shift. eta_loc[i] is the floored secant written above, so D = eta_loc − base and the stored shift
  // D·x_k − E'(q_k) makes the Picard fixed point exact (the basis x_k = q_k − q0, no Δ_p). Only rows with q0 != 0 on a
  // raw-q term; skipped under Newton (its own pass below overwrites eta_loc and anh_rhs).
  if (anh_q0shift && !anh_newton_now) {
    anh_rhs_alloc();
    for (int i = 0; i < nlocal; i++) {
      anh_rhs[i] = 0.0;
      if (!(mask[i] & groupbit) || !anh_q0shift_row(type[i], mask[i])) continue;
      const int t = type[i];
      const double base = lr_etaloc ? eta_scr[i] : (eta0 ? eta0[t] : eta[t]);
      double f = 0.0; anh_force_add(f, qa[i], t, mask[i] & quartic_groupbit, quartic_gate[i]);   // f = −E'(q_k)
      anh_rhs[i] = (eta_loc[i] - base)*(qa[i] - q0[t]) + f;
    }
  }
  if (anh_newton_now) {
    anh_rhs_alloc();
    for (int i = 0; i < nlocal; i++) {
      anh_rhs[i] = 0.0;
      const int t = type[i];
      const bool ing = mask[i] & quartic_groupbit;
      if (!(mask[i] & groupbit) || !(ing || c3_type[t] != 0.0 || c4_type[t] != 0.0)) continue;
      const double base = lr_etaloc ? eta_scr[i] : (eta0 ? eta0[t] : eta[t]);
      double e = base;
      anh_tangent_add(e, qa[i], t, ing, quartic_gate[i]);
      // Wall fix (fix_qeq_sam.h at quartic_prox): proximal term +P on the WALL-GROUP rows. It rides on the
      // same D = e - base below, so the RHS shift carries +P x_k and the fixed point is untouched. prox_cur == 0 unless a
      // caller armed the bundle => byte-identical.
      if (ing && prox_cur > 0.0) e += prox_cur;
      const double gd = eta0 ? eta[t] - eta0[t] : 0.0;
      if (e + gd < quartic_etafloor) e = quartic_etafloor - gd;
      eta_loc[i] = e;
      double f = 0.0; anh_force_add(f, qa[i], t, ing, quartic_gate[i]);        // f = −E'(q_k)
      // the operator acts on x = q − q0 (qeq_solve removes P·Ã·Δ_p with the FULL matvec, whose diagonal holds
      // D), so the shift is D·x_k − E'(q_k) with x_k = q_k − q0 -- NOT the solve variable qs = x − Δ_p.
      const double xk = qa[i] - q0[t];
      anh_rhs[i] = (e - base)*xk + f;                                            // D·x_k − E'(q_k)
    }
  }
}


/* ----------------------------------------------------------------------
   GATE-GUARD. A failure mode of the gated Ewald saddle in a dense liquid: a Li+ box under the gated
   Ewald saddle converged (resid/b 9e-6) to q_Li = +17.7 e at step 0 and diverged by step 9, while the
   plain-Ewald control on the same deck was exact. Root cause, measured on that box:
   the Li row carried the NEUTRAL atom's Rappe-Goddard chi/eta (3.00/4.77 eV) on a q0 = +1 site. Under
   lr_ewald<=2 a single-atom fragment's charge is held at q0, so those numbers had never been exercised;
   the gate is the first consumer, reads IP(q0) = chi+eta/2 = 5.4 eV and EA(q0) = 0.6 eV as Li's levels,
   finds resonance (bare d = 1.0, live d < 0 after Schur screening) against the fitted CF3 carbon
   (chi 14.5, eta 20.3 => EA 4.4 eV), opens the channel fully (w = Omega ~ 0.28 per Li-C edge), and the
   Li-pocket hardness matrix is near-singular (constrained min eigenvalue +0.1 .. -1.1 eV/e^2) against a
   ~20 eV drive. With the ION's levels (chi 40.5, eta 70.2) every variant converges in 13-16 matvecs to
   q_Li 0.5-0.8 e with electrons flowing anion -> cation, and runs clean. These diagnostics make that trap
   visible at init and at step 0; they never touch the numerics.
-------------------------------------------------------------------------*/
double FixQEqSam::gate_pair_gap(int ti, int tj) const
{
  if (gate_frontier) {                          // molecular frontier levels (unscreened), as cross_gap's bare base
    const double ELOC_MIN = 1.0e-3*ev_scale;
    double wi = elumo[ti] - ehomo[ti], wj = elumo[tj] - ehomo[tj];
    if (wi < ELOC_MIN) wi = ELOC_MIN;
    if (wj < ELOC_MIN) wj = ELOC_MIN;
    const double cgi = -0.5*(ehomo[ti] + elumo[ti]), cgj = -0.5*(ehomo[tj] + elumo[tj]);
    const double d = 0.5*(wi + wj) - fabs(cgi - cgj);
    return d > 0.0 ? d : 0.0;
  }
  const double *eh = eta0 ? eta0 : eta;         // chemical (gas-phase) eta, as compute_local_levels screens it
  const double d = 0.5*(eh[ti] + eh[tj]) - fabs(chi[ti] - chi[tj]);
  return d > 0.0 ? d : 0.0;
}

void FixQEqSam::gateguard_init_table()
{
  if (comm->me != 0) return;
  const int nt = atom->ntypes;
  const double g = gamma_align;
  std::string msg = fmt::format("samqeq GATE-GUARD (init): bare gate offset d per type pair from {} (unscreened; the live "
                                "gate also subtracts the local Schur screening, so live d <= bare d). gate = g/(d^2+g^2), "
                                "g = gamma_align = {:.4g}: d <= g is at least HALF open, d = 0 is full resonance 1/g.\n",
                                gate_frontier ? "frontier eHOMO/eLUMO levels" : "atomic chi/eta", g);
  for (int t = 1; t <= nt; t++) {
    double dmin = 1.0e300; int tmin = 0;
    for (int u = 1; u <= nt; u++) {
      if (u == t) continue;
      const double d = gate_pair_gap(t, u);
      if (d < dmin) { dmin = d; tmin = u; }
    }
    if (tmin == 0) continue;
    msg += fmt::format("  type {:3d}: min bare d = {:8.3f} (vs type {:3d}), openness g^2/(d^2+g^2) = {:.3f}\n",
                       t, dmin, tmin, g*g/(dmin*dmin + g*g));
    if (gate_frontier && (elumo[t] - ehomo[t]) < 1.0*ev_scale)
      msg += fmt::format("    ^ type {} frontier gap eLUMO-eHOMO = {:.3f}: a metal (fine) or mis-assigned levels -- a "
                         "+1 cation's eHOMO is -IP2 (Li+: -75.6 eV), not the neutral atom's -IP1\n",
                         t, elumo[t] - ehomo[t]);
  }
  utils::logmesg(lmp, msg);
  int nres = 0; std::string res;
  for (int t = 1; t <= nt; t++)
    for (int u = t; u <= nt; u++) {
      const double d = gate_pair_gap(t, u);
      if (d <= g) { nres++; res += fmt::format(" ({},{}) d={:.3f}", t, u, d); }
    }
  if (nres)
    error->warning(FLERR, "samqeq GATE-GUARD: {} type pair(s) at gate RESONANCE (bare d <= gamma_align):{}. Between "
                          "DIFFERENT fragments such a pair is an essentially unpenalised charge-transfer channel; if "
                          "either type is a soft site (small eta) the saddle is near-singular there and the solve "
                          "converges to large, physically meaningless CT (measured: Li+ with neutral-atom chi/eta "
                          "against a CF3 carbon -> q_Li +17.7 e at step 0). Intended for a metal at resonance; an ION "
                          "must carry the ion's levels. Silence with `fix_modify {} gateguard off`", nres, res, id);
}

void FixQEqSam::gateguard_census()
{
  const int nt = atom->ntypes;
  // (b) tally steps: reduce the LIVE resonant inter-fragment edge tally filled by compute_X (this precedes the
  //     one-time census so the census can name live-resonant partners, not just bare type-pair ones).
  std::vector<bigint> tt;
  if (gate_count_now) {
    bigint c[2] = {gate_nres, gate_ninter}; double w = gate_wres;
    MPI_Allreduce(MPI_IN_PLACE, c, 2, MPI_LMP_BIGINT, MPI_SUM, world);
    MPI_Allreduce(MPI_IN_PLACE, &w, 1, MPI_DOUBLE, MPI_SUM, world);
    tt = gate_nres_tt; if (tt.size() != (size_t)(nt+1)*(nt+1)) tt.assign((size_t)(nt+1)*(nt+1), 0);
    MPI_Allreduce(MPI_IN_PLACE, tt.data(), (int)tt.size(), MPI_LMP_BIGINT, MPI_SUM, world);
    if (comm->me == 0) {
      std::string top;
      for (int k = 0; k < 5; k++) {              // the five busiest type pairs
        bigint best = 0; int bi = 0, bj = 0;
        for (int a = 1; a <= nt; a++) for (int b = a; b <= nt; b++)
          if (tt[(size_t)a*(nt+1)+b] > best) { best = tt[(size_t)a*(nt+1)+b]; bi = a; bj = b; }
        if (best == 0) break;
        top += fmt::format(" ({},{}):{}", bi, bj, best); tt[(size_t)bi*(nt+1)+bj] = 0;
      }
      utils::logmesg(lmp, "samqeq GATE-GUARD step {}: {} of {} inter-fragment gate edges at resonance (live d <= "
                          "gamma_align = {:.3g}), summed X weight {:.4g}; busiest type pairs{}\n",
                     update->ntimestep, c[0], c[1], gamma_align, w, top.empty() ? std::string(" none") : top);
    }
    gate_count_now = 0;
    // restore the reduced (global) tally for the census below
    tt = gate_nres_tt; MPI_Allreduce(MPI_IN_PLACE, tt.data(), (int)tt.size(), MPI_LMP_BIGINT, MPI_SUM, world);

    // xreg leak: the u-row reads q_i = ... + (xreg+ridge)·u_i, so a fragment whose gate edges are all closed
    // carries Δq_F = (xreg+ridge)·Σ_F u_i that no physics put there (a molten salt: 6.3 me⁻ on Na⁺, 15-20x
    // the DFT CT). s[NN+i] is the solved u on both the host and the device solve (the device writes back into s).
    const double reg = xreg + lr_ridge;
    leak_type.assign(nt+1, 0.0);
    struct { double v; int loc; } lk = {0.0, 0};
    int *type = atom->type, *mask = atom->mask; tagint *tag = atom->tag;
    for (int ii = 0; ii < nn; ii++) {
      const int i = ilist[ii];
      if (!(mask[i] & groupbit)) continue;
      const double v = fabs(reg*s[NN+i]);
      if (v > leak_type[type[i]]) leak_type[type[i]] = v;
      if (v > lk.v) { lk.v = v; lk.loc = (int)tag[i]; }
    }
    MPI_Allreduce(MPI_IN_PLACE, leak_type.data(), nt+1, MPI_DOUBLE, MPI_MAX, world);
    MPI_Allreduce(MPI_IN_PLACE, &lk, 1, MPI_DOUBLE_INT, MPI_MAXLOC, world);
    if (comm->me == 0) {
      int tmax = 0;
      for (int t = 1; t <= nt; t++) if (leak_type[t] == lk.v && lk.v > 0.0) { tmax = t; break; }
      utils::logmesg(lmp, "samqeq GATE-GUARD step {}: xreg leak max |(xreg+ridge)*u_i| = {:.2e} e (tag {}, type {}; "
                          "xreg {:.3g}, ridge {:.3g}) -- the charge a closed-gate fragment acquires from the "
                          "regularizer; `fix_modify {} xreg 0` makes it exactly zero\n",
                     update->ntimestep, lk.v, lk.loc, tmax, xreg, lr_ridge, id);
    }
  }
  // (a) ONCE per run: charged single-atom-fragment census on the FULL neighbor list (a half list can carry
  //     the intra partner on the other atom's row and would call bonded atoms monatomic).
  if (gateguard_done) return;
  gateguard_done = 1;
  tagint *mol = atom->molecule;
  if (!mol) return;
  std::vector<bigint> ntot(nt+1, 0), nmono(nt+1, 0);
  NeighList *L = list_full ? list_full : list;
  int *il = L->ilist, *nng = L->numneigh, **fn = L->firstneigh;
  double **x = atom->x; int *type = atom->type; int *mask = atom->mask;
  const double swb2 = swb*swb;
  for (int ii = 0; ii < L->inum; ii++) {
    const int i = il[ii];
    if (!(mask[i] & groupbit)) continue;
    ntot[type[i]]++;
    bool intra = false;
    if (mol[i] != 0) {
      int *jl = fn[i]; const int jnum = nng[i];
      for (int jj = 0; jj < jnum; jj++) {
        const int j = jl[jj] & NEIGHMASK;
        if (!(mask[j] & groupbit) || mol[j] != mol[i]) continue;
        const double dx=x[j][0]-x[i][0], dy=x[j][1]-x[i][1], dz=x[j][2]-x[i][2];
        if (dx*dx+dy*dy+dz*dz <= swb2) { intra = true; break; }
      }
    }
    if (!intra) nmono[type[i]]++;
  }
  MPI_Allreduce(MPI_IN_PLACE, ntot.data(),  nt+1, MPI_LMP_BIGINT, MPI_SUM, world);
  MPI_Allreduce(MPI_IN_PLACE, nmono.data(), nt+1, MPI_LMP_BIGINT, MPI_SUM, world);
  if (comm->me != 0) return;
  const double *eh = eta0 ? eta0 : eta;
  for (int t = 1; t <= nt; t++) {
    if (ntot[t] == 0 || nmono[t] != ntot[t] || q0[t] == 0.0) continue;
    std::string bare, live;
    for (int u = 1; u <= nt; u++) {
      if (u != t && gate_pair_gap(t, u) <= gamma_align) bare += fmt::format(" {}", u);
      if (!tt.empty()) {
        const bigint n = tt[(size_t)std::min(t,u)*(nt+1) + std::max(t,u)];
        if (n > 0) live += fmt::format(" {}:{}", u, n);
      }
    }
    error->warning(FLERR, "samqeq GATE-GUARD: type {} is a CHARGED SINGLE-ATOM fragment (q0 = {:+.3f} e; {} atoms, "
                          "none with a same-molecule neighbour within swb). Under lr_ewald<=2 its charge is held at "
                          "q0 and its chi/eta are INERT; under the gate they are LIVE: the gate reads IP(q0) = "
                          "chi+eta/2 = {:.2f} and EA(q0) = chi-eta/2 = {:.2f} as this site's donor/acceptor levels "
                          "and eta = {:.2f} is the curvature the solve sees at q0 (deck energy units). For an ion "
                          "these must be the ION's levels (a +1 cation: chi = (IP2+IP1)/2, eta = IP2-IP1; Li+ = "
                          "40.5/70.2 eV), not the neutral atom's. Bare type-pair resonance (d <= gamma_align) with "
                          "type(s):{}; LIVE resonant edges at this step (type:count):{}. Measured with neutral-atom "
                          "Li values in a Li+ box: gate at resonance, q_Li = +17.7 e at step 0, "
                          "divergence by step 9; with the ion's levels: 13 matvecs, q_Li 0.5-0.7 e, 20 steps clean",
                   t, q0[t], ntot[t], chi[t] + 0.5*eh[t], chi[t] - 0.5*eh[t], eh[t],
                   bare.empty() ? std::string(" none") : bare, live.empty() ? std::string(" none") : live);
    if ((size_t)t < leak_type.size() && leak_type[t] > 1.0e-3)   // a lone ion's gate is closed in practice
      error->warning(FLERR, "samqeq GATE-GUARD: xreg charge leak on CHARGED SINGLE-ATOM type {}: up to {:.2e} e "
                            "= (xreg+ridge)*u_i (xreg {:.3g}, ridge {:.3g}). With its gate edges closed this is the "
                            "regularizer, not charge transfer (measured: Na+ next to FSI-, 6.3 me- vs ~0.4 me- "
                            "ALMO-EDA CT). `fix_modify {} xreg 0` removes it exactly; lr_ridge adds to it",
                     t, leak_type[t], xreg, lr_ridge, id);
  }
}

/* ----------------------------------------------------------------------
   runtime eta_loc cluster cap `fix_modify <id> etaloc maxcluster N`.
   The per-site cluster scratch that used to be MAXC-sized stack arrays lives in one EtalocScratch per thread (a
   function-local `static thread_local` in compute_local_levels' per-atom lambda, like the gradient scratch), grown
   to N on demand and never shrunk. Every buffer holds at most N (or N*N) entries: m <= N always (the gather stops at N),
   so mr = m-1, the BFS queue, the interp subsets (k <= m) and the molcharge constraint columns (nc <= mr) all fit.
   Not a member, so the Kokkos per-dispatch copy of the fix is unaffected (fixqeqsam-members-must-be-copyable).
-------------------------------------------------------------------------*/
void FixQEqSam::EtalocScratch::ensure(int n)
{
  if (n <= nc) return;
  const size_t n1 = (size_t) n, n2 = (size_t) n * (size_t) n;
  idx.assign(n1, 0); hop.assign(n1, 0); bq.assign(n1, 0); gid.assign(n1, 0); Tl.assign(n1, 0); Fl.assign(n1, 0);
  nodes.assign(n1, 0); gmol.assign(n1, 0); above.assign(n1, 0); adj.assign(n2, 0);
  idr2.assign(n1, 0.0); Ssw.assign(n1, 0.0); dSsw.assign(n1, 0.0); wL.assign(n1, 0.0); hvec.assign(n1, 0.0);
  v.assign(n1, 0.0); wR.assign(n1, 0.0); y.assign(n1, 0.0); xg.assign(n1, 0.0); gacc.assign(3 * n1, 0.0);
  Lap.assign(n2, 0.0); He.assign(n2, 0.0); VL.assign(n2, 0.0); Hr.assign(n2, 0.0); C.assign(n2, 0.0); VR.assign(n2, 0.0);
  nc = n;
}

int FixQEqSam::etaloc_thread_id() const
{
#if defined(_OPENMP)
  return omp_in_parallel() ? omp_get_thread_num() : 0;
#else
  return 0;
#endif
}

/* per-pass cap tallies. Called once per levels pass on EVERY rank (compute_local_levels is collective: it ends
   in a forward_comm and its cache early-return tests the global neighbor->lastcall), so the first-pass reduction is
   rank-uniform. The census prints only when some site was truncated or the deck set maxcluster: a default deck whose
   clusters all fit logs nothing new; a default deck on which the 64-atom cap binds now says so (it never passes
   silently). The tally adds integer operations only -- no floating-point operation of the eta_loc value path moves.
   Taper interp (the default) at large N: once a cluster reaches r_on = 0.85 r_loc, every molecule group with members in
   the taper window costs 2^nT (nT <= ETALOC_KMAX = 8) subset eigensolves of up to the cluster size -- on a one-molecule
   substrate (graphite as molecule 1) up to 256 x the N^3 solve per site. The census reports that path; a set
   maxcluster > 64 whose interp sites average >= 16 subset solves warns once per run.*/
void FixQEqSam::etaloc_cap_pass(const std::vector<long> &s, const std::vector<long> &t, const std::vector<int> &mx,
                                const std::vector<long> &is, const std::vector<long> &isub)
{
  long ls = 0, lt = 0, li = 0, lu = 0; int lm = 0;
  for (size_t k = 0; k < s.size(); k++) {
    ls += s[k]; lt += t[k]; if (mx[k] > lm) lm = mx[k];
    li += is[k]; lu += isub[k];
  }
  etaloc_cap_passes++; etaloc_cap_sites += ls; etaloc_cap_trunc += lt; etaloc_cap_isites += li; etaloc_cap_isubs += lu;
  if (lm > etaloc_cap_maxn) etaloc_cap_maxn = lm;
  if (etaloc_cap_census_done) return;
  etaloc_cap_census_done = 1;
  double loc[4] = {(double) ls, (double) lt, (double) li, (double) lu}, tot[4] = {0.0, 0.0, 0.0, 0.0};
  int gm = 0;
  MPI_Allreduce(loc, tot, 4, MPI_DOUBLE, MPI_SUM, world);
  MPI_Allreduce(&lm, &gm, 1, MPI_INT, MPI_MAX, world);
  if (comm->me == 0 && (tot[1] > 0.0 || etaloc_maxc_set))
    utils::logmesg(lmp, "samqeq: etaloc cluster cap step {}: {:.0f} of {:.0f} sites ({:.4f}) truncated at maxcluster {} "
                        "({}; the nearest {} in-group atoms within r_loc {:.3f} kept); largest uncapped cluster {} atoms{}{}\n",
                   update->ntimestep, tot[1], tot[0], tot[0] > 0.0 ? tot[1]/tot[0] : 0.0, etaloc_maxc,
                   etaloc_maxc_set ? "set" : "default", etaloc_maxc - 1, r_loc, gm,
                   tot[2] > 0.0 ? fmt::format("; taper interp subset path on {:.0f} sites (mean {:.1f} subset "
                                              "eigensolves each)", tot[2], tot[3]/tot[2]) : std::string(),
                   tot[1] > 0.0 ? fmt::format(" -- eta_loc is CAPPED on those sites (r_loc is nominal there): raise "
                                              "`fix_modify {} etaloc maxcluster N` (limit {}; Schur cost ~N^3)", id,
                                              (int) ETALOC_MAXC_LIMIT) : std::string());
  etaloc_cap_interp_warn(tot[2], tot[3]);
}

/* run totals, from post_run. etaloc_cap_passes is rank-uniform (above), so the guard keeps the collective
   rank-uniform and a deck that never builds cluster levels (every `etaloc diagonal off` lr deck) runs nothing.*/
void FixQEqSam::etaloc_cap_report_run()
{
  if (etaloc_cap_passes <= 0) return;
  double loc[4] = {(double) etaloc_cap_sites, (double) etaloc_cap_trunc, (double) etaloc_cap_isites,
                   (double) etaloc_cap_isubs}, tot[4] = {0.0, 0.0, 0.0, 0.0};
  int gm = 0;
  MPI_Allreduce(loc, tot, 4, MPI_DOUBLE, MPI_SUM, world);
  MPI_Allreduce(&etaloc_cap_maxn, &gm, 1, MPI_INT, MPI_MAX, world);
  if (comm->me == 0 && (tot[1] > 0.0 || etaloc_maxc_set))
    utils::logmesg(lmp, "samqeq: etaloc cluster cap over {} levels passes: {:.0f} of {:.0f} site-passes ({:.4f}) truncated "
                        "at maxcluster {}; largest uncapped cluster {} atoms{}\n", etaloc_cap_passes, tot[1], tot[0],
                   tot[0] > 0.0 ? tot[1]/tot[0] : 0.0, etaloc_maxc, gm,
                   tot[2] > 0.0 ? fmt::format("; taper interp subset path on {:.0f} site-passes (mean {:.1f} subset "
                                              "eigensolves each)", tot[2], tot[3]/tot[2]) : std::string());
  etaloc_cap_interp_warn(tot[2], tot[3]);
}

/* the large-N taper-interp cost warning (rank 0 prints; the inputs are already global sums). Only a deck that
   SET maxcluster above the default can trigger it, so no default deck gains a WARNING line.*/
void FixQEqSam::etaloc_cap_interp_warn(double isites, double isubs)
{
  if (etaloc_cap_iwarned || !etaloc_maxc_set || etaloc_maxc <= MAXC || etaloc_taper != 2 || !(isites > 0.0)) return;
  if (isubs / isites < 16.0) return;
  etaloc_cap_iwarned = 1;
  if (comm->me == 0)
    error->warning(FLERR, "samqeq: etaloc maxcluster {} with `etaloc taper interp`: {:.0f} site(s) ran the presence-"
                          "interpolation subset path with a mean of {:.1f} cluster eigensolves each (up to 2^{} per "
                          "molecule group in the taper window), so each costs that many times the N^3 solve. On a "
                          "one-molecule substrate use `fix_modify {} etaloc taper soft` (continuous for terminal leavers) "
                          "or a smaller maxcluster / r_loc", etaloc_maxc, isites, isubs / isites, (int) ETALOC_KMAX, id);
}

/* Memory of `taper interp` + a gradient at large N. With the etaloc force or the gate chain on,
   the interp branch keeps every subset's k x k L+ (thread_local iLp) for the gradient: up to 2^ETALOC_KMAX = 256 subsets per
   molecule group, i.e. <= 256 N^2 doubles = 2048 N^2 bytes per thread, never released (134 MB at N 256, 537 MB at 512).
   Refused above N = 256 (the store then passes ~0.5 GB per thread, and each such site costs up to 256 N^3 eigensolve work);
   warned once per run for 64 < N <= 256. Called before the per-atom loop of every levels pass; the inputs are rank-uniform
   deck settings, so the error is collective-safe. Default N = 64 never enters.*/
void FixQEqSam::etaloc_maxc_guard(bool want_grad)
{
  if (etaloc_maxc <= MAXC || etaloc_taper != 2 || !want_grad) return;
  const double mb = 2048.0 * (double) etaloc_maxc * (double) etaloc_maxc / 1.0e6;
  if (etaloc_maxc > ETALOC_MAXC_GRAD_INTERP)
    error->all(FLERR, "samqeq: etaloc maxcluster {} with `etaloc taper interp` and a position gradient (etaloc force / gate "
                      "chain): the interp gradient keeps up to 256 subset L+ blocks of N^2 doubles per site, ~{:.0f} MB per "
                      "thread, plus up to 256 N^3 eigensolve work per site -- refused above N = {}. Use `fix_modify {} etaloc "
                      "taper soft`, or maxcluster <= {}", etaloc_maxc, mb, (int) ETALOC_MAXC_GRAD_INTERP, id,
               (int) ETALOC_MAXC_GRAD_INTERP);
  if (!etaloc_cap_gwarned) {
    etaloc_cap_gwarned = 1;
    if (comm->me == 0)
      error->warning(FLERR, "samqeq: etaloc maxcluster {} with `etaloc taper interp` and a position gradient: sites on the "
                            "interp subset path keep up to 256 subset L+ blocks for the gradient (up to ~{:.0f} MB per "
                            "thread, never released) and cost up to 256x the N^3 solve; `etaloc taper soft` avoids both",
                     etaloc_maxc, mb);
  }
}

void FixQEqSam::etaloc_cap_reset_run()
{
  etaloc_cap_census_done = 0; etaloc_cap_iwarned = 0; etaloc_cap_gwarned = 0;
  etaloc_cap_passes = etaloc_cap_sites = etaloc_cap_trunc = 0;
  etaloc_cap_isites = etaloc_cap_isubs = 0;
  etaloc_cap_maxn = 0;
  etaloc_knote_done = 0;
  etaloc_esnote_done = 0; etaloc_gsnote_done = 0;  // the envself NOTE prints once per run; the gself-edge NOTE too
  if (etaloc_envself_any()) etaloc_molres_valid = 0;   // under solve the reservoir sums eta (D), which init() refolds
}

/* first-pass census of one site's environment
   block H_rest, from the eigenvalues wR the Schur step has just computed (pre-floor; nothing is recomputed and no value of the
   eta_loc path is touched). A site with a molcharge projection (nc > 0) carries nc exact null modes from the projector, which
   are not a property of the kernel, so it is counted as projected and left out of the eigenvalue tallies.*/
void FixQEqSam::etaloc_kc_site(EtalocKCensus &c, const double *w, int mr, int nc) const
{
  c.sites++;
  if (nc > 0) { c.proj++; return; }
  long nf = 0; bool neg = false;
  for (int k = 0; k < mr; k++) {
    if (w[k] < c.lmin) c.lmin = w[k];
    if (!(w[k] > pd_lam_min)) nf++;     // the same test as the floor: w = wR > pd_lam_min ? wR : pd_lam_min
    if (w[k] < 0.0) neg = true;
  }
  if (nf) { c.fl_sites++; c.fl_modes += nf; }
  if (neg) c.neg_sites++;
}

/* the non-Gram cluster-kernel NOTE. Called on every rank at the end of the first levels pass of a run, and only when
   etaloc_kernel_nongram() != 0 (rank-uniform deck settings), so the two reductions are collective-safe and a Gram deck, or one
   that builds no cluster levels (`etaloc diagonal off` lr decks), runs none of this. Prints only when some site reached
   the Schur step (a cluster of >= 2 atoms after hop pruning), i.e. when the cluster kernel was actually evaluated. Why the
   Gram kernels are exempt: under gaussian (erf(a_ij r)/r, a_ij = sqrt(a_i a_j/(a_i+a_j))) and Slater (the k-space quadrature
   (2/pi) sum_k dk f_a(k) f_b(k) sinc(k r), positive trapezoid weights) K_ab is the Coulomb energy of two single-site charge
   densities, so [S_a S_b K_ab] with its own self terms S_a^2 K_aa(0) is positive semidefinite for every geometry, and
   lambda_min(H_rest) >= min_a (d_a - S_a^2 qqrd2e K_aa(0)) (d_a = the env diagonal; the bond-softness L+ and the molcharge
   reservoir only add PSD terms). 1/cbrt(r^3 + gamma^-3) is the Coulomb kernel of no charge density: no bound exists.*/
void FixQEqSam::etaloc_kernel_note(const std::vector<EtalocKCensus> &kc)
{
  if (etaloc_knote_done) return;
  etaloc_knote_done = 1;
  const int why = etaloc_kernel_nongram();
  if (!why) return;
  double loc[5] = {0.0, 0.0, 0.0, 0.0, 0.0}, tot[5] = {0.0, 0.0, 0.0, 0.0, 0.0}, lmin = 1.0e300, gmin = 1.0e300;
  for (const auto &c : kc) {
    loc[0] += (double) c.sites; loc[1] += (double) c.proj; loc[2] += (double) c.fl_sites;
    loc[3] += (double) c.fl_modes; loc[4] += (double) c.neg_sites;
    if (c.lmin < lmin) lmin = c.lmin;
  }
  MPI_Allreduce(loc, tot, 5, MPI_DOUBLE, MPI_SUM, world);
  MPI_Allreduce(&lmin, &gmin, 1, MPI_DOUBLE, MPI_MIN, world);
  if (comm->me != 0 || !(tot[0] > 0.0)) return;
  const double nc_sites = tot[0] - tot[1];
  const std::string eig = nc_sites > 0.0
    ? fmt::format("environment-block min eigenvalue {:.4f} eV; {:.0f} of {:.0f} sites ({:.4f}) with {:.0f} mode(s) at or below "
                  "the floor; {:.0f} sites indefinite (eigenvalue < 0){}", gmin / ev_scale, tot[2], nc_sites,
                  tot[2] / nc_sites, tot[3], tot[4],
                  tot[1] > 0.0 ? fmt::format("; {:.0f} molcharge-projected sites not censused", tot[1]) : std::string())
    : fmt::format("all {:.0f} sites molcharge-projected, eigenvalues not censused", tot[0]);
  utils::logmesg(lmp, "samqeq: NOTE etaloc cluster kernel = cbrt ({}) -- no positive-definiteness (Gram) guarantee for the "
                      "eta_loc environment block: eta_loc may be floor-set (pd_lam_min {:.3f} eV) on dense metal/graphite "
                      "clusters. First levels pass, step {}: {:.0f} sites; {}. A Gram kernel: `fix_modify {} etaloc kernel "
                      "gaussian [wscale]` (cluster only; param col 4 read as the Gaussian radius there), or a Gaussian or "
                      "Slater shield (`fix_modify {} shield gaussian|slater` + the matching pair_style; changes the solve)\n",
                 why == 1 ? "explicit `etaloc kernel cbrt`"
                          : "`etaloc kernel match`, the default, following the unshielded (cbrt) solve",
                 pd_lam_min / ev_scale, update->ntimestep, tot[0], eig, id, id);
}

/* true iff `etaloc envself solve` (the default) and at least one type is gself-folded, i.e. some environment row CAN
   carry D. Deck settings only, so rank-uniform: it gates the census collective below. False on every deck without gself.*/
bool FixQEqSam::etaloc_envself_any() const
{
  if (!etaloc_envself || !eta0 || !gself_flag) return false;
  for (int t = 1; t <= atom->ntypes; t++) if (etaloc_envself_on(t)) return true;
  return false;
}

/* the `etaloc envself solve` NOTE. Called on EVERY
   rank at the end of the first levels pass of a run, and only when etaloc_envself_any() (rank-uniform), so the reduction is
   collective-safe and a deck without gself, or under `envself gas`, runs none of this. es = per-thread {D-carrying environment
   rows, sites with at least one} of this pass. Rank 0 prints only when some site's environment actually held a gself atom,
   naming each gself type and D = eta[t] -- the array the charge solve itself puts on its diagonal (fix_qeq_sam.cpp init():
   eta[t] = eta0[t] + E_self) -- with its split. Default or explicit `solve` alike.*/
void FixQEqSam::etaloc_envself_note(const std::vector<long> &es)
{
  etaloc_esnote_done = 1;
  long loc[2] = {0L, 0L}, tot[2] = {0L, 0L};
  for (size_t k = 0; k + 1 < es.size(); k += 2) { loc[0] += es[k]; loc[1] += es[k + 1]; }
  MPI_Allreduce(loc, tot, 2, MPI_LONG, MPI_SUM, world);
  if (comm->me != 0 || tot[1] == 0) return;
  std::string line;
  for (int t = 1; t <= atom->ntypes; t++) {
    if (!etaloc_envself_on(t)) continue;
    line += fmt::format(" {}:{:.6f} (eta0 {:.6f} + E_self {:.6f})", t, eta[t] / ev_scale, eta0[t] / ev_scale,
                        (eta[t] - eta0[t]) / ev_scale);
  }
  utils::logmesg(lmp, "samqeq: NOTE etaloc envself solve: eta_loc ENVIRONMENT rows of gself type(s) carry the solve "
                      "diagonal D = eta0 + E_self (eV/e^2):{}; central rows and all other types keep eta0. First levels "
                      "pass, step {}: {} site(s), {} environment row(s) (`fix_modify {} etaloc envself gas` restores the "
                      "earlier gas-eta block)\n", line, update->ntimestep, tot[1], tot[0], id);
}

#include "domain.h"   // (here, not at the top: the error-site line numbers above stay unchanged)

/* called once per compute_local_levels pass, after the cache test (collective: every rank, every pass). Returns the
   component state when the whole-molecule rule is in effect (and refreshes it), else nullptr; prints the HOPS NOTE once per
   run when the hop-only rule is in effect on a deck with molecule ids.*/
const FixQEqSam::EtalocComp *FixQEqSam::etaloc_comp_prepare()
{
  if (atom->molecule == nullptr) return nullptr;
  if (etaloc_comp_mode()) { etaloc_build_components(); return etaloc_comp; }
  if (!etaloc_comp_noted && graph_hop_max > 0) {
    etaloc_comp_noted = 1;
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: NOTE etaloc exclude = HOPS ({}): hops 1..{} of the W-edge graph are dropped from every "
                          "site's eta_loc cluster, finite molecules included (the earlier rule). `fix_modify {} etaloc "
                          "exclude component` drops a site's whole finite molecule instead\n",
                     etaloc_exclude == 1 ? "requested" : "param header field 11 given explicitly", graph_hop_max, id);
  }
  return nullptr;
}

/* Default rule: a site i of a FINITE bonded molecule drops EVERY cluster member of the same copy of that molecule
   (label equal and lattice offset d equal: a periodic image of the molecule is another molecule and stays). The compaction
   is stable (the kept members keep their (r^2, tag) order), as the hop rule's. Sites of an EXTENDED network and molecule-id-0
   atoms never come here: they take the hop rule, unchanged. Thread-safe: reads the component state only.*/
int FixQEqSam::etaloc_comp_prune(const EtalocComp *ecp, int i, int *idx, double *idr2, int m) const
{
  const tagint li = ecp->lab[i]; const double *di = &ecp->d[3*(size_t) i]; const double tc2 = ecp->tolc2;
  int mm = 1;
  for (int a = 1; a < m; a++) {
    const int j = idx[a]; const double *dj = &ecp->d[3*(size_t) j];
    const double ex = dj[0]-di[0], ey = dj[1]-di[1], ez = dj[2]-di[2];
    if (ecp->lab[j] == li && ex*ex + ey*ey + ez*ez < tc2) continue;   // same molecule, same copy: dropped
    idx[mm] = idx[a]; idr2[mm] = idr2[a]; mm++;
  }
  return mm;
}

/* ----------------------------------------------------------------------
   bonded components for the whole-molecule eta_loc exclusion. COLLECTIVE: every rank enters
   (compute_local_levels is collective) and the rebuild decision is Allreduce'd, so no collective hangs on a rank-local
   flag.
   Edge set = the hop BFS's: same nonzero molecule id AND (topology: a 1-2 partner, nearest copy only | distance:
   kappa exp(-r^2/r_ov^2) > graph_wedge), over all atoms of the full list (group-agnostic: connectivity is the molecule's).
   Labels: min-tag flood, ghost-comm iterated (pack_flag 21). Each atom carries d = u - x, the lattice offset of its
   unwrapped coordinate u along the flood's spanning tree; a ghost receives u of its owner, so d(ghost) = d(owner) - shift.
   An edge whose two ends have different d closes a cycle with a nonzero lattice translation: the component WRAPS a
   periodic boundary = EXTENDED. A finite molecule straddling the box face has one consistent d per copy (no wrap).
   Rebuilt on every neighbor build (topology: the labels never change, d follows the remap) and, under DISTANCE edges,
   on every pass (the components follow the configuration: MD == rerun, no reneighbor-schedule dependence).
-------------------------------------------------------------------------*/
void FixQEqSam::etaloc_build_components()
{
  if (!etaloc_comp) etaloc_comp = new EtalocComp();
  EtalocComp &C = *etaloc_comp;
  int need = (!C.valid || C.ncalls != neighbor->ncalls || C.natoms != atom->natoms || etaloc_edges_eff == 0) ? 1 : 0;
  int need_any = need;
  MPI_Allreduce(&need, &need_any, 1, MPI_INT, MPI_MAX, world);
  if (!need_any) return;
  NeighList *L = list_full ? list_full : list;
  const int nlocal = atom->nlocal, nall = nlocal + atom->nghost;
  const size_t nsz = (size_t) MAX(atom->nmax, nall);
  if (C.lab.size() < nsz) { C.lab.resize(nsz); C.d.resize(3*nsz); C.ext.resize(nsz); }
  tagint *tag = atom->tag; tagint *mol = atom->molecule; double **x = atom->x;
  // nearest-copy tolerance: two copies of one atom differ by a lattice vector, |T| >= min periodic box length
  double lmin = 1.0e300;
  if (domain->xperiodic) lmin = MIN(lmin, domain->xprd);
  if (domain->yperiodic) lmin = MIN(lmin, domain->yprd);
  if (domain->zperiodic) lmin = MIN(lmin, domain->zprd);
  C.tolc2 = (lmin < 1.0e299) ? 0.25*lmin*lmin : 1.0e300;
  const double rov2 = r_ov*r_ov;
  // local edge list (i local, j local or ghost). MOLECULAR topology: the 1-2 partners straight from special at their
  // closest image (independent of the neighbor list, so `special_bonds coul 0`, which deletes bonded pairs from it,
  // cannot split a molecule). Template topology and distance edges: the full list (both directions appear in it).
  C.e0.clear(); C.e1.clear();
  std::vector<int> deg(nlocal, 0);
  if (mol && etaloc_edges_eff == 1 && atom->molecular == Atom::MOLECULAR && atom->nspecial) {
    for (int i = 0; i < nlocal; i++) {
      if (mol[i] == 0) continue;
      for (int s = 0; s < atom->nspecial[i][0]; s++) {
        int j = atom->map(atom->special[i][s]);
        if (j < 0) continue;                         // partner not present on this rank (beyond the ghost cutoff)
        j = domain->closest_image(i, j);
        if (j < 0 || mol[j] != mol[i] || etaloc_gself_noedge(i, j)) continue;     // same-molecule edges only, as the hop BFS; no gself-gself edge
        C.e0.push_back(i); C.e1.push_back(j); deg[i]++;
      }
    }
  } else if (L && mol) {
    int *ilist = L->ilist, *numneigh = L->numneigh, **firstneigh = L->firstneigh;
    for (int ii = 0; ii < L->inum; ii++) {
      const int i = ilist[ii]; if (i >= nlocal || mol[i] == 0) continue;
      const int *jl = firstneigh[i]; const int jn = numneigh[i];
      for (int jj = 0; jj < jn; jj++) {
        const int j = jl[jj] & NEIGHMASK;
        if (mol[j] != mol[i] || etaloc_gself_noedge(i, j)) continue;   // no gself-gself edge
        const double dx = x[j][0]-x[i][0], dy = x[j][1]-x[i][1], dz = x[j][2]-x[i][2];
        const double rsq = dx*dx + dy*dy + dz*dz;
        const bool edge = (etaloc_edges_eff == 1) ? (rsq < C.tolc2 && etaloc_edge12(i, j))   // template: nearest copy
                                                  : (kappa_bond*exp(-rsq/rov2) > graph_wedge);
        if (!edge) continue;
        C.e0.push_back(i); C.e1.push_back(j); deg[i]++;
      }
    }
  }
  for (int i = 0; i < nlocal; i++) { C.lab[i] = tag[i]; C.d[3*i] = C.d[3*i+1] = C.d[3*i+2] = 0.0; C.ext[i] = 0; }
  pack_flag = 21; comm->forward_comm(this, 5);
  const size_t ne = C.e0.size();
  int iters = 0;
  while (true) {
    int changed = 0, lc;
    do {                                             // local Gauss-Seidel sweeps to a local fixed point
      lc = 0;
      for (size_t k = 0; k < ne; k++) {
        const int i = C.e0[k], j = C.e1[k];
        int to = -1, from = -1;
        if (C.lab[j] < C.lab[i]) { to = i; from = j; }
        else if (C.lab[i] < C.lab[j] && j < nlocal) { to = j; from = i; }
        if (to < 0) continue;
        C.lab[to] = C.lab[from];
        C.d[3*to] = C.d[3*from]; C.d[3*to+1] = C.d[3*from+1]; C.d[3*to+2] = C.d[3*from+2];
        lc = 1; changed = 1;
      }
    } while (lc);
    int any = changed;
    MPI_Allreduce(&changed, &any, 1, MPI_INT, MPI_MAX, world);
    if (!any) break;
    pack_flag = 21; comm->forward_comm(this, 5);
    if (++iters > 1000000) error->all(FLERR, "samqeq: component flood did not converge");
  }
  // wrap test: an edge whose ends carry different lattice offsets closes a cycle with a net lattice translation
  std::vector<tagint> extl;
  for (size_t k = 0; k < ne; k++) {
    const int i = C.e0[k], j = C.e1[k];
    const double ex = C.d[3*j]-C.d[3*i], ey = C.d[3*j+1]-C.d[3*i+1], ez = C.d[3*j+2]-C.d[3*i+2];
    if (ex*ex + ey*ey + ez*ez > C.tolc2) extl.push_back(C.lab[i]);
  }
  std::sort(extl.begin(), extl.end()); extl.erase(std::unique(extl.begin(), extl.end()), extl.end());
  int nl = (int) extl.size(); const int np = comm->nprocs;
  std::vector<int> cnt(np, 0), dsp(np, 0);
  MPI_Allgather(&nl, 1, MPI_INT, cnt.data(), 1, MPI_INT, world);
  for (int p = 1; p < np; p++) dsp[p] = dsp[p-1] + cnt[p-1];
  const int ntot = dsp[np-1] + cnt[np-1];
  std::vector<tagint> extg((size_t) ntot + 1);
  MPI_Allgatherv(extl.data(), nl, MPI_LMP_TAGINT, extg.data(), cnt.data(), dsp.data(), MPI_LMP_TAGINT, world);
  extg.resize((size_t) ntot);
  std::sort(extg.begin(), extg.end()); extg.erase(std::unique(extg.begin(), extg.end()), extg.end());
  for (int i = 0; i < nlocal; i++) C.ext[i] = std::binary_search(extg.begin(), extg.end(), C.lab[i]) ? 1 : 0;
  pack_flag = 21; comm->forward_comm(this, 5);       // labels, offsets and the verdict to the ghosts
  C.ncalls = neighbor->ncalls; C.natoms = atom->natoms; C.valid = 1;
  if (!etaloc_comp_noted) {                          // census + one NOTE per run (log text read by parsers)
    etaloc_comp_noted = 1;
    long loc[6] = {0, 0, 0, 0, 0, 0}, glob[6];
    for (int i = 0; i < nlocal; i++) {
      if (!mol || mol[i] == 0) { loc[5]++; continue; }
      const bool root = (C.lab[i] == tag[i]);
      if (C.ext[i]) { loc[4]++; if (root) loc[3]++; }
      else if (deg[i] > 0) { loc[1]++; if (root) loc[0]++; }
      else loc[2]++;                                 // single-atom fragment (no edge: its own root)
    }
    MPI_Allreduce(loc, glob, 6, MPI_LONG, MPI_SUM, world);
    C.nfin = glob[0]; C.afin = glob[1]; C.nsing = glob[2]; C.next = glob[3]; C.aext = glob[4]; C.amol0 = glob[5];
    if (comm->me == 0)
      utils::logmesg(lmp, "samqeq: NOTE etaloc exclude = COMPONENT (default): {} finite molecule(s) ({} atoms) "
                          "drop their WHOLE molecule from each own site's eta_loc cluster; {} extended network(s) ({} atoms) "
                          "keep hops 1..{}; {} single-atom fragment(s), {} atom(s) with molecule id 0 (no edges). Edges = {}{}. "
                          "`fix_modify {} etaloc exclude hops` restores the earlier hop-only rule\n",
                     C.nfin, C.afin, C.next, C.aext, graph_hop_max, C.nsing, C.amol0,
                     etaloc_edges_eff == 1 ? "TOPOLOGY" : "DISTANCE",
                     etaloc_edges_eff == 1 ? "" : " (components re-derived every pass: a W-edge crossing graph_wedge can "
                                                  "split or join a molecule and toggle its whole-molecule drop set)", id);
  }
}

/* fix_modify ID etaloc exclude component|hops. component (the default) drops a site's whole FINITE
   bonded molecule from its eta_loc cluster and keeps hops 1..graph_hop_max for EXTENDED networks; hops = the earlier
   rule (hops 1..graph_hop_max for every site). Unset: component, unless param header field 11 is given (then hops).*/
int FixQEqSam::etaloc_parse_exclude(int narg, char **arg)
{
  if (narg < 3) error->all(FLERR, "fix_modify etaloc exclude: needs a mode (component|hops)");
  if (strcmp(arg[2], "component") == 0) etaloc_exclude = 0;
  else if (strcmp(arg[2], "hops") == 0) etaloc_exclude = 1;
  else error->all(FLERR, "fix_modify etaloc exclude: unknown mode {} (use component|hops)", arg[2]);
  etaloc_valid = 0; etaloc_gbuf_step = -1; etaloc_comp_noted = 0;   // announced at the first levels pass
  if (etaloc_comp) etaloc_comp->valid = 0;
  return 3;
}

int FixQEqSam::etaloc_comp_pack(int n, int *lst, double *buf)
{
  const EtalocComp &C = *etaloc_comp; double **x = atom->x; int m = 0;
  for (int k = 0; k < n; k++) {
    const int j = lst[k];
    buf[m++] = (double) C.lab[j];
    buf[m++] = x[j][0] + C.d[3*j]; buf[m++] = x[j][1] + C.d[3*j+1]; buf[m++] = x[j][2] + C.d[3*j+2];   // u (unshifted)
    buf[m++] = (double) C.ext[j];
  }
  return m;
}

void FixQEqSam::etaloc_comp_unpack(int n, int first, double *buf)
{
  EtalocComp &C = *etaloc_comp; double **x = atom->x; int m = 0;
  for (int i = first; i < first + n; i++) {
    C.lab[i] = (tagint) buf[m++];
    C.d[3*i] = buf[m++] - x[i][0]; C.d[3*i+1] = buf[m++] - x[i][1]; C.d[3*i+2] = buf[m++] - x[i][2];   // d(ghost) = u(owner) - x(ghost)
    C.ext[i] = (unsigned char) (buf[m++] + 0.5);
  }
}

/* Merge into the metal network, UNBONDED atoms only: fix_modify ID etaloc
   gselfedges off|on. off (the default) = no W-edge between two atoms of gself-folded types (`gself ... types`) when at least
   one of them has no declared bond, for distance and topology edges, in the hop BFS and the component flood;
   on = the earlier edge set, bitwise. Inert under global gself (no `types` list).*/
int FixQEqSam::etaloc_parse_gselfedges(int narg, char **arg)
{
  if (narg < 3) error->all(FLERR, "fix_modify etaloc gselfedges: needs on|off");
  if (strcmp(arg[2], "off") == 0) etaloc_gselfedges = 0;
  else if (strcmp(arg[2], "on") == 0) etaloc_gselfedges = 1;
  else error->all(FLERR, "fix_modify etaloc gselfedges: unknown mode {} (use on|off)", arg[2]);
  etaloc_valid = 0; etaloc_gbuf_step = -1; etaloc_gsnote_done = 0; etaloc_comp_noted = 0;   // re-announced at the first levels pass
  if (etaloc_comp) etaloc_comp->valid = 0;
  return 3;
}

/* Atom i (local or ghost) has NO declared bond. MOLECULAR: nb12[i] = min(nspecial[i][0], NB12), the 1-2 partner
   count the topology path reads (etaloc_build_b12, fix_qeq_sam.cpp; forward-communicated with pack_flag 17, and
   built whenever this rule is on: compute_local_levels' first statement block). TEMPLATE: the template's
   nspecial[molatom][0] (molindex/molatom are border-communicated). Any other system carries no bonds.*/
bool FixQEqSam::etaloc_unbonded(int i) const
{
  if (atom->molecular == Atom::TEMPLATE) {
    const int mi = atom->molindex[i];
    return mi < 0 || atom->molecules[mi]->nspecial[atom->molatom[i]][0] == 0;
  }
  if (atom->molecular == Atom::MOLECULAR) return !(nb12 && i < b12_nmax && nb12[i] > 0);
  return true;
}

/* the pair (ia, ib) is NOT a W-edge: both of gself-folded types AND at least one of them unbonded. A topology edge
   joins two declared partners, so under topology edges this is false by construction (the rule is vacuous there and the
   test is kept for one code path); it bites on distance edges: metal-site and metal-metal pairs, never a bonded sheet.*/
bool FixQEqSam::etaloc_gself_noedge(int ia, int ib) const
{
  if (!etaloc_gself_rule_on()) return false;
  const int ta = atom->type[ia], tb = atom->type[ib];
  if (ta >= gself_ntype || tb >= gself_ntype || !gself_type[ta] || !gself_type[tb]) return false;
  return etaloc_unbonded(ia) || etaloc_unbonded(ib);
}

/* One-shot per run, collective (compute_local_levels is). Counts the same-molecule pairs the rule removes that WOULD
   be W-edges under the earlier edge set (distance: kappa exp(-r^2/r_ov^2) > graph_wedge; template topology: a 1-2 partner;
   MOLECULAR topology: none, by construction) and prints a NOTE only when that count is nonzero, so decks the rule does not
   touch keep their log text. Pairs are counted once per (local i, neighbor j) with tag_i < tag_j (a periodic-image pair
   counts once per image).*/
void FixQEqSam::etaloc_gself_note()
{
  if (etaloc_gsnote_done) return;
  etaloc_gsnote_done = 1;
  tagint *mol = atom->molecule;
  if (!etaloc_gself_rule_on() || !mol) return;   // rank-uniform: no rank skips the collective alone
  const int nlocal = atom->nlocal; tagint *tag = atom->tag; double **x = atom->x;
  const double rov2 = r_ov*r_ov;
  long loc = 0, glob = 0;
  NeighList *L = list_full ? list_full : list;
  if (L && (etaloc_edges_eff == 0 || atom->molecular == Atom::TEMPLATE)) {
    int *ilist = L->ilist, *numneigh = L->numneigh, **firstneigh = L->firstneigh;
    for (int ii = 0; ii < L->inum; ii++) {
      const int i = ilist[ii]; if (i >= nlocal || mol[i] == 0) continue;
      const int *jl = firstneigh[i]; const int jn = numneigh[i];
      for (int jj = 0; jj < jn; jj++) {
        const int j = jl[jj] & NEIGHMASK;
        if (mol[j] != mol[i] || tag[j] <= tag[i] || !etaloc_gself_noedge(i, j)) continue;
        const double dx = x[j][0]-x[i][0], dy = x[j][1]-x[i][1], dz = x[j][2]-x[i][2];
        const bool edge = (etaloc_edges_eff == 1) ? etaloc_edge12(i, j)
                                                  : (kappa_bond*exp(-(dx*dx + dy*dy + dz*dz)/rov2) > graph_wedge);
        if (edge) loc++;
      }
    }
  }
  MPI_Allreduce(&loc, &glob, 1, MPI_LONG, MPI_SUM, world);
  if (glob > 0 && comm->me == 0)
    utils::logmesg(lmp, "samqeq: NOTE etaloc gselfedges off (default): {} same-molecule pair(s) of gself-folded "
                        "(conductor) types with an UNBONDED member are NOT W-edges ({} edges): a metal and its image sites "
                        "form no bonded component and stay in each other's eta_loc environment; bonded gself pairs keep "
                        "their edge. `fix_modify {} etaloc gselfedges on` restores the earlier edge set\n",
                   glob, etaloc_edges_eff == 1 ? "TOPOLOGY" : "DISTANCE", id);
}

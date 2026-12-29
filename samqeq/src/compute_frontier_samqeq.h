/* -*- c++ -*- ----------------------------------------------------------
   compute samqeq/frontier — per-FRAGMENT floating frontier levels
   (eps_HOMO / eps_LUMO / IP / EA) projected from the live samQEq charge solve.

   ★ DUAL ROUTE, deliberately. A fragment-size ladder established that the GLOBAL
   molecular hardness over-softens with fragment size (eta_mol 8.46 -> 3.00 eV over
   N = 2..16) while the LOCAL relaxed hardness is size-stable (7.16 -> 7.80). Which of the
   two actually tracks a reference IP is exactly the open question a reference-IP
   comparison has to answer, so this compute emits BOTH and lets the measurement decide, rather
   than hard-coding the route theory already predicts will fail for large fragments.

   ⚠ UNIT/SIGN CONVENTION: samQEq's `eta` is
   the FULL frontier gap, eta = IP - EA (Rappe Xo/Jo definition; E = chi q + 1/2 eta q^2).
   Hence eps_HOMO = -(chi + eta/2), eps_LUMO = -(chi - eta/2), gap = eta.
   Do NOT use a half-gap eta convention here: that symbol collision puts a factor of 2 into
   the level formulas. All output here is in eV.
-------------------------------------------------------------------------*/

#ifdef COMPUTE_CLASS
// clang-format off
ComputeStyle(samqeq/frontier,ComputeFrontierSamQEq);
// clang-format on
#else

#ifndef LMP_COMPUTE_FRONTIER_SAMQEQ_H
#define LMP_COMPUTE_FRONTIER_SAMQEQ_H

#include "compute.h"

namespace LAMMPS_NS {

class FixQEqSam;

class ComputeFrontierSamQEq : public Compute {
 public:
  ComputeFrontierSamQEq(class LAMMPS *, int, char **);
  ~ComputeFrontierSamQEq() override;
  void init() override;
  double compute_scalar() override;   // mean fragment IP (eV) on the PRIMARY route
  void compute_vector() override;     // system-level summary, 8 slots (see .cpp header)
  void compute_array() override;      // one row per fragment, 10 cols (see .cpp header)
  double memory_usage() override;

 private:
  char *fixid;                 // user-supplied fix ID ("fix" keyword); nullptr => find by style
  FixQEqSam *fqs;
  int primary_local;           // 1 = LOCAL route feeds the scalar (default), 0 = GLOBAL
  int verbose;                 // 1 = print a per-fragment table to the log on each invocation
  int maxatom_cap;             // refuse to gather more than this many group atoms (safety)
  int center_mu;               // 1 = mu-centred local route (`center mu`); 0 = legacy bare-chi

  // gathered group-atom table (every proc holds the full set: fragments span procs)
  //   9 doubles per atom: tag, mol, type, xu, yu, zu, chi_atom, eta_loc, q (tag first: rows are
  //   tag-sorted per fragment so output is reproducible across MPI decompositions)
  // (enum, not static const int: these are passed through macros/arithmetic in the .cpp and an
  //  in-class static const would be ODR-used without an out-of-line definition.)
  enum { NPACK = 11, NCOL = 13 };   // +mu,+spread packed; +mu_f,+spread_f columns (center mu)
  double *sendbuf, *recvbuf;
  int *rcounts, *displs;
  int nbuf_send, nbuf_recv;

  // per-fragment results (nfrag rows of NCOL)
  double *frag;
  double **arrayptr;           // row-pointer view of frag handed to LAMMPS as `array`
  int nfrag, nfrag_alloc;

  // small dense linear algebra on one fragment
  double *amat, *ainv;
  int nmat_alloc;

  void gather_group_atoms();
  void build_fragments();
  int  invert_sym(double *a, double *inv, int n);   // 0 = ok, 1 = singular
  int  constrained_pd(const double *a, int n);      // 1 = PD on the Sum-q=0 subspace, 0 = indefinite
  void grow_frag(int);
  void grow_mat(int);
};

}    // namespace LAMMPS_NS

#endif
#endif

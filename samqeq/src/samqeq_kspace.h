/* -*- c++ -*- ----------------------------------------------------------
   SamqeqKspace — tiny abstract interface for the per-atom reciprocal-space
   Coulomb potential that fix qeq/sam needs. Both pppm/samqeq (CPU) and
   pppm/samqeq/kk (device) implement it, so the fix can dynamic_cast to ONE
   type regardless of backend. (PPPMSamqeqKokkos derives from PPPMKokkos, NOT
   PPPMSamqeq, so they have no common concrete base beyond PPPM — this interface
   is the shared compute_vector contract.)
------------------------------------------------------------------------*/

#ifndef LMP_SAMQEQ_KSPACE_H
#define LMP_SAMQEQ_KSPACE_H

#include "atom.h"
#include "math_const.h"
#include <mpi.h>
#include <cmath>
namespace LAMMPS_NS {

/* the analytic Ewald IMAGE self-potential xi of a unit charge in the grid-periodic box Lx x Ly x Lz at
   split g, with k = 0 dropped exactly as the PPPM grid drops it:
       xi = sum_{k!=0} 4 pi/(V k^2) e^{-k^2/4g^2} - 2g/sqrt(pi) + sum_{n!=0} erfc(g n)/n (raw 1/length)
   Under EW3DC Lz is the vacuum-EXTENDED period (zprd * slab_volfactor), the period the grid actually has. The body is
   PPPMSamqeq::build_self_kernel()'s xi block moved here VERBATIM -- same loop bounds, same operation order --
   so that the per-atom route (K_ii - xi) and the fix's lone-charge probes share ONE definition. The host
   build must keep the 10 `recip_self peratom` goldens at exactly 0.000 after this move (no -march/FMA locally; on an
   FMA-contracting cluster build gate it at the suite tolerance instead). xi is a pure function of (L, g): every rank
   computes the same value, no communication. Cost: (2 m_x+1)(2 m_y+1)(2 m_z+1) terms with m = 12 g L/(2 pi) -- a 20x20x180
   extended slab at g 0.35 is ~2.3e5 terms, milliseconds; callers cache it per grid signature.*/
inline double samqeq_image_self_xi(double Lx, double Ly, double Lz, double a)
{
  const double V = Lx*Ly*Lz, kx = MathConst::MY_2PI/Lx, ky = MathConst::MY_2PI/Ly, kz = MathConst::MY_2PI/Lz;
  const double kmax = sqrt(4.0*a*a*36.0);           // e^{-k^2/4a^2} < 2e-16 beyond this
  const int mx = (int)(kmax/kx)+1, my = (int)(kmax/ky)+1, mz = (int)(kmax/kz)+1;
  double sk = 0.0;
  for (int i = -mx; i <= mx; i++)
    for (int j = -my; j <= my; j++)
      for (int k = -mz; k <= mz; k++) {
        if (i == 0 && j == 0 && k == 0) continue;
        const double k2 = (i*kx)*(i*kx) + (j*ky)*(j*ky) + (k*kz)*(k*kz);
        if (k2 > kmax*kmax) continue;
        sk += 4.0*MathConst::MY_PI/(V*k2) * exp(-k2/(4.0*a*a));
      }
  double sr = 0.0;                                  // real-space images: erfc(a n)/n, a few shells suffice
  const double rmax = 6.0/a;
  const int nx = (int)(rmax/Lx)+1, ny = (int)(rmax/Ly)+1, nz = (int)(rmax/Lz)+1;
  for (int i = -nx; i <= nx; i++)
    for (int j = -ny; j <= ny; j++)
      for (int k = -nz; k <= nz; k++) {
        if (i == 0 && j == 0 && k == 0) continue;
        const double n = sqrt((i*Lx)*(i*Lx) + (j*Ly)*(j*Ly) + (k*Lz)*(k*Lz));
        sr += erfc(a*n)/n;
      }
  return sk - 2.0*a/MathConst::MY_PIS + sr;
}

class SamqeqKspace {
 public:
  // accumulate the RAW reciprocal potential (no qqrd2e) of the source group's charges
  // at the sensor group's atoms into vec[0,nlocal). invert_source flips source membership.
  virtual void compute_vector(double *vec, int sensor_grpbit, int source_grpbit, bool invert_source) = 0;
  // For a caller that relocates atoms and re-runs exchange/borders MID-timestep. start_compute()'s
  // once-per-step lazy particle_map (and the within-a-dynamics-step refresh skip) both assume
  // positions/ownership are FIXED within a step -- violated exactly then: make_rho_in_brick would index
  // the PRE-exchange part2grid with POST-exchange atom indices (OOB segfault when unlucky, silently wrong
  // grid charges when not). Implementations must drop that cache so the NEXT compute_vector re-grows +
  // re-maps. Default no-op for backends without a cached map.
  virtual void invalidate_particle_map() {}
  // the EXACT per-atom PPPM grid self-coefficient c_i (raw, no
  // qqrd2e) = the reciprocal potential atom i's own unit charge produces at its own position through the grid:
  // c_i = (delvolinv/N_grid) sum_{g,g'} W_i(g) W_i(g') Kr(g-g'), Kr = backward FFT of greensfn. Fills
  // out[i] for local atoms in grpbit. Returns false when the backend cannot (Kokkos) -> caller must error.
  virtual bool compute_self_peratom(double * /*out*/, int /*grpbit*/) { return false; }
  virtual double self_image_term() const { return 0.0; }   // xi = psi_{k!=0}(0) - 2a/sqrt(pi) (+ real images), raw
  // Not called in this release (kept for a later version): the global minimum of the influence function greensfn over the k-mesh.
  // compute_vector's operator is W^T (F^H G F) W with the SAME assignment/interpolation stencil on both sides, so it is
  // symmetric PSD exactly when G >= 0 everywhere. COLLECTIVE (Allreduce). A backend that cannot answer (Kokkos: the
  // table lives on the device) returns -1 (unknown).
  virtual double greensfn_min() const { return -1.0; }
  // stock PPPM::init() sizes the mesh from the charges present at `run` start (error estimate ∝ Σq²),
  // so a run that starts at q≈0 keeps a coarse grid -- and the recip_self calibrated on it -- for its whole length
  // (seen in one double-layer cell: recip_self 1.37 % low, 35-41 mV). If the current mesh misses the kspace accuracy for the
  // CURRENT atom->q at the HELD g_ewald (the real-space pair cached it at init_style), re-size by the stock search at that
  // g_ewald and adopt the result if it is finer, via a full init().
  // Returns true iff the mesh changed; old/new dims in od/nd. No-op when the mesh is pinned (kspace_modify mesh).
  virtual bool resize_mesh_from_charges(int * /*od*/, int * /*nd*/) { return false; }
  // True iff resize_mesh_from_charges CAN fire (mesh not pinned by kspace_modify mesh); arms the quiet flag only then
  virtual bool mesh_resizable() const { return false; }
  // True iff g_ewald is fixed by `kspace_modify gewald` (else PPPM::init's adjust_gewald balanced
  // the real-space error at the run-start q2, which a re-size at the held g_ewald does not re-balance)
  virtual bool gewald_pinned() const { return true; }
  // The reciprocal part of the delta pass.
  // Spreads the LOCAL per-atom charge vector c (indexed by local atom, >= nlocal entries), solves, and adds
  // scale * F_recip(c) to atom->f (locals), where F_recip is the force of the reciprocal energy of c. Returns this rank's
  // PARTIAL of scale * E_recip(c) in *e and of scale * W_recip(c) in vir[6] (xx yy zz xy xz yz), both pre-Allreduce so the
  // caller folds them into Fix::compute_scalar (which reduces) and Fix::virial (which compute pressure reduces).
  // E_recip(c) = 1/2 qscale V sum_k G|rho_k|^2 - 1/2 qscale c_self sum c^2 - qscale pi/(2 g^2 V) (sum c)^2 [+ the EW3DC slab
  // term under slabflag 1], with c_self the OPERATOR self term pushed by set_operator_self (scalar only; per-atom -> false),
  // i.e. exactly 1/2 c. (J_recip c) with J_recip the matvec compute_vector + add_reciprocal apply. Must not touch the
  // class's energy / virial / eatom / qsum / qsqsum (save and restore) nor atom->q. Returns false when the backend cannot.
  virtual bool delta_force(const double * /*c*/, double /*scale*/, double * /*e*/, double * /*vir*/) { return false; }
  // the OPERATOR self term. fix qeq/sam's solve removes the grid self-coefficient c (calibrated scalar
  // recip_self, or per-atom c_i under `recip_self peratom`) from the reciprocal diagonal; stock PPPM's E_long removes the
  // analytic 2g/sqrt(pi). The fix pushes the c it just used (add_reciprocal, host and device); compute() then adds
  // qscale*sum_{i in grp} (g/sqrt(pi) - c_i/2) q_i^2 so pe is the energy the solve minimises (mu = dpe/dq). No push
  // (fixed-charge decks, no reciprocal in the solve) => 0 => stock energy. Position-independent => no force, no virial.
  // c_atom (if non-null) is indexed by LOCAL atom and valid for i < c_len; beyond that (nlocal grown mid-step) the scalar c
  // is used
  void set_operator_self(double c, const double *c_atom, int c_len, int grpbit) { op_self_c = c; op_self_atom = c_atom;
    op_self_len = c_atom ? c_len : 0; op_self_grpbit = grpbit; }
  void clear_operator_self() { op_self_grpbit = 0; op_self_atom = nullptr; op_self_len = 0; op_self_c = 0.0; }
 protected:
  double op_self_c = 0.0;
  const double *op_self_atom = nullptr;
  int op_self_len = 0;
  int op_self_grpbit = 0;
  int op_self_logged = 0;   // one log line per run (reset by the PPPM init)
  // returns the GLOBAL energy delta (collective: call on every rank); adds the per-atom share to eatom if non-null
  double operator_self_delta(Atom *atom, MPI_Comm world, double g_ewald, double qscale, double *eatom) const {
    if (!op_self_grpbit) return 0.0;
    const double *q = atom->q; const int *mask = atom->mask; const int nlocal = atom->nlocal;
    const double ga = g_ewald / MathConst::MY_PIS;
    double loc = 0.0;
    for (int i = 0; i < nlocal; i++) { if (!(mask[i] & op_self_grpbit)) continue;
      const double c = (op_self_atom && i < op_self_len) ? op_self_atom[i] : op_self_c;
      const double e = qscale * (ga - 0.5*c) * q[i]*q[i];
      loc += e; if (eatom) eatom[i] += e; }
    double tot = 0.0; MPI_Allreduce(&loc, &tot, 1, MPI_DOUBLE, MPI_SUM, world);
    return tot;
  }
 public:
  // process-unique serial of THIS kspace object, stamped at construction from a monotone counter. fix qeq/sam
  // records it at init() and route_guard() compares it: `kspace_style` re-issued between runs deletes the old object
  // and allocates the new one (Force::create_kspace), and operator new hands a same-style object the freed address back
  // (measured), so a pointer compare alone cannot see the change. Copies
  // (Kokkos functor copies of pppm/samqeq/kk) keep the serial: they are the same kspace, never force->kspace themselves.
  long samqeq_kspace_serial() const { return samqeq_kspace_serial_; }
 protected:
  SamqeqKspace() : samqeq_kspace_serial_(++samqeq_kspace_counter()) {}
  // protected + non-virtual: objects are only ever deleted through KSpace*, never through this
  // mix-in interface, so no virtual dtor is needed (and a virtual one would clash with PPPM's
  // noexcept(false) destructor exception spec).
  ~SamqeqKspace() = default;
 private:
  long samqeq_kspace_serial_;
  // in-class => inline with external linkage: ONE counter per process across translation units. Constructed only by the
  // input thread (kspace_style), so no atomic is needed; the plain long member keeps Kokkos by-value copies valid.
  static long &samqeq_kspace_counter() { static long n = 0; return n; }
};

}    // namespace LAMMPS_NS

#endif

/* ----------------------------------------------------------------------
   compute samqeq/frontier — per-fragment floating frontier levels from the samQEq solve.

   Usage:
     compute ID group-ID samqeq/frontier [fix <fixID>] [primary local|global]
                                         [verbose] [maxatom <N>] [center chi|mu]

   Output (all energies in eV, regardless of deck units):
     scalar = mean fragment IP over populated fragments, PRIMARY route
     vector[0] = number of fragments scored
     vector[1..2] = mean IP, mean EA (global route)
     vector[3] = mean gap (global route)
     vector[4..5] = mean IP, mean EA (local route)
     vector[6] = mean gap (local route)
     vector[7] = min fragment IP over the system, PRIMARY route
                     (= the least-stable species: what oxidizes first)
     array[f][0] = molecule id
     array[f][1] = atoms in fragment
     array[f][2] = chi_mol (global route)
     array[f][3] = eta_mol (global route; = FULL gap)
     array[f][4] = eps_HOMO (global route)
     array[f][5] = eps_LUMO (global route)
     array[f][6] = eps_HOMO (local route)
     array[f][7] = eps_LUMO (local route)
     array[f][8] = ATOM TAG (global id) of the site carrying eps_HOMO -- NOT a local index.
                     (fix: this was a gather-order index, which depends on the MPI decomposition
                     and is meaningless as chemistry. Rows within a fragment are now tag-sorted, so
                     both this column and the verbose table are reproducible across proc counts.)
     array[f][9] = net charge of the fragment
     array[f][11] = mu_f (eV) -- `center mu` only, else 0
     array[f][12] = spread_f (eV) -- `center mu` only: max_i|g_i - mu_f|, the equalization
                     witness. A converged solve equalizes g within a fragment; a LARGE spread means
                     the level was read off an unconverged / ridge-bounded / ASPC-lagged solve.
     array[f][10] = STATUS: 0 = ok; 1 = Hessian NOT positive definite on the charge-
                     conservation subspace (global-route level is a saddle of an ill-posed
                     energy model -- NOT a physical level, prefer the local route);
                     2 = singular (global route fell back to local). ALWAYS CHECK THIS.

   ROUTES
   ------
   GLOBAL: assemble the fragment's intramolecular
   hardness matrix eta^f (diagonal = BARE atomic eta, off-diagonal = the solver's OWN shielded
   Coulomb J_AB(r) via FixQEqSam::frontier_Jij), invert it, then
        S_f = 1^T (eta^f)^-1 1
        eta_mol = 1 / S_f
        chi_mol = [ 1^T (eta^f)^-1 chi^f ] / S_f
   This is the electronegativity-equalization (EEM/Sanderson) projection onto the uniform
   charge-addition direction -- the thermodynamic response to adding an electron to the whole
   fragment. Known to over-soften with fragment size (see the header note).

   ⚠ THE GLOBAL ROUTE IS NOT TRUSTWORTHY AT COVALENT BOND LENGTHS. When J_AB rivals
   the atomic eta (measured J/eta = 0.65-1.18 on small molecules with universal Rappe params)
   the EEM weights escape [0,1] and chi_mol leaves the atomic range entirely, AND 7 of 13 test
   molecules had a constrained-INDEFINITE Hessian. Against NIST vertical IEs the route scored
   r = 0.29 and ordered same-group pairs BACKWARDS (H2O/H2S, HF/HCl). Adding SQE/ACKS2 bond
   hardness repairs all of it (see column 10). Always check the
   status column before using a global-route level for anything.

   LOCAL (the size-stable route): use the solver's relaxed local hardness eta_loc,i (the Schur
   complement / inverse-diagonal already computed every step by compute_local_levels) with the
   per-atom chi_b(i). Scalarize over the fragment by which SITE ionizes first:
        eps_HOMO = max_i [ -(chi_i + eta_loc,i / 2) ] (least bound => oxidizes first)
        eps_LUMO = min_i [ -(chi_i - eta_loc,i / 2) ] (deepest acceptor => reduces first)
   That max/min pairing is the "min cross-gap" scalarization.

   PARALLEL: fragments span processors, so the group's atoms are Allgathered (7 doubles each)
   and every rank builds the small per-fragment matrices redundantly. Molecules are small, so
   the O(n^3) inverse is cheap; the `maxatom` cap guards against pointing this at a bulk cell.

   BYTE-IDENTICAL: read-only. Nothing here runs on a solve path.
-------------------------------------------------------------------------*/

#include "compute_frontier_samqeq.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "fix_qeq_sam.h"
#include "memory.h"
#include "modify.h"
#include "update.h"
#include "utils.h"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <map>
#include <vector>

using namespace LAMMPS_NS;

/* ----------------------------------------------------------------------*/

ComputeFrontierSamQEq::ComputeFrontierSamQEq(LAMMPS *lmp, int narg, char **arg) :
    Compute(lmp, narg, arg), fixid(nullptr), fqs(nullptr),
    sendbuf(nullptr), recvbuf(nullptr), rcounts(nullptr), displs(nullptr),
    frag(nullptr), arrayptr(nullptr), amat(nullptr), ainv(nullptr)
{
  primary_local = 1;        // the size-stable route is the sane default primary
  center_mu     = 0;        // default = legacy bare-chi centre (byte-identical output)
  verbose       = 0;
  maxatom_cap   = 20000;
  nbuf_send = nbuf_recv = 0;
  nfrag = nfrag_alloc = 0;
  nmat_alloc = 0;

  int iarg = 3;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "fix") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "compute samqeq/frontier: 'fix' needs a fix ID");
      delete[] fixid;
      fixid = utils::strdup(arg[iarg + 1]);
      iarg += 2;
    } else if (strcmp(arg[iarg], "primary") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "compute samqeq/frontier: 'primary' needs local|global");
      if (strcmp(arg[iarg + 1], "local") == 0) primary_local = 1;
      else if (strcmp(arg[iarg + 1], "global") == 0) primary_local = 0;
      else error->all(FLERR, "compute samqeq/frontier: unknown primary route {}", arg[iarg + 1]);
      iarg += 2;
    } else if (strcmp(arg[iarg], "center") == 0) {
      // ★ `center mu` replaces the bare per-type chi in the LOCAL route with the fragment
      // chemical potential mu_f, which carries the local electrostatic potential and is
      // site-independent. Without it a species has NO field response.
      if (iarg + 2 > narg) error->all(FLERR, "compute samqeq/frontier: 'center' needs chi|mu");
      if (strcmp(arg[iarg + 1], "mu") == 0) center_mu = 1;
      else if (strcmp(arg[iarg + 1], "chi") == 0) center_mu = 0;
      else error->all(FLERR, "compute samqeq/frontier: unknown center {} (use chi|mu)", arg[iarg + 1]);
      iarg += 2;
    } else if (strcmp(arg[iarg], "verbose") == 0) {
      verbose = 1;
      iarg += 1;
    } else if (strcmp(arg[iarg], "maxatom") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "compute samqeq/frontier: 'maxatom' needs a count");
      maxatom_cap = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else {
      error->all(FLERR, "compute samqeq/frontier: unknown keyword {}", arg[iarg]);
    }
  }

  if (!atom->molecule_flag)
    error->all(FLERR, "compute samqeq/frontier requires a molecular atom_style "
                      "(fragments are identified by molecule ID)");

  scalar_flag = 1;
  vector_flag = 1;
  size_vector = 8;
  array_flag  = 1;
  size_array_cols = NCOL;
  size_array_rows = 0;
  size_array_rows_variable = 1;     // one row per fragment; count varies with the cell
  extscalar = 0;
  extvector = 0;
  extarray  = 0;

  vector = new double[size_vector];
  for (int i = 0; i < size_vector; i++) vector[i] = 0.0;
}

/* ----------------------------------------------------------------------*/

ComputeFrontierSamQEq::~ComputeFrontierSamQEq()
{
  delete[] fixid;
  delete[] vector;
  memory->destroy(sendbuf);
  memory->destroy(recvbuf);
  memory->destroy(rcounts);
  memory->destroy(displs);
  memory->destroy(frag);
  delete[] arrayptr;
  memory->destroy(amat);
  memory->destroy(ainv);
}

/* ----------------------------------------------------------------------*/

void ComputeFrontierSamQEq::init()
{
  fqs = nullptr;
  if (fixid) {
    Fix *f = modify->get_fix_by_id(fixid);
    if (!f) error->all(FLERR, "compute samqeq/frontier: no fix with ID {}", fixid);
    fqs = dynamic_cast<FixQEqSam *>(f);
    if (!fqs) error->all(FLERR, "compute samqeq/frontier: fix {} is not a qeq/sam fix", fixid);
  } else {
    auto flist = modify->get_fix_by_style("qeq/sam");
    if (flist.size() < 1)
      error->all(FLERR, "compute samqeq/frontier requires a fix qeq/sam (none defined)");
    if (flist.size() > 1)
      error->all(FLERR, "compute samqeq/frontier: {} qeq/sam fixes defined -- disambiguate with "
                        "the 'fix <fixID>' keyword", flist.size());
    fqs = dynamic_cast<FixQEqSam *>(flist[0]);
    if (!fqs) error->all(FLERR, "compute samqeq/frontier: fix qeq/sam has an unexpected type");
  }
  if (center_mu && !fqs->frontier_mu_armed())
    error->all(FLERR, "compute samqeq/frontier center mu: the fix must arm the mu readout first -- add "
                      "`fix_modify <fixID> frontier mu on`");
}

/* ----------------------------------------------------------------------
   Allgather the group's atoms so every rank can build whole fragments.
-------------------------------------------------------------------------*/

void ComputeFrontierSamQEq::gather_group_atoms()
{
  double **x = atom->x;
  int *mask = atom->mask;
  int *type = atom->type;
  tagint *molecule = atom->molecule;
  imageint *image = atom->image;
  int nlocal = atom->nlocal;

  int nmine = 0;
  for (int i = 0; i < nlocal; i++)
    if (mask[i] & groupbit) nmine++;

  int need = nmine * NPACK;
  if (need > nbuf_send) {
    memory->destroy(sendbuf);
    memory->create(sendbuf, need > 0 ? need : 1, "frontier:sendbuf");
    nbuf_send = need;
  }

  int m = 0;
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    double u[3];
    domain->unmap(x[i], image[i], u);
    sendbuf[m++] = (double) atom->tag[i];
    sendbuf[m++] = (double) molecule[i];
    sendbuf[m++] = (double) type[i];
    sendbuf[m++] = u[0];
    sendbuf[m++] = u[1];
    sendbuf[m++] = u[2];
    sendbuf[m++] = fqs->frontier_chi_atom(i);
    sendbuf[m++] = fqs->frontier_eta_loc(i);
    sendbuf[m++] = atom->q[i];
    sendbuf[m++] = fqs->frontier_mu_atom(i);      // mu (0 unless armed + solved)
    sendbuf[m++] = fqs->frontier_mu_spread(i);
  }

  int nprocs = comm->nprocs;
  if (!rcounts) {
    memory->create(rcounts, nprocs, "frontier:rcounts");
    memory->create(displs, nprocs, "frontier:displs");
  }
  MPI_Allgather(&need, 1, MPI_INT, rcounts, 1, MPI_INT, world);
  int tot = 0;
  for (int p = 0; p < nprocs; p++) { displs[p] = tot; tot += rcounts[p]; }

  if (tot / NPACK > maxatom_cap)
    error->all(FLERR, "compute samqeq/frontier: {} atoms in the group exceeds the maxatom cap of "
                      "{}. This compute gathers the whole group on every rank and inverts a dense "
                      "matrix per fragment -- it is built for molecular/cluster cells. Raise the cap "
                      "with 'maxatom <N>' only if you mean it.", tot / NPACK, maxatom_cap);

  if (tot > nbuf_recv) {
    memory->destroy(recvbuf);
    memory->create(recvbuf, tot > 0 ? tot : 1, "frontier:recvbuf");
    nbuf_recv = tot;
  }
  MPI_Allgatherv(sendbuf, need, MPI_DOUBLE, recvbuf, rcounts, displs, MPI_DOUBLE, world);
  nbuf_recv = tot;
}

/* ----------------------------------------------------------------------
   Symmetric dense inverse by Gauss-Jordan with partial pivoting.
   Returns 1 if the matrix is numerically singular.
-------------------------------------------------------------------------*/

/* ----------------------------------------------------------------------
   ★ is the fragment Hessian POSITIVE DEFINITE on the
   CHARGE-CONSERVATION SUBSPACE (Sum q = 0)?

   Why this exists: a non-singular inverse is NOT enough. At covalent bond lengths the
   shielded off-diagonal J_AB can rival the atomic eta, and the fragment Hessian then goes
   INDEFINITE on the constrained subspace -- the QEq energy is unbounded below even with the
   fragment's charge fixed, so the "molecular level" is evaluated at a saddle of an ill-posed
   energy model, not a minimum. Measured on a small-molecule test set with universal Rappe params: 7 of 13
   small molecules are constrained-indefinite (PH3 -1.80 eV ... N2 -0.045 eV). Those fragments
   invert perfectly cleanly, so invert_sym's pivot test never fires and the compute would
   otherwise emit a physically meaningless global-route level with NO warning.

   This is a DIFFERENT pathology from the negative-EEM-weight one and they do not coincide:
   H2S is indefinite with every weight in [0,1]; H2O is constrained-PD yet has a weight of
   -0.32. Both must be detectable.

   Method: congruence onto a basis of the zero-sum subspace, b_k = e_k - e_{n-1}, giving
   M_ij = A_ij - A_i,n-1 - A_n-1,j + A_n-1,n-1, then an unpivoted Cholesky. Inertia is
   preserved under congruence, so a failed Cholesky == indefinite. O(n^3), same order as the
   inverse already being done. Returns 1 if constrained-PD, 0 if not.
-------------------------------------------------------------------------*/

int ComputeFrontierSamQEq::constrained_pd(const double *a, int n)
{
  if (n < 2) return 1;                       // a 1-atom fragment has no constrained subspace
  const int m = n - 1;
  std::vector<double> M((std::size_t) m * m);
  const double ann = a[(n - 1) * n + (n - 1)];
  for (int i = 0; i < m; i++)
    for (int j = 0; j < m; j++)
      M[(std::size_t) i * m + j] = a[i * n + j] - a[i * n + (n - 1)]
                                 - a[(n - 1) * n + j] + ann;

  // unpivoted Cholesky; any non-positive pivot => not positive definite
  for (int k = 0; k < m; k++) {
    double d = M[(std::size_t) k * m + k];
    for (int p = 0; p < k; p++) d -= M[(std::size_t) k * m + p] * M[(std::size_t) k * m + p];
    if (d <= 1.0e-12) return 0;
    d = sqrt(d);
    M[(std::size_t) k * m + k] = d;
    for (int i = k + 1; i < m; i++) {
      double s = M[(std::size_t) i * m + k];
      for (int p = 0; p < k; p++) s -= M[(std::size_t) i * m + p] * M[(std::size_t) k * m + p];
      M[(std::size_t) i * m + k] = s / d;
    }
  }
  return 1;
}

/* ----------------------------------------------------------------------*/

int ComputeFrontierSamQEq::invert_sym(double *a, double *inv, int n)
{
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) inv[i * n + j] = (i == j) ? 1.0 : 0.0;

  for (int col = 0; col < n; col++) {
    int piv = col;
    double best = fabs(a[col * n + col]);
    for (int r = col + 1; r < n; r++) {
      double v = fabs(a[r * n + col]);
      if (v > best) { best = v; piv = r; }
    }
    if (best < 1.0e-12) return 1;
    if (piv != col) {
      for (int c = 0; c < n; c++) {
        double t = a[col * n + c];  a[col * n + c] = a[piv * n + c];  a[piv * n + c] = t;
        t = inv[col * n + c];  inv[col * n + c] = inv[piv * n + c];  inv[piv * n + c] = t;
      }
    }
    double d = a[col * n + col];
    for (int c = 0; c < n; c++) { a[col * n + c] /= d; inv[col * n + c] /= d; }
    for (int r = 0; r < n; r++) {
      if (r == col) continue;
      double f = a[r * n + col];
      if (f == 0.0) continue;
      for (int c = 0; c < n; c++) {
        a[r * n + c]   -= f * a[col * n + c];
        inv[r * n + c] -= f * inv[col * n + c];
      }
    }
  }
  return 0;
}

/* ----------------------------------------------------------------------*/

void ComputeFrontierSamQEq::grow_frag(int n)
{
  if (n <= nfrag_alloc) return;
  memory->destroy(frag);
  memory->create(frag, n * NCOL, "frontier:frag");
  // NB: a bare array-of-pointers is NOT a memory->create shape (it rejects it with
  // "Cannot create/grow a vector/array of pointers") -- this is a plain row-pointer view
  // into frag, so allocate it with new.
  delete[] arrayptr;
  arrayptr = new double *[n];
  for (int i = 0; i < n; i++) arrayptr[i] = &frag[i * NCOL];
  nfrag_alloc = n;
}

void ComputeFrontierSamQEq::grow_mat(int n)
{
  if (n <= nmat_alloc) return;
  memory->destroy(amat);
  memory->destroy(ainv);
  memory->create(amat, n * n, "frontier:amat");
  memory->create(ainv, n * n, "frontier:ainv");
  nmat_alloc = n;
}

/* ----------------------------------------------------------------------
   Bucket the gathered atoms by molecule ID and project both routes.
-------------------------------------------------------------------------*/

void ComputeFrontierSamQEq::build_fragments()
{
  const int natom = nbuf_recv / NPACK;
  const double evs = fqs->frontier_ev_scale();     // native energy units per eV

  // bucket rows by molecule id (ordered, so fragment rows are reproducible across runs)
  std::map<tagint, std::vector<int>> buckets;
  for (int a = 0; a < natom; a++) {
    tagint mol = (tagint) recvbuf[a * NPACK + 1];
    buckets[mol].push_back(a);
  }

  nfrag = (int) buckets.size();
  grow_frag(nfrag > 0 ? nfrag : 1);

  int nmax = 0;
  for (auto &kv : buckets) nmax = MAX(nmax, (int) kv.second.size());
  grow_mat(nmax > 0 ? nmax : 1);

  int nsing = 0, nindef = 0;
  int f = 0;
  for (auto &kv : buckets) {
    const tagint mol = kv.first;
    std::vector<int> &rows = kv.second;
    const int n = (int) rows.size();
    // ★ sort by atom TAG. Without this the row order is the MPI gather order, so the
    // reported site depended on the domain decomposition -- meaningless as chemistry and not
    // reproducible across proc counts.
    std::sort(rows.begin(), rows.end(), [&](int a, int b) {
      return recvbuf[a * NPACK + 0] < recvbuf[b * NPACK + 0];
    });

    // ---------- LOCAL route: per-site levels, scalarized by which site ionizes first -------
    double homo_loc = -1.0e30, lumo_loc = 1.0e30;
    int homo_site = 0;
    double qfrag = 0.0, mu_f = 0.0, spread_f = 0.0;
    if (center_mu) {
      // ★ mu-CENTRED local route:
      //     eps_HOMO = -(mu_f + min_i eta_loc,i / 2), eps_LUMO = -(mu_f - min_i eta_loc,i / 2)
      // The centre is the fragment chemical potential (site-independent, and carrying the local
      // electrostatic potential); the WIDTH and the SITE come from the relaxed local hardness --
      // whichever site is cheapest to make a hole on with the environment responding. Site selection
      // is therefore by RELAXED HARDNESS, not by bare atomic chi. (Pairing mu with eta_mol was
      // considered and REJECTED: eta_mol is the object the small-molecule IP test falsified -- constrained-indefinite at bond
      // lengths and over-softening with size.)
      double eta_min = 1.0e30;
      for (int k = 0; k < n; k++) {
        const double *r = &recvbuf[rows[k] * NPACK];
        const double eta_i = r[7] / evs;
        if (eta_i < eta_min) { eta_min = eta_i; homo_site = (int) r[0]; }
        qfrag += r[8];
        mu_f = r[9] / evs;                             // uniform within the fragment by construction
        if (r[10] / evs > spread_f) spread_f = r[10] / evs;
      }
      homo_loc = -(mu_f + 0.5 * eta_min);
      lumo_loc = -(mu_f - 0.5 * eta_min);
    } else {
    for (int k = 0; k < n; k++) {
      const double *r = &recvbuf[rows[k] * NPACK];
      const double chi_i = r[6] / evs;                 // eV
      const double eta_i = r[7] / evs;                 // eV, FULL gap (relaxed local hardness)
      const double h = -(chi_i + 0.5 * eta_i);
      const double l = -(chi_i - 0.5 * eta_i);
      if (h > homo_loc) { homo_loc = h; homo_site = (int) r[0]; }   // r[0] = atom tag
      if (l < lumo_loc) lumo_loc = l;
      qfrag += r[8];                                    // fragment net charge (species accounting)
    }
    }

    // ---------- GLOBAL route: EEM projection onto the uniform charge-addition mode ---------
    // eta^f is the fragment's QEq ENERGY HESSIAN: for
    //     E = SUM_i chi_i q_i + 1/2 SUM_i eta_i q_i^2 + 1/2 SUM_{i!=j} J_ij q_i q_j
    // the Hessian is diagonal = BARE atomic eta_i, off-diagonal = J_ij.
    //
    // ⚠ It must NOT be eta_loc. eta_loc,i = 1/(eta^f)^-1_ii is *derived by inverting this very
    // matrix*, so seeding the diagonal with it and inverting again applies the intramolecular
    // relaxation TWICE. Measured cost of that bug on a bare O-H diatomic: eta_mol 8.218 vs the
    // correct 9.585 eV (-14.3%), i.e. 0.68 eV of spurious eps_HOMO shift -- growing with fragment
    // size, and biased in the same direction as the IP trend being measured.
    // (The environment-renormalized eta_loc is what the LOCAL route above uses; that is precisely
    //  the division of labour between the two routes.)
    for (int k = 0; k < n; k++) {
      const double *rk = &recvbuf[rows[k] * NPACK];
      for (int j = 0; j < n; j++) {
        if (j == k) {
          amat[k * n + k] = fqs->frontier_eta_type((int) rk[2]);   // bare atomic eta (native)
        } else {
          const double *rj = &recvbuf[rows[j] * NPACK];
          const double dx = rk[3] - rj[3];
          const double dy = rk[4] - rj[4];
          const double dz = rk[5] - rj[5];
          const double rr = sqrt(dx * dx + dy * dy + dz * dz);
          amat[k * n + j] = fqs->frontier_Jij((int) rk[2], (int) rj[2], rr);
        }
      }
    }

    // ★ definiteness must be tested BEFORE invert_sym, which destroys amat in place.
    const int pd_ok = constrained_pd(amat, n);
    if (!pd_ok) nindef++;

    double chi_mol = 0.0, eta_mol = 0.0, homo_g = 0.0, lumo_g = 0.0;
    int status = pd_ok ? 0 : 1;               // 0 = ok, 1 = constrained-indefinite, 2 = singular
    if (invert_sym(amat, ainv, n)) {
      status = 2;
      nsing++;
      // singular fragment: fall back to the local route so the row is still usable, and mark it
      chi_mol = 0.0; eta_mol = 0.0;
      homo_g = homo_loc; lumo_g = lumo_loc;
    } else {
      double S = 0.0, num = 0.0;
      for (int k = 0; k < n; k++)
        for (int j = 0; j < n; j++) {
          S += ainv[k * n + j];
          num += ainv[k * n + j] * recvbuf[rows[j] * NPACK + 6];   // (eta^-1)_kj * chi_j
        }
      if (fabs(S) < 1.0e-30) {
        nsing++; status = 2;
        homo_g = homo_loc; lumo_g = lumo_loc;
      } else {
        eta_mol = (1.0 / S) / evs;          // eV, FULL gap
        chi_mol = (num / S) / evs;          // eV
        homo_g = -(chi_mol + 0.5 * eta_mol);
        lumo_g = -(chi_mol - 0.5 * eta_mol);
      }
    }

    frag[f * NCOL + 0] = (double) mol;
    frag[f * NCOL + 1] = (double) n;
    frag[f * NCOL + 2] = chi_mol;
    frag[f * NCOL + 3] = eta_mol;
    frag[f * NCOL + 4] = homo_g;
    frag[f * NCOL + 5] = lumo_g;
    frag[f * NCOL + 6] = homo_loc;
    frag[f * NCOL + 7] = lumo_loc;
    frag[f * NCOL + 8] = (double) homo_site;
    frag[f * NCOL + 9] = qfrag;
    frag[f * NCOL + 10] = (double) status;
    frag[f * NCOL + 11] = mu_f;                        // mu_f (0 unless center mu)
    frag[f * NCOL + 12] = spread_f;
    f++;
  }

  if (nindef && comm->me == 0)
    error->warning(FLERR, "compute samqeq/frontier: {} fragment(s) have a Hessian that is NOT "
                          "positive definite on the charge-conservation subspace -- their "
                          "GLOBAL-route level sits at a saddle of an ill-posed energy model and is "
                          "not a physical molecular level (column 11 = 1). This is the strong-"
                          "intramolecular-coupling regime (J_AB ~ eta); prefer the LOCAL route, or "
                          "add SQE/ACKS2 bond hardness. The LOCAL route is unaffected.", nindef);
  if (nsing && comm->me == 0)
    error->warning(FLERR, "compute samqeq/frontier: {} fragment(s) had a singular hardness matrix; "
                          "their GLOBAL-route levels fell back to the local route", nsing);
}

/* ----------------------------------------------------------------------*/

void ComputeFrontierSamQEq::compute_array()
{
  invoked_array = update->ntimestep;

  if (!fqs->frontier_etaloc_ready())
    error->all(FLERR, "compute samqeq/frontier: eta_loc is not populated. Either (a) no charge solve "
                      "has run yet -- define the compute AFTER fix qeq/sam and do at least a `run 0`; "
                      "or (b) you are on the LONG-RANGE path (lr_ewald >= 1), where eta_loc is OPT-IN "
                      "and is NOT computed by default -- add `fix_modify <fixID> etaloc diagonal on`. "
                      "In case (b) running longer will NOT help. (eta_loc is computed unconditionally "
                      "only on the short-range path.) Note fix_modify xl does not support etaloc.");

  if (center_mu) fqs->frontier_mu_solve();     // collective; off the solve path; ~1 matvec
  gather_group_atoms();
  build_fragments();

  // hand LAMMPS a row-pointer view of the packed fragment table (per-instance, not function-static)
  size_array_rows = nfrag;
  array = nfrag > 0 ? arrayptr : nullptr;

  // ---- summary vector ----
  double sIPg = 0.0, sEAg = 0.0, sIPl = 0.0, sEAl = 0.0;
  double minIP = 1.0e30;
  for (int i = 0; i < nfrag; i++) {
    const double ipg = -frag[i * NCOL + 4], eag = -frag[i * NCOL + 5];
    const double ipl = -frag[i * NCOL + 6], eal = -frag[i * NCOL + 7];
    sIPg += ipg; sEAg += eag; sIPl += ipl; sEAl += eal;
    const double ip = primary_local ? ipl : ipg;
    if (ip < minIP) minIP = ip;
  }
  const double inv = nfrag > 0 ? 1.0 / (double) nfrag : 0.0;
  vector[0] = (double) nfrag;
  vector[1] = sIPg * inv;
  vector[2] = sEAg * inv;
  vector[3] = (sIPg - sEAg) * inv;
  vector[4] = sIPl * inv;
  vector[5] = sEAl * inv;
  vector[6] = (sIPl - sEAl) * inv;
  vector[7] = (nfrag > 0) ? minIP : 0.0;

  if (verbose && comm->me == 0) {
    std::string s = fmt::format("samqeq/frontier (eV) step {}  route=global|local  nfrag={}\n",
                                update->ntimestep, nfrag);
    s += "  mol    n    chi_mol   eta_mol   eHOMO_g   eLUMO_g   eHOMO_l   eLUMO_l   tagHOMO"
           + std::string(center_mu ? "       mu_f    spread_f\n" : "\n");
    for (int i = 0; i < nfrag; i++)
      s += fmt::format("{:>5}  {:>3}  {:9.4f} {:9.4f} {:9.4f} {:9.4f} {:9.4f} {:9.4f}  {:>6}",
                       (tagint) frag[i * NCOL + 0], (int) frag[i * NCOL + 1],
                       frag[i * NCOL + 2], frag[i * NCOL + 3], frag[i * NCOL + 4],
                       frag[i * NCOL + 5], frag[i * NCOL + 6], frag[i * NCOL + 7],
                       (tagint) frag[i * NCOL + 8])
           + (center_mu ? fmt::format(" {:11.6f} {:10.3e}\n", frag[i*NCOL+11], frag[i*NCOL+12])
                        : std::string("\n"));
    utils::logmesg(lmp, s);
  }
}

/* ----------------------------------------------------------------------*/

void ComputeFrontierSamQEq::compute_vector()
{
  if (invoked_array != update->ntimestep) compute_array();
  invoked_vector = update->ntimestep;
}

/* ----------------------------------------------------------------------*/

double ComputeFrontierSamQEq::compute_scalar()
{
  if (invoked_array != update->ntimestep) compute_array();
  invoked_scalar = update->ntimestep;
  scalar = primary_local ? vector[4] : vector[1];    // mean fragment IP, primary route
  return scalar;
}

/* ----------------------------------------------------------------------*/

double ComputeFrontierSamQEq::memory_usage()
{
  double b = 0.0;
  b += (double) (nbuf_send + nbuf_recv) * sizeof(double);
  b += (double) nfrag_alloc * NCOL * sizeof(double);
  b += 2.0 * (double) nmat_alloc * nmat_alloc * sizeof(double);
  return b;
}

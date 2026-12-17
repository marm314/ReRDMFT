#ifndef RERDMFT_C4_DHF_H
#define RERDMFT_C4_DHF_H

#include <complex>
#include <functional>
#include <vector>

#include "Input.h"
#include "Matrix.h"
#include "RkbCholesky.h"
#include "RkbTwoElectron.h"
#include "UkbFockMatrixDirect.h"
#include "UkbFockMatrixRi.h"

namespace rerdmft {

// GAUNT TRUE: the Gaunt two-electron Fock contribution F^G[P] (C4_DHF/RkbGaunt.h) as a callback, added to the Coulomb Fock matrix of
// every SCF iteration; empty = Dirac-Coulomb only. The SCF energy 1/2 Re Tr[P (h + F_C + F^G)] then includes the Gaunt energy,
// reported separately as DiracHartreeFockResult::gaunt_energy.
using GauntFockFn = std::function<Matrix<std::complex<double>>(const Matrix<std::complex<double>>&)>;

// One SCF cycle's diagnostics: the one-body (Fock_ortho) eigenvalues
// obtained by diagonalizing with X_full that iteration, plus the energy
// and convergence metrics evaluated for that same cycle.
struct ScfIteration {
  int iteration = 0;
  double energy = 0.0;
  double density_change = 0.0;  // max|P_new - P_current|; NaN on the first iteration
  double energy_change = 0.0;   // |energy - previous energy|; NaN on the first iteration
  std::vector<double> orbital_energies;  // Fock_ortho eigenvalues (ascending), this cycle
};

// Result of a converged (or not) 4-component Dirac-Hartree-Fock SCF run.
struct DiracHartreeFockResult {
  bool converged = false;
  int iterations = 0;
  double electronic_energy = 0.0;         // (1/2) Re Tr[P (H_RKB + F)] at convergence
  double nuclear_repulsion_energy = 0.0;  // sum_{A<B} Z_A Z_B / R_AB (constant, geometry only)
  double total_energy = 0.0;              // electronic_energy + nuclear_repulsion_energy
  std::vector<double> orbital_energies;   // final Fock_ortho eigenvalues, ascending
  Matrix<std::complex<double>> density_matrix;  // final (unmixed) density, RKB spinor AO basis
  Matrix<std::complex<double>> fock_matrix;     // final Fock matrix, RKB spinor AO basis
  Matrix<std::complex<double>> c_dhf;           // final C_DHF = X_full * U
  // Final Fock_ortho = X_full^dagger F X_full eigenvectors, in the SAME
  // orthonormalized RKB basis as H_RKB_ortho's -- so KramersSymmetry.h's
  // maxKramersPartnerDeviation applies to these directly, to check that
  // diagonalizing the (self-consistent) Fock matrix still yields genuine
  // Kramers pairs, not just degenerate-looking eigenvalues.
  Matrix<std::complex<double>> fock_ortho_eigenvectors;
  std::vector<ScfIteration> history;  // one entry per iteration, in order
  // Kramers-restricted SCF only: the largest matrix element removed from any iteration's density
  // by the time-reversal symmetrization (0 = the SCF stayed time-reversal symmetric on its own;
  // a LARGE value means the unrestricted iteration was drifting toward a Kramers-broken solution).
  double max_density_asymmetry = 0.0;
  // GAUNT TRUE only: 1/2 Re Tr[P F^G] of the final iteration (already contained in electronic_energy), 0 otherwise.
  double gaunt_energy = 0.0;
};

// Runs the 4-component Dirac-Hartree-Fock (DHF) self-consistent field
// procedure in the restricted-kinetic-balance (RKB) spinor AO basis,
// starting from `initial_density` (typically the core-Hamiltonian-guess
// density already built by RkbDensityMatrix.h in main.cpp). Each
// iteration:
//   1. Builds F = rkbFockMatrix(h_rkb, eri, P_current) (RkbFockMatrix.h).
//   2. Orthonormalizes and diagonalizes it: F_ortho = X_full^dagger F
//      X_full, eigenvectors U (LinearAlgebra.h's diagonalizeHermitian).
//   3. Builds C_DHF = X_full * U and the corresponding density P_new
//      (RkbDensityMatrix.h), occupying the lowest n_electrons
//      positive-energy spinors.
//   4. Evaluates the SCF energy with the density that actually built F:
//      E = (1/2) Re Tr[P_current (H_RKB + F)] -- the standard
//      self-consistent-pair HF energy expression.
//   5. Checks convergence: EITHER the density change |P_new - P_current|
//      or the energy change from the previous iteration falling below
//      its own tolerance is enough (OR, not AND) -- skipped on the first
//      iteration, which has no previous energy to compare against.
//   6. If not converged, linearly mixes the density fed into the next
//      iteration: P_current <- mixing*P_new + (1-mixing)*P_current
//      (`mixing`, e.g. Input::mixing(), is a damping aid for convergence
//      only -- it does not change what a converged result looks like,
//      only how the iterations get there).
//
// Stops after `max_iterations` regardless of convergence (converged is
// false in that case, but the last iteration's results are still
// returned). total_energy adds the constant nuclear_repulsion_energy.
//
// With `diis_size` >= 2 the linear mixing is replaced by Pulay's DIIS (Utils/DIIS.h): the Fock
// matrix built from P_current is extrapolated with the last `diis_size` (F P S - S P F, F) pairs
// -- `overlap` is the AO overlap of the same space (S_full) -- and THAT matrix is diagonalized
// (result.fock_matrix and the orbitals belong to it; the energy is still
// E = 1/2 Re Tr[P_current (H + F)] with the unextrapolated F); `mixing` is then unused.
// `diis_size` < 2 keeps the linear mixing.
// returned). total_energy adds the constant nuclear_repulsion_energy.
DiracHartreeFockResult runDiracHartreeFockScf(
    const Matrix<std::complex<double>>& h_rkb, const RkbTwoElectronTensor& eri,
    const Matrix<std::complex<double>>& x_full,
    const Matrix<std::complex<double>>& initial_density, int n_electrons,
    const std::vector<Atom>& geometry, double mixing, const Matrix<std::complex<double>>& overlap,
    int diis_size, int max_iterations = 100, double energy_tolerance = 1e-8,
    double density_tolerance = 1e-6, bool kramers_restricted = true, const GauntFockFn& gaunt_fock = GauntFockFn());

// The same SCF with the Fock matrices built from the RKB Cholesky vectors (C4_DHF/RkbCholesky.h): no packed
// RKB tensor is ever formed (CHOLESKY TRUE).
DiracHartreeFockResult runDiracHartreeFockScf(
    const Matrix<std::complex<double>>& h_rkb, const RkbCholesky& eri,
    const Matrix<std::complex<double>>& x_full,
    const Matrix<std::complex<double>>& initial_density, int n_electrons,
    const std::vector<Atom>& geometry, double mixing, const Matrix<std::complex<double>>& overlap,
    int diis_size, int max_iterations = 100, double energy_tolerance = 1e-8,
    double density_tolerance = 1e-6, bool kramers_restricted = true, const GauntFockFn& gaunt_fock = GauntFockFn());

// SCF_DIRECT_4C: the same SCF with the Fock matrices built fully integral-direct (UKB/
// UkbFockMatrixDirect.h's ukbFockTwoElectronDirect, via UkbDirectEriSource's own rkbFockMatrix
// overload) -- no two-electron representation (dense, packed, or Cholesky) is ever held at all.
DiracHartreeFockResult runDiracHartreeFockScf(
    const Matrix<std::complex<double>>& h_rkb, const UkbDirectEriSource& eri,
    const Matrix<std::complex<double>>& x_full,
    const Matrix<std::complex<double>>& initial_density, int n_electrons,
    const std::vector<Atom>& geometry, double mixing, const Matrix<std::complex<double>>& overlap,
    int diis_size, int max_iterations = 100, double energy_tolerance = 1e-8,
    double density_tolerance = 1e-6, bool kramers_restricted = true, const GauntFockFn& gaunt_fock = GauntFockFn());

// RI_4C: the same SCF with the Fock matrices built from a pre-built RI (resolution-of-identity)
// 3-center tensor (UKB/UkbFockMatrixRi.h's riFockTwoElectronDirect, via RiDirectEriSource's own
// rkbFockMatrix overload) -- no 4-index two-electron representation (dense, packed, or Cholesky)
// is ever formed; only the (small -- see project memory project-ri-pauto-kr-validation) 3-center
// tensor is held.
DiracHartreeFockResult runDiracHartreeFockScf(
    const Matrix<std::complex<double>>& h_rkb, const RiDirectEriSource& eri,
    const Matrix<std::complex<double>>& x_full,
    const Matrix<std::complex<double>>& initial_density, int n_electrons,
    const std::vector<Atom>& geometry, double mixing, const Matrix<std::complex<double>>& overlap,
    int diis_size, int max_iterations = 100, double energy_tolerance = 1e-8,
    double density_tolerance = 1e-6, bool kramers_restricted = true, const GauntFockFn& gaunt_fock = GauntFockFn());

}  // namespace rerdmft

#endif  // RERDMFT_C4_DHF_H

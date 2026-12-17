#include "C4_DHF.h"
#include "Progress.h"

#include <iomanip>
#include <cstddef>

#include "DIIS.h"
#include "KramersPairing.h"
#include "LinearAlgebra.h"
#include "NuclearRepulsion.h"
#include "RkbDensityMatrix.h"
#include "RkbFockMatrix.h"

namespace rerdmft {

namespace {

std::complex<double> traceOfProduct(const Matrix<std::complex<double>>& a,
                                     const Matrix<std::complex<double>>& b) {
  std::complex<double> trace(0.0, 0.0);
  for (std::size_t i = 0; i < a.rows(); ++i) {
    for (std::size_t j = 0; j < a.cols(); ++j) {
      trace += a(i, j) * b(j, i);
    }
  }
  return trace;
}

double maxAbsDifference(const Matrix<std::complex<double>>& a,
                         const Matrix<std::complex<double>>& b) {
  double max_diff = 0.0;
  for (std::size_t i = 0; i < a.rows(); ++i) {
    for (std::size_t j = 0; j < a.cols(); ++j) {
      max_diff = std::max(max_diff, std::abs(a(i, j) - b(i, j)));
    }
  }
  return max_diff;
}

}  // namespace

namespace {
// The SCF loop, generic over the source of the two-electron integrals: the packed RKB tensor or the RKB
// Cholesky vectors (anything with a matching rkbFockMatrix overload).
template <typename Eri>
DiracHartreeFockResult dhfScfImpl(
    const Matrix<std::complex<double>>& h_rkb, const Eri& eri,
    const Matrix<std::complex<double>>& x_full,
    const Matrix<std::complex<double>>& initial_density, int n_electrons,
    const std::vector<Atom>& geometry, double mixing, const Matrix<std::complex<double>>& overlap,
    int diis_size, int max_iterations, double energy_tolerance, double density_tolerance,
    bool kramers_restricted, const GauntFockFn& gaunt_fock) {
  DiracHartreeFockResult result;
  result.nuclear_repulsion_energy = nuclearRepulsionEnergy(geometry);

  // Kramers-restricted SCF: project every density onto its time-reversal-even part
  // (Utils/KramersPairing.h's kramersSymmetrizeRkbAo). The closed-shell orbital-optimization
  // machinery downstream assumes Kramers-paired spinors, but nothing in the plain SCF iteration
  // enforces that: at a geometry where the restricted solution is unstable (stretched LiH) any
  // tiny time-reversal asymmetry -- e.g. from Cholesky-decomposed integrals -- grows into a
  // lower-energy Kramers-BROKEN solution whose levels are not doublets (found on LiH at 5
  // Angstrom with CHOLESKY TRUE: E = -7.930 instead of the restricted -7.823 Ha, partner levels
  // split by 1.6e-2 Ha). On an already symmetric density this is a no-op.
  // An odd electron count fills half of a Kramers pair: that density is not time-reversal even by
  // construction, and projecting it would silently turn the open shell into an averaged ensemble.
  const bool restrict_active = kramers_restricted && n_electrons % 2 == 0;
  const auto restrictDensity = [&](const Matrix<std::complex<double>>& p) -> Matrix<std::complex<double>> {
    if (!restrict_active) return p;
    double removed = 0.0;
    Matrix<std::complex<double>> even = kramersSymmetrizeRkbAo(p, &removed);
    result.max_density_asymmetry = std::max(result.max_density_asymmetry, removed);
    return even;
  };

  Matrix<std::complex<double>> p_current = restrictDensity(initial_density);
  double previous_energy = 0.0;
  const bool use_diis = diis_size >= 2;
  Diis<std::complex<double>> diis(static_cast<std::size_t>(use_diis ? diis_size : 0));

  for (int iteration = 1; iteration <= max_iterations; ++iteration) {
    Matrix<std::complex<double>> fock = rkbFockMatrix(h_rkb, eri, p_current);
    if (gaunt_fock) {
      const Matrix<std::complex<double>> fock_gaunt = gaunt_fock(p_current);
      result.gaunt_energy = 0.5 * traceOfProduct(p_current, fock_gaunt).real();
      for (std::size_t i = 0; i < fock.rows(); ++i)
        for (std::size_t j = 0; j < fock.cols(); ++j) fock(i, j) += fock_gaunt(i, j);
    }
    // DIIS: extrapolate F (the first iteration has a single pair and returns F unchanged).
    const Matrix<std::complex<double>> fock_scf =
        use_diis ? diis.extrapolate(scfCommutatorError(fock, p_current, overlap), fock) : fock;
    const Matrix<std::complex<double>> fock_ortho = dagger(x_full) * (fock_scf * x_full);
    const HermitianEigenResult eig = diagonalizeHermitian(fock_ortho);
    const Matrix<std::complex<double>> c_dhf = x_full * eig.eigenvectors;
    const Matrix<std::complex<double>> p_new = restrictDensity(rkbDensityMatrix(c_dhf, n_electrons));

    // Self-consistent-pair energy: evaluated with the SAME density that
    // built this Fock matrix, not the (not yet computed) mixed one.
    const double energy = 0.5 * traceOfProduct(p_current, h_rkb + fock).real();
    const double density_change = maxAbsDifference(p_new, p_current);
    const double energy_change = std::abs(energy - previous_energy);

    ProgressLine() << "C4_DHF SCF iteration " << iteration << ": E(elec) = " << std::setprecision(10) << energy
                   << std::setprecision(3) << (iteration > 1 ? "  dE = " : "") << (iteration > 1 ? energy_change : 0.0)
                   << (iteration > 1 ? "  dP = " : "") << (iteration > 1 ? density_change : 0.0);
    result.iterations = iteration;
    result.electronic_energy = energy;
    result.orbital_energies = eig.eigenvalues;
    result.density_matrix = p_current;
    result.fock_matrix = fock_scf;
    result.c_dhf = c_dhf;
    result.fock_ortho_eigenvectors = eig.eigenvectors;

    ScfIteration record;
    record.iteration = iteration;
    record.energy = energy;
    record.density_change = iteration > 1 ? density_change : std::nan("");
    record.energy_change = iteration > 1 ? energy_change : std::nan("");
    record.orbital_energies = eig.eigenvalues;
    result.history.push_back(std::move(record));

    // Converged as soon as EITHER metric is satisfied (OR, not AND) --
    // see the header's note.
    const bool converged = iteration > 1 && (density_change < density_tolerance ||
                                              energy_change < energy_tolerance);
    previous_energy = energy;
    if (converged) {
      result.converged = true;
      break;
    }

    if (use_diis) {
      p_current = p_new;  // DIIS replaces the linear density mixing
      continue;
    }
    // Linear mixing: only affects the density fed into the NEXT
    // iteration's Fock build, not the energy/results just recorded above.
    Matrix<std::complex<double>> p_mixed(p_current.rows(), p_current.cols());
    for (std::size_t i = 0; i < p_mixed.rows(); ++i) {
      for (std::size_t j = 0; j < p_mixed.cols(); ++j) {
        p_mixed(i, j) = mixing * p_new(i, j) + (1.0 - mixing) * p_current(i, j);
      }
    }
    p_current = std::move(p_mixed);
  }

  result.total_energy = result.electronic_energy + result.nuclear_repulsion_energy;
  return result;
}
}  // namespace

DiracHartreeFockResult runDiracHartreeFockScf(
    const Matrix<std::complex<double>>& h_rkb, const RkbTwoElectronTensor& eri,
    const Matrix<std::complex<double>>& x_full,
    const Matrix<std::complex<double>>& initial_density, int n_electrons,
    const std::vector<Atom>& geometry, double mixing, const Matrix<std::complex<double>>& overlap,
    int diis_size, int max_iterations, double energy_tolerance, double density_tolerance,
    bool kramers_restricted, const GauntFockFn& gaunt_fock) {
  return dhfScfImpl(h_rkb, eri, x_full, initial_density, n_electrons, geometry, mixing, overlap, diis_size,
                    max_iterations, energy_tolerance, density_tolerance, kramers_restricted, gaunt_fock);
}

DiracHartreeFockResult runDiracHartreeFockScf(
    const Matrix<std::complex<double>>& h_rkb, const RkbCholesky& eri,
    const Matrix<std::complex<double>>& x_full,
    const Matrix<std::complex<double>>& initial_density, int n_electrons,
    const std::vector<Atom>& geometry, double mixing, const Matrix<std::complex<double>>& overlap,
    int diis_size, int max_iterations, double energy_tolerance, double density_tolerance,
    bool kramers_restricted, const GauntFockFn& gaunt_fock) {
  return dhfScfImpl(h_rkb, eri, x_full, initial_density, n_electrons, geometry, mixing, overlap, diis_size,
                    max_iterations, energy_tolerance, density_tolerance, kramers_restricted, gaunt_fock);
}

DiracHartreeFockResult runDiracHartreeFockScf(
    const Matrix<std::complex<double>>& h_rkb, const UkbDirectEriSource& eri,
    const Matrix<std::complex<double>>& x_full,
    const Matrix<std::complex<double>>& initial_density, int n_electrons,
    const std::vector<Atom>& geometry, double mixing, const Matrix<std::complex<double>>& overlap,
    int diis_size, int max_iterations, double energy_tolerance, double density_tolerance,
    bool kramers_restricted, const GauntFockFn& gaunt_fock) {
  return dhfScfImpl(h_rkb, eri, x_full, initial_density, n_electrons, geometry, mixing, overlap, diis_size,
                    max_iterations, energy_tolerance, density_tolerance, kramers_restricted, gaunt_fock);
}

DiracHartreeFockResult runDiracHartreeFockScf(
    const Matrix<std::complex<double>>& h_rkb, const RiDirectEriSource& eri,
    const Matrix<std::complex<double>>& x_full,
    const Matrix<std::complex<double>>& initial_density, int n_electrons,
    const std::vector<Atom>& geometry, double mixing, const Matrix<std::complex<double>>& overlap,
    int diis_size, int max_iterations, double energy_tolerance, double density_tolerance,
    bool kramers_restricted, const GauntFockFn& gaunt_fock) {
  return dhfScfImpl(h_rkb, eri, x_full, initial_density, n_electrons, geometry, mixing, overlap, diis_size,
                    max_iterations, energy_tolerance, density_tolerance, kramers_restricted, gaunt_fock);
}

}  // namespace rerdmft

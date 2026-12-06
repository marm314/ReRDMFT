#ifndef RERDMFT_CC_Z_UCCSD_H
#define RERDMFT_CC_Z_UCCSD_H

#include <cstddef>
#include <ostream>
#include <string>
#include <vector>

#include "Matrix.h"
#include "Uccsd.h"

namespace rerdmft {

// Orbital-relaxed one-particle density of the (complex spin-orbital) CCSD on a HF reference: the Z-vector (Handy-Schaefer) equation,
// doc/relaxed_vs_unrelaxed_densities.tex. With E(x) the CCSD energy of the HF orbitals of h + x V,
//
//   dE/dx = sum_pq V_pq gamma_pq (unrelaxed Lambda density) + orbital response,
//
// and the orbital response is a second one-particle density gamma^z built from the solution of ONE linear equation (the CPHF
// operator T acting on the occupied-virtual rotations kappa_ai, which is Hermitian with respect to Re sum conj(u) v):
//
//   T z = -s,   T(kappa)_ai = (F_vv kappa - kappa F_oo)_ai + sum_bj [ <aj||ib> kappa_bj + <ab||ij> conj(kappa_bj) ],
//   s_ai = 2 conj(w_ai),   w_xy = GF_xy - conj(GF_yx)   (the orbital gradient of the CC Lagrangian),
//   GF_xy = sum_p h_px gamma_py + 1/2 sum_pqs Gamma_pqys <pq||xs>   (generalized Fock matrix),
//
//   gamma^z_ai = 1/2 conj(z_ai),  gamma^z_ia = 1/2 z_ai.
//
// With frozen core the energy is not invariant under core-active occupied rotations; they are fixed by the canonical-HF condition
// F_ci = 0 (kappa_ci = -[V_ci + B(kappa)_ci] / (eps_c - eps_i)) and add a second block gamma^z_ci / gamma^z_ic and a coupling term
// to the right-hand side. Rotations occupied-occupied (active) and virtual-virtual leave the CCSD energy invariant (w = 0 for them;
// checked with RERDMFT_CC_RDM_DEBUG=1); the 4-component no-pair truncation (negative-energy spinors dropped) is NOT relaxed.
//
// Everything below lives in the "file" index space of the density-matrix files (CcOrbitalSpaces::file_index): n spinors, class
// cls[p] = 0 virtual, 1 active occupied, 2 frozen occupied, glob[p] = index of the spinor in h_mo / the integral source.

// Accumulates the two-body part of the generalized Fock matrix from the stored 2-RDM elements Gamma_PQRS (P<Q, R<S) while the
// 2-RDM is being generated (it needs the integral slab <P q|r s> of the current first index).
//   GF2_xy = sum_{P<Q} sum_{R<S} Gamma_PQRS [ delta_yR <PQ||xS> - delta_yS <PQ||xR> ]
// Only the pairs (x,y) the Z-vector needs (occupied-virtual in both orders, frozen-active occupied) are accumulated unless
// `all_pairs` (diagnostics: orbital gradient of the invariant rotations).
class CcGeneralizedFock {
 public:
  CcGeneralizedFock(const std::vector<int>& cls, bool all_pairs);

  std::vector<CcScalar> makeLocal() const { return std::vector<CcScalar>(n_ * n_, CcScalar{}); }
  // slab[(q*n + r)*n + s] = <P q | r s> over the n file-order spinors.
  void add(std::vector<CcScalar>& local, std::size_t P, std::size_t Q, std::size_t R, std::size_t S, CcScalar gamma,
           const CcScalar* slab) const;
  void merge(const std::vector<CcScalar>& local);
  const std::vector<CcScalar>& matrix() const { return g_; }
  bool allPairs() const { return all_pairs_; }

 private:
  std::size_t n_;
  bool all_pairs_;
  std::vector<std::vector<std::size_t>> xlist_;  // for every y: the x with GF_xy needed
  std::vector<CcScalar> g_;
};

struct CcRelaxedSettings {
  int max_iterations = 200;
  double convergence = 1e-10;       // norm of the CG residual
  double max_memory_gb = 4.0;       // the Z-vector kernels <aj||ib>, <ab||ij> (o_all v)^2 each are held in memory
};

struct CcRelaxedResult {
  bool done = false;            // false: skipped (see `message`)
  bool converged = false;
  int iterations = 0;
  double residual = 0.0;
  double z_norm = 0.0;          // sqrt(sum |z_ai|^2)
  double max_w_ov = 0.0;        // largest |w_ai| (orbital gradient of the Lagrangian; 0 would mean no relaxation needed)
  double max_w_core_active = 0.0;
  double max_w_invariant = -1.0;  // largest |w| over the active occupied-occupied and virtual-virtual pairs (diagnostic, -1 = not computed)
  double max_asymmetry = 0.0;     // debug: adjointness / self-adjointness defects of T and B
  std::string message;
  Matrix<CcScalar> gamma;       // relaxed 1-RDM <a_p^+ a_q>, n x n (file order)
};

// gamma(p,q) = <a_p^+ a_q> unrelaxed (Hermitian part). gf2 = CcGeneralizedFock::matrix() after the whole 2-RDM was visited.
CcRelaxedResult computeRelaxedOneRdm(const Matrix<CcScalar>& h_mo, const CcIntegrals& ints, const std::vector<std::size_t>& glob,
                                     const std::vector<int>& cls, const Matrix<CcScalar>& gamma,
                                     const std::vector<CcScalar>& gf2, bool gf2_all_pairs, const CcRelaxedSettings& settings,
                                     std::ostream& log);

}  // namespace rerdmft

#endif  // RERDMFT_CC_Z_UCCSD_H

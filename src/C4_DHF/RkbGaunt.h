#ifndef RERDMFT_C4_DHF_RKBGAUNT_H
#define RERDMFT_C4_DHF_RKBGAUNT_H

#include <complex>
#include <cstddef>

#include "Matrix.h"
#include "MolecularBasis.h"
#include "SymmetricEri.h"

namespace rerdmft {

// The Gaunt interaction  g_G(1,2) = -(alpha_1 . alpha_2)/r12,  alpha_k = [[0,sigma_k],[sigma_k,0]] (dimensionless: the c's of
// the current-current coupling cancel; c enters only through the Small-component normalization of the RKB coefficients),
// in the RKB spinor basis, in this project's physics notation <AB|CD> = (AC|BD). With the pair currents
//   rho^k_AC(r) = psi_A^dagger(r) alpha_k psi_C(r)            (Hermitian: conj rho^k_AC = rho^k_CA)
// the Gaunt integral is
//   <AB|CD>_G = - sum_k int int rho^k_AC(1) rho^k_BD(2) / r12 ,
// which has the SAME symmetry class as the complex Coulomb tensor (<AB|CD> = <BA|DC>, <AB|CD> = conj <CD|AB>), so it is held in the
// same SymmetricEri store and the total two-electron integral is simply <AB|CD>_C + <AB|CD>_G.
//
// Working in the UKB spinor basis u = (f, x) with f in {Large-alpha, Large-beta, Small-alpha, Small-beta} and x the real
// spatial AO, a pair current only couples a Large function to a Small one (alpha_k is block off-diagonal), with the spin factor
// sigma^k_{s s'}; Pauli completeness sum_k sigma^k_{s1 s3} sigma^k_{s2 s4} = 2 d_{s1 s4} d_{s2 s3} - d_{s1 s3} d_{s2 s4} then gives
//   <u1 u2|u3 u4>_G = -(2 d_{s1 s4} d_{s2 s3} - d_{s1 s3} d_{s2 s4}) T(x1 x3 | x2 x4),  type(u1) != type(u3), type(u2) != type(u4),
// with T the real (Large,Small|Large,Small) AO tensor of ElectronRepulsion.h's twoElectronIntegralsLargeSmall. Embedding into the
// RKB basis through `v_total` (UKB rows [Large-alpha(nl), Large-beta(nl), Small-alpha(ns), Small-beta(ns)] x RKB columns --
// the same matrix the SCF_DIRECT_4C/RI sources use, so the spherical reduction, the RKB-Small coefficients and any LOWGEN drop are
// all inherited) the per-k pair coefficients are
//   Omega^k_AC(mu,a) = sum_sigma [ conj(Vl_sigma(mu,A)) Sk_sigma(a,C) + conj(Sk_sigma(a,A)) Vl_sigma(mu,C) ],
//   Sk_sigma(a,C) = sum_s sigma^k_{sigma s} Vs_s(a,C),
// and <AB|CD>_G = - sum_k sum_{PQ} Omega^k_AC(P) T(P,Q) Omega^k_BD(Q), P = (mu,a).
//
// This builder is the exact DENSE reference (no Cholesky, no RI): it forms Omega (n_rkb^2 x n_l n_s) and the n_rkb^2 x n_rkb^2
// result, so it is meant for small systems and for validating the Cholesky/RI Gaunt paths against.
SymmetricEri<std::complex<double>> rkbGauntTwoElectronIntegrals(const Matrix<double>& t_ls,
                                                                 const Matrix<std::complex<double>>& v_total,
                                                                 std::size_t n_large_cart, std::size_t n_small);

// The Gaunt contribution to the Fock matrix for a general Hermitian RKB density P (project convention: J(A,C) = sum P(D,B) <AB|CD>,
// K(A,C) = sum P(D,B) <AB|DC>):  F^G(A,C) = sum_{B,D} P(D,B) (<AB|CD>_G - <AB|DC>_G). The Hartree-like term is the interaction of the
// current density of P with itself and vanishes for a time-reversal-even P, but it is computed in general (never assumed zero).
// E_G = 1/2 Re Tr[P F^G].
Matrix<std::complex<double>> rkbGauntFockMatrix(const SymmetricEri<std::complex<double>>& eri_gaunt,
                                                 const Matrix<std::complex<double>>& density);


// Real factors of the Gaunt pair matrix T = sum_L X_L X_L^T together with the UKB -> RKB embedding they are used with. Built once per
// geometry (Cholesky: buildGauntFactors; RI: the rows of RiDirectEriSource::eri3_LS play the role of x_fac).
struct GauntFactors {
  Matrix<double> x_fac;                        // n_fac x (nl*ns), row L = X_L(mu*ns + a)
  Matrix<std::complex<double>> v_total;        // UKB [La, Lb, Sa, Sb] rows x RKB columns
  std::size_t nl = 0, ns = 0;
  bool valid() const { return x_fac.rows() > 0; }
};
// Rank compression of real Gaunt factors: T = X^T X is unchanged on the retained space when X is replaced by X' = Q_r^T X, Q_r the
// eigenvectors of the Gram matrix X X^T with eigenvalue > rel_tol * lambda_max (an orthogonal row rotation, so the dropped part of T has
// norm sqrt(sum of the dropped eigenvalues)). Every consumer (SCF Fock, RI-MO rows: 3 channels per factor) shrinks with the row count.
// Returns the new number of rows.
std::size_t compressGauntFactors(Matrix<double>& x_fac, double rel_tol);
// Pivoted (incomplete) Cholesky of the Gaunt pair matrix T(mu a|nu b) = (chi_mu s_a | chi_nu s_b), evaluated ON DEMAND (diagonal
// first, then one row per accepted pivot: (rank+1)*nl*ns two-electron quadruplets, never the (nl*ns)^2 matrix). Stops when the largest
// remaining diagonal falls below `threshold`.
GauntFactors buildGauntFactors(const std::vector<BasisFunction>& large_basis, const std::vector<BasisFunction>& small_basis,
                               const Matrix<std::complex<double>>& v_total, double threshold);

// ---- Factorized Gaunt (Cholesky / RI): T(mu a|nu b) = sum_L X_L(mu,a) X_L(nu,b) with real factors (rows of `x_fac`, shape
// n_fac x (nl*ns), entry (L, mu*ns+a)). Then
//   <AB|CD>_G = - sum_{k,L} W^k_L(A,C) W^k_L(B,D),   W^k_L(A,C) = sum_{mu,a} Omega^k_AC(mu,a) X_L(mu,a)  (Hermitian in A<->C),
// i.e. 3 n_fac "current channels" that enter the two-electron integral with a MINUS sign (the Coulomb vectors enter with plus).
// Rows k*n_fac + L, row layout A*n + C, in the MO basis whose UKB coefficients are `c_ukb` ([La, Lb, Sa, Sb] rows x n columns):
// W = M + M^dagger, M = Vl^dagger (X_L Sk). `first`/`count` select a chunk of L (all channels k) so a caller can bound memory;
// the returned rows are (k, L - first) ordered k*count + (L - first).
Matrix<std::complex<double>> rkbGauntPairVectors(const Matrix<double>& x_fac, const Matrix<std::complex<double>>& c_ukb,
                                                  std::size_t n_large_cart, std::size_t n_small, std::size_t first,
                                                  std::size_t count);
// Gaunt Fock matrix F^G = -sum_{k,L} [ W Tr(W P) - W P W ] straight from the real factors, in the RKB basis (c_ukb = v_total),
// never storing more than a chunk of W (same convention as rkbGauntFockMatrix; agrees with it to the factorization accuracy).
Matrix<std::complex<double>> rkbGauntFockFromFactors(const Matrix<double>& x_fac, const Matrix<std::complex<double>>& v_total,
                                                      std::size_t n_large_cart, std::size_t n_small,
                                                      const Matrix<std::complex<double>>& density);


// ---- Integral-direct Gaunt (SCF_DIRECT_4C): the Gaunt two-electron Fock matrix in the UKB basis [La, Lb, Sa, Sb] straight from the
// closed form (G1) with T evaluated on the fly (twoElectronQuadruplet), never stored:
//   F_u(u1,u3) = sum_{u2,u4} P_u(u4,u2) ( <u1u2|u3u4>_G - <u1u2|u4u3>_G ).
// `density_ukb` = V P V^dagger for the RKB density P (the same embedding ukbFockTwoElectronDirect takes); the RKB Fock is V^dagger F_u V.
Matrix<std::complex<double>> ukbGauntFockDirect(const std::vector<BasisFunction>& large_basis,
                                                 const std::vector<BasisFunction>& small_basis,
                                                 const Matrix<std::complex<double>>& density_ukb);
// F^G in the RKB basis, direct: V^dagger ukbGauntFockDirect(V P V^dagger) V.
Matrix<std::complex<double>> rkbGauntFockDirect(const std::vector<BasisFunction>& large_basis,
                                                 const std::vector<BasisFunction>& small_basis,
                                                 const Matrix<std::complex<double>>& v_total,
                                                 const Matrix<std::complex<double>>& density_rkb);


// ---- Integral-direct Gaunt GenFock primitives (FUNCTIONAL_DIRECT_4C): for an ARBITRARY list of UKB densities D (n_ukb x n_ukb, not
// necessarily Hermitian) the three contractions of the Gaunt integral W(u1,u2,u3,u4) = <u1u2|u3u4>_G the GenFock terms reduce to:
//   J [D](u1,u3) = sum_{u2,u4} W(u1,u2,u3,u4) D(u4,u2)      (Hartree-like)
//   K2[D](u1,u3) = sum_{u2,u4} W(u1,u2,u4,u3) D(u4,u2)      (exchange-like: the Fock exchange form)
//   K1[D](u1,u2) = sum_{u3,u4} W(u1,u2,u3,u4) D(u3,u4)      (pair-transfer: the l1/l2 terms)
// For the Coulomb integrals of real AOs K1 == K2 numerically; the current-current Gaunt term breaks that, hence the third output.
// The T integrals are evaluated once (row batches) and contracted with every density; results are ADDED into j / k2 / k1.
void ukbGauntGenFockAdd(const std::vector<BasisFunction>& large_basis, const std::vector<BasisFunction>& small_basis,
                        const std::vector<Matrix<std::complex<double>>>& densities,
                        std::vector<Matrix<std::complex<double>>>& j, std::vector<Matrix<std::complex<double>>>& k2,
                        std::vector<Matrix<std::complex<double>>>& k1);

}  // namespace rerdmft

#endif  // RERDMFT_C4_DHF_RKBGAUNT_H

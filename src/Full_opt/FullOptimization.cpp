#include "FullOptimization.h"
#include "CasModel.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <type_traits>

#include "ADAM.h"
#include "DetHash.h"
#include "OutputFormat.h"
#include "CholeskyEri.h"
#include "HartreeExchangeGradient.h"
#include "HartreeExchangeHessian.h"
#include "HartreeExchangeSigmaHessianVectorRi.h"
#include "JkOnlyFock.h"
#include "JkOnlyHessian.h"
#include "JkOnlySigmaHessianVectorRi.h"
#include "KramersPairing.h"
#include "KramersRestriction.h"
#include "LBFGS.h"
#include "LinearAlgebra.h"
#include "OccupationEnergy.h"
#include "OrbitalGradient.h"
#include "PccdFock.h"
#include "PccdHessian.h"
#include "PhysicalConstants.h"
#include "PnofFock.h"
#include "Progress.h"
#include "PnofHessian.h"
#include "SQP.h"
#include "SpinorRotation.h"
#include "SymmetricTransform.h"
#include "RiJkOnlyFock.h"
#include "RiMoEri.h"
#include "RiPccdFock.h"
#include "RiPnofFock.h"
#include "NonRelSpinRiMoEri.h"
#include "UkbJkOnlyFock.h"
#include "UkbJkOnlyFockFast.h"
#include "UkbPnofFock.h"
#include "UkbPccdFock.h"

namespace rerdmft {

namespace {

constexpr double kOccupationEpsilon = 1e-6;

inline double conjugate(double x) { return x; }
inline std::complex<double> conjugate(const std::complex<double>& x) { return std::conj(x); }

using Pair = std::pair<std::size_t, std::size_t>;

// `n_negative` (default 0): excludes every pair touching an index < n_negative -- C4_DHF's
// negative-energy (Dirac sea) branch, which orbital rotations must never mix into an occupied
// positive-energy orbital (Talman 1986's min-max characterization of relativistic SCF; Saue,
// ChemPhysChem 12, 3077 (2011)) to stay within the no-pair approximation. Checking q < n_negative
// alone suffices since q < p always, so q is the smaller of the two indices.
std::vector<Pair> lowerPairs(std::size_t n, std::size_t n_negative = 0) {
  std::vector<Pair> pairs;
  pairs.reserve(n * (n - 1) / 2);
  for (std::size_t p = 1; p < n; ++p) {
    for (std::size_t q = 0; q < p; ++q) {
      if (q < n_negative) continue;
      pairs.emplace_back(p, q);
    }
  }
  return pairs;
}

// Drops every pair touching an index < n_negative from an arbitrary (e.g. adamPairIndices')
// pair list, preserving order -- same exclusion as lowerPairs' own n_negative, for a caller
// that cannot build its list with lowerPairs directly (RotationProblem, below).
std::vector<Pair> excludeNegative(std::vector<Pair> pairs, std::size_t n_negative) {
  if (n_negative == 0) return pairs;
  std::vector<Pair> out;
  out.reserve(pairs.size());
  for (const auto& pr : pairs) {
    if (pr.first < n_negative || pr.second < n_negative) continue;
    out.push_back(pr);
  }
  return out;
}

}  // namespace

// =====================================================================
// exact integral rotation
// =====================================================================

namespace {

// h' = U^dagger h U.
template <typename T>
Matrix<T> oneElectronRotated(const Matrix<T>& h, const Matrix<T>& u) {
  const std::size_t n = h.rows();
  if (h.cols() != n || u.rows() != n || u.cols() != n) {
    throw std::runtime_error("oneElectronRotated: inconsistent input dimensions");
  }
  Matrix<T> uh(n, n, T{});
  for (std::size_t a = 0; a < n; ++a) {
    for (std::size_t b = 0; b < n; ++b) {
      const T hab = h(a, b);
      for (std::size_t q = 0; q < n; ++q) uh(a, q) += hab * u(b, q);
    }
  }
  Matrix<T> out(n, n, T{});
  for (std::size_t a = 0; a < n; ++a) {
    for (std::size_t p = 0; p < n; ++p) {
      const T uap = conjugate(u(a, p));
      for (std::size_t q = 0; q < n; ++q) out(p, q) += uap * uh(a, q);
    }
  }
  return out;
}

// eri: transform the LAST index of an (n^3 x n) view with W, then cyclically
// permute (a,b,c,s) -> (s,a,b,c) so the next leg is last; legs d, c, b, a
// carry U, U, conj(U), conj(U) (physics notation <ab|cd>: the BRA legs, the
// first two indices, are conjugated -- the pattern rotateIntegrals'
// Cholesky path actually implements: V' = U^dagger V conj(U) per vector,
// eri' = sum_L V'(a,b) conj(V'(c,d))) and after four cycles the order is
// (p,q,r,s).
template <typename T>
Tensor4<T> twoElectronRotated(const Tensor4<T>& eri, const Matrix<T>& u) {
  const std::size_t n = u.rows();
  if (u.cols() != n || eri.dim0() != n || eri.dim1() != n || eri.dim2() != n || eri.dim3() != n) {
    throw std::runtime_error("twoElectronRotated: inconsistent input dimensions");
  }
  Matrix<T> uc(n, n, T{});
  for (std::size_t i = 0; i < n; ++i) for (std::size_t j = 0; j < n; ++j) uc(i, j) = conjugate(u(i, j));
  const std::size_t n3 = n * n * n;
  std::vector<T> cur(eri.data(), eri.data() + n3 * n);
  std::vector<T> tmp(n3 * n);
  const Matrix<T>* legs[4] = {&u, &u, &uc, &uc};
  for (int leg = 0; leg < 4; ++leg) {
    const Matrix<T>& w = *legs[leg];
#pragma omp parallel for
    for (std::size_t x = 0; x < n3; ++x) {
      T* row = &tmp[x * n];
      for (std::size_t s = 0; s < n; ++s) row[s] = T{};
      for (std::size_t d = 0; d < n; ++d) {
        const T c = cur[x * n + d];
        for (std::size_t s = 0; s < n; ++s) row[s] += c * w(d, s);
      }
    }
#pragma omp parallel for
    for (std::size_t s = 0; s < n; ++s) {
      for (std::size_t x = 0; x < n3; ++x) cur[s * n3 + x] = tmp[x * n + s];
    }
  }
  Tensor4<T> out(n, n, n, n);
  std::copy(cur.begin(), cur.end(), out.data());
  return out;
}

// The two-electron part of a rotation for either ERI representation: a dense tensor is
// transformed leg by leg (O(n^5)), Cholesky vectors are transformed one by one (O(Nchol n^3)).
template <typename T>
Tensor4<T> rotateEri(const Tensor4<T>& eri, const Matrix<T>& u) { return twoElectronRotated(eri, u); }
template <typename T>
CholeskyEri<T> rotateEri(const CholeskyEri<T>& eri, const Matrix<T>& u) { return eri.rotated(u); }
// Unique-element store: transformed by slabs straight into a new store (no dense n^4 array).
template <typename T>
SymmetricEri<T> rotateEri(const SymmetricEri<T>& eri, const Matrix<T>& u) {
  return transformToSymmetric<T>(eri, eri.dim0(), u);
}
// USE_RI's own FULL_OPTIMIZATION occupation-optimizer extension (PNOF/JK_only/pCCD, all three
// methods): the RI-MO tensor rotates itself in place (B'_P = U^dagger B_P U), never touching an
// AO-level integral again -- see RiMoEri::rotated/RiNonRelSpinMoEri::rotated's own comments.
inline RiMoEri rotateEri(const RiMoEri& eri, const Matrix<std::complex<double>>& u) { return eri.rotated(u); }
inline RiNonRelSpinMoEri rotateEri(const RiNonRelSpinMoEri& eri, const Matrix<double>& u) { return eri.rotated(u); }

// GAUNT TRUE: the Dirac-Coulomb part of the CURRENT integrals `eri` (same basis), or nullopt when there is none to split off (no Gaunt,
// NON_REL/X2C, a saddle run whose integrals were pre-rotated by the start rotation). Dense: FullOptSettings::coulomb_eri rotated by
// `total_rotation`; Cholesky / RI: the container's own trailing Gaunt vectors/rows dropped (a unitary rotation acts per vector/row).
template <typename E, typename R>
std::optional<E> coulombOnlyEri(const E&, const FullOptSettings&, const Matrix<R>&) { return std::nullopt; }
template <typename T, typename R>
std::optional<CholeskyEri<T>> coulombOnlyEri(const CholeskyEri<T>& eri, const FullOptSettings&, const Matrix<R>&) {
  if (eri.nNegative() == 0) return std::nullopt;
  return eri.coulombPart();
}
template <typename R>
std::optional<RiMoEri> coulombOnlyEri(const RiMoEri& eri, const FullOptSettings&, const Matrix<R>&) {
  if (eri.nGauntRows() == 0) return std::nullopt;
  return eri.coulombPart();
}
template <typename T, typename R>
std::optional<SymmetricEri<T>> coulombOnlyEri(const SymmetricEri<T>&, const FullOptSettings& s, const Matrix<R>& u) {
  if constexpr (std::is_same_v<T, std::complex<double>> && std::is_same_v<R, T>) {
    using Ptr = std::shared_ptr<const SymmetricEri<std::complex<double>>>;
    if (const Ptr* p = std::any_cast<Ptr>(&s.coulomb_eri); p && *p) return rotateEri(**p, u);
  }
  return std::nullopt;
}

// denseOf(RiMoEri)/denseOf(RiNonRelSpinMoEri): see RiMoEri.h/NonRelSpinRiMoEri.h's own definition
// (needed in both this file and main.cpp, hence living in the header, not here).

// USE_RI's RI-MO Eri types: makeJkOnlyModel/makePnofModel/makePccdModel skip building the
// orbital-rotation-Hessian closures (hessian_vector/hessian_diagonal/hessian_matrix/
// hessian_vector_dense/hessian_diagonal_dense, and PNOF's DEBUG-only symmetric_shortcut_energy)
// for these -- NEO and the dense-Hessian/DEBUG/HESSIAN_MEAN_FIELD diagnostics are already
// mutually exclusive with USE_RI (Input.cpp's own checks; `ukb_direct_fock` being set, which is
// ALWAYS true whenever Eri is one of these, already independently disallows NEO), so those
// closures would never be called -- skipping their ASSIGNMENT (not just their invocation) avoids
// needing Hessian_opt's own orbital-rotation-Hessian functions (jkOnlyHessian*Impl/
// pnofHessian*Impl/pccdHessian*Impl) to support these Eri types at all, since a lambda's body is
// compiled as soon as its enclosing function template is instantiated, regardless of whether the
// resulting std::function is ever invoked.
template <typename E> constexpr bool kIsRiMoEri = std::is_same_v<E, RiMoEri> || std::is_same_v<E, RiNonRelSpinMoEri>;

// Cholesky vectors (as opposed to a dense tensor / unique-element store, which hold the integrals themselves).
template <typename E> constexpr bool kIsCholesky = false;
template <typename T> constexpr bool kIsCholesky<CholeskyEri<T>> = true;
template <typename T> std::string eriKind(const CholeskyEri<T>& e) {
  return "Cholesky-vector (" + std::to_string(e.nVectors()) + " vectors, O(Nchol n^3))";
}
template <typename E> std::string eriKind(const E&) { return "unique-element"; }

// The dense tensor: a reference for a dense ERI, a freshly assembled O(n^4) tensor for Cholesky
// vectors (used only by start-up/final checks).

}  // namespace

template <typename T>
RotatedIntegrals<T> rotateIntegralsExact(const Matrix<T>& h, const Tensor4<T>& eri,
                                         const Matrix<T>& u) {
  const std::size_t n = h.rows();
  if (h.cols() != n || u.rows() != n || u.cols() != n || eri.dim0() != n || eri.dim1() != n ||
      eri.dim2() != n || eri.dim3() != n) {
    throw std::runtime_error("rotateIntegralsExact: inconsistent input dimensions");
  }
  RotatedIntegrals<T> out;
  out.h = oneElectronRotated(h, u);
  out.eri = twoElectronRotated(eri, u);
  return out;
}

template RotatedIntegrals<double> rotateIntegralsExact(const Matrix<double>&, const Tensor4<double>&,
                                                       const Matrix<double>&);
template RotatedIntegrals<std::complex<double>> rotateIntegralsExact(
    const Matrix<std::complex<double>>&, const Tensor4<std::complex<double>>&,
    const Matrix<std::complex<double>>&);

namespace {

// Shared body of RdmftModel::hessian_vector/hessian_vector_dense (JK_only and PNOF, below):
// factored into a free function template, parameterized on the ERI type SEPARATELY from the
// model's own `Eri`, so the SAME logic can be instantiated once for the model's native
// representation (Tensor4 or CholeskyEri) and once more, always, for `Tensor4<T>` -- the second
// instantiation is what NeoOrbitalProblem's dense-tensor CACHE (see its own comment) calls for a
// Cholesky-vector model, avoiding CholeskyEri::operator()'s O(Nchol)-per-element cost on every one
// of the many Hessian-vector products a single Newton step's Davidson solve needs.
// Diagonal of the matrix jkOnlyHessianVectorImpl applies (NEO's Davidson preconditioner): real T
// -> jkOnlyHessianElement(p,q,p,q) (symmetrization 0.5(e_ij+e_ji) is the element itself at I = J);
// complex T -> the joint [t;y] diagonal, size 2*n_pairs.
template <typename T, typename EriT>
std::vector<double> jkOnlyHessianDiagonalImpl(JkFunctional functional, std::size_t f_l,
                                              const std::vector<Pair>& pair_indices,
                                              const Matrix<T>& h, const EriT& eri,
                                              const std::vector<double>& occ) {
  const auto hc = jkHartreeCoupling(functional, occ, f_l);
  const auto xc = jkExchangeCoupling(functional, occ, f_l);
  if constexpr (std::is_same_v<T, double>) {
    const std::size_t n_pairs = pair_indices.size();
    std::vector<double> d(n_pairs, 0.0);
#pragma omp parallel for
    for (std::size_t i = 0; i < n_pairs; ++i) {
      const auto& [p, q] = pair_indices[i];
      d[i] = jkOnlyHessianElement(h, eri, occ, hc, xc, p, q, p, q);
    }
    return d;
  } else {
    return jkOnlyJointHessianDiagonal(h, eri, occ, hc, xc, pair_indices);
  }
}

template <typename T, typename EriT>
std::vector<double> jkOnlyHessianVectorImpl(JkFunctional functional, std::size_t f_l,
                                            const std::vector<Pair>& pair_indices,
                                            const Matrix<T>& h, const EriT& eri,
                                            const std::vector<double>& occ,
                                            const std::vector<double>& v) {
  const auto hc = jkHartreeCoupling(functional, occ, f_l);
  const auto xc = jkExchangeCoupling(functional, occ, f_l);
  if constexpr (std::is_same_v<T, double>) {
    const std::size_t n_pairs = pair_indices.size();
    if (v.size() != n_pairs) throw std::runtime_error("JK_only hessian_vector: v has the wrong size");
    std::vector<double> w(n_pairs, 0.0);
    // jkOnlyHessianElement(pq,rs) is the SEQUENTIAL derivative (d/dkappa_pq of pair rs's
    // gradient), asymmetric off orbital stationarity, exactly like the complex-T joint
    // functions below -- symmetrize the same way main.cpp's symmetrizeReal(jkOnlyHessianMatrix
    // (...)) does before using it as a genuine (Newton-usable) Hessian.
#pragma omp parallel for
    for (std::size_t i = 0; i < n_pairs; ++i) {
      const auto& [p, q] = pair_indices[i];
      double acc = 0.0;
      for (std::size_t j = 0; j < n_pairs; ++j) {
        const auto& [r, s] = pair_indices[j];
        const double e_ij = jkOnlyHessianElement(h, eri, occ, hc, xc, p, q, r, s);
        const double e_ji = jkOnlyHessianElement(h, eri, occ, hc, xc, r, s, p, q);
        acc += 0.5 * (e_ij + e_ji) * v[j];
      }
      w[i] = acc;
    }
    return w;
  } else {
    return jkOnlyJointHessianVector(h, eri, occ, hc, xc, pair_indices, v);
  }
}

// Diagonal of the matrix pnofHessianVectorImpl applies -- see jkOnlyHessianDiagonalImpl. `full`/
// `pair_of` are the caller's cached 2-RDM matrices (same cache the Hessian-vector product uses).
template <typename T, typename EriT>
std::vector<double> pnofHessianDiagonalImpl(PnofFunctional functional,
                                            const std::vector<PnofGeminal>& geminals,
                                            const PnofFullTwoRdm& full,
                                            const std::vector<std::size_t>& pair_of, bool relativistic,
                                            const std::vector<Pair>& pair_indices, const Matrix<T>& h,
                                            const EriT& eri, const std::vector<double>& occ) {
  const auto fock = pnofFockMatrix(functional, h, eri, geminals, occ, relativistic);
  if constexpr (std::is_same_v<T, double>) {
    const std::size_t n_pairs = pair_indices.size();
    std::vector<double> d(n_pairs, 0.0);
#pragma omp parallel for
    for (std::size_t i = 0; i < n_pairs; ++i) {
      const auto& [p, q] = pair_indices[i];
      d[i] = hartreeExchangeHessianElement(h, eri, occ, full.two_rdm_h, full.two_rdm_x, fock, p, q, p, q,
                                           pair_of, full.two_rdm_l1, full.two_rdm_l2);
    }
    return d;
  } else {
    return hartreeExchangeJointHessianDiagonal(h, eri, occ, full.two_rdm_h, full.two_rdm_x, fock, pair_indices,
                                               pair_of, full.two_rdm_l1, full.two_rdm_l2);
  }
}

template <typename T, typename EriT>
std::vector<double> pnofHessianVectorImpl(PnofFunctional functional,
                                          const std::vector<PnofGeminal>& geminals,
                                          const PnofFullTwoRdm& full,
                                          const std::vector<std::size_t>& pair_of,
                                          bool relativistic, const std::vector<Pair>& pair_indices,
                                          const Matrix<T>& h, const EriT& eri,
                                          const std::vector<double>& occ,
                                          const std::vector<double>& v) {
  const auto fock = pnofFockMatrix(functional, h, eri, geminals, occ, relativistic);
  if constexpr (std::is_same_v<T, double>) {
    const std::size_t n_pairs = pair_indices.size();
    if (v.size() != n_pairs) throw std::runtime_error("PNOF hessian_vector: v has the wrong size");
    std::vector<double> w(n_pairs, 0.0);
    // Same symmetrization as the JK_only branch above (see its comment): pnofHessianElement
    // is the sequential derivative, asymmetric off stationarity.
#pragma omp parallel for
    for (std::size_t i = 0; i < n_pairs; ++i) {
      const auto& [p, q] = pair_indices[i];
      double acc = 0.0;
      for (std::size_t j = 0; j < n_pairs; ++j) {
        const auto& [r, s] = pair_indices[j];
        // `full`/`pair_of` are built ONCE per occupation vector (the caller's cache) -- rebuilding
        // them inside pnofHessianElement for each of the 2*n_pairs^2 elements cost about half of
        // every Hessian-vector product.
        const double e_ij = hartreeExchangeHessianElement(h, eri, occ, full.two_rdm_h, full.two_rdm_x, fock,
                                                          p, q, r, s, pair_of, full.two_rdm_l1, full.two_rdm_l2);
        const double e_ji = hartreeExchangeHessianElement(h, eri, occ, full.two_rdm_h, full.two_rdm_x, fock,
                                                          r, s, p, q, pair_of, full.two_rdm_l1, full.two_rdm_l2);
        acc += 0.5 * (e_ij + e_ji) * v[j];
      }
      w[i] = acc;
    }
    return w;
  } else {
    return pnofJointHessianVector(functional, h, eri, geminals, occ, relativistic, fock, pair_indices, v);
  }
}


// Dense symmetrized joint Hessian matrix of a JK_only functional (see RdmftModel::hessian_matrix).
template <typename T>
Matrix<double> jkOnlyHessianMatrixImpl(JkFunctional functional, std::size_t f_l, const std::vector<Pair>& pair_indices,
                                       const Matrix<T>& h, const Tensor4<T>& eri, const std::vector<double>& occ) {
  const auto hc = jkHartreeCoupling(functional, occ, f_l);
  const auto xc = jkExchangeCoupling(functional, occ, f_l);
  Matrix<double> m;
  if constexpr (std::is_same_v<T, double>) {
    m = jkOnlyHessianMatrix(h, eri, occ, hc, xc, pair_indices);
  } else {
    m = jkOnlyJointHessianMatrix(h, eri, occ, hc, xc, pair_indices);
  }
  Matrix<double> sym(m.rows(), m.cols());
  for (std::size_t i = 0; i < m.rows(); ++i)
    for (std::size_t j = 0; j < m.cols(); ++j) sym(i, j) = 0.5 * (m(i, j) + m(j, i));
  return sym;
}

template <typename T>
Matrix<double> pnofHessianMatrixImpl(PnofFunctional functional, const std::vector<PnofGeminal>& geminals, bool relativistic,
                                     const std::vector<Pair>& pair_indices, const Matrix<T>& h, const Tensor4<T>& eri,
                                     const std::vector<double>& occ) {
  const auto fock = pnofFockMatrix(functional, h, eri, geminals, occ, relativistic);
  Matrix<double> m;
  if constexpr (std::is_same_v<T, double>) {
    m = pnofHessianMatrix(functional, h, eri, geminals, occ, relativistic, fock, pair_indices);
  } else {
    m = pnofJointHessianMatrix(functional, h, eri, geminals, occ, relativistic, fock, pair_indices);
  }
  Matrix<double> sym(m.rows(), m.cols());
  for (std::size_t i = 0; i < m.rows(); ++i)
    for (std::size_t j = 0; j < m.cols(); ++j) sym(i, j) = 0.5 * (m(i, j) + m(j, i));
  return sym;
}

// The pCCD counterparts of pnofHessianDiagonalImpl/pnofHessianVectorImpl/pnofHessianMatrixImpl
// above -- same structure (real T: direct per-element sum/symmetrization; complex T: the joint
// [t;y] functions), substituting pccdFockMatrix/pccdHessianMatrix/pccdJointHessianVector/
// pccdJointHessianDiagonal/pccdJointHessianMatrix for their PNOF counterparts. `full`/`pair_of`
// are the caller's cached full two-RDM (makePccdModel's own `cachedTwoRdm`, keyed by `occ`
// exactly like PNOF's); `rdm` (pair-indexed, NOT the unfolded `full`) is only needed to rebuild
// `fock` via pccdFockMatrix.
template <typename T, typename EriT>
std::vector<double> pccdHessianDiagonalImpl(const std::vector<std::size_t>& reps,
                                            const std::vector<std::size_t>& bar, std::size_t n_core,
                                            std::size_t n_occ, std::size_t n_vir, const PccdRdm& rdm,
                                            const PccdFullTwoRdm& full,
                                            const std::vector<std::size_t>& pair_of,
                                            const std::vector<Pair>& pair_indices, const Matrix<T>& h,
                                            const EriT& eri, const std::vector<double>& occ) {
  const auto fock = pccdFockMatrix(h, eri, reps, bar, n_core, n_occ, n_vir, rdm, occ);
  if constexpr (std::is_same_v<T, double>) {
    const std::size_t n_pairs = pair_indices.size();
    std::vector<double> d(n_pairs, 0.0);
#pragma omp parallel for
    for (std::size_t i = 0; i < n_pairs; ++i) {
      const auto& [p, q] = pair_indices[i];
      d[i] = hartreeExchangeHessianElement(h, eri, occ, full.two_rdm_h, full.two_rdm_x, fock, p, q, p, q,
                                           pair_of, full.two_rdm_l1, full.two_rdm_l2);
    }
    return d;
  } else {
    return hartreeExchangeJointHessianDiagonal(h, eri, occ, full.two_rdm_h, full.two_rdm_x, fock, pair_indices,
                                               pair_of, full.two_rdm_l1, full.two_rdm_l2);
  }
}

template <typename T, typename EriT>
std::vector<double> pccdHessianVectorImpl(const std::vector<std::size_t>& reps,
                                          const std::vector<std::size_t>& bar, std::size_t n_core,
                                          std::size_t n_occ, std::size_t n_vir, const PccdRdm& rdm,
                                          const PccdFullTwoRdm& full,
                                          const std::vector<std::size_t>& pair_of,
                                          const std::vector<Pair>& pair_indices, const Matrix<T>& h,
                                          const EriT& eri, const std::vector<double>& occ,
                                          const std::vector<double>& v) {
  const auto fock = pccdFockMatrix(h, eri, reps, bar, n_core, n_occ, n_vir, rdm, occ);
  if constexpr (std::is_same_v<T, double>) {
    const std::size_t n_pairs = pair_indices.size();
    if (v.size() != n_pairs) throw std::runtime_error("pCCD hessian_vector: v has the wrong size");
    std::vector<double> w(n_pairs, 0.0);
#pragma omp parallel for
    for (std::size_t i = 0; i < n_pairs; ++i) {
      const auto& [p, q] = pair_indices[i];
      double acc = 0.0;
      for (std::size_t j = 0; j < n_pairs; ++j) {
        const auto& [r, s] = pair_indices[j];
        const double e_ij = hartreeExchangeHessianElement(h, eri, occ, full.two_rdm_h, full.two_rdm_x, fock,
                                                          p, q, r, s, pair_of, full.two_rdm_l1, full.two_rdm_l2);
        const double e_ji = hartreeExchangeHessianElement(h, eri, occ, full.two_rdm_h, full.two_rdm_x, fock,
                                                          r, s, p, q, pair_of, full.two_rdm_l1, full.two_rdm_l2);
        acc += 0.5 * (e_ij + e_ji) * v[j];
      }
      w[i] = acc;
    }
    return w;
  } else {
    return pccdJointHessianVector(h, eri, reps, bar, n_core, n_occ, n_vir, rdm, occ, fock, pair_indices, v);
  }
}

template <typename T>
Matrix<double> pccdHessianMatrixImpl(const std::vector<std::size_t>& reps,
                                     const std::vector<std::size_t>& bar, std::size_t n_core,
                                     std::size_t n_occ, std::size_t n_vir, const PccdRdm& rdm,
                                     const std::vector<Pair>& pair_indices, const Matrix<T>& h,
                                     const Tensor4<T>& eri, const std::vector<double>& occ) {
  const auto fock = pccdFockMatrix(h, eri, reps, bar, n_core, n_occ, n_vir, rdm, occ);
  Matrix<double> m;
  if constexpr (std::is_same_v<T, double>) {
    m = pccdHessianMatrix(h, eri, reps, bar, n_core, n_occ, n_vir, rdm, occ, fock, pair_indices);
  } else {
    m = pccdJointHessianMatrix(h, eri, reps, bar, n_core, n_occ, n_vir, rdm, occ, fock, pair_indices);
  }
  Matrix<double> sym(m.rows(), m.cols());
  for (std::size_t i = 0; i < m.rows(); ++i)
    for (std::size_t j = 0; j < m.cols(); ++j) sym(i, j) = 0.5 * (m(i, j) + m(j, i));
  return sym;
}

}  // namespace

// =====================================================================
// models
// =====================================================================

template <typename T, typename Eri>
RdmftModel<T, Eri> makeJkOnlyModel(JkFunctional functional, std::size_t f_l, double n_electrons,
                              std::size_t n_total, std::size_t n_frozen,
                              std::size_t n_inactive_below,
                              std::size_t n_active, bool two_columns, std::size_t n_negative,
                              const UkbDirectSource* ukb_direct,
                              std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock,
                              Matrix<T> extra_direct_c0) {
  RdmftModel<T, Eri> model;
  // NON_REL/X2C's own USE_RI extension (main.cpp builds this closure directly, capturing
  // whichever method-specific RI source it needs -- RiNonRelEriSource/RiX2cEriSource -- since
  // those have no shared shape with C4_SPINOR's UkbDirectSource at all): takes priority over the
  // UkbDirectSource branch below when set, which stays completely untouched otherwise.
  if (extra_direct_fock) {
    model.ukb_direct_c0 = std::move(extra_direct_c0);
    model.ukb_direct_ri = true;
    model.ukb_direct_fock = std::move(extra_direct_fock);
  } else if constexpr (!std::is_same_v<T, double>) {
    if (ukb_direct) {
      model.ukb_direct_c0 = ukb_direct->c0;
      model.ukb_direct_ri = ukb_direct->use_ri;
      if (ukb_direct->use_ri) {
        model.ukb_direct_fock = [functional, f_l, ukb_direct](const Matrix<T>& c_current,
                                                               const std::vector<double>& occ) {
          return riJkOnlyFockMatrix(ukb_direct->h_rkb, ukb_direct->ri, c_current, occ, functional, f_l);
        };
      } else {
        model.ukb_direct_fock = [functional, f_l, ukb_direct](const Matrix<T>& c_current,
                                                               const std::vector<double>& occ) {
          return ukbJkOnlyFockMatrixFast(ukb_direct->h_rkb, ukb_direct->eri, c_current, occ, functional, f_l);
        };
      }
    }
  }
  const std::size_t frozen_base = n_inactive_below - n_frozen;
  // Actual full-array indices of the frozen/active windows -- MUST use the exact same algorithm
  // as main.cpp's buildFunctionalReport (its own frozen_indices/active_indices, same comment
  // there for the full story): a plain contiguous range is wrong for NON_REL's BLOCK-layout
  // spin-orbitals (alpha_k and beta_k are n_total/2 apart in the array, not adjacent), so NON_REL
  // gathers by INTERLEAVED spatial rank instead (rank r -> alpha at r, beta at r+n_spatial),
  // making LOCAL indices (2k, 2k+1) an adjacent pair uniformly for every T from here on.
  std::vector<std::size_t> frozen_indices(n_frozen), active_indices(n_active);
  if constexpr (std::is_same_v<T, double>) {
    const std::size_t n_spatial = n_total / 2;
    for (std::size_t i = 0; i < n_frozen; ++i) {
      const std::size_t rank = i / 2;
      frozen_indices[i] = (i % 2 == 0) ? rank : rank + n_spatial;
    }
    for (std::size_t i = 0; i < n_active; ++i) {
      const std::size_t rank = n_frozen / 2 + i / 2;
      active_indices[i] = (i % 2 == 0) ? rank : rank + n_spatial;
    }
  } else {
    for (std::size_t i = 0; i < n_frozen; ++i) frozen_indices[i] = frozen_base + i;
    for (std::size_t i = 0; i < n_active; ++i) active_indices[i] = n_inactive_below + i;
  }
  // Same layout as main.cpp's "Optimized occupation numbers" table.
  model.print_occupations = [=](const std::vector<double>& occ, std::ostream& out) {
    const auto round5 = [](double x) { return std::round(x * 1e5) / 1e5; };
    out << "    Optimized occupation numbers (index: n_p, global index into the full "
           "orbital/spinor space, fixed 5 decimals):\n";
    out << std::fixed << std::setprecision(5);
    double displayed_sum = 0.0;
    // JK_FROZEN_PAIRS: the frozen block, pinned at exactly 1 (never an SQP variable) --
    // PNOF's own "core geminal ... (frozen)" style.
    for (std::size_t i = 0; i + 1 < n_frozen; i += 2) {
      const std::size_t g0 = frozen_indices[i], g1 = frozen_indices[i + 1];
      out << "      " << std::setw(6) << g0 << std::setw(12) << occ[g0] << std::setw(10) << g1
          << std::setw(12) << occ[g1] << "  (frozen)\n";
      displayed_sum += round5(occ[g0]) + round5(occ[g1]);
    }
    if (two_columns) {
      for (std::size_t i = 0; i + 1 < n_active; i += 2) {
        const std::size_t g0 = active_indices[i], g1 = active_indices[i + 1];
        out << "      " << std::setw(6) << g0 << std::setw(12) << occ[g0] << std::setw(10) << g1
            << std::setw(12) << occ[g1] << "\n";
        displayed_sum += round5(occ[g0]) + round5(occ[g1]);
      }
      if (n_active % 2 == 1) {
        const std::size_t g = active_indices[n_active - 1];
        out << "      " << std::setw(6) << g << std::setw(12) << occ[g] << "\n";
        displayed_sum += round5(occ[g]);
      }
    } else {
      for (std::size_t i = 0; i < n_active; ++i) {
        const std::size_t g = active_indices[i];
        out << "      " << std::setw(6) << g << std::setw(12) << occ[g] << "\n";
        displayed_sum += round5(occ[g]);
      }
    }
    out << std::defaultfloat << std::setprecision(6);
    out << "    Sum of the occupation numbers shown above, at that same 5-decimal precision "
           "(expect close to "
        << (n_electrons + static_cast<double>(n_frozen)) << "): " << std::setprecision(10)
        << displayed_sum << std::setprecision(6) << "\n";
  };
  model.energy = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) {
    return jkFunctionalEnergy(h, eri, occ, functional, f_l);
  };
  model.gradient = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) {
    const auto hc = jkHartreeCoupling(functional, occ, f_l);
    const auto xc = jkExchangeCoupling(functional, occ, f_l);
    return jkOnlyOrbitalGradient(h, eri, occ, hc, xc);
  };
  {
    // MUST be the SAME pair list RotationProblem/NeoOrbitalProblem actually rotate over (dropped
    // via excludeNegative there, C4_DHF only) -- otherwise the joint [t;y] vector NEO passes in
    // has a different size than this row-based Hv expects (hessianPairIndices(n_total) alone,
    // unfiltered, would silently mismatch whenever n_negative > 0).
    const auto pair_indices = lowerPairs(n_total, n_negative);
    if constexpr (!kIsRiMoEri<Eri>) {
      model.hessian_vector = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ,
                                 const std::vector<double>& v) {
        return jkOnlyHessianVectorImpl(functional, f_l, pair_indices, h, eri, occ, v);
      };
      model.hessian_diagonal = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) {
        return jkOnlyHessianDiagonalImpl(functional, f_l, pair_indices, h, eri, occ);
      };
    } else if constexpr (std::is_same_v<Eri, RiMoEri>) {
      // RI-direct (B-only, never-dense-eri) Hessian-vector -- see
      // [[project-ri-hessian-neo-design]] Stage 5. `RiMoEri` is always T=complex<double> in this
      // codebase (the C4_SPINOR/X2C joint [t;y] case), confirmed by `RERDMFT_INSTANTIATE_FULLOPT`
      // only ever instantiating it that way -- the `if constexpr` below is defense in depth, not
      // a genuinely exercised branch. `hessian_diagonal` reuses `jkOnlyHessianDiagonalImpl`
      // UNCHANGED -- it is already generic over `EriT` (confirmed: it only ever calls
      // `jkOnlyJointHessianDiagonal<Eri>`, which `RiMoEri` already satisfies), so this is zero
      // new derivation, just lifting the same assignment the `!kIsRiMoEri` branch above already
      // does. Found to matter in practice, not just in theory: without it NEO's Davidson solve
      // ran fully unpreconditioned on RI, far slower than the already-known CO/cc-pVDZ lesson
      // (2026-09-25) would suggest even for a tiny LiH test.
      if constexpr (std::is_same_v<T, std::complex<double>>) {
        model.hessian_diagonal = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) {
          return jkOnlyHessianDiagonalImpl(functional, f_l, pair_indices, h, eri, occ);
        };
        model.hessian_vector = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ,
                                   const std::vector<double>& v) {
          const auto hc = jkHartreeCoupling(functional, occ, f_l);
          const auto xc = jkExchangeCoupling(functional, occ, f_l);
          return jkOnlySigmaJointHessianVectorRi(h, eri.b(), eri.dim0(), occ, hc, xc, pair_indices, v);
        };
      }
    } else if constexpr (std::is_same_v<Eri, RiNonRelSpinMoEri>) {
      // NON_RELATIVISTIC's own RI type -- real T=double, so this reuses the REAL (non-joint)
      // `jkOnlySigmaHessianVectorRi` directly, fed `eri.embeddedB()` (the spin-selection rule
      // embedded as a block-diagonal B, see NonRelSpinRiMoEri.h's own comment -- confirmed exact,
      // not an approximation). See [[project-ri-hessian-neo-design]] Stage 6.
      if constexpr (std::is_same_v<T, double>) {
        model.hessian_diagonal = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) {
          return jkOnlyHessianDiagonalImpl(functional, f_l, pair_indices, h, eri, occ);
        };
        model.hessian_vector = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ,
                                   const std::vector<double>& v) {
          const auto hc = jkHartreeCoupling(functional, occ, f_l);
          const auto xc = jkExchangeCoupling(functional, occ, f_l);
          return jkOnlySigmaHessianVectorRi(h, eri.embeddedB(), eri.dim0(), occ, hc, xc, pair_indices, v);
        };
      }
    }
    // ALWAYS Tensor4-based (even when Eri = CholeskyEri) -- see NeoOrbitalProblem's own comment
    // on why (its dense-tensor cache for the Cholesky case calls this, not `hessian_vector`). No
    // Eri dependency at all, so these two always compile/stay assigned regardless of Eri.
    model.hessian_vector_dense = [=](const Matrix<T>& h, const Tensor4<T>& eri,
                                     const std::vector<double>& occ, const std::vector<double>& v) {
      return jkOnlyHessianVectorImpl(functional, f_l, pair_indices, h, eri, occ, v);
    };
    model.hessian_diagonal_dense = [=](const Matrix<T>& h, const Tensor4<T>& eri, const std::vector<double>& occ) {
      return jkOnlyHessianDiagonalImpl(functional, f_l, pair_indices, h, eri, occ);
    };
    model.hessian_matrix = [=](const Matrix<T>& h, const Tensor4<T>& eri, const std::vector<double>& occ) {
      return jkOnlyHessianMatrixImpl(functional, f_l, pair_indices, h, eri, occ);
    };
  }
  // Kramers/spin pairs within the active window -- SAME convention and SAME reasoning as
  // main.cpp's buildFunctionalReport (its own `state` is exactly this function's reduced
  // per-pair vector, carried across the FULL_OPTIMIZATION macro loop's own occupation
  // re-optimizations, so the two MUST agree): adjacent LOCAL indices (2k, 2k+1), which
  // active_indices[] above already resolves to each T's own actual-array layout.
  std::vector<std::pair<std::size_t, std::size_t>> pairs;
  pairs.reserve(n_active / 2);
  for (std::size_t i = 0; i + 1 < n_active; i += 2) pairs.emplace_back(i, i + 1);
  const std::size_t n_pairs = pairs.size();
  model.optimize_occupations = [=](const Matrix<T>& h, const Eri& eri,
                                   std::vector<double>& state) {
    auto embed = [&](const std::vector<double>& reduced) {
      std::vector<double> full(n_total, 0.0);
      for (std::size_t i = 0; i < n_frozen; ++i) full[frozen_indices[i]] = 1.0;
      for (std::size_t i = 0; i < n_pairs; ++i) {
        full[active_indices[pairs[i].first]] = reduced[i];
        full[active_indices[pairs[i].second]] = reduced[i];
      }
      return full;
    };
    const SqpValueFn value_fn = [&](const std::vector<double>& x) {
      return jkFunctionalEnergy(h, eri, embed(x), functional, f_l);
    };
    const SqpGradientFn gradient_fn = [&](const std::vector<double>& x) {
      const auto g = jkFunctionalGradient(h, eri, embed(x), functional, f_l);
      std::vector<double> reduced_grad(n_pairs);
      for (std::size_t i = 0; i < n_pairs; ++i) {
        reduced_grad[i] = g[active_indices[pairs[i].first]] + g[active_indices[pairs[i].second]];
      }
      return reduced_grad;
    };
    const SqpHessianFn hessian_fn = [&](const std::vector<double>& x) {
      const auto full = jkFunctionalHessian(h, eri, embed(x), functional, f_l);
      Matrix<double> reduced_hess(n_pairs, n_pairs);
      for (std::size_t r = 0; r < n_pairs; ++r) {
        const std::size_t pr = active_indices[pairs[r].first], qr = active_indices[pairs[r].second];
        for (std::size_t s = 0; s < n_pairs; ++s) {
          const std::size_t ps = active_indices[pairs[s].first], qs = active_indices[pairs[s].second];
          reduced_hess(r, s) = full(pr, ps) + full(pr, qs) + full(qr, ps) + full(qr, qs);
        }
      }
      return reduced_hess;
    };
    const Matrix<double> a_eq(1, n_pairs, 2.0);  // 2 electrons per pair (both members tied)
    const std::vector<double> b_eq = {n_electrons};
    const std::vector<double> lb(n_pairs, kOccupationEpsilon);
    const std::vector<double> ub(n_pairs, 1.0 - kOccupationEpsilon);
    const auto res = solveSqp(value_fn, gradient_fn, hessian_fn, a_eq, b_eq, lb, ub, state);
    state = res.x;
    return RdmftOccupationResult{embed(res.x), res.objective_value, res.converged, res.iterations};
  };
  return model;
}

template <typename T, typename Eri>
RdmftModel<T, Eri> makePnofModel(PnofFunctional functional, std::vector<PnofGeminal> geminals,
                            std::size_t n_core, int pnof_subspaces, int pnof_coupling,
                            bool relativistic, bool sqp_occupations, std::size_t n_total,
                            std::size_t n_negative, const UkbDirectSource* ukb_direct,
                              std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock,
                              Matrix<T> extra_direct_c0) {
  RdmftModel<T, Eri> model;
  if (extra_direct_fock) {
    model.ukb_direct_c0 = std::move(extra_direct_c0);
    model.ukb_direct_ri = true;
    model.ukb_direct_fock = std::move(extra_direct_fock);
  } else if constexpr (!std::is_same_v<T, double>) {
    if (ukb_direct) {
      model.ukb_direct_c0 = ukb_direct->c0;
      model.ukb_direct_ri = ukb_direct->use_ri;
      if (ukb_direct->use_ri) {
        model.ukb_direct_fock = [functional, geminals, relativistic, ukb_direct](
                                     const Matrix<T>& c_current, const std::vector<double>& occ) {
          return riPnofFockMatrix(functional, ukb_direct->h_rkb, ukb_direct->ri, c_current, geminals,
                                   occ, relativistic);
        };
      } else {
        model.ukb_direct_fock = [functional, geminals, relativistic, ukb_direct](
                                     const Matrix<T>& c_current, const std::vector<double>& occ) {
          return ukbPnofFockMatrix(functional, ukb_direct->h_rkb, ukb_direct->eri, c_current, geminals,
                                   occ, relativistic);
        };
      }
    }
  }
  const std::size_t n_frontier = geminals.size() - n_core;
  // Same layout as main.cpp's "Optimized geminal occupation numbers" listing.
  model.print_occupations = [=](const std::vector<double>& occ, std::ostream& out) {
    out << "    Optimized geminal occupation numbers (n_p, both members of each Kramers/spin "
           "pair share this value; fixed 5 decimals):\n";
    out << std::fixed << std::setprecision(5);
    for (std::size_t a = 0; a < n_core; ++a) {
      out << "      core        geminal (" << geminals[a].i << "," << geminals[a].ibar
          << "): n = 1.00000 (frozen)\n";
    }
    for (std::size_t a = n_core; a < geminals.size(); ++a) {
      out << "      subspace " << std::setw(2) << geminals[a].subspace_id << " "
          << (geminals[a].is_principal ? "principal" : "virtual  ") << " geminal (" << geminals[a].i
          << "," << geminals[a].ibar << "): n = " << occ[geminals[a].i] << "\n";
    }
    out << std::defaultfloat << std::setprecision(6);
  };
  auto embed = [=](const std::vector<double>& frontier) {
    std::vector<double> full(n_total, 0.0);
    for (std::size_t a = 0; a < n_core; ++a) full[geminals[a].i] = full[geminals[a].ibar] = 1.0;
    for (std::size_t a = n_core; a < geminals.size(); ++a) {
      full[geminals[a].i] = full[geminals[a].ibar] = frontier[a - n_core];
    }
    return full;
  };
  // The ORBITAL-rotation energy must be valid for ANY orbitals: pnofElectronicEnergy
  // reads one bar-combination of K_ij/L_ij and doubles it, i.e. assumes eri keeps
  // its full Kramers/spin-pair symmetry, which a general rotation breaks. The
  // full two-RDM path (PnofFock.h's buildPnofFullTwoRdm + hartreeExchangeEnergy,
  // the same one the gradient/Hessian were validated against) sums over every
  // actual orbital pair independently and is exact either way (and equals
  // pnofElectronicEnergy when the symmetry does hold).
  const std::vector<std::size_t> pair_of = buildPnofPairOf(geminals, n_total);
  model.energy = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) {
    const auto full = buildPnofFullTwoRdm(functional, geminals, occ, n_total, relativistic);
    return hartreeExchangeEnergy(h, eri, occ, full.two_rdm_h, full.two_rdm_x, pair_of,
                                 full.two_rdm_l1, full.two_rdm_l2);
  };
  model.gradient = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) {
    return orbitalGradient(pnofFockMatrix(functional, h, eri, geminals, occ, relativistic));
  };
  {
    // Same requirement as JK_only's own comment: must match RotationProblem/NeoOrbitalProblem's
    // actual (possibly n_negative-restricted, C4_DHF only) pair list exactly.
    const auto pair_indices = lowerPairs(n_total, n_negative);
    // The 2-RDM matrices (two_rdm_h/x/l1/l2) depend only on the occupations, which are FIXED during
    // an orbital-optimization step: build them once per occupation vector and reuse them for every
    // Hessian-vector product (each Davidson iteration of every Newton step) instead of per element.
    struct TwoRdmCache {
      std::vector<double> occ;
      PnofFullTwoRdm full;
      bool valid = false;
    };
    const auto cache = std::make_shared<TwoRdmCache>();
    const auto cachedTwoRdm = [=](const std::vector<double>& occ) -> const PnofFullTwoRdm& {
      if (!cache->valid || cache->occ != occ) {
        cache->full = buildPnofFullTwoRdm(functional, geminals, occ, n_total, relativistic);
        cache->occ = occ;
        cache->valid = true;
      }
      return cache->full;
    };
    if constexpr (!kIsRiMoEri<Eri>) {
      model.hessian_vector = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ,
                                 const std::vector<double>& v) {
        return pnofHessianVectorImpl(functional, geminals, cachedTwoRdm(occ), pair_of, relativistic, pair_indices,
                                     h, eri, occ, v);
      };
      model.hessian_diagonal = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) {
        return pnofHessianDiagonalImpl(functional, geminals, cachedTwoRdm(occ), pair_of, relativistic, pair_indices,
                                       h, eri, occ);
      };
    } else if constexpr (std::is_same_v<Eri, RiMoEri>) {
      // RI-direct Hessian-vector -- see JK_only's own comment above / [[project-ri-hessian-neo-design]]
      // Stage 5. Covers PNOF AND pCCD (both call into this same hartreeExchangeSigmaJointHessianVectorRi,
      // differing only in which two_rdm_h/x/l1/l2/pair_of they pass -- see makePccdModel's own branch).
      if constexpr (std::is_same_v<T, std::complex<double>>) {
        // `fock` depends only on the CURRENT orbital point (h, eri) + occ -- NOT on `v` -- but
        // NEO's Davidson solve calls hessian_vector MANY times per Newton step, always at the SAME
        // point with a DIFFERENT trial `v` each time. Without this cache, `pnofFockMatrix` (itself
        // O(n^3*n_aux) for Eri=RiMoEri's own generic elementwise path) was being rebuilt from
        // scratch on EVERY call -- a real, measured performance bug (not just suboptimal), found
        // and fixed the same day it was wired in. Keyed on `occ` (like `cachedTwoRdm`) AND `h`
        // (exact element-wise equality -- cheap, O(n^2), negligible next to the O(n^3*n_aux)
        // rebuild it avoids): `h` changes only between accepted Newton steps, never within one
        // Davidson solve, so this reuses the SAME fock for every `v` tried at a given point.
        struct FockCache {
          std::vector<double> occ;
          Matrix<T> h;
          Matrix<T> fock;
          bool valid = false;
        };
        const auto fock_cache = std::make_shared<FockCache>();
        const auto cachedFock = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) -> const Matrix<T>& {
          const bool same_h = fock_cache->valid && fock_cache->h.rows() == h.rows() && fock_cache->h.cols() == h.cols() &&
                               [&] {
                                 for (std::size_t i = 0; i < h.rows(); ++i)
                                   for (std::size_t j = 0; j < h.cols(); ++j)
                                     if (fock_cache->h(i, j) != h(i, j)) return false;
                                 return true;
                               }();
          if (!fock_cache->valid || fock_cache->occ != occ || !same_h) {
            fock_cache->fock = pnofFockMatrix(functional, h, eri, geminals, occ, relativistic);
            fock_cache->occ = occ;
            fock_cache->h = h;
            fock_cache->valid = true;
          }
          return fock_cache->fock;
        };
        model.hessian_diagonal = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) {
          return pnofHessianDiagonalImpl(functional, geminals, cachedTwoRdm(occ), pair_of, relativistic,
                                         pair_indices, h, eri, occ);
        };
        model.hessian_vector = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ,
                                   const std::vector<double>& v) {
          const auto& full = cachedTwoRdm(occ);
          const auto& fock = cachedFock(h, eri, occ);
          return hartreeExchangeSigmaJointHessianVectorRi(h, eri.b(), n_total, occ, full.two_rdm_h,
                                                           full.two_rdm_x, fock, pair_of, full.two_rdm_l1,
                                                           full.two_rdm_l2, pair_indices, v);
        };
      }
    } else if constexpr (std::is_same_v<Eri, RiNonRelSpinMoEri>) {
      // NON_RELATIVISTIC's own RI type -- real T=double, reuses the REAL (non-joint)
      // `hartreeExchangeSigmaHessianVectorRi` directly, fed `eri.embeddedB()`. Same fock-caching
      // fix as the RiMoEri branch above (simpler here -- no complex<double>, same reasoning).
      if constexpr (std::is_same_v<T, double>) {
        struct FockCache {
          std::vector<double> occ;
          Matrix<T> h;
          Matrix<T> fock;
          bool valid = false;
        };
        const auto fock_cache = std::make_shared<FockCache>();
        const auto cachedFock = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) -> const Matrix<T>& {
          const bool same_h = fock_cache->valid && fock_cache->h.rows() == h.rows() && fock_cache->h.cols() == h.cols() &&
                               [&] {
                                 for (std::size_t i = 0; i < h.rows(); ++i)
                                   for (std::size_t j = 0; j < h.cols(); ++j)
                                     if (fock_cache->h(i, j) != h(i, j)) return false;
                                 return true;
                               }();
          if (!fock_cache->valid || fock_cache->occ != occ || !same_h) {
            fock_cache->fock = pnofFockMatrix(functional, h, eri, geminals, occ, relativistic);
            fock_cache->occ = occ;
            fock_cache->h = h;
            fock_cache->valid = true;
          }
          return fock_cache->fock;
        };
        model.hessian_diagonal = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) {
          return pnofHessianDiagonalImpl(functional, geminals, cachedTwoRdm(occ), pair_of, relativistic,
                                         pair_indices, h, eri, occ);
        };
        model.hessian_vector = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ,
                                   const std::vector<double>& v) {
          const auto& full = cachedTwoRdm(occ);
          const auto& fock = cachedFock(h, eri, occ);
          return hartreeExchangeSigmaHessianVectorRi(h, eri.embeddedB(), n_total, occ, full.two_rdm_h,
                                                      full.two_rdm_x, fock, pair_of, full.two_rdm_l1,
                                                      full.two_rdm_l2, pair_indices, v);
        };
      }
    }
    // ALWAYS Tensor4-based -- see JK_only's own comment on this field / NeoOrbitalProblem's cache.
    // No Eri dependency at all, so these two always compile/stay assigned regardless of Eri.
    model.hessian_vector_dense = [=](const Matrix<T>& h, const Tensor4<T>& eri,
                                     const std::vector<double>& occ, const std::vector<double>& v) {
      return pnofHessianVectorImpl(functional, geminals, cachedTwoRdm(occ), pair_of, relativistic, pair_indices,
                                   h, eri, occ, v);
    };
    model.hessian_diagonal_dense = [=](const Matrix<T>& h, const Tensor4<T>& eri, const std::vector<double>& occ) {
      return pnofHessianDiagonalImpl(functional, geminals, cachedTwoRdm(occ), pair_of, relativistic, pair_indices,
                                     h, eri, occ);
    };
    model.hessian_matrix = [=](const Matrix<T>& h, const Tensor4<T>& eri, const std::vector<double>& occ) {
      return pnofHessianMatrixImpl(functional, geminals, relativistic, pair_indices, h, eri, occ);
    };
  }
  model.symmetric_shortcut_energy = [=](const Matrix<T>& h, const Eri& eri,
                                        const std::vector<double>& occ) {
    const auto two_rdm = buildPnofTwoRdm(functional, geminals, occ, relativistic);
    return pnofElectronicEnergy(functional, h, eri, occ, geminals, two_rdm, relativistic);
  };

  if (sqp_occupations) {
    model.optimize_occupations = [=](const Matrix<T>& h, const Eri& eri,
                                     std::vector<double>& state) {
      const SqpValueFn value_fn = [&](const std::vector<double>& x) {
        const auto occ = embed(x);
        const auto two_rdm = buildPnofTwoRdm(functional, geminals, occ, relativistic);
        return pnofElectronicEnergy(functional, h, eri, occ, geminals, two_rdm, relativistic);
      };
      const SqpGradientFn gradient_fn = [&](const std::vector<double>& x) {
        const auto g = pnofOccupationGradient(functional, h, eri, embed(x), geminals, relativistic);
        return std::vector<double>(g.begin() + static_cast<std::ptrdiff_t>(n_core), g.end());
      };
      const SqpHessianFn hessian_fn = [&](const std::vector<double>& x) {
        const auto full = pnofIsGnofFamily(functional)
                              ? pnofOccupationHessianFD(functional, h, eri, embed(x), geminals,
                                                         relativistic, 0.1 * kOccupationEpsilon)
                              : pnofOccupationHessian(functional, h, eri, embed(x), geminals, relativistic);
        Matrix<double> active(n_frontier, n_frontier);
        for (std::size_t r = 0; r < n_frontier; ++r)
          for (std::size_t s = 0; s < n_frontier; ++s) active(r, s) = full(n_core + r, n_core + s);
        return active;
      };
      Matrix<double> a_eq(static_cast<std::size_t>(pnof_subspaces), n_frontier, 0.0);
      for (int s = 0; s < pnof_subspaces; ++s) {
        const std::size_t base = static_cast<std::size_t>(s) * static_cast<std::size_t>(pnof_coupling);
        for (int v = 0; v < pnof_coupling; ++v) a_eq(static_cast<std::size_t>(s), base + static_cast<std::size_t>(v)) = 1.0;
      }
      const std::vector<double> b_eq(static_cast<std::size_t>(pnof_subspaces), 1.0);
      const std::vector<double> lb(n_frontier, kOccupationEpsilon);
      const std::vector<double> ub(n_frontier, 1.0 - kOccupationEpsilon);
      const auto res = solveSqp(value_fn, gradient_fn, hessian_fn, a_eq, b_eq, lb, ub, state);
      state = res.x;
      return RdmftOccupationResult{embed(res.x), res.objective_value, res.converged, res.iterations};
    };
    return model;
  }

  model.optimize_occupations = [=](const Matrix<T>& h, const Eri& eri,
                                   std::vector<double>& state) {
    const std::size_t per = static_cast<std::size_t>(pnof_coupling - 1);
    auto embedGammas = [&](const std::vector<double>& gammas) {
      std::vector<double> full(n_total, 0.0);
      for (std::size_t a = 0; a < n_core; ++a) full[geminals[a].i] = full[geminals[a].ibar] = 1.0;
      for (int s = 0; s < pnof_subspaces; ++s) {
        const std::size_t gb = static_cast<std::size_t>(s) * per;
        const std::vector<double> sg(gammas.begin() + static_cast<std::ptrdiff_t>(gb),
                                     gammas.begin() + static_cast<std::ptrdiff_t>(gb + per));
        const auto occ = pnofSubspaceOccupationsFromGammas(pnof_coupling, sg);
        const std::size_t fb = n_core + static_cast<std::size_t>(s) * static_cast<std::size_t>(pnof_coupling);
        for (int v = 0; v < pnof_coupling; ++v) {
          const auto& g = geminals[fb + static_cast<std::size_t>(v)];
          full[g.i] = full[g.ibar] = occ[static_cast<std::size_t>(v)];
        }
      }
      return full;
    };
    const LbfgsValueFn value_fn = [&](const std::vector<double>& gammas) {
      const auto occ = embedGammas(gammas);
      const auto two_rdm = buildPnofTwoRdm(functional, geminals, occ, relativistic);
      return pnofElectronicEnergy(functional, h, eri, occ, geminals, two_rdm, relativistic);
    };
    const LbfgsGradientFn gradient_fn = [&](const std::vector<double>& gammas) {
      const auto occ = embedGammas(gammas);
      const auto full_grad = pnofOccupationGradient(functional, h, eri, occ, geminals, relativistic);
      std::vector<double> grad(gammas.size(), 0.0);
      for (int s = 0; s < pnof_subspaces; ++s) {
        const std::size_t gb = static_cast<std::size_t>(s) * per;
        const std::vector<double> sg(gammas.begin() + static_cast<std::ptrdiff_t>(gb),
                                     gammas.begin() + static_cast<std::ptrdiff_t>(gb + per));
        const auto jac = pnofSubspaceOccupationsFromGammasWithGradient(pnof_coupling, sg);
        const std::size_t fb = n_core + static_cast<std::size_t>(s) * static_cast<std::size_t>(pnof_coupling);
        for (std::size_t k = 0; k < per; ++k) {
          double sum = 0.0;
          for (int v = 0; v < pnof_coupling; ++v) {
            sum += full_grad[fb + static_cast<std::size_t>(v)] * jac.docc_dgamma(static_cast<std::size_t>(v), k);
          }
          grad[gb + k] = sum;
        }
      }
      return grad;
    };
    const auto res = solveLbfgs(value_fn, gradient_fn, state);
    state = res.x;
    return RdmftOccupationResult{embedGammas(res.x), res.objective_value, res.converged, res.iterations};
  };
  return model;
}

template <typename T, typename Eri>
RdmftModel<T, Eri> makePccdModel(std::vector<std::size_t> reps, std::vector<std::size_t> bar,
                                  std::size_t n_core, std::size_t n_occ, std::size_t n_vir,
                                  std::size_t n_total, PccdSettings amplitude_settings,
                                  const UkbDirectSource* ukb_direct,
                              std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&, const PccdRdm&)>
                                  extra_direct_pccd_fock,
                              Matrix<T> extra_direct_c0) {
  RdmftModel<T, Eri> model;
  const auto pair_of = buildPccdPairOf(reps, bar, n_total);

  // Unlike PNOF/JK_only's own closures, pCCD's 2-RDM is NOT a function of `occ` alone -- it needs
  // the converged t-/z-amplitudes too, which `optimize_occupations` (below) solves and stashes
  // here for `energy`/`gradient` to read. Fixed (not re-solved) during the ADAM/NEO orbital-
  // rotation phase, exactly like PNOF/JK_only's own `occ` is fixed then -- see makePccdModel's
  // own header comment. `extra_direct_pccd_fock` (NON_REL/X2C's own USE_RI extension, built
  // externally in main.cpp -- see makeJkOnlyModel's identical comment on why this cannot share a
  // shape with UkbDirectSource) therefore takes `cache->rdm` as an explicit third argument,
  // wrapped below into the SAME 2-argument `ukb_direct_fock` shape RdmftModel expects.
  struct AmplitudeCache {
    PccdRdm rdm;
    bool valid = false;
  };
  const auto cache = std::make_shared<AmplitudeCache>();

  if (extra_direct_pccd_fock) {
    model.ukb_direct_c0 = std::move(extra_direct_c0);
    model.ukb_direct_ri = true;
    model.ukb_direct_fock = [extra_direct_pccd_fock, cache](const Matrix<T>& c_current,
                                                             const std::vector<double>& occ) {
      if (!cache->valid) {
        throw std::runtime_error(
            "makePccdModel: ukb_direct_fock called before the amplitudes were ever solved "
            "(optimize_occupations must run at least once first)");
      }
      return extra_direct_pccd_fock(c_current, occ, cache->rdm);
    };
  } else if constexpr (!std::is_same_v<T, double>) {
    if (ukb_direct) {
      model.ukb_direct_c0 = ukb_direct->c0;
      model.ukb_direct_ri = ukb_direct->use_ri;
      if (ukb_direct->use_ri) {
        model.ukb_direct_fock = [reps, bar, n_core, n_occ, n_vir, cache, ukb_direct](
                                     const Matrix<T>& c_current, const std::vector<double>& occ) {
          if (!cache->valid) {
            throw std::runtime_error(
                "makePccdModel: ukb_direct_fock called before the amplitudes were ever solved "
                "(optimize_occupations must run at least once first)");
          }
          return riPccdFockMatrix(ukb_direct->h_rkb, ukb_direct->ri, c_current, reps, bar, n_core,
                                   n_occ, n_vir, cache->rdm, occ);
        };
      } else {
        model.ukb_direct_fock = [reps, bar, n_core, n_occ, n_vir, cache, ukb_direct](
                                     const Matrix<T>& c_current, const std::vector<double>& occ) {
          if (!cache->valid) {
            throw std::runtime_error(
                "makePccdModel: ukb_direct_fock called before the amplitudes were ever solved "
                "(optimize_occupations must run at least once first)");
          }
          return ukbPccdFockMatrix(ukb_direct->h_rkb, ukb_direct->eri, c_current, reps, bar, n_core,
                                   n_occ, n_vir, cache->rdm, occ);
        };
      }
    }
  }

  model.print_occupations = [=](const std::vector<double>& occ, std::ostream& out) {
    out << "    Optimized pCCD occupation numbers (n_p, both members of each Kramers/spin pair "
           "share this value; fixed 5 decimals):\n";
    out << std::fixed << std::setprecision(5);
    for (std::size_t a = 0; a < n_core; ++a) {
      out << "      core     geminal (" << reps[a] << "," << bar[a] << "): n = 1.00000 (frozen)\n";
    }
    for (std::size_t a = n_core; a < n_core + n_occ; ++a) {
      out << "      occupied geminal (" << reps[a] << "," << bar[a] << "): n = " << occ[reps[a]]
          << "\n";
    }
    for (std::size_t a = n_core + n_occ; a < n_core + n_occ + n_vir; ++a) {
      out << "      virtual  geminal (" << reps[a] << "," << bar[a] << "): n = " << occ[reps[a]]
          << "\n";
    }
    out << std::defaultfloat << std::setprecision(6);
  };

  model.energy = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) {
    if (!cache->valid) {
      throw std::runtime_error(
          "makePccdModel: energy called before the amplitudes were ever solved "
          "(optimize_occupations must run at least once first)");
    }
    const auto full = buildPccdFullTwoRdm(reps, bar, n_core, n_occ, n_vir, cache->rdm, occ, n_total);
    return hartreeExchangeEnergy(h, eri, occ, full.two_rdm_h, full.two_rdm_x, pair_of,
                                 full.two_rdm_l1, full.two_rdm_l2);
  };
  model.gradient = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) {
    if (!cache->valid) {
      throw std::runtime_error("makePccdModel: gradient called before the amplitudes were ever solved");
    }
    return orbitalGradient(pccdFockMatrix(h, eri, reps, bar, n_core, n_occ, n_vir, cache->rdm, occ));
  };

  {
    // Cache of buildPccdFullTwoRdm's own output, keyed by `occ` (cache->rdm changes only when
    // optimize_occupations runs, which also changes `occ` -- so keying on `occ` alone is exactly
    // equivalent and lets this reuse PNOF's own TwoRdmCache idiom unchanged): built once per
    // occupation vector and reused for every Hessian-vector product (each Davidson iteration of
    // every Newton step) instead of per element, exactly like makePnofModel's own cache.
    struct TwoRdmCache {
      std::vector<double> occ;
      PccdFullTwoRdm full;
      bool valid = false;
    };
    const auto rdm_cache = std::make_shared<TwoRdmCache>();
    const auto cachedTwoRdm = [=](const std::vector<double>& occ) -> const PccdFullTwoRdm& {
      if (!rdm_cache->valid || rdm_cache->occ != occ) {
        rdm_cache->full = buildPccdFullTwoRdm(reps, bar, n_core, n_occ, n_vir, cache->rdm, occ, n_total);
        rdm_cache->occ = occ;
        rdm_cache->valid = true;
      }
      return rdm_cache->full;
    };
    const auto pair_indices = lowerPairs(n_total, 0);
    if constexpr (!kIsRiMoEri<Eri>) {
      model.hessian_vector = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ,
                                 const std::vector<double>& v) {
        return pccdHessianVectorImpl(reps, bar, n_core, n_occ, n_vir, cache->rdm, cachedTwoRdm(occ),
                                     pair_of, pair_indices, h, eri, occ, v);
      };
      model.hessian_diagonal = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) {
        return pccdHessianDiagonalImpl(reps, bar, n_core, n_occ, n_vir, cache->rdm, cachedTwoRdm(occ),
                                       pair_of, pair_indices, h, eri, occ);
      };
    } else if constexpr (std::is_same_v<Eri, RiMoEri>) {
      // RI-direct Hessian-vector -- see makePnofModel's own identical branch / JK_only's own
      // comment / [[project-ri-hessian-neo-design]] Stage 5.
      if constexpr (std::is_same_v<T, std::complex<double>>) {
        // Same fock-caching fix as makePnofModel's own identical branch -- see its comment for
        // why (pccdFockMatrix does NOT depend on `v`, so rebuilding it per Hv call during NEO's
        // Davidson solve was pure waste).
        struct FockCache {
          std::vector<double> occ;
          Matrix<T> h;
          Matrix<T> fock;
          bool valid = false;
        };
        const auto fock_cache = std::make_shared<FockCache>();
        const auto cachedFock = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) -> const Matrix<T>& {
          const bool same_h = fock_cache->valid && fock_cache->h.rows() == h.rows() && fock_cache->h.cols() == h.cols() &&
                               [&] {
                                 for (std::size_t i = 0; i < h.rows(); ++i)
                                   for (std::size_t j = 0; j < h.cols(); ++j)
                                     if (fock_cache->h(i, j) != h(i, j)) return false;
                                 return true;
                               }();
          if (!fock_cache->valid || fock_cache->occ != occ || !same_h) {
            fock_cache->fock = pccdFockMatrix(h, eri, reps, bar, n_core, n_occ, n_vir, cache->rdm, occ);
            fock_cache->occ = occ;
            fock_cache->h = h;
            fock_cache->valid = true;
          }
          return fock_cache->fock;
        };
        model.hessian_diagonal = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) {
          return pccdHessianDiagonalImpl(reps, bar, n_core, n_occ, n_vir, cache->rdm, cachedTwoRdm(occ),
                                         pair_of, pair_indices, h, eri, occ);
        };
        model.hessian_vector = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ,
                                   const std::vector<double>& v) {
          const auto& full = cachedTwoRdm(occ);
          const auto& fock = cachedFock(h, eri, occ);
          return hartreeExchangeSigmaJointHessianVectorRi(h, eri.b(), n_total, occ, full.two_rdm_h,
                                                           full.two_rdm_x, fock, pair_of, full.two_rdm_l1,
                                                           full.two_rdm_l2, pair_indices, v);
        };
      }
    } else if constexpr (std::is_same_v<Eri, RiNonRelSpinMoEri>) {
      // NON_RELATIVISTIC's own RI type -- real T=double, same reasoning as makePnofModel's own
      // identical branch.
      if constexpr (std::is_same_v<T, double>) {
        struct FockCache {
          std::vector<double> occ;
          Matrix<T> h;
          Matrix<T> fock;
          bool valid = false;
        };
        const auto fock_cache = std::make_shared<FockCache>();
        const auto cachedFock = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) -> const Matrix<T>& {
          const bool same_h = fock_cache->valid && fock_cache->h.rows() == h.rows() && fock_cache->h.cols() == h.cols() &&
                               [&] {
                                 for (std::size_t i = 0; i < h.rows(); ++i)
                                   for (std::size_t j = 0; j < h.cols(); ++j)
                                     if (fock_cache->h(i, j) != h(i, j)) return false;
                                 return true;
                               }();
          if (!fock_cache->valid || fock_cache->occ != occ || !same_h) {
            fock_cache->fock = pccdFockMatrix(h, eri, reps, bar, n_core, n_occ, n_vir, cache->rdm, occ);
            fock_cache->occ = occ;
            fock_cache->h = h;
            fock_cache->valid = true;
          }
          return fock_cache->fock;
        };
        model.hessian_diagonal = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ) {
          return pccdHessianDiagonalImpl(reps, bar, n_core, n_occ, n_vir, cache->rdm, cachedTwoRdm(occ),
                                         pair_of, pair_indices, h, eri, occ);
        };
        model.hessian_vector = [=](const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ,
                                   const std::vector<double>& v) {
          const auto& full = cachedTwoRdm(occ);
          const auto& fock = cachedFock(h, eri, occ);
          return hartreeExchangeSigmaHessianVectorRi(h, eri.embeddedB(), n_total, occ, full.two_rdm_h,
                                                      full.two_rdm_x, fock, pair_of, full.two_rdm_l1,
                                                      full.two_rdm_l2, pair_indices, v);
        };
      }
    }
    model.hessian_vector_dense = [=](const Matrix<T>& h, const Tensor4<T>& eri,
                                     const std::vector<double>& occ, const std::vector<double>& v) {
      return pccdHessianVectorImpl(reps, bar, n_core, n_occ, n_vir, cache->rdm, cachedTwoRdm(occ),
                                   pair_of, pair_indices, h, eri, occ, v);
    };
    model.hessian_diagonal_dense = [=](const Matrix<T>& h, const Tensor4<T>& eri, const std::vector<double>& occ) {
      return pccdHessianDiagonalImpl(reps, bar, n_core, n_occ, n_vir, cache->rdm, cachedTwoRdm(occ),
                                     pair_of, pair_indices, h, eri, occ);
    };
    model.hessian_matrix = [=](const Matrix<T>& h, const Tensor4<T>& eri, const std::vector<double>& occ) {
      return pccdHessianMatrixImpl(reps, bar, n_core, n_occ, n_vir, cache->rdm, pair_indices, h, eri, occ);
    };
  }

  model.optimize_occupations = [=](const Matrix<T>& h, const Eri& eri, std::vector<double>& state) {
    const auto coeff = buildPccdCoefficients(h, eri, reps, bar, n_core, n_occ, n_vir);
    Matrix<double> t0(n_occ, n_vir, 0.0), z0(n_occ, n_vir, 0.0);
    // `state`: the flattened [t; z] warm start from the PREVIOUS macro-iteration's amplitude
    // solve (zero on the very first call -- a valid, if slower-converging, starting point).
    if (state.size() == 2 * n_occ * n_vir) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          t0(i, a) = state[i * n_vir + a];
          z0(i, a) = state[n_occ * n_vir + i * n_vir + a];
        }
      }
    }
    const auto t_result = solvePccdTAmplitudes(coeff, t0, amplitude_settings);
    const auto z_result = solvePccdZAmplitudes(coeff, t_result.t, z0, amplitude_settings);
    if (amplitude_settings.debug) {  // PCCD_DEBUG: amplitude-solve diagnostics (live file): size of the amplitudes, residuals, and for DIIS the root Newton reaches from the same start
      const auto max_abs = [](const Matrix<double>& m) {
        double v = 0.0;
        for (std::size_t k = 0; k < m.rows() * m.cols(); ++k) v = std::max(v, std::abs(m.data()[k]));
        return v;
      };
      const double e_corr = pccdCorrelationEnergy(coeff, t_result.t);
      std::ostringstream d;
      d << std::scientific << std::setprecision(3) << "pCCD amplitudes: t " << t_result.t_iterations << " its |R| = " << t_result.t_residual_norm
        << " max|t| = " << max_abs(t_result.t) << " E_corr = " << std::setprecision(10) << e_corr << std::setprecision(3)
        << "; z " << z_result.z_iterations << " its |R| = " << z_result.z_residual_norm << " max|z| = " << max_abs(z_result.z)
        << "; start max|t0| = " << max_abs(t0);
      if (amplitude_settings.solver == PccdAmplitudeSolver::kDiis) {
        PccdSettings newton = amplitude_settings;
        newton.solver = PccdAmplitudeSolver::kNewton;
        const auto t_newton = solvePccdTAmplitudes(coeff, t0, newton);
        double diff = 0.0;
        for (std::size_t k = 0; k < t0.rows() * t0.cols(); ++k) diff = std::max(diff, std::abs(t_newton.t.data()[k] - t_result.t.data()[k]));
        d << "; NEWTON from the same start: " << (t_newton.t_converged ? "converged" : "NOT converged") << " " << t_newton.t_iterations
          << " its max|t| = " << max_abs(t_newton.t) << " E_corr = " << std::setprecision(10) << pccdCorrelationEnergy(coeff, t_newton.t)
          << std::setprecision(3) << " max|t_DIIS - t_NEWTON| = " << diff;
      }
      progress(d.str());
    }
    const PccdRdm rdm = buildPccdRdm(t_result.t, z_result.z);
    cache->rdm = rdm;
    cache->valid = true;

    std::vector<double> occ(n_total, 0.0);
    for (std::size_t a = 0; a < n_core; ++a) occ[reps[a]] = occ[bar[a]] = 1.0;
    for (std::size_t i = 0; i < n_occ; ++i) occ[reps[n_core + i]] = occ[bar[n_core + i]] = rdm.n_occ[i];
    for (std::size_t a = 0; a < n_vir; ++a) {
      occ[reps[n_core + n_occ + a]] = occ[bar[n_core + n_occ + a]] = rdm.n_vir[a];
    }

    state.assign(2 * n_occ * n_vir, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        state[i * n_vir + a] = t_result.t(i, a);
        state[n_occ * n_vir + i * n_vir + a] = z_result.z(i, a);
      }
    }

    const double electronic_energy =
        pccdReferenceEnergy(coeff) + pccdCorrelationEnergy(coeff, t_result.t);
    const bool converged = t_result.t_converged && z_result.z_converged;
    const int iterations = t_result.t_iterations + z_result.z_iterations;
    std::string warning = t_result.warning;
    if (!z_result.warning.empty() && z_result.warning != warning) warning += (warning.empty() ? "" : " | ") + z_result.warning;
    return RdmftOccupationResult{occ, electronic_energy, converged, iterations, warning};
  };
  return model;
}

// =====================================================================
// ADAM problem over the orbital rotations
// =====================================================================

namespace {

// Trial and best integrals in the ROTATED basis, plus the cumulative
// rotation matrices (C_new = C_start * U_total) -- occupations fixed.
template <typename T, typename Eri>
class RotationProblem : public AdamProblem<T> {
 public:
  // `n_negative` (default 0, C4_DHF only): excludes every pair touching the negative-energy
  // branch's first n_negative indices from the rotation entirely -- see lowerPairs' own comment.
  RotationProblem(const RdmftModel<T, Eri>& model, const Matrix<T>& h, const Eri& eri,
                  const std::vector<std::size_t>& spin_partner = {}, std::size_t n_negative = 0)
      : model_(model), n_(h.rows()),
        pairs_(excludeNegative(adamPairIndices(h.rows(), false), n_negative)), h_t_(h), eri_t_(eri),
        h_b_(h), eri_b_(eri), u_t_(h.rows(), h.rows(), T{}), u_b_(h.rows(), h.rows(), T{}),
        ukb_pending_(h.rows(), h.rows(), T{}), ukb_pending_b_(h.rows(), h.rows(), T{}) {
    for (std::size_t i = 0; i < n_; ++i) u_t_(i, i) = u_b_(i, i) = ukb_pending_(i, i) = ukb_pending_b_(i, i) = T(1.0);
    if (!spin_partner.empty()) {
      // twin[I] = index of the pair (P p, P q) when it is again a p > q pair (a same-spin pair's
      // twin); spin-mixing pairs map to a swapped pair and are left alone (their gradient is
      // exactly zero by Sz symmetry).
      std::vector<long> index(n_ * n_, -1);
      for (std::size_t i = 0; i < pairs_.size(); ++i) index[pairs_[i].first * n_ + pairs_[i].second] = static_cast<long>(i);
      twin_.assign(pairs_.size(), -1);
      for (std::size_t i = 0; i < pairs_.size(); ++i) {
        const std::size_t pp = spin_partner[pairs_[i].first], qq = spin_partner[pairs_[i].second];
        if (pp > qq) twin_[i] = index[pp * n_ + qq];
      }
    }
  }
  void setOccupations(const std::vector<double>& occ) { occ_ = occ; saddle_g_.reset(); }
  // ADAM_NEO min-max: the descent-ascent view (merit, flipped/scaled gradient) is on only while ADAM drives; NEO needs the true energy.
  void setSaddleActive(bool active) { saddle_active_ = active; saddle_g_.reset(); }
  // Min-max stage driven by ADAM (SaddleStage::use_adam): `scale[I]` > 0 marks pair I as a maximization direction (an occupied
  // positive x negative-energy rotation) with electron-positron curvature ~ `scale[I]`; its gradient enters ADAM sign-flipped and
  // divided by sqrt(scale), and its step is divided by sqrt(scale) again (ADAM runs in the variables sqrt(scale) kappa, where all
  // curvatures are O(1) and a fixed-size ADAM step no longer overshoots the stiff direction). While active energy() returns the
  // merit 0.5 |scaled gradient|^2 -- the energy is not monotone along a descent-ascent path, so "best so far" needs another measure.
  void setSaddleScales(std::vector<double> scale) {
    saddle_scale_ = std::move(scale);
    saddle_active_ = true;
    saddle_g_.reset();
  }
  std::size_t dimension() const override { return pairs_.size(); }
  // FUNCTIONAL_DIRECT_4C (model_.ukb_direct_fock set, C4_SPINOR only): energy()/gradient() build
  // the generalized Fock DIRECTLY from UKB AO integrals at the CURRENT trial orbitals
  // (c_current = model_.ukb_direct_c0 * u_t_) instead of reading it off eri_t_ -- see this class's
  // own header comment and rotate()'s for why eri_t_ itself is NOT kept up to date while this is
  // active. The build is cached (ukbEnsureBuilt) so one call to energy() immediately followed by
  // one call to gradient() at the SAME trial point (exactly how AdamOptimizer::run uses this
  // class) pays for it only once.
  bool ukbDirect() const { return static_cast<bool>(model_.ukb_direct_fock); }
  double energy() override {
    if (saddle_active_) {
      double merit = 0.0;
      for (const T& x : gradient()) merit += 0.5 * std::norm(std::complex<double>(x));
      return merit;
    }
    if (ukbDirect()) {
      ukbEnsureBuilt();
      // Classic double-counting trace identity E = 0.5 * sum_q [occ[q]*Re(h(q,q)) + Re(F(q,q))] --
      // verified this session (standalone probe against HartreeExchangeGradient.cpp's own
      // hartreeExchangeFockMatrix/hartreeExchangeEnergy, random non-symmetric two_rdm_h/x/l1/l2
      // data, with and without the l1/l2 term) to float precision; see RdmftModel::ukb_direct_fock's
      // own comment. `h_t_` is exactly dagger(c_current) * h_rkb * c_current here (NOT an
      // approximation): it starts as dagger(ukb_direct_c0) * h_rkb * ukb_direct_c0 and every
      // rotate() step keeps applying the SAME u on both sides that u_t_ accumulates, so the two
      // stay mathematically identical throughout, without ever needing h_rkb directly in this class.
      double e = 0.0;
      for (std::size_t q = 0; q < n_; ++q) e += 0.5 * (occ_[q] * std::real(h_t_(q, q)) + std::real((*ukb_cached_f_)(q, q)));
      return e;
    }
    return model_.energy(h_t_, eri_t_, occ_);
  }
  std::vector<T> gradient() override {
    if (saddle_active_) {
      if (!saddle_g_) saddle_g_ = rawGradient();
      std::vector<T> g = *saddle_g_;
      for (std::size_t i = 0; i < g.size(); ++i) {
        const double s = saddle_scale_[i];
        g[i] = s > 0.0 ? -g[i] / std::sqrt(s) : (s < 0.0 ? T(0.0) : g[i]);  // s < 0: frozen direction
      }
      return g;
    }
    return rawGradient();
  }
  std::vector<T> rawGradient() {
    std::vector<T> g = rawGradientImpl();
    if (detProbeEnabled()) {
      static int calls = 0;
      detHash(("ADAM gradient " + std::to_string(calls++)).c_str(), g.data(), g.size() * sizeof(T));
    }
    return g;
  }
  std::vector<T> rawGradientImpl() {
    std::vector<T> g;
    if (ukbDirect()) {
      ukbEnsureBuilt();
      g = adamGradientVector(orbitalGradient(*ukb_cached_f_), pairs_);
    } else {
      g = adamGradientVector(model_.gradient(h_t_, eri_t_, occ_), pairs_);
    }
    if (!twin_.empty()) {
      const std::vector<T> raw = g;
      for (std::size_t i = 0; i < g.size(); ++i) {
        if (twin_[i] >= 0) g[i] = T(0.5) * (raw[i] + raw[static_cast<std::size_t>(twin_[i])]);
      }
    }
    return g;
  }
  void rotate(const std::vector<T>& step) override {
    if (detProbeEnabled()) {
      static int calls = 0;
      detHash(("ADAM step " + std::to_string(calls++)).c_str(), step.data(), step.size() * sizeof(T));
    }
    if (saddle_active_) {
      std::vector<T> kappa = step;
      for (std::size_t i = 0; i < kappa.size(); ++i)
        if (saddle_scale_[i] > 0.0) kappa[i] = kappa[i] / std::sqrt(saddle_scale_[i]);
        else if (saddle_scale_[i] < 0.0) kappa[i] = T(0.0);
      applyOrthogonal(spinorRotationMatrix(adamKappaMatrix(n_, pairs_, kappa)));
      return;
    }
    applyOrthogonal(spinorRotationMatrix(adamKappaMatrix(n_, pairs_, step)));
  }
  void applyOrthogonal(const Matrix<T>& u) {
    // h_t_ is ALWAYS kept exactly up to date (a plain n x n rotation, O(n^3) -- cheap relative to
    // the UKB-direct Fock build itself, so there is nothing to gain by deferring it, unlike eri_t_
    // below) -- both for the non-UKB-direct path's own model_.energy/gradient calls AND for
    // energy()'s own double-counting trace identity above.
    h_t_ = oneElectronRotated(h_t_, u);
    u_t_ = u_t_ * u;
    saddle_g_.reset();
    if (detProbeEnabled()) {
      static int calls = 0;
      detHashMatrix(("ADAM rotation u " + std::to_string(calls) + " / h after " + std::to_string(calls)).c_str(), h_t_);
      ++calls;
    }
    if (ukbDirect()) {
      // eri_t_ is NOT rotated here -- nothing reads it until syncIntegrals() is called (right
      // after this ADAM run finishes, by runFullOptimization), which is the entire point: the
      // expensive O(n^5) rotateEri (dense) / O(n_chol n^2) (Cholesky) is paid ONCE per
      // macro-iteration instead of once per ADAM step. `ukb_pending_` accumulates exactly what
      // syncIntegrals() still owes eri_t_.
      ukb_pending_ = ukb_pending_ * u;
      ukb_cached_f_.reset();
    } else {
      eri_t_ = rotateEri(eri_t_, u);
    }
  }
  void saveBest() override {
    h_b_ = h_t_; eri_b_ = eri_t_; u_b_ = u_t_;
    if (ukbDirect()) ukb_pending_b_ = ukb_pending_;
  }
  void restoreBest() override {
    h_t_ = h_b_; eri_t_ = eri_b_; u_t_ = u_b_;
    saddle_g_.reset();
    if (ukbDirect()) { ukb_pending_ = ukb_pending_b_; ukb_cached_f_.reset(); }
  }
  // FUNCTIONAL_DIRECT_4C only: brings eri_t_ up to date with every rotate() call since the last
  // sync (or construction). A no-op otherwise. Must be called before anything downstream (the REST
  // of the macro loop: occupation re-optimization, logging, the final checks) reads eri() --
  // runFullOptimization calls this immediately after every adam.run()/AdamOptimizer::run()
  // returns, exactly once per macro-iteration.
  void syncIntegrals() {
    if (!ukbDirect()) return;
    eri_t_ = rotateEri(eri_t_, ukb_pending_);
    for (std::size_t i = 0; i < n_; ++i)
      for (std::size_t j = 0; j < n_; ++j) ukb_pending_(i, j) = (i == j) ? T(1.0) : T(0.0);
  }
  const Matrix<T>& h() const { return h_t_; }
  const Eri& eri() const { return eri_t_; }
  const Matrix<T>& totalRotation() const { return u_t_; }
  const std::vector<Pair>& pairs() const { return pairs_; }

 private:
  void ukbEnsureBuilt() {
    if (ukb_cached_f_) return;
    const Matrix<T> c_current = model_.ukb_direct_c0 * u_t_;
    ukb_cached_f_ = model_.ukb_direct_fock(c_current, occ_);
  }
  const RdmftModel<T, Eri>& model_;
  std::size_t n_;
  std::vector<Pair> pairs_;
  std::vector<double> occ_;
  Matrix<T> h_t_;
  Eri eri_t_;
  Matrix<T> h_b_;
  Eri eri_b_;
  Matrix<T> u_t_, u_b_;
  Matrix<T> ukb_pending_, ukb_pending_b_;
  std::optional<Matrix<T>> ukb_cached_f_;
  std::vector<long> twin_;
  bool saddle_active_ = false;
  std::vector<double> saddle_scale_;
  std::optional<std::vector<T>> saddle_g_;  // raw gradient at the current trial point (energy() and gradient() share it)
};

// =====================================================================
// NEO problem over the orbital rotations
// =====================================================================

// Trial integrals and the cumulative rotation, in the JOINT real parametrization NEO.h expects
// (Utils/NEO.h: T = double, real orbitals directly for NON_REL; the real [t;y] joint vector,
// Hessian_opt/OrbitalGradient.h's own convention, for X2C's complex spinors -- see NEO.h's own
// note that this IS its intended use of T = double). Works for `Eri = Tensor4<Scalar>` AND
// `Eri = CholeskyEri<Scalar>` (RdmftModel::hessian_vector is set for both -- see
// FullOptimization.h). `Scalar` is the integrals' own scalar type (double for NON_REL,
// complex<double> for X2C); `dimension()` is pairs_.size() (NON_REL) or 2*pairs_.size() (X2C).
//
// NOTE (NON_REL, spin_partner): unlike RotationProblem, this does NOT average the alpha/beta twin
// gradient entries the way ADAM does. It relies instead on the underlying physics: a spin-
// restricted (Sz-conserving) starting point has IDENTICAL gradient/Hessian-action on a pure-alpha
// pair and its pure-beta twin, and exactly zero on a spin-mixing pair, so a trajectory that starts
// there stays there analytically. The end-of-run final test (spin symmetry of h/eri) still checks
// this rather than assuming it -- unlike ADAM's per-parameter normalization, NEO's Newton step has
// no mechanism that would spontaneously BREAK an exact tie, but a degenerate Davidson eigenvector
// choice in principle could; a genuine spin-restricted NEO problem (a "SpinRestriction" analogous
// to Utils/KramersRestriction.h) would remove even that risk and is a natural follow-up if the
// final test ever shows drift.
// A THIN wrapper, not a second state holder: it reads/rotates the SAME RotationProblem the ADAM
// branch would use (h()/eri()/pairs() for reading, rotate() -- via the identical adamKappaMatrix
// per-pair convention adamPairIndices/hessianPairIndices already share -- for the one-shot commit
// accept() needs), so `problem.totalRotation()`/`h()`/`eri()` stay the SINGLE source of truth the
// rest of runFullOptimization (occupation re-optimization, the final tests) already reads,
// whichever optimizer actually advanced them. Only trialEnergy() needs its own (non-mutating)
// rotation -- built with the SAME oneElectronRotated/rotateEri pair RotationProblem::rotate()
// itself uses (Tensor4: exact O(n^5); CholeskyEri: rotates the vectors), rather than the
// Tensor4-only rotateIntegralsExact -- since NEO must be able to try a step without committing it.
template <typename Scalar, typename Eri>
class NeoOrbitalProblem : public NeoProblem<double> {
 public:
  NeoOrbitalProblem(const RdmftModel<Scalar, Eri>& model, RotationProblem<Scalar, Eri>& problem)
      : model_(model), problem_(problem) {}
  void setOccupations(const std::vector<double>& occ) {
    occ_ = occ;
    g0_valid_ = false;
  }
  std::size_t dimension() const override {
    return std::is_same_v<Scalar, double> ? problem_.pairs().size() : 2 * problem_.pairs().size();
  }
  // Min-max stage guard (setEnergyFloor): the min-max energy lies slightly ABOVE the no-pair minimum, so a TRIAL point far below it is a
  // variational collapse into the negative-energy sea (seen from a not fully converged no-pair start: a Newton step along a flat direction
  // rotates occupied spinors into the negative-energy ones and the energy runs away to -1e4 Ha). trialEnergy() reports such a point as a very
  // high energy, so the trust region rejects the step and shrinks (guarding energy() instead is wrong: by then the step has been accepted).
  void setEnergyFloor(double floor) { energy_floor_ = floor; }
  double energy() override { return model_.energy(problem_.h(), problem_.eri(), occ_); }
  int floorRejections() const { return floor_rejections_; }
  // Frozen parameters (size = dimension(), nonzero = frozen; empty = none): the min-max stage freezes the rotations between UNOCCUPIED
  // positive-energy spinors and negative-energy ones. At fixed occupations they cost no energy (gradient and curvature ~ 0, flat), so the Newton
  // step g/lambda along them is huge; it mixes negative-energy character into the virtual orbitals, and the next occupation re-optimization fills
  // them and the energy collapses. Frozen entries get zero gradient, zero Hessian action and zero step.
  void setFrozen(std::vector<char> frozen) { frozen_ = std::move(frozen); }
  std::vector<double> gradient() override {
    g0_ = jointOrbitalGradient(model_.gradient(problem_.h(), problem_.eri(), occ_), problem_.pairs());
    zeroFrozen(g0_);
    g0_valid_ = true;
    return g0_;
  }
  std::vector<double> hessianVector(const std::vector<double>& v_in) override {
    std::vector<double> v = v_in;
    zeroFrozen(v);
    std::vector<double> w;
    if constexpr (!kIsCholesky<Eri>) {
      if (!model_.hessian_vector) {
        throw std::runtime_error("NeoOrbitalProblem: the model has no hessian_vector");
      }
      w = model_.hessian_vector(problem_.h(), problem_.eri(), occ_, v);
    } else {
      // Cholesky vectors: NO dense tensor. H*v is obtained matrix-free from the gradient (see
      // finiteDifferenceHessianVector), O(N_chol n^3) per product.
      w = finiteDifferenceHessianVector(v);
    }
    zeroFrozen(w);
    return w;
  }

  // Matrix-free Hessian-vector product for integrals held ONLY as Cholesky vectors: a central
  // difference of the orbital gradient along v, evaluated on the vectors rotated by exp(-/+ eta K(v)),
  // plus the exponential-map correction. With U(d) = exp(-K(d)) and the rotations composed in the
  // moving frame (C -> C U(d) U(eps), which is how accept() and trialEnergy() rotate), the LOCAL
  // gradient g_loc(d) = dE(U(d)U(eps))/d eps satisfies grad_kappa f = A(kappa)^T g_loc, A = 1 +
  // ad_K/2 + ..., so the symmetric Hessian of f(kappa) = E(exp(-K(kappa))) -- the operator the analytic
  // hessian_vector applies -- is
  //     (H v)_i = d/d eta g_loc(eta v)_i  -  (1/2) [K(v), G]_{p_i q_i},     G = K(g0)
  // (real part -> t, imaginary part -> y for complex spinors). The first term is the finite
  // difference. O(N_chol n^3) per product (two vector rotations and two gradients), n^2 memory -- no
  // n^4 object and no per-step cache.
  std::vector<double> finiteDifferenceHessianVector(const std::vector<double>& v) {
    constexpr double kRotation = 1e-4;  // rotation "length" eta*|v| of the difference step
    const std::size_t dim = v.size();
    double vnorm = 0.0;
    for (double x : v) vnorm += x * x;
    vnorm = std::sqrt(vnorm);
    std::vector<double> w(dim, 0.0);
    if (vnorm == 0.0) return w;
    const double eta = kRotation / vnorm;
    const auto gradient_at = [&](double sign) {
      std::vector<double> d(dim);
      for (std::size_t i = 0; i < dim; ++i) d[i] = sign * eta * v[i];
      const auto u = spinorRotationMatrix(buildKappa(d));
      const auto h_trial = oneElectronRotated(problem_.h(), u);
      const auto eri_trial = rotateEri(problem_.eri(), u);
      return jointOrbitalGradient(model_.gradient(h_trial, eri_trial, occ_), problem_.pairs());
    };
    const std::vector<double> g_plus = gradient_at(+1.0), g_minus = gradient_at(-1.0);
    for (std::size_t i = 0; i < dim; ++i) w[i] = (g_plus[i] - g_minus[i]) / (2.0 * eta);
    if (!g0_valid_) gradient();
    const Matrix<Scalar> kv = buildKappa(v), gh = buildKappa(g0_);
    const Matrix<Scalar> kg = kv * gh, gk = gh * kv;  // [K(v), G] = kg - gk
    const auto& pairs = problem_.pairs();
    for (std::size_t i = 0; i < pairs.size(); ++i) {
      const auto& [p, q] = pairs[i];
      const std::complex<double> c(kg(p, q) - gk(p, q));
      w[i] -= 0.5 * c.real();
      if constexpr (!std::is_same_v<Scalar, double>) w[pairs.size() + i] -= 0.5 * c.imag();
    }
    return w;
  }

  // DEBUG: analytic (dense-tensor) vs finite-difference Hessian-vector product at the current point,
  // for Cholesky vectors. Returns {max |analytic - fd|, max |analytic|}.
  std::pair<double, double> compareHessianVector(const std::vector<double>& v) {
    if constexpr (!kIsCholesky<Eri>) {
      return {0.0, 0.0};
    } else {
      const Tensor4<Scalar> dense = problem_.eri().toDense();
      const std::vector<double> analytic = model_.hessian_vector_dense(problem_.h(), dense, occ_, v);
      const std::vector<double> fd = finiteDifferenceHessianVector(v);
      double diff = 0.0, scale = 0.0;
      for (std::size_t i = 0; i < v.size(); ++i) {
        diff = std::max(diff, std::abs(analytic[i] - fd[i]));
        scale = std::max(scale, std::abs(analytic[i]));
      }
      return {diff, scale};
    }
  }
  // Diagonal of the Hessian the Hessian-vector product applies: NEO's Davidson preconditioner
  // (without it the unpreconditioned solve needs 150+ Hessian products per step on CO/cc-pVDZ).
  // O(n_pairs) elements, so cheap next to ONE hessianVector() call. Empty if the model has none.
  std::vector<double> hessianDiagonal() override {
    if constexpr (!kIsCholesky<Eri>) {
      if (!model_.hessian_diagonal) return {};
      return frozenDiagonal(model_.hessian_diagonal(problem_.h(), problem_.eri(), occ_));
    } else {
      // Cholesky vectors: O(n_pairs) elements, each O(N_chol) per integral access -- cheap next to one
      // Hessian-vector product, and no dense tensor.
      if (!model_.hessian_diagonal) return {};
      return frozenDiagonal(model_.hessian_diagonal(problem_.h(), problem_.eri(), occ_));
    }
  }
  double trialEnergy(const std::vector<double>& d_in) override {
    std::vector<double> d = d_in;
    zeroFrozen(d);
    const auto u = spinorRotationMatrix(buildKappa(d));
    const auto h_trial = oneElectronRotated(problem_.h(), u);
    const auto eri_trial = rotateEri(problem_.eri(), u);
    const double e = model_.energy(h_trial, eri_trial, occ_);
    if (e < energy_floor_) {
      ++floor_rejections_;
      return 1.0e6;
    }
    return e;
  }
  void accept(const std::vector<double>& d_in) override {
    std::vector<double> d = d_in;
    zeroFrozen(d);
    problem_.rotate(toStep(d));
    // RI-direct Hessian wiring (ukbDirect()&&ukb_direct_ri, see
    // [[project-ri-hessian-neo-design]] Stage 5): `rotate()` DEFERS eri_t_'s own rotation while
    // ukbDirect() (the whole point of that deferral is to amortize the EXPENSIVE dense/Cholesky
    // integral rotation across many ADAM steps) -- but `energy()`/`gradient()`/`hessianVector()`/
    // `trialEnergy()` above all read `problem_.eri()` DIRECTLY (unlike RotationProblem's own
    // ADAM-facing energy()/gradient(), which route through `ukb_direct_fock` instead and never
    // see eri_t_ at all), so without this, every one of those calls after the FIRST accept()
    // would silently read a STALE eri. A no-op whenever !ukbDirect() (unchanged behavior for every
    // already-shipped NEO case) -- NEO never reached a ukbDirect()==true model before this RI
    // wiring (Input.cpp already blocks FUNCTIONAL_DIRECT_4C+NEO), so this was dormant, not
    // previously relied upon. For RI specifically the extra sync is cheap (RiMoEri::rotated() is
    // O(n_aux*n^2), same cost class as the Hessian-vector's own per-call cost), so paying it once
    // per accepted Newton step (not once per ADAM step) is not a performance concern.
    problem_.syncIntegrals();
    g0_valid_ = false;  // the point moved
  }

 private:
  Matrix<Scalar> buildKappa(const std::vector<double>& x) const {
    const auto& pairs = problem_.pairs();
    Matrix<Scalar> kappa(problem_.h().rows(), problem_.h().rows(), Scalar{});
    for (std::size_t i = 0; i < pairs.size(); ++i) {
      const auto& [p, q] = pairs[i];
      if constexpr (std::is_same_v<Scalar, double>) {
        kappa(p, q) = x[i];
        kappa(q, p) = -x[i];
      } else {
        const Scalar z(x[i], x[pairs.size() + i]);
        kappa(p, q) = z;
        kappa(q, p) = -std::conj(z);
      }
    }
    return kappa;
  }
  std::vector<Scalar> toStep(const std::vector<double>& d) const {
    const auto& pairs = problem_.pairs();
    std::vector<Scalar> step(pairs.size());
    for (std::size_t i = 0; i < pairs.size(); ++i) {
      if constexpr (std::is_same_v<Scalar, double>) {
        step[i] = d[i];
      } else {
        step[i] = Scalar(d[i], d[pairs.size() + i]);
      }
    }
    return step;
  }

  void zeroFrozen(std::vector<double>& x) const {
    for (std::size_t i = 0; i < frozen_.size() && i < x.size(); ++i)
      if (frozen_[i]) x[i] = 0.0;
  }
  std::vector<double> frozenDiagonal(std::vector<double> diag) const {
    for (std::size_t i = 0; i < frozen_.size() && i < diag.size(); ++i)
      if (frozen_[i]) diag[i] = 1.0;  // keeps the Davidson preconditioner finite; the entry never carries weight
    return diag;
  }
  std::vector<char> frozen_;
  double energy_floor_ = -std::numeric_limits<double>::infinity();
  int floor_rejections_ = 0;
  const RdmftModel<Scalar, Eri>& model_;
  RotationProblem<Scalar, Eri>& problem_;
  std::vector<double> occ_;
  std::vector<double> g0_;  // gradient at the current point (for the exponential-map correction of the FD product)
  bool g0_valid_ = false;
};

// The (pure-alpha-index, pure-beta-twin-index) pairs of pairs, one entry per orbit, canonically
// ordered (alpha < beta): SAME twin relation as RotationProblem's own `twin_` (spin_partner maps
// each half rigidly onto the other, preserving p>q order within a pure pair), just returned as a
// list instead of consumed inline. A spin-mixing pair (one index alpha, one beta) has no orbit --
// left out entirely, matching that its gradient/Hessian-action is exactly zero by Sz symmetry.
std::vector<std::pair<std::size_t, std::size_t>> spinOrbits(
    const std::vector<Pair>& pairs, const std::vector<std::size_t>& spin_partner) {
  const std::size_t n = spin_partner.size();
  std::vector<long> index(n * n, -1);
  for (std::size_t i = 0; i < pairs.size(); ++i) index[pairs[i].first * n + pairs[i].second] = static_cast<long>(i);
  std::vector<std::pair<std::size_t, std::size_t>> orbits;
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    const std::size_t pp = spin_partner[pairs[i].first], qq = spin_partner[pairs[i].second];
    if (pp > qq) {
      const long twin = index[pp * n + qq];
      if (twin >= 0 && i < static_cast<std::size_t>(twin)) orbits.emplace_back(i, static_cast<std::size_t>(twin));
    }
  }
  return orbits;
}

// Q^T H Q for the spin-restricted sector (see SpinRestrictedNeoProblem): Q's columns are (e_alpha + e_beta)/sqrt(2) per
// tied pair, H the dense real Hessian over the full pair list.
Matrix<double> contractSpinRestricted(const Matrix<double>& hessian, const std::vector<std::pair<std::size_t, std::size_t>>& orbits) {
  const std::size_t m = orbits.size();
  Matrix<double> out(m, m, 0.0);
  for (std::size_t k = 0; k < m; ++k)
    for (std::size_t l = 0; l < m; ++l) {
      out(k, l) = 0.5 * (hessian(orbits[k].first, orbits[l].first) + hessian(orbits[k].first, orbits[l].second) +
                         hessian(orbits[k].second, orbits[l].first) + hessian(orbits[k].second, orbits[l].second));
    }
  return out;
}

// NEO in the spin-restricted (Sz-conserving) sector for NON_REL, the T=double analogue of
// Utils/KramersRestriction.h's KramersNeoProblem: an ISOMETRIC embedding Q (Q^T Q = 1) tying each
// pure-alpha pair to its pure-beta twin with EQUAL weight 1/sqrt(2) (no signs -- unlike Kramers
// orbits, real orbitals have no y and the two twins are related by nothing more than a spin swap),
// so every accepted step is exactly alpha/beta-symmetric by construction, closing the gap ADAM's
// own per-parameter gradient AVERAGING only approximates (see NeoOrbitalProblem's own header
// comment: without this wrapper the end-of-run spin-symmetry test can fail by ~1e-6, confirmed on
// water_muller_as_full_optimization.inp with ORBITAL_OPTIMIZER NEO).
class SpinRestrictedNeoProblem : public NeoProblem<double> {
 public:
  SpinRestrictedNeoProblem(NeoProblem<double>& full, std::vector<std::pair<std::size_t, std::size_t>> orbits)
      : full_(full), orbits_(std::move(orbits)) {}
  std::size_t dimension() const override { return orbits_.size(); }
  double energy() override { return full_.energy(); }
  std::vector<double> gradient() override { return contract(full_.gradient()); }
  std::vector<double> hessianVector(const std::vector<double>& v) override {
    return contract(full_.hessianVector(expand(v)));
  }
  // Preconditioner only: the reduced diagonal is (H_aa + H_bb)/2 + H_ab; the alpha-beta cross term
  // H_ab is dropped (same approximation as KramersRestriction::contractDiagonal), which affects
  // only the convergence rate of the Davidson solve, never its result.
  std::vector<double> hessianDiagonal() override {
    const std::vector<double> d = full_.hessianDiagonal();
    if (d.empty()) return {};
    std::vector<double> reduced(orbits_.size());
    for (std::size_t k = 0; k < orbits_.size(); ++k) reduced[k] = 0.5 * (d[orbits_[k].first] + d[orbits_[k].second]);
    return reduced;
  }
  double trialEnergy(const std::vector<double>& d) override { return full_.trialEnergy(expand(d)); }
  void accept(const std::vector<double>& d) override { full_.accept(expand(d)); }

 private:
  std::vector<double> expand(const std::vector<double>& reduced) const {
    std::vector<double> full(full_.dimension(), 0.0);
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    for (std::size_t k = 0; k < orbits_.size(); ++k) {
      full[orbits_[k].first] = kInvSqrt2 * reduced[k];
      full[orbits_[k].second] = kInvSqrt2 * reduced[k];
    }
    return full;
  }
  std::vector<double> contract(const std::vector<double>& full) const {
    std::vector<double> reduced(orbits_.size());
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    for (std::size_t k = 0; k < orbits_.size(); ++k) {
      reduced[k] = kInvSqrt2 * (full[orbits_[k].first] + full[orbits_[k].second]);
    }
    return reduced;
  }

  NeoProblem<double>& full_;
  std::vector<std::pair<std::size_t, std::size_t>> orbits_;
};

// Kramers-structure deviations (Utils/KramersPairing.h) for either scalar type (complex only used).
template <typename T>
double timeReversalDeviation(const Matrix<T>& m) {
  Matrix<std::complex<double>> c(m.rows(), m.cols());
  for (std::size_t p = 0; p < m.rows(); ++p)
    for (std::size_t q = 0; q < m.cols(); ++q) c(p, q) = std::complex<double>(m(p, q));
  return kramersOneBodyDeviation(c);
}

template <typename T>
std::pair<double, double> twoBodyTimeReversalDeviation(const Tensor4<T>& eri) {
  Tensor4<std::complex<double>> c(eri.dim0(), eri.dim1(), eri.dim2(), eri.dim3());
  for (std::size_t a = 0; a < eri.dim0(); ++a)
    for (std::size_t b = 0; b < eri.dim1(); ++b)
      for (std::size_t x = 0; x < eri.dim2(); ++x)
        for (std::size_t d = 0; d < eri.dim3(); ++d) c(a, b, x, d) = std::complex<double>(eri(a, b, x, d));
  double scale = 0.0;
  const double dev = kramersTwoBodyDeviation(c, &scale);
  return {dev, scale};
}

template <typename T>
Matrix<T> generatorMatrix(std::size_t n, std::size_t p, std::size_t q, double t, double y) {
  Matrix<T> k(n, n, T{});
  k(p, q) = T(t);
  k(q, p) = T(-t);
  if constexpr (!std::is_same_v<T, double>) {
    k(p, q) += std::complex<double>(0.0, y);
    k(q, p) += std::complex<double>(0.0, y);
  }
  return k;
}

template <typename T>
constexpr std::size_t g0_size_for_check(std::size_t n_pairs) { return std::is_same_v<T, double> ? n_pairs : 2 * n_pairs; }

// Part (a): validation of the pieces the macro loop relies on.
template <typename T, typename Eri>
bool runChecks(const Matrix<T>& h, const Eri& eri, const std::vector<double>& occ,
               const RdmftModel<T, Eri>& model, bool kramers, const std::vector<std::size_t>& spin_partner,
               std::ostream& log, std::size_t n_negative = 0, bool check_hessian_diagonal = false, bool debug = false,
               double roundoff_scale = 0.0) {
  const std::size_t n = h.rows();
  const auto pairs = lowerPairs(n, n_negative);
  bool ok = true;
  auto verdict = [&](bool pass, const std::string& what) {
    log << "    [" << (pass ? "PASS" : "FAIL") << "] " << what << "\n";
    ok = ok && pass;
  };
  const Matrix<T> g0 = model.gradient(h, eri, occ);
  const auto joint_gradient = jointOrbitalGradient(g0, pairs);
  double g_max = 0.0;
  for (double v : joint_gradient) g_max = std::max(g_max, std::abs(v));
  log << std::scientific << std::setprecision(2);
  log << "    max |orbital gradient entry| at the start: " << g_max << "\n";
  // FUNCTIONAL_DIRECT_4C/RI_4C: an always-on (not DEBUG-gated -- cheap, one extra GenFock build)
  // in-situ cross-check that the alternate (UKB-AO-integral-direct, or RI) gradient this run will
  // actually use agrees with the ordinary stored-tensor one, on THIS system's real integrals (not
  // just the standalone toy bases this scheme was validated on this session) -- at the identity
  // rotation, c_current = model.ukb_direct_c0 exactly. FUNCTIONAL_DIRECT_4C recomputes the SAME
  // exact integrals a different way, so agreement there should be ~machine precision; RI_4C
  // introduces a genuine (small) density-fitting approximation, so a somewhat looser but still
  // tiny deviation there is EXPECTED, not a bug -- the printed deviation is diagnostic either way.
  if (model.ukb_direct_fock) {
    const Matrix<T> f_ukb = model.ukb_direct_fock(model.ukb_direct_c0, occ);
    const Matrix<T> g_ukb = orbitalGradient(f_ukb);
    double ukb_dev = 0.0, ukb_scale = 0.0;
    for (const auto& [p, q] : pairs) {
      ukb_dev = std::max(ukb_dev, std::abs(std::complex<double>(g_ukb(p, q) - g0(p, q))));
      ukb_scale = std::max(ukb_scale, std::abs(std::complex<double>(g0(p, q))));
    }
    log << "    FUNCTIONAL_DIRECT_4C/RI_4C: max |alternate-source gradient - stored-tensor gradient| = "
        << ukb_dev << " (max |gradient| = " << ukb_scale << ")\n";
    // FUNCTIONAL_DIRECT_4C recomputes the SAME exact integrals a different way (tight 1e-6
    // ABSOLUTE bound, float-roundoff scale expected); RI_4C is a genuine density-fitting
    // approximation (looser 1e-3 RELATIVE bound -- see RdmftModel::ukb_direct_ri's own comment
    // for the observed ~2e-4 relative level this leaves headroom above).
    const double tol = model.ukb_direct_ri ? 1e-3 * std::max(1.0, ukb_scale) : 1e-6 * std::max(1.0, ukb_scale);
    verdict(ukb_dev <= tol,
            model.ukb_direct_ri
                ? "RI orbital gradient matches the ordinary stored-tensor one within RI's own expected "
                  "approximation level (1e-3 relative)"
                : "UKB-direct orbital gradient matches the ordinary stored-tensor one to 1e-6");
  }
  if (debug && model.symmetric_shortcut_energy) {
    // The occupation optimizer minimizes the pair-symmetric shortcut energy, the orbital
    // stage the full two-RDM energy whose derivative is the gradient: they must be the same
    // functional, else the two alternating stages would optimize different things.
    const double e_full = model.energy(h, eri, occ);
    const double e_sym = model.symmetric_shortcut_energy(h, eri, occ);
    log << "    energy of the orbital stage (full two-RDM) against the occupation optimizer's (pair-symmetric):\n";
    printEnergyLine(log, 6, "Full two-RDM", e_full);
    printEnergyLine(log, 6, "Pair-symmetric", e_sym);
    printScientificLine(log, 6, "Difference", std::abs(e_full - e_sym), " Hartree");
    verdict(std::abs(e_full - e_sym) < 1e-8,
            "orbital-stage and occupation-stage energies are the same functional");
  }
  // The two pairs with the largest |g| carry the FD test.
  std::vector<std::size_t> order(pairs.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
  const std::size_t m = pairs.size();
  auto mag = [&](std::size_t i) {
    return std::abs(std::complex<double>(g0(pairs[i].first, pairs[i].second)));
  };
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return mag(a) > mag(b); });
  const std::size_t n_test = std::min<std::size_t>(2, m);

  // (1) the rotation of the two-electron integrals, at a probe rotation (DEBUG only: it needs the dense
  // integrals, exact rotation vs Cholesky-vector rotation).
  if (debug) {
    const auto [p, q] = pairs[order[0]];
    const Matrix<T> u = spinorRotationMatrix(generatorMatrix<T>(n, p, q, 0.3, 0.15));
    if constexpr (std::is_same_v<Eri, Tensor4<T>>) {
      // Dense: the exact O(n^5) leg transform against the Cholesky-based reference rotation.
      const auto exact = rotateIntegralsExact(h, eri, u);
      const auto ref = rotateIntegrals(h, eri, u);
      double dh = 0.0, de = 0.0;
      for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = 0; b < n; ++b) dh = std::max(dh, std::abs(std::complex<double>(exact.h(a, b) - ref.h(a, b))));
      for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = 0; b < n; ++b)
          for (std::size_t c = 0; c < n; ++c)
            for (std::size_t d = 0; d < n; ++d)
              de = std::max(de, std::abs(std::complex<double>(exact.eri(a, b, c, d) - ref.eri(a, b, c, d))));
      log << "    exact integral rotation vs Cholesky rotation: max |dh| = " << dh << ", max |deri| = " << de << "\n";
      verdict(dh < 1e-8 && de < 1e-7, "exact O(n^5) integral rotation reproduces the reference rotation");
    } else {
      // Cholesky vectors: rotating the vectors must equal the exact dense rotation of the
      // integrals they represent.
      const Tensor4<T> dense_start = denseOf(eri);
      const Tensor4<T> exact = twoElectronRotated(dense_start, u);
      const Eri rotated = rotateEri(eri, u);
      double de = 0.0;
      for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = 0; b < n; ++b)
          for (std::size_t c = 0; c < n; ++c)
            for (std::size_t d = 0; d < n; ++d)
              de = std::max(de, std::abs(std::complex<double>(exact(a, b, c, d) - rotated(a, b, c, d))));
      log << "    " << eriKind(eri) << " rotation vs exact dense rotation: max |deri| = " << de << "\n";
      verdict(de < 1e-9, "rotating the integral representation reproduces the exact rotation of the integrals");
    }
  }

  // (2) orbital gradient vs finite differences of the energy (t, and y for complex).
  if (g_max < 1e-7) {
    log << "    (gradient ~ 0 at the start: finite-difference test not informative, skipped)\n";
  } else {
    constexpr double kStep = 1e-4;
    double worst = 0.0;
    for (std::size_t k = 0; k < n_test; ++k) {
      const auto [p, q] = pairs[order[k]];
      auto energy_at = [&](double t, double y) {
        const Matrix<T> u = spinorRotationMatrix(generatorMatrix<T>(n, p, q, t, y));
        return model.energy(oneElectronRotated(h, u), rotateEri(eri, u), occ);
      };
      const double dt = (energy_at(kStep, 0.0) - energy_at(-kStep, 0.0)) / (2.0 * kStep);
      const std::complex<double> g(g0(p, q));
      worst = std::max(worst, std::abs(g.real() - dt));
      if constexpr (!std::is_same_v<T, double>) {
        const double dy = (energy_at(0.0, kStep) - energy_at(0.0, -kStep)) / (2.0 * kStep);
        worst = std::max(worst, std::abs(g.imag() - dy));
      }
    }
    log << "    gradient (dE/dt" << (std::is_same_v<T, double> ? "" : " + i dE/dy")
        << ") vs central finite difference of the energy at the " << n_test
        << " largest-gradient pairs: max |diff| = " << worst << "\n";
    verdict(worst < 1e-5, "orbital gradient matches the energy finite difference");
  }

  // (2a) (NEO only -- ADAM never uses the diagonal) NEO's Hessian-diagonal preconditioner against finite differences of the (local) gradient at
  // the same pairs: H_II = d g_I / d t_I (and, for complex spinors, H_(y_I) = d g_(y_I) / d y_I) via
  // a central difference of the gradient at the rotated integrals -- the definition NeoProblem's
  // hessianVector documents -- and against the Hessian-vector product's own I-th entry for the unit
  // vector e_I (must agree to roundoff: the diagonal is the diagonal of that very operator).
  if (debug && check_hessian_diagonal && model.hessian_diagonal_dense && model.hessian_vector_dense) {
    // Dense-tensor variants (identical computation; a Cholesky model's own would pay O(n_chol) per
    // element access). The Hessian-vector comparison costs one product per tested direction, so it
    // is skipped for very large rotation spaces.
    const auto& eri_dense = denseOf(eri);
    const bool compare_hv = pairs.size() <= 4000;
    const std::vector<double> diag = model.hessian_diagonal_dense(h, eri_dense, occ);
    constexpr double kStepD = 1e-4;
    double worst_fd = 0.0, worst_hv = 0.0, scale = 0.0;
    const std::size_t n_pairs_all = pairs.size();
    for (std::size_t k = 0; k < n_test; ++k) {
      const std::size_t idx = order[k];
      const auto [p, q] = pairs[idx];
      auto gradient_at = [&](double t, double y) {
        const Matrix<T> u = spinorRotationMatrix(generatorMatrix<T>(n, p, q, t, y));
        return jointOrbitalGradient(model.gradient(oneElectronRotated(h, u), rotateEri(eri, u), occ), pairs);
      };
      const auto gt_plus = gradient_at(kStepD, 0.0), gt_minus = gradient_at(-kStepD, 0.0);
      const double fd_t = (gt_plus[idx] - gt_minus[idx]) / (2.0 * kStepD);
      std::vector<double> e(diag.size(), 0.0);
      e[idx] = 1.0;
      worst_fd = std::max(worst_fd, std::abs(diag[idx] - fd_t));
      if (compare_hv) worst_hv = std::max(worst_hv, std::abs(diag[idx] - model.hessian_vector_dense(h, eri_dense, occ, e)[idx]));
      scale = std::max(scale, std::abs(diag[idx]));
      if constexpr (!std::is_same_v<T, double>) {
        const auto gy_plus = gradient_at(0.0, kStepD), gy_minus = gradient_at(0.0, -kStepD);
        const double fd_y = (gy_plus[n_pairs_all + idx] - gy_minus[n_pairs_all + idx]) / (2.0 * kStepD);
        std::vector<double> ey(diag.size(), 0.0);
        ey[n_pairs_all + idx] = 1.0;
        worst_fd = std::max(worst_fd, std::abs(diag[n_pairs_all + idx] - fd_y));
        if (compare_hv) {
          worst_hv = std::max(worst_hv, std::abs(diag[n_pairs_all + idx] -
                                                 model.hessian_vector_dense(h, eri_dense, occ, ey)[n_pairs_all + idx]));
        }
        scale = std::max(scale, std::abs(diag[n_pairs_all + idx]));
      }
    }
    log << "    Hessian diagonal (NEO preconditioner) at the " << n_test << " largest-gradient pairs: max |diag - central"
        << " finite difference of the gradient| = " << worst_fd;
    if (compare_hv) log << ", max |diag - (H e_I)_I| = " << worst_hv;
    log << " (largest |diag| tested " << scale << ")\n";
    verdict(worst_hv < 1e-8 * std::max(1.0, scale) && worst_fd < 1e-5 * std::max(1.0, scale),
            "Hessian diagonal matches the Hessian-vector product and the gradient finite difference");
  }

  // (2a') The WHOLE Hessian (every term of it, not one element or the diagonal) in the quadratic form v^T H v along random directions v over
  // all rotation pairs: with phi(s) = g(e^{sK}) . v (K the antihermitian generator of v, g the joint gradient at the rotated integrals),
  // phi(s) = dE/ds along e^{sK} exactly (e^{sK} e^{tK} = e^{(s+t)K}), so phi'(0) = v^T H v with no gauge/commutator ambiguity. A random v
  // excites every block of H (Hartree, exchange, pair terms, and with GAUNT the Gaunt integrals' own terms).
  // Two routes to H v: DEBUG (dense tensor, `hessian_vector_dense`), or -- for the matrix-free RI engine, which DEBUG rejects because it needs a
  // dense tensor -- the model's own `hessian_vector` on the native integrals, enabled by the environment variable RERDMFT_HV_CHECK.
  const bool hv_native_check = !kIsCholesky<Eri> && model.hessian_vector && std::getenv("RERDMFT_HV_CHECK") != nullptr;
  if (check_hessian_diagonal && ((debug && model.hessian_vector_dense) || hv_native_check)) {
    constexpr double kStepQ = 1e-4;
    const std::size_t n_par = g0_size_for_check<T>(pairs.size());
    double worst_rel = 0.0, worst_abs = 0.0, scale_q = 0.0, worst_matrix = 0.0;
    std::uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto next_unit = [&rng]() {  // xorshift64*: reproducible directions, uniform in [-1, 1)
      rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
      return 2.0 * static_cast<double>((rng * 0x2545F4914F6CDD1Dull) >> 11) / 9007199254740992.0 - 1.0;
    };
    constexpr int kDirections = 4;
    for (int dir = 0; dir < kDirections; ++dir) {
      std::vector<double> v(n_par);
      double nrm = 0.0;
      for (double& x : v) { x = next_unit(); nrm += x * x; }
      nrm = std::sqrt(nrm);
      for (double& x : v) x /= nrm;
      Matrix<T> kgen(n, n, T{});
      for (std::size_t k = 0; k < pairs.size(); ++k) {
        const auto [p, q] = pairs[k];
        kgen(p, q) += T(v[k]);
        kgen(q, p) -= T(v[k]);
        if constexpr (!std::is_same_v<T, double>) {
          kgen(p, q) += std::complex<double>(0.0, v[pairs.size() + k]);
          kgen(q, p) += std::complex<double>(0.0, v[pairs.size() + k]);
        }
      }
      auto phi = [&](double s) {
        Matrix<T> sk(n, n, T{});
        for (std::size_t a = 0; a < n; ++a) for (std::size_t b = 0; b < n; ++b) sk(a, b) = kgen(a, b) * s;
        const Matrix<T> u = spinorRotationMatrix(sk);
        const auto g = jointOrbitalGradient(model.gradient(oneElectronRotated(h, u), rotateEri(eri, u), occ), pairs);
        double dot = 0.0;
        for (std::size_t k = 0; k < n_par; ++k) dot += g[k] * v[k];
        return dot;
      };
      const double fd = (phi(kStepQ) - phi(-kStepQ)) / (2.0 * kStepQ);
      const auto hv = hv_native_check ? model.hessian_vector(h, eri, occ, v) : model.hessian_vector_dense(h, denseOf(eri), occ, v);
      double an = 0.0;
      for (std::size_t k = 0; k < n_par; ++k) an += v[k] * hv[k];
      if (model.hessian_matrix && debug) {  // the dense Hessian MATRIX (used by the DEBUG eigenvalue count) must apply the same operator
        static thread_local Matrix<double> hmat;
        if (dir == 0) hmat = model.hessian_matrix(h, denseOf(eri), occ);
        double dm = 0.0;
        for (std::size_t i = 0; i < n_par; ++i) {
          double s = 0.0;
          for (std::size_t j = 0; j < n_par; ++j) s += hmat(i, j) * v[j];
          dm = std::max(dm, std::abs(s - hv[i]));
        }
        worst_matrix = std::max(worst_matrix, dm);
      }
      worst_abs = std::max(worst_abs, std::abs(an - fd));
      scale_q = std::max(scale_q, std::abs(an));
      worst_rel = std::max(worst_rel, std::abs(an - fd) / std::max(std::abs(an), 1e-3));
    }
    log << "    Hessian quadratic form v^T H v (" << (hv_native_check ? "matrix-free Hessian-vector product" : "dense tensor") << ") along " << kDirections << " random directions over all " << pairs.size()
        << " rotation pairs: max |analytic - finite difference| = " << std::scientific << std::setprecision(3) << worst_abs
        << ", relative " << worst_rel << " (largest |v^T H v| " << scale_q << ")" << std::defaultfloat << std::setprecision(6) << "\n";
    if (debug && model.hessian_matrix) log << "    Dense Hessian matrix x v vs the Hessian-vector product (full unrestricted space): max |diff| = " << std::scientific
                                          << std::setprecision(3) << worst_matrix << std::defaultfloat << std::setprecision(6) << "\n";
    verdict(worst_abs < 1e-6 * std::max(1.0, scale_q) && worst_matrix < 1e-8 * std::max(1.0, scale_q),
            "full Hessian matches the finite difference of the gradient (random directions)");
  }

  // (2b) PNOF only: the orbital gradient against a finite difference of the INDEPENDENT
  // occupation-side energy (pnofElectronicEnergy, the pair-symmetric shortcut that the occupation
  // optimizer minimizes and that equals the exact pair-CI energy for two electrons), along a
  // direction that keeps the Kramers / spin-pair symmetry that shortcut assumes (a rotation of a
  // single pair would break it). The check (2) above differentiates the full two-RDM energy the
  // gradient itself is built from, so it cannot see an error common to both.
  if (model.symmetric_shortcut_energy && g_max >= 1e-7) {
    std::vector<double> dir(joint_gradient.size(), 0.0);
    bool have_dir = false;
    if constexpr (!std::is_same_v<T, double>) {
      if (kramers && n % 2 == 0) {
        const KramersRestriction kr(n, pairs);
        const std::vector<double> reduced_grad = kr.contractRepresentative(joint_gradient);
        std::size_t best = 0;
        for (std::size_t j = 0; j < reduced_grad.size(); ++j)
          if (std::abs(reduced_grad[j]) > std::abs(reduced_grad[best])) best = j;
        std::vector<double> e(kr.reducedSize(), 0.0);
        e[best] = 1.0;
        dir = kr.expandRepresentative(e);
        have_dir = true;
      }
    } else {
      if (!spin_partner.empty()) {
        std::vector<long> index(n * n, -1);
        for (std::size_t i = 0; i < pairs.size(); ++i) index[pairs[i].first * n + pairs[i].second] = static_cast<long>(i);
        std::size_t best = pairs.size();
        double best_mag = 0.0;
        for (std::size_t i = 0; i < pairs.size(); ++i) {
          const std::size_t pp = spin_partner[pairs[i].first], qq = spin_partner[pairs[i].second];
          if (pp > qq && std::abs(joint_gradient[i]) > best_mag) { best = i; best_mag = std::abs(joint_gradient[i]); }
        }
        if (best < pairs.size()) {
          const long twin = index[spin_partner[pairs[best].first] * n + spin_partner[pairs[best].second]];
          dir[best] = 1.0;
          if (twin >= 0) dir[static_cast<std::size_t>(twin)] = 1.0;
          have_dir = true;
        }
      }
    }
    if (have_dir) {
      double analytic = 0.0;
      for (std::size_t i = 0; i < dir.size(); ++i) analytic += joint_gradient[i] * dir[i];
      auto shortcut_at = [&](double scale) {
        Matrix<T> kappa(n, n, T{});
        for (std::size_t i = 0; i < pairs.size(); ++i) {
          const auto [p, q] = pairs[i];
          if constexpr (std::is_same_v<T, double>) {
            kappa(p, q) = scale * dir[i];
            kappa(q, p) = -scale * dir[i];
          } else {
            const std::complex<double> z(scale * dir[i], scale * dir[pairs.size() + i]);
            kappa(p, q) = z;
            kappa(q, p) = -std::conj(z);
          }
        }
        const Matrix<T> u = spinorRotationMatrix(kappa);
        return model.symmetric_shortcut_energy(oneElectronRotated(h, u), rotateEri(eri, u), occ);
      };
      constexpr double kStep2 = 1e-4;
      const double fd = (shortcut_at(kStep2) - shortcut_at(-kStep2)) / (2.0 * kStep2);
      log << "    directional derivative along a symmetry-preserving rotation: analytic gradient " << analytic
          << " vs finite difference of the independent pair-symmetric energy " << fd << " (|diff| = "
          << std::abs(analytic - fd) << ")\n";
      verdict(std::abs(analytic - fd) < 1e-5 * std::max(1.0, std::abs(analytic)),
              "orbital gradient matches the finite difference of the independent occupation-side energy");
    }
  }

  // (3) Kramers-restriction machinery (complex spinors only).
  if constexpr (!std::is_same_v<T, double>) {
    if (kramers) {
      if (n % 2 != 0) {
        verdict(false, "even number of spinors for the Kramers pairing (2k, 2k+1)");
      } else {
        const KramersRestriction kr(n, pairs);
        // The STARTING integrals must already have the Kramers structure (Theta|2k> = |2k+1>
        // for every spinor): a Kramers-restricted rotation preserves it but cannot create it.
        // (Near-degenerate Kramers pairs, e.g. a spin-orbit-split p shell of a stretched
        // molecule, can leave the SCF eigenvectors slightly mixed across pairs.)
        {
          const double h_dev = timeReversalDeviation(h);
          double h_scale = 0.0;
          for (std::size_t p = 0; p < n; ++p)
            for (std::size_t q = 0; q < n; ++q) h_scale = std::max(h_scale, std::abs(std::complex<double>(h(p, q))));
          log << "    starting integrals: max |h(P p,P q) - s_p s_q conj h(p,q)| = " << h_dev << " (max |h| = " << h_scale << ")\n";
          verdict(h_dev <= 1e-8 * std::max(1.0, h_scale), "starting one-electron integrals have the Kramers-pair structure");
          if (debug) {  // two-electron structure: DEBUG only (dense integrals)
            const auto [eri_dev, eri_scale] = twoBodyTimeReversalDeviation(denseOf(eri));
            log << "    starting two-electron integrals: max |<Pa Pb|Pc Pd> - s_a s_b s_c s_d conj <ab|cd>| = " << eri_dev
                << " (max |eri| = " << eri_scale << ")\n";
            verdict(eri_dev <= 1e-8 * std::max(1.0, eri_scale), "starting two-electron integrals have the Kramers-pair structure");
          }
        }
        const double occ_dev = kramersOccupationDeviation(occ);
        log << "    Kramers restriction: " << kr.nOrbits() << " orbit(s) (" << kr.reducedSize()
            << " of " << kr.fullSize() << " real parameters), max |n_a - n_abar| = " << occ_dev << "\n";
        verdict(occ_dev < 2e-6, "occupation numbers equal within every Kramers pair");
        const double asym = kr.asymmetry(joint_gradient);
        log << "    gradient time-reversal asymmetry max |nu - R nu| = " << asym << " (max |nu| = " << g_max << ")\n";
        // The gradient sums involve h/eri entries of the whole basis (for C4_DHF the negative-energy branch, ~1e4 Hartree, also
        // when it is trimmed away from this run): roundoff reaches ~1e-13 relative to that scale even though the physical
        // asymmetry is zero (see the final test below).
        double h_top = roundoff_scale;
        for (std::size_t p = 0; p < n; ++p)
          for (std::size_t q = 0; q < n; ++q) h_top = std::max(h_top, std::abs(std::complex<double>(h(p, q))));
        verdict(asym <= 1e-6 * std::max(g_max, 1e-10) + 1e-12 + 1000.0 * std::numeric_limits<double>::epsilon() * h_top,
                "orbital gradient is time-reversal symmetric (R nu = nu)");
        // Probe rotation from a random-looking reduced step: exp(-kappa) must commute with time reversal.
        std::vector<double> probe(kr.reducedSize());
        for (std::size_t i = 0; i < probe.size(); ++i) probe[i] = 0.05 * std::sin(1.7 * static_cast<double>(i) + 0.3);
        const auto x = kr.expandRepresentative(probe);
        Matrix<T> kappa(n, n, T{});
        for (std::size_t i = 0; i < pairs.size(); ++i) {
          const std::complex<double> z(x[i], x[pairs.size() + i]);
          kappa(pairs[i].first, pairs[i].second) = z;
          kappa(pairs[i].second, pairs[i].first) = -std::conj(z);
        }
        const double dev = timeReversalDeviation(spinorRotationMatrix(kappa));
        log << "    probe Kramers-restricted rotation: time-reversal deviation of exp(-kappa) = " << dev << "\n";
        verdict(dev < 1e-10, "Kramers-restricted rotations preserve the Kramers pairing");
      }
    }
  }
  if constexpr (std::is_same_v<T, double>) {
    if (!spin_partner.empty()) {
      double h_dev = 0.0, e_dev = 0.0, h_scale = 0.0, e_scale = 0.0;
      for (std::size_t p = 0; p < n; ++p)
        for (std::size_t q = 0; q < n; ++q) {
          h_scale = std::max(h_scale, std::abs(h(p, q)));
          h_dev = std::max(h_dev, std::abs(h(spin_partner[p], spin_partner[q]) - h(p, q)));
        }
      log << "    starting one-electron integrals, alpha/beta symmetry: max |h(alpha)-h(beta)| = " << h_dev << "\n";
      verdict(h_dev <= 1e-8 * std::max(1.0, h_scale), "starting one-electron integrals are spin-restricted (alpha = beta)");
      if (debug) {  // two-electron part: DEBUG only (dense integrals)
        const auto& eri_view = denseOf(eri);
        for (std::size_t a = 0; a < n; ++a)
          for (std::size_t b = 0; b < n; ++b)
            for (std::size_t c = 0; c < n; ++c)
              for (std::size_t d = 0; d < n; ++d) {
                e_scale = std::max(e_scale, std::abs(eri_view(a, b, c, d)));
                e_dev = std::max(e_dev, std::abs(eri_view(spin_partner[a], spin_partner[b], spin_partner[c], spin_partner[d]) - eri_view(a, b, c, d)));
              }
        log << "    starting two-electron integrals, alpha/beta symmetry: max |eri(alpha..)-eri(beta..)| = " << e_dev << "\n";
        verdict(e_dev <= 1e-8 * std::max(1.0, e_scale), "starting two-electron integrals are spin-restricted (alpha = beta)");
      }
    }
  }
  log << std::defaultfloat << std::setprecision(6);
  return ok;
}

}  // namespace

// =====================================================================
// the macro loop
// =====================================================================

template <typename T, typename Eri>
FullOptResult runFullOptimization(const Matrix<T>& h_in, const Eri& eri_in,
                                  const std::vector<double>& occupations,
                                  const std::vector<double>& state, const RdmftModel<T, Eri>& model,
                                  const FullOptSettings& settings, bool kramers_restricted,
                                  double nuclear_repulsion_energy, std::ostream& log,
                                  const std::vector<std::size_t>& spin_partner,
                                  std::size_t n_negative) {
  FullOptResult result;
  result.occupations = occupations;
  // Min-max stage (FullOptSettings::saddle): NEO with a saddle target, integrals rotated to the no-pair minimum first.
  const bool saddle = settings.saddle.n_negative > 0;
  const bool saddle_adam = saddle && settings.saddle.use_adam;
  // ADAM min-max: never NEO, whatever orbital_optimizer says (the functional min-max call sites set kNeo).
  const bool saddle_hybrid = saddle_adam && settings.saddle.adam_neo;
  const bool want_neo = (!saddle_adam || saddle_hybrid) && ((saddle && !saddle_adam) || settings.orbital_optimizer == OrbitalOptimizer::kNeo ||
                                         settings.orbital_optimizer == OrbitalOptimizer::kAdamNeo);
  if (saddle && (!saddle_adam || saddle_hybrid) && !model.hessian_vector) {
    throw std::runtime_error("FULL_OPTIMIZATION_4C_NEG: the model has no Hessian-vector callback (NEO is required)");
  }
  // FUNCTIONAL_DIRECT_4C: Input.cpp already rejects ORBITAL_OPTIMIZER NEO/ADAM_NEO and
  // FULL_OPTIMIZATION_4C_NEG together with this keyword at parse time -- this is defense in depth
  // only (no UKB-direct orbital-rotation Hessian exists for NEO to use). Scoped to EXCLUDE the RI
  // case (`model.ukb_direct_ri`): USE_RI also sets `ukb_direct_fock` (the RI gradient closure),
  // but unlike FUNCTIONAL_DIRECT_4C it NOW has its own Hessian-vector too (`model.hessian_vector`,
  // see [[project-ri-hessian-neo-design]] Stage 5) -- Input.cpp's own USE_RI+FULL_OPTIMIZATION_4C_NEG
  // throw (still in place) already blocks the one RI+NEO combination that genuinely isn't
  // supported yet (the min-max/saddle stage).
  if (model.ukb_direct_fock && !model.ukb_direct_ri && want_neo) {
    throw std::runtime_error(
        "FULL_OPTIMIZATION: a model with ukb_direct_fock set (FUNCTIONAL_DIRECT_4C) was asked to "
        "run NEO/the min-max stage, which it does not support (no UKB-direct Hessian exists yet)");
  }
  std::optional<Matrix<T>> h_start;
  std::optional<Eri> eri_start;
  if (saddle) {
    const std::size_t n = h_in.rows();
    if (settings.saddle.start_rotation.rows() != n || settings.saddle.start_rotation.cols() != n) {
      throw std::runtime_error("FULL_OPTIMIZATION_4C_NEG: the starting rotation has the wrong dimension");
    }
    Matrix<T> u0(n, n);
    for (std::size_t i = 0; i < n * n; ++i) {
      if constexpr (std::is_same_v<T, double>) u0.data()[i] = settings.saddle.start_rotation.data()[i].real();
      else u0.data()[i] = settings.saddle.start_rotation.data()[i];
    }
    h_start = oneElectronRotated(h_in, u0);
    eri_start = rotateEri(eri_in, u0);
  }
  const Matrix<T>& h = h_start ? *h_start : h_in;
  const Eri& eri = eri_start ? *eri_start : eri_in;
  std::string driver_phrase = saddle_hybrid ? "ADAM descent-ascent / NEO (switching by |dE|)" : want_neo ? "NEO" : (saddle_adam ? "ADAM descent-ascent (electron-positron gradient sign-flipped)" : "ADAM");
  if (settings.orbital_optimizer == OrbitalOptimizer::kAdamNeo && !saddle) {
    std::ostringstream tol_str;
    tol_str << std::scientific << std::setprecision(1) << settings.adam_neo_switch_tolerance;
    driver_phrase = "ADAM for the first " + std::to_string(settings.adam_neo_initial_adam_iterations) + " macro-iterations, then switching to NEO whenever |dE| <= " + tol_str.str() + " Ha (after at least " + std::to_string(settings.adam_neo_min_adam_iterations) + " ADAM macro-iterations) and back whenever it grows again";
  }
  log << "\n  FULL orbital + occupation optimization ("
      << driver_phrase
      << " orbital rotations at fixed occupations, then\n"
         "  occupation re-optimization at the new orbitals, macro-iterated to convergence; energy tolerance "
      << settings.energy_tolerance << ", orbital-gradient tolerance " << settings.gradient_tolerance << ", at most "
      << settings.max_macro_iterations << " macro-iterations";
  if (kramers_restricted) log << "; orbital rotations Kramers-restricted (Utils/KramersRestriction.h)";
  if (!spin_partner.empty()) log << "; spin-restricted orbital rotations (alpha and beta rotate identically)";
  if (n_negative > 0) {
    log << "; rotations excluded from the " << n_negative
        << " negative-energy (Dirac sea) spinors (no-pair approximation, Talman 1986/Saue"
           " ChemPhysChem 2011's min-max characterization -- see project notes)";
  }
  if (saddle) {
    log << "; MIN-MAX (saddle-point) stage: rotations include the " << settings.saddle.n_negative
        << " negative-energy spinors, starting from the no-pair minimum";
  }
  log << "):\n";

  if constexpr (kIsCholesky<Eri>) {
    log << "  Two-electron integrals held as " << eri.nVectors()
        << " Cholesky vectors (threshold " << settings.cholesky_threshold
        << "): orbital rotations act on the vectors (O(Nchol n^3) instead of O(n^5)), elements are\n"
           "  evaluated on demand, and no dense n^4 tensor is kept anywhere in the loop (the checks that\n"
           "  need one run only under DEBUG TRUE).\n";
  }
  progress("FULL_OPTIMIZATION: start-up validation checks");
  log << "  a) Validation of the ADAM / Kramers-restriction machinery on this system:\n";
  result.checks_passed =
      runChecks<T, Eri>(h, eri, occupations, model, kramers_restricted, spin_partner, log, n_negative,
                        /*check_hessian_diagonal=*/want_neo, settings.debug, settings.roundoff_scale);
  if (!result.checks_passed) {
    log << "  A validation check FAILED -- the macro-iteration loop is NOT run.\n";
    return result;
  }
  log << "  All validation checks passed.\n";
  if (std::getenv("RERDMFT_DET_PROBE") != nullptr) {
    // Run-to-run reproducibility probe: each building block of an orbital step, repeated on identical input and compared BIT FOR BIT.
    const auto same = [](const Matrix<T>& a, const Matrix<T>& b) {
      return a.rows() == b.rows() && a.cols() == b.cols() && std::memcmp(a.data(), b.data(), a.rows() * a.cols() * sizeof(T)) == 0;
    };
    constexpr int kRepeats = 6;
    bool e_same = true, g_same = true, h_same = true, eri_same = true, ge_same = true;
    const double e_ref = model.energy(h, eri, occupations);
    const Matrix<T> g_ref = model.gradient(h, eri, occupations);
    const std::size_t nn_ = h.rows();
    Matrix<T> kappa(nn_, nn_, T{});  // a fixed, dense, small anti-Hermitian generator
    // NON_REL spin-orbitals ([alpha | beta] blocks): the generator must be spin-restricted (same-spin pairs only, alpha = beta)
    const std::size_t span = spin_partner.empty() ? nn_ : nn_ / 2;
    for (std::size_t p = 0; p < span; ++p)
      for (std::size_t q = 0; q < p; ++q) {
        const double x = 1e-2 * std::sin(1.0 + 0.37 * static_cast<double>(p) + 0.91 * static_cast<double>(q));
        kappa(p, q) = T(x);
        kappa(q, p) = -T(x);
        if (!spin_partner.empty()) {
          kappa(spin_partner[p], spin_partner[q]) = T(x);
          kappa(spin_partner[q], spin_partner[p]) = -T(x);
        }
      }
    const Matrix<T> u = spinorRotationMatrix(kappa);
    const Matrix<T> h_rot_ref = oneElectronRotated(h, u);
    const auto eri_rot_ref = rotateEri(eri, u);
    const double e_rot_ref = model.energy(h_rot_ref, eri_rot_ref, occupations);
    const Matrix<T> g_rot_ref = model.gradient(h_rot_ref, eri_rot_ref, occupations);
    for (int rep = 0; rep < kRepeats; ++rep) {
      e_same = e_same && model.energy(h, eri, occupations) == e_ref;
      g_same = g_same && same(model.gradient(h, eri, occupations), g_ref);
      h_same = h_same && same(oneElectronRotated(h, u), h_rot_ref);
      const auto eri_rot = rotateEri(eri, u);
      eri_same = eri_same && model.energy(h_rot_ref, eri_rot, occupations) == e_rot_ref;
      ge_same = ge_same && same(model.gradient(h_rot_ref, eri_rot, occupations), g_rot_ref);
    }
    // matrix exponential of the generator, and the occupation / CI re-solve from an identical start (rotated integrals, same state)
    bool u_same = true, occ_same = true, state_same = true;
    {
      const std::vector<double> state0 = state;
      std::vector<double> st_ref = state0;
      const auto occ_ref = model.optimize_occupations(h_rot_ref, eri_rot_ref, st_ref);
      for (int rep = 0; rep < kRepeats; ++rep) {
        u_same = u_same && same(spinorRotationMatrix(kappa), u);
        std::vector<double> st = state0;
        const auto o = model.optimize_occupations(h_rot_ref, eri_rot_ref, st);
        occ_same = occ_same && o.occupations.size() == occ_ref.occupations.size() &&
                   std::memcmp(o.occupations.data(), occ_ref.occupations.data(), o.occupations.size() * sizeof(double)) == 0 &&
                   o.electronic_energy == occ_ref.electronic_energy;
        state_same = state_same && st.size() == st_ref.size() && std::memcmp(st.data(), st_ref.data(), st.size() * sizeof(double)) == 0;
      }
    }
    {
      const auto fnv = [](const void* data, std::size_t bytes) {
        std::uint64_t hsh = 1469598103934665603ULL;
        const unsigned char* b = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < bytes; ++i) hsh = (hsh ^ b[i]) * 1099511628211ULL;
        return hsh;
      };
      log << "  [DET PROBE] start-state hashes: h " << std::hex << fnv(h.data(), h.rows() * h.cols() * sizeof(T) ) % 0xffffff << ", gradient "
          << fnv(g_ref.data(), g_ref.rows() * g_ref.cols() * sizeof(T)) % 0xffffff << ", occupations "
          << fnv(occupations.data(), occupations.size() * sizeof(double)) % 0xffffff << ", state " << fnv(state.data(), state.size() * sizeof(double)) % 0xffffff
          << std::dec << "\n";
    }
    log << "  [DET PROBE] rotation exponential " << (u_same ? "yes" : "NO") << ", occupation/CI re-solve: occupations+energy "
        << (occ_same ? "yes" : "NO") << ", state vector " << (state_same ? "yes" : "NO") << "\n";
    log << "  [DET PROBE] bitwise reproducible over " << kRepeats << " repeats: energy " << (e_same ? "yes" : "NO") << ", gradient "
        << (g_same ? "yes" : "NO") << ", one-electron rotation " << (h_same ? "yes" : "NO") << ", two-electron rotation (via energy) "
        << (eri_same ? "yes" : "NO") << ", gradient on rotated integrals " << (ge_same ? "yes" : "NO") << "\n";
  }

  log << "  b) Macro-iteration loop:\n";
  ProgressLine() << "FULL_OPTIMIZATION (" << (want_neo ? "NEO" : "ADAM")
                 << "): macro-iteration loop starting";
  RotationProblem<T, Eri> problem(model, h, eri, spin_partner, n_negative);
  AdamOptions adam_options;
  adam_options.gradient_tolerance = settings.gradient_tolerance;
  // ADAM min-max: the run "energy" is the gradient merit (RotationProblem::energy), which is ~1e-7 or smaller near the saddle -- a 1e-9
  // change threshold would stop every run after two steps. Disabled: runs end on the gradient tolerance or the step budget.
  adam_options.energy_tolerance = saddle_adam ? 0.0 : settings.energy_tolerance;
  AdamOptimizer<T> adam(adam_options);
  std::unique_ptr<KramersRestriction> kr;
  if constexpr (!std::is_same_v<T, double>) {
    if (kramers_restricted) kr = std::make_unique<KramersRestriction>(h.rows(), problem.pairs());
  }
  // NON_REL's NEO analogue of `kr`: ties every pure-alpha pair to its pure-beta twin (see
  // SpinRestrictedNeoProblem's own comment on why this is needed, unlike ADAM's averaging).
  std::vector<std::pair<std::size_t, std::size_t>> spin_orbits;
  if constexpr (std::is_same_v<T, double>) {
    if (!spin_partner.empty()) spin_orbits = spinOrbits(problem.pairs(), spin_partner);
  }

  // NEO branch: needs the model's hessian_vector (set for both Tensor4 and CholeskyEri models --
  // see RdmftModel's own note) AND ORBITAL_OPTIMIZER NEO; falls back to ADAM (with a printed
  // note) if hessian_vector is somehow unset (defensive -- every model built by makeJkOnlyModel/
  // makePnofModel sets it).
  // `neo_available`: was neo_problem successfully built (capability), NOT which optimizer actually drives any
  // given macro-iteration -- for ORBITAL_OPTIMIZER ADAM_NEO that choice is re-made every iteration (see `run_neo`
  // inside the macro loop below), from the previous iteration's own |dE|.
  bool neo_available = false;
  std::unique_ptr<NeoOrbitalProblem<T, Eri>> neo_problem;
  if (want_neo && model.hessian_vector) {
    neo_problem = std::make_unique<NeoOrbitalProblem<T, Eri>>(model, problem);
    neo_available = true;
    if (saddle && !std::isnan(settings.saddle.start_energy)) {
      neo_problem->setEnergyFloor(settings.saddle.start_energy - settings.saddle.collapse_guard);
    }
    if constexpr (kIsCholesky<Eri>) {
      if (settings.debug) {
        // DEBUG: the matrix-free (finite-difference) Hessian-vector product used with Cholesky vectors
        // against the analytic one on a dense tensor, at the starting point.
        neo_problem->setOccupations(occupations);
        std::vector<double> probe(neo_problem->dimension());
        double norm = 0.0;
        for (std::size_t i = 0; i < probe.size(); ++i) {
          probe[i] = std::sin(0.7 * static_cast<double>(i) + 0.3);
          norm += probe[i] * probe[i];
        }
        for (double& x : probe) x /= std::sqrt(norm);
        const auto [diff, scale] = neo_problem->compareHessianVector(probe);
        log << "    [DEBUG] finite-difference vs analytic Hessian-vector product (Cholesky vectors, NEO): max |diff| = "
            << std::scientific << std::setprecision(2) << diff << " (max |H v| = " << scale << ")"
            << std::defaultfloat << std::setprecision(6) << "  [" << (diff <= 1e-5 * std::max(1.0, scale) ? "PASS" : "FAIL")
            << "]\n";
      }
    }
  }
  if (want_neo && !neo_available) {
    log << "    ORBITAL_OPTIMIZER " << (settings.orbital_optimizer == OrbitalOptimizer::kAdamNeo ? "ADAM_NEO" : "NEO")
        << " requested but the model has no Hessian-vector callback: using ADAM.\n";
  }
  NeoOptions neo_options;
  // Inexact Newton: the Davidson solve for each step only needs a residual of ~0.1*|g| (the
  // library default 1e-6 is an absolute cap, which over-solves every step while |g| >> 1e-5 -- on
  // CO/cc-pVDZ (GNOF, NON_REL) the residual stagnated near 2e-5 for hundreds of Hessian products).
  // Tolerance = min(residual_tolerance, 0.1*|g|), so it still tightens as the gradient falls.
  neo_options.step.residual_tolerance = 1e-3;
  neo_options.progress = true;  // one live line per Newton step (Utils/Progress.h)
  neo_options.energy_offset = nuclear_repulsion_energy;  // printed NEO step energies are TOTAL energies
  // Minimum (target_order 0) for the ordinary loop. Min-max stage: a saddle of order m = number of
  // (occupied positive, negative) rotation parameters in the space NEO searches (the Kramers-reduced
  // one when kr is set) -- the electron-positron rotations are maximized, everything else minimized.
  // The Hessian index expected at the min-max point, from the occupations: every (positive spinor with
  // occupation > threshold) x (negative spinor) rotation parameter is a maximization direction. Pairs whose
  // occupation lies below the threshold but is not negligible still curve downward by -O(4 c^2 n_i), so the
  // end-of-run check accepts anything between the count at `occupied_threshold` and the count at 1e-10.
  std::size_t saddle_order = 0, saddle_order_max = 0;
  // Recomputed from the CURRENT occupations every time it is called (not just once, from the
  // pre-loop `occupations`): occupation re-optimization inside the macro loop can push a
  // positive-energy spinor's occupation across `occupied_threshold` (e.g. a pCCD pair's fresh
  // amplitude re-solve collapsing the active window -- see project notes on the min-max
  // divergence), which changes which electron-positron rotation parameters belong in the stiff
  // `sector` NEO is told to maximize along. Calling this with stale occupations leaves NEO
  // targeting the WRONG saddle order/sector for however many macro-iterations go by before the
  // next refresh.
  const auto refreshSaddleTargeting = [&](const std::vector<double>& occ_now) {
    const std::size_t nn = settings.saddle.n_negative;
    const auto& prs = problem.pairs();
    const auto countMixed = [&](double threshold, std::size_t& n_occupied, std::size_t& n_pairs) {
      std::vector<Pair> mixed;
      n_occupied = 0;
      for (std::size_t i = nn; i < occ_now.size(); ++i) n_occupied += occ_now[i] > threshold;
      for (const auto& pr : prs) {
        const std::size_t lo = std::min(pr.first, pr.second), hi = std::max(pr.first, pr.second);
        if (lo < nn && hi >= nn && occ_now[hi] > threshold) mixed.push_back(pr);
      }
      n_pairs = mixed.size();
      return kr ? KramersRestriction(h.rows(), mixed).reducedSize() : (std::is_same_v<T, double> ? 1 : 2) * mixed.size();
    };
    std::size_t n_occupied = 0, n_pairs = 0, n_occupied_max = 0, n_pairs_max = 0;
    const std::size_t new_order = countMixed(settings.saddle.occupied_threshold, n_occupied, n_pairs);
    const std::size_t new_order_max = countMixed(1e-10, n_occupied_max, n_pairs_max);
    const bool changed = new_order != saddle_order || new_order_max != saddle_order_max;
    saddle_order = new_order;
    saddle_order_max = new_order_max;
    log << "    " << (changed ? "Saddle-point order RE-derived" : "Saddle-point order from the occupations") << ": "
        << saddle_order << " = the " << (kr ? "Kramers-reduced " : "") << "electron-positron rotation parameters ("
        << n_pairs << " pairs) of the " << n_occupied << " positive-energy spinors with occupation > "
        << settings.saddle.occupied_threshold << " times the " << nn
        << " negative-energy spinors -- those directions are maximized, all others minimized"
        << (saddle_order_max > saddle_order ? " (" + std::to_string(saddle_order_max) + " counting occupations > 1e-10)" : std::string())
        << ".\n";
    const auto electronPositron = [&](std::size_t pair) {
      return std::min(prs[pair].first, prs[pair].second) < nn && std::max(prs[pair].first, prs[pair].second) >= nn;
    };
    // Mask over the parameters NEO sees (Kramers-reduced [t_orbits; y_orbits] or the full joint layout).
    const auto buildMask = [&](const auto& predicate) {
      std::vector<char> mask;
      if (kr) {
        const std::size_t n_orb = kr->nOrbits();
        mask.assign(kr->reducedSize(), 0);
        for (std::size_t j = 0; j < n_orb; ++j) mask[j] = mask[n_orb + j] = predicate(kr->orbits()[j].first);
      } else {
        const std::size_t reps = std::is_same_v<T, double> ? 1 : 2;
        mask.assign(reps * prs.size(), 0);
        for (std::size_t i = 0; i < prs.size(); ++i)
          for (std::size_t r = 0; r < reps; ++r) mask[r * prs.size() + i] = predicate(i);
      }
      return mask;
    };
    neo_options.step.sector = buildMask(electronPositron);
    // Rotations between an UNOCCUPIED positive-energy spinor and a negative-energy one are flat at fixed occupations: freeze them (see
    // NeoOrbitalProblem::setFrozen). Parameter layout of the full (unreduced) NEO vector: [t; (y)] blocks of prs.size() entries.
    std::vector<char> frozen_pairs(prs.size(), 0);
    for (std::size_t i = 0; i < prs.size(); ++i) {
      const std::size_t lo = std::min(prs[i].first, prs[i].second), hi = std::max(prs[i].first, prs[i].second);
      frozen_pairs[i] = lo < nn && hi >= nn && occ_now[hi] <= settings.saddle.occupied_threshold;
    }
    if (neo_problem) {
      const std::size_t reps_full = std::is_same_v<T, double> ? 1 : 2;
      std::vector<char> frozen_full(reps_full * prs.size(), 0);
      for (std::size_t r = 0; r < reps_full; ++r)
        for (std::size_t i = 0; i < prs.size(); ++i) frozen_full[r * prs.size() + i] = frozen_pairs[i];
      neo_problem->setFrozen(std::move(frozen_full));
    }
    if (saddle_adam) {
      // ADAM descent-ascent: the same (occupied positive x negative) pairs, with their curvature ~ 4 c^2 n_i (Kramers/spin twins share it);
      // the flat (unoccupied positive x negative) pairs get scale -1 = frozen.
      std::vector<double> scale(prs.size(), 0.0);
      for (std::size_t i = 0; i < prs.size(); ++i) {
        const std::size_t lo = std::min(prs[i].first, prs[i].second), hi = std::max(prs[i].first, prs[i].second);
        if (lo < nn && hi >= nn && occ_now[hi] > settings.saddle.occupied_threshold)
          scale[i] = 4.0 * settings.saddle.speed_of_light * settings.saddle.speed_of_light * occ_now[hi];
        else if (frozen_pairs[i]) scale[i] = -1.0;
      }
      problem.setSaddleScales(std::move(scale));
    }
  };
  if (saddle) {
    refreshSaddleTargeting(occupations);
    log << "    NEO applies it as a dynamic order: at every Newton step, the number of gradient-coupled Hessian directions with curvature below -"
        << settings.saddle.curvature_cutoff << " (symmetry leaves only some of them coupled to the gradient);"
           " the order/sector above are RE-DERIVED from the occupations after every occupation re-optimization in the macro loop below.\n";
    // DEBUG TRUE: sanity-check the electron-positron curvature scale BEFORE any NEO step is taken,
    // i.e. at the no-pair minimum the min-max search starts from. This block should be
    // functional-independent: the lowest eigenvalue is dominated by the bare one-electron Dirac
    // operator's 2mc^2 gap (-4c^2 per positive-occupied x negative-energy pair, see the comment
    // above on `saddle_order`), not by the 2-RDM ansatz, so a correctly-behaved model (any
    // functional) should show the SAME lowest eigenvalue here as the one found at the converged
    // saddle point further down. A model whose starting curvature in this sector is anomalously
    // far from that scale is a model NEO will mis-size its very first trust-region step for.
    if (settings.debug && model.hessian_matrix) {
      progress("FULL_OPTIMIZATION (NEO): dense Hessian diagonalization at the min-max STARTING point");
      const auto& eri_dense0 = denseOf(problem.eri());
      Matrix<double> hessian0 = model.hessian_matrix(problem.h(), eri_dense0, occupations);
      const char* space0 = "unrestricted";
      if (kr) {
        hessian0 = kr->contractMatrix(hessian0);
        space0 = "Kramers-restricted";
      } else if (!spin_orbits.empty()) {
        hessian0 = contractSpinRestricted(hessian0, spin_orbits);
        space0 = "spin-restricted";
      }
      const SymmetricEigenResult start_eig = diagonalizeSymmetric(hessian0);
      const auto& w0 = start_eig.eigenvalues;
      const std::size_t n_neg0 =
          static_cast<std::size_t>(std::count_if(w0.begin(), w0.end(), [](double e) { return e < -1e-6; }));
      ProgressLine() << "FULL_OPTIMIZATION_4C_NEG starting-point Hessian: " << n_neg0 << " negative eigenvalue(s), lowest "
                     << std::scientific << std::setprecision(3) << w0.front() << " (expected -4c^2 = "
                     << (-4.0 * settings.saddle.speed_of_light * settings.saddle.speed_of_light) << ")" << std::defaultfloat << std::setprecision(6);
      log << "    Hessian check (dense diagonalization of the " << space0 << " " << hessian0.rows() << " x " << hessian0.rows()
          << " orbital-rotation Hessian, AT THE STARTING POINT before any NEO step): " << n_neg0
          << " negative eigenvalue(s) (< -1e-6); lowest " << std::scientific << std::setprecision(3) << w0.front()
          << std::defaultfloat << std::setprecision(6) << " (expected scale: -4c^2 = "
          << std::scientific << std::setprecision(3) << (-4.0 * settings.saddle.speed_of_light * settings.saddle.speed_of_light)
          << std::defaultfloat << std::setprecision(6) << ", for this run's SPEED_OF_LIGHT).\n";
    }
    // DEBUG TRUE: the electron-positron GRADIENT at the same starting point. Unlike the Hessian
    // diagonal above, h_pq is EXACTLY zero between an occupied positive-energy spinor and any
    // negative-energy one (eigenvectors of the same Hermitian one-electron Dirac operator at
    // different eigenvalues), so this component of the gradient comes ENTIRELY from the
    // two-electron/2-RDM part of the generalized Fock matrix -- it has no one-electron term to
    // anchor it the way the Hessian diagonal does. A functional whose RDM misrepresents the true
    // electron-positron coupling here would show up as an anomalously large gradient component,
    // even though the Hessian (dominated by -4c^2 regardless of functional) looks fine.
    if (settings.debug) {
      const std::size_t nn = settings.saddle.n_negative;
      const Matrix<T> g0 = model.gradient(problem.h(), problem.eri(), occupations);
      double g_ep_max = 0.0, g_ord_max = 0.0;
      std::size_t n_ep_pairs = 0, n_ord_pairs = 0;
      for (const auto& [p, q] : problem.pairs()) {
        const std::size_t lo = std::min(p, q), hi = std::max(p, q);
        if (lo < nn && hi >= nn) {
          g_ep_max = std::max(g_ep_max, std::abs(std::complex<double>(g0(p, q))));
          ++n_ep_pairs;
        } else {
          g_ord_max = std::max(g_ord_max, std::abs(std::complex<double>(g0(p, q))));
          ++n_ord_pairs;
        }
      }
      ProgressLine() << "FULL_OPTIMIZATION_4C_NEG starting-point gradient: electron-positron max|g| = "
                     << std::scientific << std::setprecision(3) << g_ep_max << " over " << n_ep_pairs
                     << " pairs; ORDINARY max|g| = " << g_ord_max << " over " << n_ord_pairs << " pairs"
                     << std::defaultfloat << std::setprecision(6);
      log << "    Gradient AT THE STARTING POINT (before any NEO step): electron-positron max|g| = "
          << std::scientific << std::setprecision(3) << g_ep_max << std::defaultfloat << std::setprecision(6)
          << " over " << n_ep_pairs << " (occupied positive-energy) x (negative-energy) pairs -- NO one-electron"
             " contribution (h_pq = 0 between eigenvectors of different Dirac eigenvalues), entirely from the"
             " two-electron/RDM part of the generalized Fock matrix; ORDINARY (same-energy-sign) max|g| = "
          << std::scientific << std::setprecision(3) << g_ord_max << std::defaultfloat << std::setprecision(6)
          << " over " << n_ord_pairs << " pairs.\n";
    }
  }
  neo_options.step.target_order = 0;
  neo_options.step.stagnation_window = settings.neo_stagnation_window;
  neo_options.step.stagnation_min_iterations = settings.neo_stagnation_min_iterations;
  neo_options.step.stagnation_factor = settings.neo_stagnation_factor;
  if (saddle) {
    neo_options.step.saddle_cutoff = settings.saddle.curvature_cutoff;
    neo_options.step.guess_from_diagonal = false;
  }
  neo_options.gradient_tolerance = settings.gradient_tolerance;
  neo_options.max_iterations = settings.neo_max_iterations;  // fixed budget -- see its own comment.

  std::vector<double> occ = occupations;
  std::vector<double> occ_state = state;
  double e_elec = model.energy(problem.h(), problem.eri(), occ);
  double e_old = e_elec;
  const double e_start = e_elec;
  log << "    starting point (occupation-optimized " << (settings.core_start ? "core-Hamiltonian" : "HF") << " orbitals):\n";
  printEnergyLine(log, 4, "Total energy", e_elec + nuclear_repulsion_energy);
  if (saddle && !std::isnan(settings.saddle.start_energy)) {
    log << "    (rotating to the no-pair minimum's orbitals reproduces its energy to " << std::scientific << std::setprecision(2)
        << std::abs(settings.saddle.start_energy - e_elec) << std::defaultfloat << std::setprecision(6) << " Ha)\n";
  }
  // Iteration table: the header is built with the same column widths as the rows printed below (the last two columns are the
  // number of orbital steps and the learning rate / trust radius).
  const bool table_driver = saddle_hybrid || (settings.orbital_optimizer == OrbitalOptimizer::kAdamNeo && !saddle);
  const int steps_width = table_driver ? 5 : 10, radius_width = table_driver ? 9 : 13;
  {
    const std::string steps_title = table_driver ? "steps" : (neo_available ? "NEO steps" : "ADAM steps");
    const std::string radius_title = table_driver ? "radius/lr" : (neo_available ? "trust radius" : "learning rate");
    log << "    " << std::setw(4) << "iter" << "  " << std::setw(20) << "total energy (Ha)" << "  " << std::setw(10) << "dE" << "  "
        << std::setw(10) << "max|grad|" << "  ";
    if (table_driver) log << std::setw(6) << "driver" << "  ";
    log << std::setw(steps_width) << steps_title << "  " << std::setw(radius_width) << radius_title << "\n";
  }

  // NEO only, when target_order = 0 (ground state) was requested: is the point the macro loop
  // stopped at actually a MINIMUM of the orbital-rotation energy, within the same symmetry-
  // restricted subspace NEO searched (Kramers for X2C, spin-restricted for NON_REL, unrestricted
  // otherwise)? A stationary point with zero gradient can still be a saddle -- NEO's own stopping
  // rule is gradient-only, and a shallow negative-curvature direction can become numerically
  // decoupled (doc/NEO.tex Sec. 3.2: |z0| < decoupled_z0*||g||) before it has been descended, so
  // NEO can report "converged" at a genuine saddle (confirmed on lih_pnof5/7/7s NON_REL). When
  // that happens here, escape along the offending eigenvector -- whichever sign lowers the trial
  // energy -- and re-enter the macro loop from the perturbed point, up to a small retry cap.
  auto withReduced = [&](auto&& fn) {
    if constexpr (!std::is_same_v<T, double>) {
      if (kr) {
        KramersNeoProblem reduced(*neo_problem, *kr);
        fn(static_cast<NeoProblem<double>&>(reduced));
        return;
      }
    } else {
      if (!spin_orbits.empty()) {
        SpinRestrictedNeoProblem reduced(*neo_problem, spin_orbits);
        fn(static_cast<NeoProblem<double>&>(reduced));
        return;
      }
    }
    fn(static_cast<NeoProblem<double>&>(*neo_problem));
  };
  constexpr int kMaxSaddleEscapeAttempts = 3;

  int iter = 0;
  bool minmax_collapsed = false;  // the min-max stage left the physical basin (see the collapse check in the macro loop)
  int n_occ_unconverged = 0;
  int total_macro_iterations = 0;
  Matrix<T> g_final(h.rows(), h.rows(), T{});
  double g_max = 0.0;
  for (int escape_attempt = 0;; ++escape_attempt) {
    result.converged = false;
    // ORBITAL_OPTIMIZER ADAM_NEO: which optimizer drove the previous macro-iteration and what |dE| it produced --
    // reset at the top of every escape attempt, so a perturbed restart always starts on ADAM again (iter == 1
    // below), exactly like a fresh run does.
    std::optional<bool> prev_run_neo;
    int adam_streak = 0;  // consecutive ADAM macro-iterations just run (ADAM_NEO_MIN_ADAM_ITERATIONS)
    double last_dE = 0.0;
    int small_dE_streak = 0;  // consecutive macro-iterations with |dE| < tolerance (ADAM min-max stall-convergence below)
    for (iter = 1; iter <= settings.max_macro_iterations; ++iter) {
      problem.setOccupations(occ);
      // The actual driver for THIS macro-iteration: NEO always for the min-max stage and plain ORBITAL_OPTIMIZER
      // NEO; for ADAM_NEO, re-decided every iteration from the PREVIOUS iteration's |dE| (iter == 1 has none yet,
      // so the first adam_neo_initial_adam_iterations macro-iterations are always ADAM, regardless of |dE|).
      // MINMAX_ORBITAL_OPTIMIZER ADAM_NEO applies the same rule to the min-max stage (settings.orbital_optimizer is not consulted there).
      const bool adam_neo_rule = saddle_hybrid || (!saddle && settings.orbital_optimizer == OrbitalOptimizer::kAdamNeo);
      const bool run_neo = neo_available &&
          ((saddle && !saddle_adam) || (!saddle && settings.orbital_optimizer == OrbitalOptimizer::kNeo) ||
           (adam_neo_rule && iter > settings.adam_neo_initial_adam_iterations &&
            std::abs(last_dE) <= settings.adam_neo_switch_tolerance &&
            // Having just left NEO, ADAM must get its minimum number of macro-iterations before NEO may take over again.
            (!prev_run_neo || *prev_run_neo || adam_streak >= settings.adam_neo_min_adam_iterations)));
      // Watch out: ADAM and NEO reach the Kramers-/spin-restricted subspace through DIFFERENT parametrizations
      // (KramersAdamProblem's "representative" embedding vs. KramersNeoProblem's "isometric" one, and similarly
      // for SpinRestrictedNeoProblem vs. ADAM's own per-pair averaging) -- both are exact BY CONSTRUCTION given a
      // Kramers-/spin-paired starting point (see Utils/KramersRestriction.h), and both act on the SAME shared
      // `problem` state (no copy, no conversion, so there is nothing to desynchronize), but ADAM_NEO is the first
      // place this project hands the SAME integrals back and forth between the two, so verify it on the actual
      // data at every handoff rather than trusting the construction alone.
      if (settings.orbital_optimizer == OrbitalOptimizer::kAdamNeo && !saddle && prev_run_neo && *prev_run_neo != run_neo &&
          (kr || !spin_partner.empty())) {
        double dev = 0.0, scale = 0.0;
        if constexpr (!std::is_same_v<T, double>) {
          if (kr) {
            dev = timeReversalDeviation(problem.h());
            for (std::size_t p = 0; p < problem.h().rows(); ++p)
              for (std::size_t q = 0; q < problem.h().cols(); ++q)
                scale = std::max(scale, std::abs(std::complex<double>(problem.h()(p, q))));
          }
        } else if (!spin_partner.empty()) {
          const std::size_t n_so = problem.h().rows();
          for (std::size_t p = 0; p < n_so; ++p)
            for (std::size_t q = 0; q < n_so; ++q) {
              scale = std::max(scale, std::abs(problem.h()(p, q)));
              dev = std::max(dev, std::abs(problem.h()(spin_partner[p], spin_partner[q]) - problem.h()(p, q)));
            }
        }
        log << "    switching orbital optimizer: " << (*prev_run_neo ? "NEO -> ADAM" : "ADAM -> NEO") << " (|dE| = "
            << std::scientific << std::setprecision(2) << last_dE << (run_neo ? " <= " : " > ") << "tolerance "
            << settings.adam_neo_switch_tolerance << std::defaultfloat << std::setprecision(6) << "); "
            << (kr ? "Kramers" : "spin") << " deviation of the integrals being handed off: " << std::scientific
            << std::setprecision(2) << dev << " (max |h| = " << scale << ")" << std::defaultfloat
            << std::setprecision(6) << "\n";
        if (settings.debug) {  // two-electron part: DEBUG only (needs the dense tensor)
          double eri_dev = 0.0, eri_scale = 0.0;
          if constexpr (!std::is_same_v<T, double>) {
            if (kr) {
              const auto dev2 = twoBodyTimeReversalDeviation(denseOf(problem.eri()));
              eri_dev = dev2.first;
              eri_scale = dev2.second;
            }
          } else {
            const auto& eri_final = denseOf(problem.eri());
            const std::size_t n_so = problem.h().rows();
            for (std::size_t a = 0; a < n_so; ++a)
              for (std::size_t b = 0; b < n_so; ++b)
                for (std::size_t c = 0; c < n_so; ++c)
                  for (std::size_t d = 0; d < n_so; ++d) {
                    eri_scale = std::max(eri_scale, std::abs(eri_final(a, b, c, d)));
                    eri_dev = std::max(eri_dev,
                                       std::abs(eri_final(spin_partner[a], spin_partner[b], spin_partner[c], spin_partner[d]) -
                                                eri_final(a, b, c, d)));
                  }
          }
          log << "    [DEBUG] two-electron integrals being handed off: max deviation " << std::scientific
              << std::setprecision(2) << eri_dev << " (max |eri| = " << eri_scale << ")" << std::defaultfloat
              << std::setprecision(6) << "\n";
        }
      }
      prev_run_neo = run_neo;
      if (saddle_adam) problem.setSaddleActive(!run_neo);
      adam_streak = run_neo ? 0 : adam_streak + 1;
      double max_gradient = 0.0;
      int orbital_iterations = 0;
      bool gradient_converged = false, orbital_restart_requested = false;
      double log_extra = 0.0;  // ADAM's learning rate, or NEO's final trust radius.
      RdmftOccupationResult occ_result;
      if (run_neo) {
        neo_problem->setOccupations(occ);
        NeoResult nr;
        if constexpr (!std::is_same_v<T, double>) {
          if (kr) {
            KramersNeoProblem reduced(*neo_problem, *kr);
            nr = neoOptimize(reduced, neo_options);
          } else {
            nr = neoOptimize(*neo_problem, neo_options);
          }
        } else {
          if (!spin_orbits.empty()) {
            SpinRestrictedNeoProblem reduced(*neo_problem, spin_orbits);
            nr = neoOptimize(reduced, neo_options);
          } else {
            nr = neoOptimize(*neo_problem, neo_options);
          }
        }
        max_gradient = nr.gradient_max;
        orbital_iterations = nr.iterations;
        gradient_converged = nr.converged;
        log_extra = nr.history.empty() ? 0.0 : nr.history.back().radius;
      } else {
        AdamResult ar;
        if constexpr (!std::is_same_v<T, double>) {
          if (kr) {
            KramersAdamProblem reduced(problem, *kr);
            ar = adam.run(reduced);
          } else {
            ar = adam.run(problem);
          }
        } else {
          ar = adam.run(problem);
        }
        // FUNCTIONAL_DIRECT_4C only (no-op otherwise): bring eri_t_ back up to date with the
        // rotation this ADAM run just accumulated, exactly once, before anything below (occupation
        // re-optimization, logging) reads problem.h()/problem.eri() -- see RotationProblem's own
        // comment on syncIntegrals().
        problem.syncIntegrals();
        max_gradient = ar.max_gradient;
        orbital_iterations = ar.iterations;
        gradient_converged = ar.gradient_converged;
        orbital_restart_requested = ar.restart_requested;
        log_extra = ar.learning_rate;
      }

      if (settings.fixed_occupancies) {
        // FIXED_OCCUPANCIES TRUE: occupations stay exactly at the pre-loop optimization's result
        // (or RESTART/READ_RESTART's) -- this macro-iteration only re-optimized the orbitals above.
        occ_result.occupations = occ;
        occ_result.converged = true;
      } else {
        try {
          occ_result = model.optimize_occupations(problem.h(), problem.eri(), occ_state);
        } catch (const std::exception& e) {
          log << "    occupation re-optimization FAILED (" << e.what() << ") -- stopping.\n";
          break;
        }
        if (!occ_result.converged) ++n_occ_unconverged;
        if (!occ_result.warning.empty()) log << "    " << occ_result.warning << "\n";
      }
      occ = occ_result.occupations;
      // Fresh occupations are in hand (and, for models like PCCD whose 2-RDM is cached per
      // optimize_occupations call, the cache was just refreshed too) -- re-derive the saddle
      // order/sector from THEM before the next macro-iteration's NEO call reads
      // neo_options.step.sector, rather than running NEO against whatever occupations were
      // current when the loop (or the last refresh) started.
      if (saddle) refreshSaddleTargeting(occ);
      // Same energy definition as the orbital stage (see makePnofModel: the
      // optimizer's own value can differ for a non-symmetric eri).
      e_elec = model.energy(problem.h(), problem.eri(), occ);
      const double d_e = e_elec - e_old;
      // Min-max stage: its energy lies slightly ABOVE the no-pair minimum. Far below it, the orbitals have been rotated into the negative-energy
      // sea (variational collapse): stop, do not report it as a converged result.
      if (saddle && !std::isnan(settings.saddle.start_energy) && e_elec < settings.saddle.start_energy - settings.saddle.collapse_guard) {
        log << "    VARIATIONAL COLLAPSE: after macro-iteration " << iter << " the energy " << std::fixed << std::setprecision(10)
            << e_elec + nuclear_repulsion_energy << " Hartree is " << settings.saddle.start_energy - e_elec
            << " Hartree below the no-pair minimum (the min-max energy lies above it). The min-max stage is abandoned and its orbitals must not be used.\n"
            << std::defaultfloat << std::setprecision(6);
        minmax_collapsed = true;
        break;
      }
      log << "    " << kTableRow << std::setw(4) << iter << "  " << std::fixed << std::setprecision(10) << std::setw(20)
          << e_elec + nuclear_repulsion_energy << "  " << std::scientific << std::setprecision(2) << std::setw(10)
          << d_e << "  " << std::setw(10) << max_gradient << "  ";
      if (table_driver) log << std::setw(6) << (run_neo ? "NEO" : "ADAM") << "  ";
      log << std::defaultfloat << std::setw(steps_width) << orbital_iterations << "  " << std::scientific
          << std::setprecision(2) << std::setw(radius_width) << log_extra << (orbital_restart_requested ? "  restart" : "")
          << (gradient_converged ? "  gradient-converged" : "")
          << (settings.fixed_occupancies ? "  occupations-fixed"
                                          : (occ_result.converged ? "" : "  occupations-not-converged"))
          << std::defaultfloat << std::setprecision(6) << "\n";
      ProgressLine() << "FULL_OPTIMIZATION macro-iteration " << iter << ": E(total) = " << std::fixed << std::setprecision(10)
                     << e_elec + nuclear_repulsion_energy << std::scientific << std::setprecision(2) << "  dE = " << d_e
                     << "  max|g| = " << max_gradient << "  (" << (run_neo ? "NEO steps " : "ADAM steps ") << orbital_iterations
                     << (gradient_converged ? ", gradient converged" : "")
                     << (settings.fixed_occupancies ? ", occupations fixed"
                                                     : (occ_result.converged ? "" : ", occupations not converged"))
                     << ")";
      last_dE = d_e;
      // Periodic RESTART checkpoint (every `checkpoint_interval` macro-iterations): same fields the final result carries.
      if (settings.checkpoint && settings.checkpoint_interval > 0 && iter % settings.checkpoint_interval == 0 &&
          !(std::abs(d_e) < settings.energy_tolerance)) {
        FullOptResult snapshot;
        snapshot.checks_passed = true;
        snapshot.iterations = iter;
        snapshot.electronic_energy = e_elec;
        snapshot.occupations = occ;
        snapshot.occupation_state = occ_state;
        const Matrix<T>& u_now = problem.totalRotation();
        snapshot.total_rotation = Matrix<std::complex<double>>(u_now.rows(), u_now.cols());
        for (std::size_t i = 0; i < u_now.rows() * u_now.cols(); ++i)
          snapshot.total_rotation.data()[i] = std::complex<double>(u_now.data()[i]);
        if (saddle) snapshot.total_rotation = settings.saddle.start_rotation * snapshot.total_rotation;
        try {
          settings.checkpoint(snapshot);
        } catch (const std::exception& e) {
          log << "    RESTART checkpoint FAILED (" << e.what() << ")\n";
        }
      }
      // ORBITAL_OPTIMIZER ADAM_NEO: never declare convergence on an ADAM macro-iteration -- a forced ADAM stretch
      // (ADAM_NEO_MIN_ADAM_ITERATIONS) that finds nothing better reports dE ~ 0, which would end the run before NEO has
      // polished the point. The |dE| selector then hands the next macro-iteration to NEO, and only NEO can converge.
      const bool adam_defers_to_neo = neo_available && !run_neo && (saddle_hybrid || (!saddle && settings.orbital_optimizer == OrbitalOptimizer::kAdamNeo));
      // A restart request (ADAM found nothing better than its starting point although the energy still moved inside the run) must not
      // block convergence when the orbital gradient is already below its tolerance: the point is stationary and the energy unchanged.
      // Without this, a run that ends 'restart gradient-converged' returns to the same point every macro-iteration and never stops
      // (seen on casscf_lih: 1000 identical iterations, converged energy). A long run of unchanged energies also ends the loop
      // (3 macro-iterations for the ADAM min-max, whose run merit alternates; 10 otherwise: the learning rate has shrunk by
      // 0.2^10 by then, so no further progress is possible).
      const bool orbital_restart = !run_neo && adam.restartRequested();
      const bool restart_blocks = orbital_restart && !gradient_converged;
      small_dE_streak = std::abs(d_e) < settings.energy_tolerance ? small_dE_streak + 1 : 0;
      const int stall_limit = saddle_adam ? 3 : 10;
      const bool stalled_converged = !run_neo && !adam_defers_to_neo && small_dE_streak >= stall_limit;
      if (stalled_converged && restart_blocks) {
        log << "    Energy unchanged (|dE| < " << settings.energy_tolerance << ") for " << stall_limit
            << " consecutive macro-iterations although ADAM keeps requesting restarts: converged on the energy (max|g| = "
            << std::scientific << std::setprecision(2) << max_gradient << std::defaultfloat << std::setprecision(6) << ").\n";
      }
      if ((std::abs(d_e) < settings.energy_tolerance && !adam_defers_to_neo && !restart_blocks) || stalled_converged) {
        result.converged = true;
        break;
      }
      e_old = e_elec;
    }
    total_macro_iterations += std::min(iter, settings.max_macro_iterations);
    result.occupations = occ;
    result.occupation_state = occ_state;
    {
      const Matrix<T>& u_final = problem.totalRotation();
      result.total_rotation = Matrix<std::complex<double>>(u_final.rows(), u_final.cols());
      for (std::size_t i = 0; i < u_final.rows() * u_final.cols(); ++i) {
        result.total_rotation.data()[i] = std::complex<double>(u_final.data()[i]);
      }
    }
    if (saddle) result.total_rotation = settings.saddle.start_rotation * result.total_rotation;
    result.electronic_energy = e_elec;

    g_final = model.gradient(problem.h(), problem.eri(), occ);
    g_max = 0.0;
    for (const auto& [p, q] : problem.pairs()) g_max = std::max(g_max, std::abs(std::complex<double>(g_final(p, q))));
    result.gradient_max = g_max;

    // ADAM min-max, env RERDMFT_MINMAX_CURVATURE_PROBE=1: second derivative of the energy (fixed occupations/CI) along single rotation
    // parameters at the converged point, by central differences -- electron-positron pairs should be ~ -4 c^2 n_i, the others >= 0.
    if (saddle_adam && std::getenv("RERDMFT_MINMAX_CURVATURE_PROBE") != nullptr) {
      const std::size_t nn = settings.saddle.n_negative;
      const auto& prs = problem.pairs();
      const Matrix<T> g_raw = model.gradient(problem.h(), problem.eri(), occ);
      std::vector<std::size_t> ep, other;
      for (std::size_t i = 0; i < prs.size(); ++i) {
        const std::size_t lo = std::min(prs[i].first, prs[i].second), hi = std::max(prs[i].first, prs[i].second);
        (lo < nn && hi >= nn && occ[hi] > settings.saddle.occupied_threshold ? ep : other).push_back(i);
      }
      const auto occOf = [&](std::size_t i) { return occ[std::max(prs[i].first, prs[i].second)]; };
      std::sort(ep.begin(), ep.end(), [&](std::size_t a, std::size_t b) { return occOf(a) > occOf(b); });
      const auto absG = [&](std::size_t i) { return std::abs(std::complex<double>(g_raw(prs[i].first, prs[i].second))); };
      std::sort(other.begin(), other.end(), [&](std::size_t a, std::size_t b) { return absG(a) > absG(b); });
      const double e0 = model.energy(problem.h(), problem.eri(), occ);
      const auto curvature = [&](std::size_t i, double delta) {
        std::vector<T> step(prs.size(), T{});
        problem.saveBest();
        double e_pm[2];
        for (int sgn = 0; sgn < 2; ++sgn) {
          step[i] = T(sgn == 0 ? delta : -delta);
          problem.applyOrthogonal(spinorRotationMatrix(adamKappaMatrix(h.rows(), prs, step)));
          e_pm[sgn] = model.energy(problem.h(), problem.eri(), occ);
          problem.restoreBest();
        }
        return (e_pm[0] + e_pm[1] - 2.0 * e0) / (delta * delta);
      };
      log << "    Curvature probe (central differences of the energy at fixed occupations/CI along one real rotation parameter; expected for"
             " electron-positron pairs: -4 c^2 n = -4 c^2 x occupation):\n";
      for (std::size_t k = 0; k < std::min<std::size_t>(ep.size(), 4); ++k) {
        const std::size_t i = ep[k];
        log << "      electron-positron pair (" << prs[i].first << "," << prs[i].second << ") n = " << std::setprecision(4) << occOf(i)
            << ": d2E/dt2 = " << std::scientific << std::setprecision(4) << curvature(i, 1e-4) << "  (-4c^2 n = "
            << -4.0 * settings.saddle.speed_of_light * settings.saddle.speed_of_light * occOf(i) << ")" << std::defaultfloat << std::setprecision(6) << "\n";
      }
      for (std::size_t k = 0; k < std::min<std::size_t>(other.size(), 4); ++k) {
        const std::size_t i = other[k];
        log << "      ordinary pair (" << prs[i].first << "," << prs[i].second << ") |g| = " << std::scientific << std::setprecision(2) << absG(i)
            << ": d2E/dt2 = " << std::setprecision(4) << curvature(i, 1e-3) << std::defaultfloat << std::setprecision(6) << "\n";
      }
    }

    // Is the point really a minimum? If the lowest Hessian eigenvalues show a saddle, escape along the
    // negative-curvature eigenvector and re-optimize (see the comment before `withReduced`). Gated on NEO
    // CAPABILITY (`neo_available`), not on which optimizer drove the LAST macro-iteration: `neo_problem` reads
    // whatever state `problem` is in through a shared reference, so this check is equally valid whether that
    // state was reached by ADAM or NEO -- relevant for ADAM_NEO, where either could have run last. The min-max
    // stage (`saddle`) is a saddle by design; its type is verified only under DEBUG TRUE (dense diagonalization
    // below). Also gated on CHECK_HESS_NEO (settings.check_hess_neo, default off): this Davidson diagonalization
    // (Utils/NEO.h's neoLowestHessianEigenpairs) and the escape it can trigger cost extra Hessian-vector products
    // on top of the Newton steps already taken, so they only run when explicitly requested.
    bool escaping = false;
    if (!saddle && neo_available && settings.check_hess_neo) {
    progress("FULL_OPTIMIZATION (NEO): post-loop Hessian check (minimum vs saddle)");
    neo_problem->setOccupations(occ);
    NeoEigenOptions eig_options;
    // The negative-curvature criterion is -1e-6, and the curvatures that matter here can be a few 1e-5 among ~100 (near-)zero modes: a
    // residual tolerance as large as the default 1e-6 declares a Ritz vector converged while it still hides such a mode (weight w gives
    // residual ~ sqrt(w) * 2e-5), so the check would report a saddle as a genuine minimum.
    eig_options.residual_tolerance = 1e-9;
    constexpr std::size_t kRoots = 3;
    withReduced([&](NeoProblem<double>& reduced) {
      const std::size_t n_roots = std::min<std::size_t>(kRoots, reduced.dimension());
      // Preconditioner: was hardcoded `{}` (unpreconditioned) regardless of whether the model
      // actually has a Hessian diagonal available -- harmless when Hv itself was cheap, but once
      // RI made the post-loop check's own Davidson solve newly reachable at non-trivial
      // per-product cost, this became a real, separate slowdown on top of the main Newton loop's
      // own (now-fixed) cost. `reduced.hessianDiagonal()` already correctly forwards to the
      // underlying model's diagonal through both Kramers/spin-restriction wrappers (confirmed by
      // reading KramersRestriction.h / the SpinRestrictedNeoProblem wrapper directly) -- the SAME
      // diagonal the main Newton loop's own preconditioning already uses.
      const NeoEigenResult<double> eig = neoLowestHessianEigenpairs<double>(
          reduced.dimension(), [&](const std::vector<double>& v) { return reduced.hessianVector(v); }, n_roots,
          reduced.hessianDiagonal(), eig_options);
      const int n_negative = static_cast<int>(
          std::count_if(eig.eigenvalues.begin(), eig.eigenvalues.end(), [](double e) { return e < -1e-6; }));
      log << "    Hessian check (lowest " << eig.eigenvalues.size() << " eigenvalue(s) of the "
          << (kr ? "Kramers-restricted" : (!spin_orbits.empty() ? "spin-restricted" : "unrestricted"))
          << " orbital-rotation Hessian at this point):";
      for (double e : eig.eigenvalues) log << " " << std::scientific << std::setprecision(3) << e;
      log << std::defaultfloat << std::setprecision(6) << (eig.converged ? "" : "  (Davidson NOT converged)") << "\n";
      if (n_negative > 0 && !eig.eigenvectors.empty() && escape_attempt < kMaxSaddleEscapeAttempts) {
        const auto& v = eig.eigenvectors.front();  // most negative eigenvalue: eigenvalues is ascending
        constexpr double kEscapeStep = 0.3;
        std::vector<double> step_plus(v.size()), step_minus(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) {
          step_plus[i] = kEscapeStep * v[i];
          step_minus[i] = -kEscapeStep * v[i];
        }
        const double e0 = reduced.energy();
        const double e_plus = reduced.trialEnergy(step_plus);
        const double e_minus = reduced.trialEnergy(step_minus);
        log << "    Escaping the saddle (eigenvalue " << std::scientific << std::setprecision(3)
            << eig.eigenvalues.front() << std::defaultfloat << std::setprecision(6)
            << "): perturbing along its eigenvector, sign chosen by trial energy (" << std::fixed << std::setprecision(10)
            << e_plus << " vs " << e_minus << ", from " << e0 << std::defaultfloat << std::setprecision(6) << "), attempt "
            << (escape_attempt + 1) << "/" << kMaxSaddleEscapeAttempts << "; re-optimizing.\n";
        reduced.accept(e_plus <= e_minus ? step_plus : step_minus);
        escaping = true;
      } else {
        log << "    [" << (n_negative == 0 ? "PASS" : "FAIL")
            << "] the point is a genuine minimum (0 negative eigenvalues)\n";
      }
    });
    }
    // DEBUG TRUE: dense diagonalization of the orbital-rotation Hessian at the converged point (any orbital optimizer) --
    // exact count of the negative eigenvalues, for the minimum and for the saddle (min-max) stage alike.
    if (settings.debug && !escaping) {
      progress("FULL_OPTIMIZATION: dense Hessian diagonalization (type of the solution)");
      if (!model.hessian_matrix) {
        log << "    Hessian check of the type of the solution not available: the model has no dense Hessian matrix.\n";
      } else {
        const auto& eri_dense = denseOf(problem.eri());
        Matrix<double> hessian = model.hessian_matrix(problem.h(), eri_dense, occ);
        const Matrix<double> hessian_full = hessian;  // before the restriction (the negative-mode diagnostic below works in the full space)
        const char* space = "unrestricted";
        if (kr) {
          hessian = kr->contractMatrix(hessian);
          space = "Kramers-restricted";
        } else if (!spin_orbits.empty()) {
          hessian = contractSpinRestricted(hessian, spin_orbits);
          space = "spin-restricted";
        }
        const SymmetricEigenResult dense_eig = diagonalizeSymmetric(hessian);
        const auto& w = dense_eig.eigenvalues;
        const std::size_t n_neg = static_cast<std::size_t>(std::count_if(w.begin(), w.end(), [](double e) { return e < -1e-6; }));
        const std::size_t n_zero = static_cast<std::size_t>(
            std::count_if(w.begin(), w.end(), [](double e) { return std::abs(e) <= 1e-6; }));
        log << "    Hessian check (dense diagonalization of the " << space << " " << hessian.rows() << " x " << hessian.rows()
            << " orbital-rotation Hessian): " << n_neg << " negative eigenvalue(s) (< -1e-6), " << n_zero
            << " zero (|e| <= 1e-6), " << (w.size() - n_neg - n_zero) << " positive; lowest " << std::scientific
            << std::setprecision(3) << w.front() << ", highest negative " << (n_neg > 0 ? w[n_neg - 1] : 0.0)
            << ", lowest non-negative " << (n_neg < w.size() ? w[n_neg] : 0.0) << std::defaultfloat << std::setprecision(6)
            << "\n";
        // Negative-mode diagnostic: is the lowest eigenvector's curvature real? Compare, along that direction (rotation exp(s K(v)) of the
        // current orbitals), v^T H v from the dense Hessian MATRIX, from the Hessian-VECTOR product, and from the second difference of
        // the ENERGY, (E(s) + E(-s) - 2 E(0)) / s^2 (the gradient term cancels in the symmetric difference).
        if (n_neg > 0 && !saddle && (kr || spin_orbits.empty())) {
          std::vector<double> col(hessian.rows());
          for (std::size_t i = 0; i < col.size(); ++i) col[i] = dense_eig.eigenvectors(i, 0);
          std::vector<double> v = kr ? kr->expand(col) : col;
          const std::size_t n = problem.h().rows();
          double nrm = 0.0;
          for (double x : v) nrm += x * x;
          nrm = std::sqrt(nrm);
          for (double& x : v) x /= nrm;
          double q_mat = 0.0;
          for (std::size_t i = 0; i < v.size(); ++i)
            for (std::size_t j = 0; j < v.size(); ++j) q_mat += v[i] * hessian_full(i, j) * v[j];
          const auto hv = model.hessian_vector_dense(problem.h(), eri_dense, occ, v);
          double q_hv = 0.0;
          for (std::size_t i = 0; i < v.size(); ++i) q_hv += v[i] * hv[i];
          const auto& prs = problem.pairs();
          Matrix<T> kgen(n, n, T{});
          for (std::size_t k = 0; k < prs.size(); ++k) {
            const auto [pp, qq] = prs[k];
            kgen(pp, qq) += T(v[k]);
            kgen(qq, pp) -= T(v[k]);
            if constexpr (!std::is_same_v<T, double>) {
              kgen(pp, qq) += std::complex<double>(0.0, v[prs.size() + k]);
              kgen(qq, pp) += std::complex<double>(0.0, v[prs.size() + k]);
            }
          }
          const double e_ref = model.energy(problem.h(), problem.eri(), occ);
          log << std::scientific << std::setprecision(3) << "    Lowest mode (eigenvalue " << w.front() << "): v^T H v from the Hessian matrix = " << q_mat
              << ", from the Hessian-vector product = " << q_hv << "; energy second difference:";
          for (double s : {0.02, 0.05, 0.1}) {
            Matrix<T> sk(n, n, T{}), mk(n, n, T{});
            for (std::size_t a = 0; a < n; ++a) for (std::size_t b = 0; b < n; ++b) { sk(a, b) = kgen(a, b) * s; mk(a, b) = kgen(a, b) * (-s); }
            const Matrix<T> up = spinorRotationMatrix(sk), um = spinorRotationMatrix(mk);
            const double ep = model.energy(oneElectronRotated(problem.h(), up), rotateEri(problem.eri(), up), occ);
            const double em = model.energy(oneElectronRotated(problem.h(), um), rotateEri(problem.eri(), um), occ);
            log << "  s=" << s << ": " << (ep + em - 2.0 * e_ref) / (s * s);
          }
          log << std::defaultfloat << std::setprecision(6) << "\n";
        }
        if (saddle) {
          log << "    [" << (n_neg >= saddle_order && n_neg <= saddle_order_max ? "PASS" : "FAIL") << "] the point is a saddle of order "
              << saddle_order << (saddle_order_max > saddle_order ? "-" + std::to_string(saddle_order_max) : std::string())
              << " (found " << n_neg << " negative eigenvalue(s))\n";
        } else {
          log << "    [" << (n_neg == 0 ? "PASS" : "FAIL") << "] the point is a genuine minimum (0 negative eigenvalues)\n";
        }
      }
    } else if (saddle) {
      log << "    Type of the saddle not checked (DEBUG TRUE: dense diagonalization of the Hessian and count of its negative eigenvalues).\n";
    }
    if (!escaping) break;
    e_elec = model.energy(problem.h(), problem.eri(), occ);
    e_old = e_elec;
  }
  result.iterations = total_macro_iterations;

  log << "  " << (result.converged ? "CONVERGED" : "NOT converged") << " after " << result.iterations
      << " macro-iteration(s).\n";
  printEnergyLine(log, 4, "Final total energy", e_elec + nuclear_repulsion_energy);
  printEnergyLine(log, 4, "Change from occupation-only opt.", e_elec - e_start);
  if (neo_problem && neo_problem->floorRejections() > 0) {
    log << "    Note: " << neo_problem->floorRejections() << " trial step(s) were rejected because the energy fell more than "
        << settings.saddle.collapse_guard << " Hartree below the no-pair minimum (variational collapse guard).\n";
  }
  if (!std::isnan(settings.reference_total_energy)) {
    printEnergyLine(log, 4, settings.reference_label, e_elec + nuclear_repulsion_energy - settings.reference_total_energy);
  }
  {
    // h-onebody = sum_p n_p h_pp in the final (rotated) orbitals unless the model has its own, Vee = E - h-onebody, then the 2-RDM trace check
    double h_onebody = 0.0;
    if (!(model.one_body_energy && model.one_body_energy(h_onebody))) {
      h_onebody = 0.0;
      for (std::size_t p = 0; p < occ.size() && p < problem.h().rows(); ++p) h_onebody += occ[p] * std::real(std::complex<double>(problem.h()(p, p)));
    }
    // GAUNT TRUE: Vee (Coulomb) = the same energy at the same orbitals/occupations/amplitudes with the Dirac-Coulomb integrals alone;
    // Vee (Gaunt) = Vee - Vee (Coulomb).
    double vee_gaunt = std::numeric_limits<double>::quiet_NaN();
    {
      // The dense companion lives in the basis of the integrals handed to the run: in the min-max stage those were pre-rotated by the
      // start rotation, so the companion needs start_rotation * (rotation found here). Cholesky/RI drop their own Gaunt tail instead.
      Matrix<T> u_companion = problem.totalRotation();
      if constexpr (!std::is_same_v<T, double>) {
        if (saddle) u_companion = settings.saddle.start_rotation * u_companion;
      }
      if (const auto eri_coulomb = coulombOnlyEri(problem.eri(), settings, u_companion)) {
        const std::size_t n_h = problem.h().rows();
        const double vee_coulomb = model.energy(Matrix<T>(n_h, n_h, T{}), *eri_coulomb, occ);
        vee_gaunt = (e_elec - h_onebody) - vee_coulomb;
      }
    }
    printEnergyComponents(log, 4, h_onebody, e_elec - h_onebody, nuclear_repulsion_energy, vee_gaunt);
    if (settings.print_two_rdm_trace) settings.print_two_rdm_trace(occ, occ_state, log);
  }
  log << "    Final max |orbital gradient entry|: " << std::scientific << std::setprecision(3) << g_max
      << std::defaultfloat << std::setprecision(6) << "\n";
  if (n_occ_unconverged > 0) {
    log << "    Note: the occupation optimizer reported no convergence in " << n_occ_unconverged
        << " of the macro-iterations (its own iteration limit).\n";
  }
  if (model.print_occupations) {
    log << "  Occupation numbers after the macro-iteration loop:\n";
    model.print_occupations(occ, log);
  }
  // Final test: are the optimized orbitals still Kramers pairs (and is the PNOF
  // pair-symmetric energy shortcut still valid)?
  bool final_ok = true;
  auto final_verdict = [&](bool pass, const std::string& what) {
    log << "    [" << (pass ? "PASS" : "FAIL") << "] " << what << "\n";
    final_ok = final_ok && pass;
  };
  log << "  c) Final test of the optimized orbitals:\n";
  log << std::scientific << std::setprecision(2);
  if constexpr (!std::is_same_v<T, double>) {
    if (kr) {
      const double u_dev = timeReversalDeviation(problem.totalRotation());
      const double h_dev = timeReversalDeviation(problem.h());
      double h_scale = 0.0;
      for (std::size_t p = 0; p < problem.h().rows(); ++p)
        for (std::size_t q = 0; q < problem.h().cols(); ++q)
          h_scale = std::max(h_scale, std::abs(std::complex<double>(problem.h()(p, q))));
      double eri_dev = 0.0, eri_scale = 0.0;
      if (settings.debug) {  // two-electron structure of the final basis: DEBUG only (dense integrals)
        const auto dev = twoBodyTimeReversalDeviation(denseOf(problem.eri()));
        eri_dev = dev.first;
        eri_scale = dev.second;
      }
      const double occ_dev = kramersOccupationDeviation(occ);
      const auto joint_final = jointOrbitalGradient(g_final, problem.pairs());
      double nu_scale = 0.0;
      for (double v : joint_final) nu_scale = std::max(nu_scale, std::abs(v));
      const double nu_dev = kr->asymmetry(joint_final);
      log << "    total rotation U: max |U(P p,P q) - s_p s_q conj U(p,q)| = " << u_dev << "\n";
      log << "    h in the final basis: max |h(P p,P q) - s_p s_q conj h(p,q)| = " << h_dev << " (max |h| = " << h_scale << ")\n";
      if (settings.debug) log << "    eri in the final basis: max |<Pa Pb|Pc Pd> - s_a s_b s_c s_d conj <ab|cd>| = " << eri_dev << " (max |eri| = " << eri_scale << ")\n";
      log << "    occupations: max |n_a - n_abar| = " << occ_dev << "\n";
      log << "    final orbital gradient: max |nu - R nu| = " << nu_dev << " (max |nu| = " << nu_scale << ")\n";
      final_verdict(u_dev < 1e-8, "total orbital rotation commutes with time reversal (Theta|2k> = |2k+1> preserved)");
      final_verdict(h_dev <= 1e-8 * std::max(1.0, h_scale), "one-electron integrals keep the Kramers-pair structure");
      if (settings.debug) final_verdict(eri_dev <= 1e-8 * std::max(1.0, eri_scale), "two-electron integrals keep the Kramers-pair structure");
      final_verdict(occ_dev < 2e-6, "occupation numbers equal within every Kramers pair");
      // The 1e-12 floor alone assumes roundoff scales with the GRADIENT's own magnitude
      // (nu_scale); for C4_DHF the gradient/occupation-optimization sums also touch h/eri
      // entries up to ~h_scale/eri_scale in magnitude (the negative-energy branch, order
      // -2mc^2 ~ 1e4 Hartree, always multiplied by an exactly-zero occupation coefficient but
      // still summed over), so roundoff can reach ~machine-epsilon*h_scale even though the
      // PHYSICAL asymmetry is zero -- confirmed directly (JK_only/MULLER, water/STO-3G C4_DHF:
      // nu_dev 7.35e-12 with h_scale 3.76e4, comfortably explained by ~100*eps*h_scale but far
      // above the un-scaled 1e-12 floor). X2C's own h_scale is chemical-size, so this term stays
      // well below 1e-12 there and does not loosen that check.
      final_verdict(nu_dev <= 1e-6 * std::max(nu_scale, 1e-10) + 1e-12 +
                                  1000.0 * std::numeric_limits<double>::epsilon() *
                                      std::max({h_scale, eri_scale, settings.roundoff_scale}),
                    "final orbital gradient is time-reversal symmetric");
    } else {
      log << "    (Kramers pairing test not applicable: no Kramers restriction requested)\n";
    }
  } else if (!spin_partner.empty()) {
    const std::size_t n_so = problem.h().rows();
    double h_dev = 0.0, e_dev = 0.0, h_scale = 0.0, e_scale = 0.0;
    for (std::size_t p = 0; p < n_so; ++p)
      for (std::size_t q = 0; q < n_so; ++q) {
        h_scale = std::max(h_scale, std::abs(problem.h()(p, q)));
        h_dev = std::max(h_dev, std::abs(problem.h()(spin_partner[p], spin_partner[q]) - problem.h()(p, q)));
      }
    if (settings.debug) {  // two-electron part: DEBUG only (dense integrals)
      const auto& eri_final = denseOf(problem.eri());
      for (std::size_t a = 0; a < n_so; ++a)
        for (std::size_t b = 0; b < n_so; ++b)
          for (std::size_t c = 0; c < n_so; ++c)
            for (std::size_t d = 0; d < n_so; ++d) {
              e_scale = std::max(e_scale, std::abs(eri_final(a, b, c, d)));
              e_dev = std::max(e_dev, std::abs(eri_final(spin_partner[a], spin_partner[b], spin_partner[c], spin_partner[d]) -
                                                eri_final(a, b, c, d)));
            }
    }
    log << "    spin symmetry of the final basis: max |h(alpha)-h(beta)| = " << h_dev << " (max |h| = " << h_scale << ")";
    if (settings.debug) log << ", max |eri(alpha..)-eri(beta..)| = " << e_dev << " (max |eri| = " << e_scale << ")";
    log << "\n";
    final_verdict(h_dev <= 1e-8 * std::max(1.0, h_scale), "one-electron integrals keep alpha/beta (spin-restricted) symmetry");
    if (settings.debug) final_verdict(e_dev <= 1e-8 * std::max(1.0, e_scale), "two-electron integrals keep alpha/beta (spin-restricted) symmetry");
  } else {
    log << "    (Kramers pairing test not applicable to real NON_REL spin-orbitals)\n";
  }
  if (settings.debug && model.symmetric_shortcut_energy) {
    const double e_full = model.energy(problem.h(), problem.eri(), occ);
    const double e_sym = model.symmetric_shortcut_energy(problem.h(), problem.eri(), occ);
    log << "    energy, full two-RDM vs pair-symmetric shortcut (pnofElectronicEnergy):\n";
    printEnergyLine(log, 6, "Full two-RDM", e_full);
    printEnergyLine(log, 6, "Pair-symmetric", e_sym);
    printScientificLine(log, 6, "Difference", std::abs(e_full - e_sym), " Hartree");
    final_verdict(std::abs(e_full - e_sym) < 1e-8, "integrals still have the Kramers/spin-pair symmetry the PNOF shortcut assumes");
  }
  log << "  Final test: " << (final_ok ? "all checks PASSED" : "a check FAILED -- inspect the values above") << "\n";
  log << std::defaultfloat << std::setprecision(6);
  if (minmax_collapsed) {
    result.checks_passed = false;
    result.converged = false;
  }
  return result;
}

// ---------------------------------------------------------------------
// Public entry points: dense tensor or Cholesky vectors (settings.cholesky)
// ---------------------------------------------------------------------

namespace {

// Decomposes the dense MO integrals into Cholesky vectors and verifies the reconstruction
// (all elements for small n, a strided sample otherwise). `n_negative` (C4_DHF only): occupations
// are EXACTLY 0 on the negative-energy branch (buildPnofFullTwoRdm/jkHartree|ExchangeCoupling both
// vanish whenever either index has occ 0), and n_negative>0 additionally excludes those indices
// from every orbital rotation (excludeNegative) -- so no energy/gradient/Hessian sum ever needs
// the TRUE VALUE of an eri element touching that branch, only that IT NOT POISON the decomposition
// of the (chemically relevant) positive-energy sub-block it's fetched alongside. Confirmed
// directly it does: on LiH/6-31G C4_DHF the negative branch's sheer magnitude (~-2mc^2, order
// 1e4 Hartree) made the pivoted decomposition of the FULL tensor reconstruct even the
// positive-only sub-block only to ~3.5e-05 at the default 1e-10 threshold (vs. ~1e-15 for
// NON_REL/X2C's own, single-scale tensors) -- so those entries are zeroed out (not merely
// excluded from the check) before decomposition when n_negative>0, eliminating the mixed-scale
// pivot competition entirely; the check below then confirms the positive-block reconstruction
// this actually achieves.
template <typename T>
CholeskyEri<T> makeCholeskyEri(const Tensor4<T>& eri, double threshold, std::ostream& log,
                               std::size_t n_negative = 0) {
  Tensor4<T> sanitized;
  const Tensor4<T>* decompose_from = &eri;
  if (n_negative > 0) {
    sanitized = eri;
    const std::size_t n_full = eri.dim0();
    for (std::size_t a = 0; a < n_full; ++a) {
      for (std::size_t b = 0; b < n_full; ++b) {
        for (std::size_t c = 0; c < n_full; ++c) {
          for (std::size_t d = 0; d < n_full; ++d) {
            if (a < n_negative || b < n_negative || c < n_negative || d < n_negative) {
              sanitized(a, b, c, d) = T{};
            }
          }
        }
      }
    }
    decompose_from = &sanitized;
  }
  const std::size_t n = eri.dim0();
  const std::size_t n_check = n - n_negative;
  const std::size_t total = n_check * n_check * n_check * n_check;
  const std::size_t stride = total > 20000000 ? total / 20000000 + 1 : 1;
  // Batched pivoting (the default, fastest) can lose accuracy on a tensor with roundoff-level non-PSD
  // noise at tight thresholds (CO/cc-pVDZ X2C at 1e-10: reconstruction error 8e-8 before the
  // in-batch pivot guard was added): verify the reconstruction and, if it misses the tolerance,
  // redo the decomposition with a smaller batch (64 -> 8 -> 1, the last being classic greedy).
  const double tolerance = 100.0 * threshold + 1e-9;
  CholeskyEri<T> ch;
  double worst = 0.0;
  for (const std::size_t batch : {std::size_t{64}, std::size_t{8}, std::size_t{1}}) {
    ch = CholeskyEri<T>::fromDense(*decompose_from, threshold, batch);
    worst = 0.0;
    for (std::size_t flat = 0; flat < total; flat += stride) {
      const std::size_t d = n_negative + flat % n_check, c = n_negative + (flat / n_check) % n_check,
                         b = n_negative + (flat / (n_check * n_check)) % n_check,
                         a = n_negative + flat / (n_check * n_check * n_check);
      worst = std::max(worst, std::abs(std::complex<double>(ch(a, b, c, d) - eri(a, b, c, d))));
    }
    if (worst <= tolerance) break;
    log << "  Cholesky decomposition (batch " << batch << ") reconstructs the integrals only to " << std::scientific
        << std::setprecision(2) << worst << " (tolerance " << tolerance << ")" << std::defaultfloat
        << std::setprecision(6) << (batch > 1 ? ": retrying with a smaller batch\n" : "\n");
  }
  log << "  Cholesky decomposition of the MO integrals (Coulomb grouping, threshold " << threshold << "): "
      << ch.nVectors() << " vectors for n = " << n << " spinors (n^2 = " << n * n << ")";
  if (n_negative > 0) {
    log << "; reconstruction checked over the " << n_check
        << " positive-energy spinors only (the rest never enters an energy/gradient/Hessian sum"
           " with a nonzero coefficient)";
  }
  log << "; max |reconstruction - dense| = " << std::scientific << std::setprecision(2) << worst
      << std::defaultfloat << std::setprecision(6) << (stride > 1 ? " (sampled)" : "") << "\n";
  if (worst > tolerance) {
    throw std::runtime_error("the Cholesky vectors do not reproduce the two-electron integrals");
  }
  return ch;
}

}  // namespace

template <typename T>
FullOptResult runFullOptimizationJk(const Matrix<T>& h, const Tensor4<T>& eri,
                                    const std::vector<double>& occupations,
                                    const std::vector<double>& state, JkFunctional functional,
                                    std::size_t f_l, double n_electrons, std::size_t n_total,
                                    std::size_t n_frozen, std::size_t n_inactive_below,
                                    std::size_t n_active,
                                    bool two_columns, const FullOptSettings& settings,
                                    bool kramers_restricted, double nuclear_repulsion_energy,
                                    std::ostream& log, const std::vector<std::size_t>& spin_partner,
                                    std::size_t n_negative, const UkbDirectSource* ukb_direct,
                              std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock,
                              Matrix<T> extra_direct_c0) {
  if (settings.cholesky) {
    const CholeskyEri<T> ch = makeCholeskyEri(eri, settings.cholesky_threshold, log, n_negative);
    const auto model = makeJkOnlyModel<T, CholeskyEri<T>>(functional, f_l, n_electrons, n_total,
                                                          n_frozen, n_inactive_below, n_active,
                                                          two_columns, n_negative, ukb_direct,
                                                          extra_direct_fock, extra_direct_c0);
    return runFullOptimization<T, CholeskyEri<T>>(h, ch, occupations, state, model, settings,
                                                   kramers_restricted, nuclear_repulsion_energy, log,
                                                   spin_partner, n_negative);
  }
  const auto model = makeJkOnlyModel<T, Tensor4<T>>(functional, f_l, n_electrons, n_total,
                                                    n_frozen, n_inactive_below, n_active,
                                                    two_columns, n_negative, ukb_direct,
                                                    extra_direct_fock, extra_direct_c0);
  return runFullOptimization<T, Tensor4<T>>(h, eri, occupations, state, model, settings,
                                              kramers_restricted, nuclear_repulsion_energy, log,
                                              spin_partner, n_negative);
}

template <typename T>
FullOptResult runFullOptimizationPnof(const Matrix<T>& h, const Tensor4<T>& eri,
                                      const std::vector<double>& occupations,
                                      const std::vector<double>& state, PnofFunctional functional,
                                      const std::vector<PnofGeminal>& geminals, std::size_t n_core,
                                      int pnof_subspaces, int pnof_coupling, bool relativistic,
                                      bool sqp_occupations, std::size_t n_total,
                                      const FullOptSettings& settings, bool kramers_restricted,
                                      double nuclear_repulsion_energy, std::ostream& log,
                                      const std::vector<std::size_t>& spin_partner,
                                      std::size_t n_negative, const UkbDirectSource* ukb_direct,
                              std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock,
                              Matrix<T> extra_direct_c0) {
  if (settings.cholesky) {
    const CholeskyEri<T> ch = makeCholeskyEri(eri, settings.cholesky_threshold, log, n_negative);
    const auto model = makePnofModel<T, CholeskyEri<T>>(functional, geminals, n_core, pnof_subspaces,
                                                        pnof_coupling, relativistic, sqp_occupations,
                                                        n_total, n_negative, ukb_direct,
                                                        extra_direct_fock, extra_direct_c0);
    return runFullOptimization<T, CholeskyEri<T>>(h, ch, occupations, state, model, settings,
                                                   kramers_restricted, nuclear_repulsion_energy, log,
                                                   spin_partner, n_negative);
  }
  const auto model = makePnofModel<T, Tensor4<T>>(functional, geminals, n_core, pnof_subspaces,
                                                  pnof_coupling, relativistic, sqp_occupations, n_total,
                                                  n_negative, ukb_direct, extra_direct_fock, extra_direct_c0);
  return runFullOptimization<T, Tensor4<T>>(h, eri, occupations, state, model, settings,
                                             kramers_restricted, nuclear_repulsion_energy, log,
                                             spin_partner, n_negative);
}

namespace {

// ---------------------------------------------------------------------
// No-pair (C4_DHF) trim: the negative-energy branch never takes part in the orbital optimization (its occupations
// are exactly 0 and every pair touching it is excluded from the rotations), yet it makes every integral array,
// rotation and gradient (RKB dimension n) about 4-8x more expensive than the positive-energy problem (n/2) that is
// actually solved. The macro loop therefore runs on the positive-energy block alone and the result is embedded back.
// ---------------------------------------------------------------------
// The trimmed (no-pair) runs never see the negative-energy branch, whose ~1e4 Hartree entries set the roundoff of the
// gradient sums (see the time-reversal checks): carry the untrimmed scale in the settings.
FullOptResult embedTrimmedResult(FullOptResult r, std::size_t off, std::size_t n_full);

template <typename T>
SymmetricEri<T> positiveBlock(const SymmetricEri<T>& e, std::size_t off);

template <typename T>
FullOptSettings withRoundoffScale(FullOptSettings s, const Matrix<T>& h, std::size_t n_negative) {
  if constexpr (std::is_same_v<T, std::complex<double>>) {
    // The dense Dirac-Coulomb companion (GAUNT) is trimmed to the positive-energy block like the integrals themselves.
    using Ptr = std::shared_ptr<const SymmetricEri<std::complex<double>>>;
    if (const Ptr* p = std::any_cast<Ptr>(&s.coulomb_eri); p && *p && n_negative > 0)
      s.coulomb_eri = Ptr(std::make_shared<const SymmetricEri<std::complex<double>>>(positiveBlock(**p, n_negative)));
  }
  // The trimmed loop's periodic checkpoint result is in the positive-energy block: embed it back before handing it on.
  if (s.checkpoint) {
    s.checkpoint = [inner = s.checkpoint, n_negative, n_full = h.rows()](const FullOptResult& r) {
      inner(embedTrimmedResult(r, n_negative, n_full));
    };
  }
  if (s.print_two_rdm_trace) {  // the trimmed loop's occupations lack the negative-energy block: pad them
    s.print_two_rdm_trace = [inner = s.print_two_rdm_trace, n_negative](const std::vector<double>& occ, const std::vector<double>& state,
                                                                        std::ostream& out) {
      std::vector<double> full(n_negative, 0.0);
      full.insert(full.end(), occ.begin(), occ.end());
      inner(full, state, out);
    };
  }
  for (std::size_t p = 0; p < h.rows(); ++p)
    for (std::size_t q = 0; q < h.cols(); ++q) s.roundoff_scale = std::max(s.roundoff_scale, std::abs(std::complex<double>(h(p, q))));
  return s;
}

template <typename T>
Matrix<T> positiveBlock(const Matrix<T>& h, std::size_t off) {
  const std::size_t m = h.rows() - off;
  Matrix<T> out(m, m);
  for (std::size_t p = 0; p < m; ++p)
    for (std::size_t q = 0; q < m; ++q) out(p, q) = h(p + off, q + off);
  return out;
}
template <typename T>
Tensor4<T> positiveBlock(const Tensor4<T>& e, std::size_t off) {
  const std::size_t m = e.dim0() - off;
  Tensor4<T> out(m, m, m, m);
  for (std::size_t a = 0; a < m; ++a)
    for (std::size_t b = 0; b < m; ++b)
      for (std::size_t c = 0; c < m; ++c)
        for (std::size_t d = 0; d < m; ++d) out(a, b, c, d) = e(a + off, b + off, c + off, d + off);
  return out;
}
template <typename T>
SymmetricEri<T> positiveBlock(const SymmetricEri<T>& e, std::size_t off) {
  const std::size_t m = e.dim0() - off;
  SymmetricEri<T> out(m);
  for (std::size_t a = 0; a < m; ++a)
    for (std::size_t c = a; c < m; ++c)
      for (std::size_t b = 0; b < m; ++b)
        for (std::size_t d = 0; d < m; ++d) out.set(a, b, c, d, e(a + off, b + off, c + off, d + off));
  return out;
}
template <typename T>
CholeskyEri<T> positiveBlock(const CholeskyEri<T>& e, std::size_t off) { return e.restricted(off); }
// USE_RI's own FULL_OPTIMIZATION occupation-optimizer extension (C4_SPINOR's own no-pair trim --
// X2C never has n_negative > 0, so this is never actually exercised there, but must still compile
// for the SAME runFullOptimizationJk/Pnof(RiMoEri) overload both methods share).
inline RiMoEri positiveBlock(const RiMoEri& e, std::size_t off) { return e.positiveBlock(off); }
// NON_REL never has n_negative > 0 (no negative-energy branch at all) -- this must still compile
// (runFullOptimizationPccd<T,Eri> is a single generic template, instantiated for Eri =
// RiNonRelSpinMoEri too, and its n_negative>0 branch is compiled regardless of whether it is ever
// taken at runtime), but is never actually reached; a real implementation would need to decide
// what "the top [off, n_total) slice" even means for a spin-orbital-doubled, spatial-only B
// tensor, which has no answer worth writing since it is dead code.
inline RiNonRelSpinMoEri positiveBlock(const RiNonRelSpinMoEri&, std::size_t) {
  throw std::runtime_error("positiveBlock(RiNonRelSpinMoEri): NON_REL never has n_negative > 0");
}

// FUNCTIONAL_DIRECT_4C: the no-pair trim above drops `off` rows/columns from `h`/`eri` (the MO
// basis the recursive call now works in), so `ukb_direct_c0` -- which maps the FIXED UKB basis
// into that SAME MO basis -- must drop the matching `off` COLUMNS (never rows: those are indexed
// by the untouched UKB basis, not the MO one). Returns std::nullopt when `source` is null, so
// every call site can write `ukb_direct ? &*trimmed : nullptr` uniformly.
std::optional<UkbDirectSource> positiveBlockUkbDirect(const UkbDirectSource* source, std::size_t off) {
  if (!source) return std::nullopt;
  const std::size_t rows = source->c0.rows(), cols = source->c0.cols() - off;
  Matrix<std::complex<double>> c0_trim(rows, cols);
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t c = 0; c < cols; ++c) c0_trim(r, c) = source->c0(r, c + off);
  return UkbDirectSource{source->h_rkb, source->eri, std::move(c0_trim), source->use_ri, source->ri};
}

FullOptResult embedTrimmedResult(FullOptResult r, std::size_t off, std::size_t n_full) {
  std::vector<double> occ(off, 0.0);
  occ.insert(occ.end(), r.occupations.begin(), r.occupations.end());
  r.occupations = std::move(occ);
  if (r.total_rotation.rows() > 0) {
    Matrix<std::complex<double>> u(n_full, n_full, std::complex<double>(0.0, 0.0));
    for (std::size_t i = 0; i < off; ++i) u(i, i) = 1.0;
    for (std::size_t p = 0; p < r.total_rotation.rows(); ++p)
      for (std::size_t q = 0; q < r.total_rotation.cols(); ++q) u(off + p, off + q) = r.total_rotation(p, q);
    r.total_rotation = std::move(u);
  }
  return r;
}

}  // namespace

template <typename T>
FullOptResult runFullOptimizationJk(const Matrix<T>& h, const CholeskyEri<T>& eri,
                                    const std::vector<double>& occupations,
                                    const std::vector<double>& state, JkFunctional functional,
                                    std::size_t f_l, double n_electrons, std::size_t n_total,
                                    std::size_t n_frozen, std::size_t n_inactive_below,
                                    std::size_t n_active,
                                    bool two_columns, const FullOptSettings& settings,
                                    bool kramers_restricted, double nuclear_repulsion_energy,
                                    std::ostream& log, const std::vector<std::size_t>& spin_partner,
                                    std::size_t n_negative, const UkbDirectSource* ukb_direct,
                              std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock,
                              Matrix<T> extra_direct_c0) {
  if (n_negative > 0) {
    log << "\n  No-pair treatment: the " << n_negative << " negative-energy indices take no part in the optimization, so the loop runs on the\n"
           "  positive-energy block alone (" << n_total - n_negative << " spinors) and the result is embedded back.\n";
    const auto trimmed_ukb_direct = positiveBlockUkbDirect(ukb_direct, n_negative);
    return embedTrimmedResult(
        runFullOptimizationJk<T>(positiveBlock(h, n_negative), positiveBlock(eri, n_negative),
                                 std::vector<double>(occupations.begin() + static_cast<std::ptrdiff_t>(n_negative), occupations.end()),
                                 state, functional, f_l, n_electrons, n_total - n_negative, n_frozen,
                                 n_inactive_below - n_negative, n_active, two_columns, withRoundoffScale(settings, h, n_negative), kramers_restricted,
                                 nuclear_repulsion_energy, log, spin_partner, 0,
                                 trimmed_ukb_direct ? &*trimmed_ukb_direct : nullptr, extra_direct_fock, extra_direct_c0),
        n_negative, n_total);
  }
  const auto model = makeJkOnlyModel<T, CholeskyEri<T>>(functional, f_l, n_electrons, n_total, n_frozen,
                                                        n_inactive_below, n_active, two_columns, n_negative,
                                                        ukb_direct, extra_direct_fock, extra_direct_c0);
  return runFullOptimization<T, CholeskyEri<T>>(h, eri, occupations, state, model, settings, kramers_restricted,
                                                 nuclear_repulsion_energy, log, spin_partner, n_negative);
}

template <typename T>
FullOptResult runFullOptimizationPnof(const Matrix<T>& h, const CholeskyEri<T>& eri,
                                      const std::vector<double>& occupations,
                                      const std::vector<double>& state, PnofFunctional functional,
                                      const std::vector<PnofGeminal>& geminals, std::size_t n_core,
                                      int pnof_subspaces, int pnof_coupling, bool relativistic,
                                      bool sqp_occupations, std::size_t n_total,
                                      const FullOptSettings& settings, bool kramers_restricted,
                                      double nuclear_repulsion_energy, std::ostream& log,
                                      const std::vector<std::size_t>& spin_partner, std::size_t n_negative,
                                      const UkbDirectSource* ukb_direct,
                              std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock,
                              Matrix<T> extra_direct_c0) {
  if (n_negative > 0) {
    log << "\n  No-pair treatment: the " << n_negative << " negative-energy indices take no part in the optimization, so the loop runs on the\n"
           "  positive-energy block alone (" << n_total - n_negative << " spinors) and the result is embedded back.\n";
    std::vector<PnofGeminal> shifted = geminals;
    for (PnofGeminal& g : shifted) {
      if (g.i < n_negative || g.ibar < n_negative) throw std::runtime_error("FULL_OPTIMIZATION: a geminal touches the negative-energy branch");
      g.i -= n_negative;
      g.ibar -= n_negative;
    }
    const auto trimmed_ukb_direct = positiveBlockUkbDirect(ukb_direct, n_negative);
    return embedTrimmedResult(
        runFullOptimizationPnof<T>(positiveBlock(h, n_negative), positiveBlock(eri, n_negative),
                                   std::vector<double>(occupations.begin() + static_cast<std::ptrdiff_t>(n_negative), occupations.end()),
                                   state, functional, shifted, n_core, pnof_subspaces, pnof_coupling, relativistic,
                                   sqp_occupations, n_total - n_negative, withRoundoffScale(settings, h, n_negative), kramers_restricted,
                                   nuclear_repulsion_energy, log, spin_partner, 0,
                                   trimmed_ukb_direct ? &*trimmed_ukb_direct : nullptr, extra_direct_fock, extra_direct_c0),
        n_negative, n_total);
  }
  const auto model = makePnofModel<T, CholeskyEri<T>>(functional, geminals, n_core, pnof_subspaces, pnof_coupling,
                                                      relativistic, sqp_occupations, n_total, n_negative,
                                                      ukb_direct, extra_direct_fock, extra_direct_c0);
  return runFullOptimization<T, CholeskyEri<T>>(h, eri, occupations, state, model, settings, kramers_restricted,
                                                 nuclear_repulsion_energy, log, spin_partner, n_negative);
}

template <typename T>
FullOptResult runFullOptimizationJk(const Matrix<T>& h, const SymmetricEri<T>& eri,
                                    const std::vector<double>& occupations,
                                    const std::vector<double>& state, JkFunctional functional,
                                    std::size_t f_l, double n_electrons, std::size_t n_total,
                                    std::size_t n_frozen, std::size_t n_inactive_below,
                                    std::size_t n_active,
                                    bool two_columns, const FullOptSettings& settings,
                                    bool kramers_restricted, double nuclear_repulsion_energy,
                                    std::ostream& log, const std::vector<std::size_t>& spin_partner,
                                    std::size_t n_negative, const UkbDirectSource* ukb_direct,
                              std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock,
                              Matrix<T> extra_direct_c0) {
  if (n_negative > 0) {
    log << "\n  No-pair treatment: the " << n_negative << " negative-energy indices take no part in the optimization, so the loop runs on the\n"
           "  positive-energy block alone (" << n_total - n_negative << " spinors) and the result is embedded back.\n";
    const auto trimmed_ukb_direct = positiveBlockUkbDirect(ukb_direct, n_negative);
    return embedTrimmedResult(
        runFullOptimizationJk<T>(positiveBlock(h, n_negative), positiveBlock(eri, n_negative),
                                 std::vector<double>(occupations.begin() + static_cast<std::ptrdiff_t>(n_negative), occupations.end()),
                                 state, functional, f_l, n_electrons, n_total - n_negative, n_frozen,
                                 n_inactive_below - n_negative, n_active, two_columns, withRoundoffScale(settings, h, n_negative), kramers_restricted,
                                 nuclear_repulsion_energy, log, spin_partner, 0,
                                 trimmed_ukb_direct ? &*trimmed_ukb_direct : nullptr, extra_direct_fock, extra_direct_c0),
        n_negative, n_total);
  }
  const auto model = makeJkOnlyModel<T, SymmetricEri<T>>(functional, f_l, n_electrons, n_total, n_frozen,
                                                        n_inactive_below, n_active, two_columns, n_negative,
                                                        ukb_direct, extra_direct_fock, extra_direct_c0);
  return runFullOptimization<T, SymmetricEri<T>>(h, eri, occupations, state, model, settings, kramers_restricted,
                                                 nuclear_repulsion_energy, log, spin_partner, n_negative);
}

template <typename T>
FullOptResult runFullOptimizationPnof(const Matrix<T>& h, const SymmetricEri<T>& eri,
                                      const std::vector<double>& occupations,
                                      const std::vector<double>& state, PnofFunctional functional,
                                      const std::vector<PnofGeminal>& geminals, std::size_t n_core,
                                      int pnof_subspaces, int pnof_coupling, bool relativistic,
                                      bool sqp_occupations, std::size_t n_total,
                                      const FullOptSettings& settings, bool kramers_restricted,
                                      double nuclear_repulsion_energy, std::ostream& log,
                                      const std::vector<std::size_t>& spin_partner, std::size_t n_negative,
                                      const UkbDirectSource* ukb_direct,
                              std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock,
                              Matrix<T> extra_direct_c0) {
  if (n_negative > 0) {
    log << "\n  No-pair treatment: the " << n_negative << " negative-energy indices take no part in the optimization, so the loop runs on the\n"
           "  positive-energy block alone (" << n_total - n_negative << " spinors) and the result is embedded back.\n";
    std::vector<PnofGeminal> shifted = geminals;
    for (PnofGeminal& g : shifted) {
      if (g.i < n_negative || g.ibar < n_negative) throw std::runtime_error("FULL_OPTIMIZATION: a geminal touches the negative-energy branch");
      g.i -= n_negative;
      g.ibar -= n_negative;
    }
    const auto trimmed_ukb_direct = positiveBlockUkbDirect(ukb_direct, n_negative);
    return embedTrimmedResult(
        runFullOptimizationPnof<T>(positiveBlock(h, n_negative), positiveBlock(eri, n_negative),
                                   std::vector<double>(occupations.begin() + static_cast<std::ptrdiff_t>(n_negative), occupations.end()),
                                   state, functional, shifted, n_core, pnof_subspaces, pnof_coupling, relativistic,
                                   sqp_occupations, n_total - n_negative, withRoundoffScale(settings, h, n_negative), kramers_restricted,
                                   nuclear_repulsion_energy, log, spin_partner, 0,
                                   trimmed_ukb_direct ? &*trimmed_ukb_direct : nullptr, extra_direct_fock, extra_direct_c0),
        n_negative, n_total);
  }
  const auto model = makePnofModel<T, SymmetricEri<T>>(functional, geminals, n_core, pnof_subspaces, pnof_coupling,
                                                      relativistic, sqp_occupations, n_total, n_negative,
                                                      ukb_direct, extra_direct_fock, extra_direct_c0);
  return runFullOptimization<T, SymmetricEri<T>>(h, eri, occupations, state, model, settings, kramers_restricted,
                                                 nuclear_repulsion_energy, log, spin_partner, n_negative);
}

// USE_RI's own FULL_OPTIMIZATION occupation-optimizer extension: the RI-MO Eri overloads.
// RiMoEri (T=complex<double>, shared by X2C's own ns=0 shim and C4_SPINOR): C4_SPINOR's no-pair
// trim (n_negative > 0) is handled exactly like the CholeskyEri/SymmetricEri overloads above; X2C
// simply never takes that branch (n_negative is always 0 there). `T` is a genuine template
// parameter (deducible from `h`/explicitly given, same as the Tensor4/CholeskyEri/SymmetricEri
// overloads above), even though RiMoEri itself is only ever meaningful for T=complex<double> --
// restricted to that one instantiation below, never actually requested for any other T.
template <typename T>
FullOptResult runFullOptimizationJk(const Matrix<T>& h, const RiMoEri& eri,
                                    const std::vector<double>& occupations,
                                    const std::vector<double>& state, JkFunctional functional,
                                    std::size_t f_l, double n_electrons, std::size_t n_total,
                                    std::size_t n_frozen, std::size_t n_inactive_below,
                                    std::size_t n_active,
                                    bool two_columns, const FullOptSettings& settings,
                                    bool kramers_restricted, double nuclear_repulsion_energy,
                                    std::ostream& log, const std::vector<std::size_t>& spin_partner,
                                    std::size_t n_negative, const UkbDirectSource* ukb_direct,
                              std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock,
                              Matrix<T> extra_direct_c0) {
  if (n_negative > 0) {
    log << "\n  No-pair treatment: the " << n_negative << " negative-energy indices take no part in the optimization, so the loop runs on the\n"
           "  positive-energy block alone (" << n_total - n_negative << " spinors) and the result is embedded back.\n";
    const auto trimmed_ukb_direct = positiveBlockUkbDirect(ukb_direct, n_negative);
    return embedTrimmedResult(
        runFullOptimizationJk(positiveBlock(h, n_negative), positiveBlock(eri, n_negative),
                               std::vector<double>(occupations.begin() + static_cast<std::ptrdiff_t>(n_negative), occupations.end()),
                               state, functional, f_l, n_electrons, n_total - n_negative, n_frozen,
                               n_inactive_below - n_negative, n_active, two_columns, withRoundoffScale(settings, h, n_negative), kramers_restricted,
                               nuclear_repulsion_energy, log, spin_partner, 0,
                               trimmed_ukb_direct ? &*trimmed_ukb_direct : nullptr, extra_direct_fock, extra_direct_c0),
        n_negative, n_total);
  }
  const auto model = makeJkOnlyModel<T, RiMoEri>(functional, f_l, n_electrons, n_total, n_frozen,
                                                 n_inactive_below, n_active, two_columns, n_negative,
                                                 ukb_direct, extra_direct_fock, extra_direct_c0);
  return runFullOptimization<T, RiMoEri>(h, eri, occupations, state, model, settings, kramers_restricted,
                                         nuclear_repulsion_energy, log, spin_partner, n_negative);
}
template <typename T>
FullOptResult runFullOptimizationPnof(const Matrix<T>& h, const RiMoEri& eri,
                                      const std::vector<double>& occupations,
                                      const std::vector<double>& state, PnofFunctional functional,
                                      const std::vector<PnofGeminal>& geminals, std::size_t n_core,
                                      int pnof_subspaces, int pnof_coupling, bool relativistic,
                                      bool sqp_occupations, std::size_t n_total,
                                      const FullOptSettings& settings, bool kramers_restricted,
                                      double nuclear_repulsion_energy, std::ostream& log,
                                      const std::vector<std::size_t>& spin_partner, std::size_t n_negative,
                                      const UkbDirectSource* ukb_direct,
                              std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock,
                              Matrix<T> extra_direct_c0) {
  if (n_negative > 0) {
    log << "\n  No-pair treatment: the " << n_negative << " negative-energy indices take no part in the optimization, so the loop runs on the\n"
           "  positive-energy block alone (" << n_total - n_negative << " spinors) and the result is embedded back.\n";
    std::vector<PnofGeminal> shifted = geminals;
    for (PnofGeminal& g : shifted) {
      if (g.i < n_negative || g.ibar < n_negative) throw std::runtime_error("FULL_OPTIMIZATION: a geminal touches the negative-energy branch");
      g.i -= n_negative;
      g.ibar -= n_negative;
    }
    const auto trimmed_ukb_direct = positiveBlockUkbDirect(ukb_direct, n_negative);
    return embedTrimmedResult(
        runFullOptimizationPnof(positiveBlock(h, n_negative), positiveBlock(eri, n_negative),
                                 std::vector<double>(occupations.begin() + static_cast<std::ptrdiff_t>(n_negative), occupations.end()),
                                 state, functional, shifted, n_core, pnof_subspaces, pnof_coupling, relativistic,
                                 sqp_occupations, n_total - n_negative, withRoundoffScale(settings, h, n_negative), kramers_restricted,
                                 nuclear_repulsion_energy, log, spin_partner, 0,
                                 trimmed_ukb_direct ? &*trimmed_ukb_direct : nullptr, extra_direct_fock, extra_direct_c0),
        n_negative, n_total);
  }
  const auto model = makePnofModel<T, RiMoEri>(functional, geminals, n_core, pnof_subspaces, pnof_coupling,
                                               relativistic, sqp_occupations, n_total, n_negative,
                                               ukb_direct, extra_direct_fock, extra_direct_c0);
  return runFullOptimization<T, RiMoEri>(h, eri, occupations, state, model, settings, kramers_restricted,
                                         nuclear_repulsion_energy, log, spin_partner, n_negative);
}
// RiNonRelSpinMoEri (T=double, NON_REL only): never has n_negative > 0, so no trim branch at all.
// `T` is a genuine template parameter for the same reason as the RiMoEri overloads above.
template <typename T>
FullOptResult runFullOptimizationJk(const Matrix<T>& h, const RiNonRelSpinMoEri& eri,
                                    const std::vector<double>& occupations,
                                    const std::vector<double>& state, JkFunctional functional,
                                    std::size_t f_l, double n_electrons, std::size_t n_total,
                                    std::size_t n_frozen, std::size_t n_inactive_below,
                                    std::size_t n_active,
                                    bool two_columns, const FullOptSettings& settings,
                                    bool kramers_restricted, double nuclear_repulsion_energy,
                                    std::ostream& log, const std::vector<std::size_t>& spin_partner,
                                    std::size_t n_negative, const UkbDirectSource* ukb_direct,
                              std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock,
                              Matrix<T> extra_direct_c0) {
  const auto model = makeJkOnlyModel<T, RiNonRelSpinMoEri>(functional, f_l, n_electrons, n_total, n_frozen,
                                                           n_inactive_below, n_active, two_columns, n_negative,
                                                           ukb_direct, extra_direct_fock, extra_direct_c0);
  return runFullOptimization<T, RiNonRelSpinMoEri>(h, eri, occupations, state, model, settings, kramers_restricted,
                                                   nuclear_repulsion_energy, log, spin_partner, n_negative);
}
template <typename T>
FullOptResult runFullOptimizationPnof(const Matrix<T>& h, const RiNonRelSpinMoEri& eri,
                                      const std::vector<double>& occupations,
                                      const std::vector<double>& state, PnofFunctional functional,
                                      const std::vector<PnofGeminal>& geminals, std::size_t n_core,
                                      int pnof_subspaces, int pnof_coupling, bool relativistic,
                                      bool sqp_occupations, std::size_t n_total,
                                      const FullOptSettings& settings, bool kramers_restricted,
                                      double nuclear_repulsion_energy, std::ostream& log,
                                      const std::vector<std::size_t>& spin_partner, std::size_t n_negative,
                                      const UkbDirectSource* ukb_direct,
                              std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock,
                              Matrix<T> extra_direct_c0) {
  const auto model = makePnofModel<T, RiNonRelSpinMoEri>(functional, geminals, n_core, pnof_subspaces, pnof_coupling,
                                                         relativistic, sqp_occupations, n_total, n_negative,
                                                         ukb_direct, extra_direct_fock, extra_direct_c0);
  return runFullOptimization<T, RiNonRelSpinMoEri>(h, eri, occupations, state, model, settings, kramers_restricted,
                                                   nuclear_repulsion_energy, log, spin_partner, n_negative);
}

#define RERDMFT_INSTANTIATE_FULLOPT(T, ERI)                                                        \
  template RdmftModel<T, ERI> makeJkOnlyModel<T, ERI>(JkFunctional, std::size_t, double,           \
                                                      std::size_t, std::size_t, std::size_t,        \
                                                      std::size_t, bool, std::size_t,               \
                                                      const UkbDirectSource*,                       \
                                                      std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)>, \
                                                      Matrix<T>);                                    \
  template RdmftModel<T, ERI> makePnofModel<T, ERI>(PnofFunctional, std::vector<PnofGeminal>,      \
                                                    std::size_t, int, int, bool, bool, std::size_t, \
                                                    std::size_t, const UkbDirectSource*,             \
                                                    std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)>, \
                                                    Matrix<T>);                                      \
  template FullOptResult runFullOptimization<T, ERI>(                                              \
      const Matrix<T>&, const ERI&, const std::vector<double>&, const std::vector<double>&,        \
      const RdmftModel<T, ERI>&, const FullOptSettings&, bool, double, std::ostream&,              \
      const std::vector<std::size_t>&, std::size_t);

RERDMFT_INSTANTIATE_FULLOPT(double, Tensor4<double>)
RERDMFT_INSTANTIATE_FULLOPT(double, CholeskyEri<double>)
RERDMFT_INSTANTIATE_FULLOPT(double, SymmetricEri<double>)
RERDMFT_INSTANTIATE_FULLOPT(std::complex<double>, Tensor4<std::complex<double>>)
RERDMFT_INSTANTIATE_FULLOPT(std::complex<double>, CholeskyEri<std::complex<double>>)
RERDMFT_INSTANTIATE_FULLOPT(std::complex<double>, SymmetricEri<std::complex<double>>)
// USE_RI's own FULL_OPTIMIZATION occupation-optimizer extension (NON_REL/X2C/C4_SPINOR, PNOF/
// JK_only): makeJkOnlyModel/makePnofModel/runFullOptimization for the RI-MO Eri types.
RERDMFT_INSTANTIATE_FULLOPT(double, RiNonRelSpinMoEri)
RERDMFT_INSTANTIATE_FULLOPT(std::complex<double>, RiMoEri)
#undef RERDMFT_INSTANTIATE_FULLOPT

template FullOptResult runFullOptimizationJk<double>(
    const Matrix<double>&, const Tensor4<double>&, const std::vector<double>&,
    const std::vector<double>&, JkFunctional, std::size_t, double, std::size_t, std::size_t,
    std::size_t, std::size_t, bool, const FullOptSettings&, bool, double, std::ostream&,
    const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<double>(const Matrix<double>&, const std::vector<double>&)>, Matrix<double>);
template FullOptResult runFullOptimizationJk<std::complex<double>>(
    const Matrix<std::complex<double>>&, const Tensor4<std::complex<double>>&,
    const std::vector<double>&, const std::vector<double>&, JkFunctional, std::size_t, double,
    std::size_t, std::size_t, std::size_t, std::size_t, bool, const FullOptSettings&, bool, double,
    std::ostream&, const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<std::complex<double>>(const Matrix<std::complex<double>>&, const std::vector<double>&)>, Matrix<std::complex<double>>);
template FullOptResult runFullOptimizationPnof<double>(
    const Matrix<double>&, const Tensor4<double>&, const std::vector<double>&,
    const std::vector<double>&, PnofFunctional, const std::vector<PnofGeminal>&, std::size_t, int,
    int, bool, bool, std::size_t, const FullOptSettings&, bool, double, std::ostream&,
    const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<double>(const Matrix<double>&, const std::vector<double>&)>, Matrix<double>);
template FullOptResult runFullOptimizationPnof<std::complex<double>>(
    const Matrix<std::complex<double>>&, const Tensor4<std::complex<double>>&,
    const std::vector<double>&, const std::vector<double>&, PnofFunctional,
    const std::vector<PnofGeminal>&, std::size_t, int, int, bool, bool, std::size_t,
    const FullOptSettings&, bool, double, std::ostream&, const std::vector<std::size_t>&,
    std::size_t, const UkbDirectSource*,
    std::function<Matrix<std::complex<double>>(const Matrix<std::complex<double>>&, const std::vector<double>&)>, Matrix<std::complex<double>>);

template FullOptResult runFullOptimizationJk<double>(
    const Matrix<double>&, const CholeskyEri<double>&, const std::vector<double>&,
    const std::vector<double>&, JkFunctional, std::size_t, double, std::size_t, std::size_t,
    std::size_t, std::size_t, bool, const FullOptSettings&, bool, double, std::ostream&,
    const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<double>(const Matrix<double>&, const std::vector<double>&)>, Matrix<double>);
template FullOptResult runFullOptimizationJk<std::complex<double>>(
    const Matrix<std::complex<double>>&, const CholeskyEri<std::complex<double>>&,
    const std::vector<double>&, const std::vector<double>&, JkFunctional, std::size_t, double,
    std::size_t, std::size_t, std::size_t, std::size_t, bool, const FullOptSettings&, bool, double,
    std::ostream&, const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<std::complex<double>>(const Matrix<std::complex<double>>&, const std::vector<double>&)>, Matrix<std::complex<double>>);
template FullOptResult runFullOptimizationPnof<double>(
    const Matrix<double>&, const CholeskyEri<double>&, const std::vector<double>&,
    const std::vector<double>&, PnofFunctional, const std::vector<PnofGeminal>&, std::size_t, int,
    int, bool, bool, std::size_t, const FullOptSettings&, bool, double, std::ostream&,
    const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<double>(const Matrix<double>&, const std::vector<double>&)>, Matrix<double>);
template FullOptResult runFullOptimizationPnof<std::complex<double>>(
    const Matrix<std::complex<double>>&, const CholeskyEri<std::complex<double>>&,
    const std::vector<double>&, const std::vector<double>&, PnofFunctional,
    const std::vector<PnofGeminal>&, std::size_t, int, int, bool, bool, std::size_t,
    const FullOptSettings&, bool, double, std::ostream&, const std::vector<std::size_t>&,
    std::size_t, const UkbDirectSource*,
    std::function<Matrix<std::complex<double>>(const Matrix<std::complex<double>>&, const std::vector<double>&)>, Matrix<std::complex<double>>);

template FullOptResult runFullOptimizationJk<double>(
    const Matrix<double>&, const SymmetricEri<double>&, const std::vector<double>&,
    const std::vector<double>&, JkFunctional, std::size_t, double, std::size_t, std::size_t,
    std::size_t, std::size_t, bool, const FullOptSettings&, bool, double, std::ostream&,
    const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<double>(const Matrix<double>&, const std::vector<double>&)>, Matrix<double>);
template FullOptResult runFullOptimizationJk<std::complex<double>>(
    const Matrix<std::complex<double>>&, const SymmetricEri<std::complex<double>>&,
    const std::vector<double>&, const std::vector<double>&, JkFunctional, std::size_t, double,
    std::size_t, std::size_t, std::size_t, std::size_t, bool, const FullOptSettings&, bool, double,
    std::ostream&, const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<std::complex<double>>(const Matrix<std::complex<double>>&, const std::vector<double>&)>, Matrix<std::complex<double>>);
template FullOptResult runFullOptimizationPnof<double>(
    const Matrix<double>&, const SymmetricEri<double>&, const std::vector<double>&,
    const std::vector<double>&, PnofFunctional, const std::vector<PnofGeminal>&, std::size_t, int,
    int, bool, bool, std::size_t, const FullOptSettings&, bool, double, std::ostream&,
    const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<double>(const Matrix<double>&, const std::vector<double>&)>, Matrix<double>);
template FullOptResult runFullOptimizationPnof<std::complex<double>>(
    const Matrix<std::complex<double>>&, const SymmetricEri<std::complex<double>>&,
    const std::vector<double>&, const std::vector<double>&, PnofFunctional,
    const std::vector<PnofGeminal>&, std::size_t, int, int, bool, bool, std::size_t,
    const FullOptSettings&, bool, double, std::ostream&, const std::vector<std::size_t>&,
    std::size_t, const UkbDirectSource*,
    std::function<Matrix<std::complex<double>>(const Matrix<std::complex<double>>&, const std::vector<double>&)>, Matrix<std::complex<double>>);

// USE_RI's own FULL_OPTIMIZATION occupation-optimizer extension: the RI-MO Eri types.
template FullOptResult runFullOptimizationJk<double>(
    const Matrix<double>&, const RiNonRelSpinMoEri&, const std::vector<double>&,
    const std::vector<double>&, JkFunctional, std::size_t, double, std::size_t, std::size_t,
    std::size_t, std::size_t, bool, const FullOptSettings&, bool, double, std::ostream&,
    const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<double>(const Matrix<double>&, const std::vector<double>&)>, Matrix<double>);
template FullOptResult runFullOptimizationJk<std::complex<double>>(
    const Matrix<std::complex<double>>&, const RiMoEri&,
    const std::vector<double>&, const std::vector<double>&, JkFunctional, std::size_t, double,
    std::size_t, std::size_t, std::size_t, std::size_t, bool, const FullOptSettings&, bool, double,
    std::ostream&, const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<std::complex<double>>(const Matrix<std::complex<double>>&, const std::vector<double>&)>, Matrix<std::complex<double>>);
template FullOptResult runFullOptimizationPnof<double>(
    const Matrix<double>&, const RiNonRelSpinMoEri&, const std::vector<double>&,
    const std::vector<double>&, PnofFunctional, const std::vector<PnofGeminal>&, std::size_t, int,
    int, bool, bool, std::size_t, const FullOptSettings&, bool, double, std::ostream&,
    const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<double>(const Matrix<double>&, const std::vector<double>&)>, Matrix<double>);
template FullOptResult runFullOptimizationPnof<std::complex<double>>(
    const Matrix<std::complex<double>>&, const RiMoEri&,
    const std::vector<double>&, const std::vector<double>&, PnofFunctional,
    const std::vector<PnofGeminal>&, std::size_t, int, int, bool, bool, std::size_t,
    const FullOptSettings&, bool, double, std::ostream&, const std::vector<std::size_t>&,
    std::size_t, const UkbDirectSource*,
    std::function<Matrix<std::complex<double>>(const Matrix<std::complex<double>>&, const std::vector<double>&)>, Matrix<std::complex<double>>);

// makePccdModel + runFullOptimization -- see FullOptimization.h's own header comment on this
// function for how it covers NON_REL/X2C_HF/C4_DHF uniformly. The n_negative>0 (C4_DHF no-pair)
// branch mirrors runFullOptimizationPnof's own EXACTLY (trim to the positive-energy block, shift
// the pair-representative indices, recurse, then embed the trimmed result back), substituting a
// plain `-n_negative` shift of `reps`/`bar` for a PnofGeminal's `.i`/`.ibar` shift -- `reps`/`bar`
// carry no other state that needs adjusting.
template <typename T, typename Eri>
FullOptResult runFullOptimizationPccd(const Matrix<T>& h, const Eri& eri,
                                      const std::vector<double>& occupations,
                                      const std::vector<double>& state,
                                      const std::vector<std::size_t>& reps,
                                      const std::vector<std::size_t>& bar, std::size_t n_core,
                                      std::size_t n_occ, std::size_t n_vir, std::size_t n_total,
                                      const PccdSettings& amplitude_settings,
                                      const FullOptSettings& settings, bool kramers_restricted,
                                      double nuclear_repulsion_energy, std::ostream& log,
                                      const std::vector<std::size_t>& spin_partner,
                                      std::size_t n_negative, const UkbDirectSource* ukb_direct,
                              std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&, const PccdRdm&)>
                                  extra_direct_pccd_fock,
                              Matrix<T> extra_direct_c0) {
  if (n_negative > 0) {
    log << "\n  No-pair treatment: the " << n_negative << " negative-energy indices take no part in the optimization, so the loop runs on the\n"
           "  positive-energy block alone (" << n_total - n_negative << " spinors) and the result is embedded back.\n";
    std::vector<std::size_t> shifted_reps = reps, shifted_bar = bar;
    for (std::size_t a = 0; a < shifted_reps.size(); ++a) {
      if (shifted_reps[a] < n_negative || shifted_bar[a] < n_negative) {
        throw std::runtime_error("FULL_OPTIMIZATION: a pCCD pair touches the negative-energy branch");
      }
      shifted_reps[a] -= n_negative;
      shifted_bar[a] -= n_negative;
    }
    const auto trimmed_ukb_direct = positiveBlockUkbDirect(ukb_direct, n_negative);
    return embedTrimmedResult(
        runFullOptimizationPccd<T>(positiveBlock(h, n_negative), positiveBlock(eri, n_negative),
                                   std::vector<double>(occupations.begin() + static_cast<std::ptrdiff_t>(n_negative), occupations.end()),
                                   state, shifted_reps, shifted_bar, n_core, n_occ, n_vir, n_total - n_negative,
                                   amplitude_settings, withRoundoffScale(settings, h, n_negative), kramers_restricted,
                                   nuclear_repulsion_energy, log, spin_partner, 0,
                                   trimmed_ukb_direct ? &*trimmed_ukb_direct : nullptr, extra_direct_pccd_fock,
                                   extra_direct_c0),
        n_negative, n_total);
  }
  const auto model = makePccdModel<T, Eri>(reps, bar, n_core, n_occ, n_vir, n_total, amplitude_settings, ukb_direct,
                                            extra_direct_pccd_fock, extra_direct_c0);
  // Pre-populate the model's amplitude cache (see makePccdModel's own header comment: unlike
  // PNOF/JK_only, energy/gradient are NOT pure functions of `occ` alone) by solving the
  // amplitudes once at the STARTING integrals before runChecks/the macro loop ever calls
  // model.gradient -- `state` already carries a warm start (the caller's own amplitude solve),
  // so this should converge in very few iterations, not redo real work.
  static_cast<void>(occupations);  // superseded by warm_up.occupations below
  std::vector<double> warm_state = state;
  // Min-max (FULL_OPTIMIZATION_4C_NEG) call: `settings.saddle.n_negative > 0` here means
  // runFullOptimization (below) will rotate `h`/`eri` by `settings.saddle.start_rotation` BEFORE
  // using them (see its own `h_start`/`eri_start`) -- i.e. the saddle search actually runs at the
  // no-pair minimum's orbitals, not at `h`/`eri` as handed in (those are main.cpp's own pre-rotation
  // integrals, reused across both the no-pair and the saddle call). Solving the warm-up amplitudes
  // against the UNROTATED `h`/`eri` would freeze the cache at the wrong point from step 0 -- a
  // basis mismatch against everything the saddle search itself evaluates against, independent of
  // (and inevitably worse than) the usual staleness the search accumulates as NEO rotates further.
  // Replicate that same rotation here, for the warm-up solve only.
  if (settings.saddle.n_negative > 0) {
    const std::size_t n = h.rows();
    if (settings.saddle.start_rotation.rows() != n || settings.saddle.start_rotation.cols() != n) {
      throw std::runtime_error("FULL_OPTIMIZATION_4C_NEG: the starting rotation has the wrong dimension");
    }
    Matrix<T> u0(n, n);
    for (std::size_t i = 0; i < n * n; ++i) {
      if constexpr (std::is_same_v<T, double>) u0.data()[i] = settings.saddle.start_rotation.data()[i].real();
      else u0.data()[i] = settings.saddle.start_rotation.data()[i];
    }
    const Matrix<T> h_rot = oneElectronRotated(h, u0);
    const Eri eri_rot = rotateEri(eri, u0);
    const auto warm_up = model.optimize_occupations(h_rot, eri_rot, warm_state);
    if (!warm_up.warning.empty()) log << "  " << warm_up.warning << "\n";
    return runFullOptimization<T, Eri>(h, eri, warm_up.occupations, warm_state, model, settings,
                                       kramers_restricted, nuclear_repulsion_energy, log,
                                       spin_partner, /*n_negative=*/0);
  }
  const auto warm_up = model.optimize_occupations(h, eri, warm_state);
  if (!warm_up.warning.empty()) log << "  " << warm_up.warning << "\n";
  return runFullOptimization<T, Eri>(h, eri, warm_up.occupations, warm_state, model, settings,
                                     kramers_restricted, nuclear_repulsion_energy, log,
                                     spin_partner, /*n_negative=*/0);
}

template FullOptResult runFullOptimizationPccd<double, Tensor4<double>>(
    const Matrix<double>&, const Tensor4<double>&, const std::vector<double>&,
    const std::vector<double>&, const std::vector<std::size_t>&, const std::vector<std::size_t>&,
    std::size_t, std::size_t, std::size_t, std::size_t, const PccdSettings&,
    const FullOptSettings&, bool, double, std::ostream&, const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<double>(const Matrix<double>&, const std::vector<double>&, const PccdRdm&)>, Matrix<double>);
template FullOptResult runFullOptimizationPccd<double, CholeskyEri<double>>(
    const Matrix<double>&, const CholeskyEri<double>&, const std::vector<double>&,
    const std::vector<double>&, const std::vector<std::size_t>&, const std::vector<std::size_t>&,
    std::size_t, std::size_t, std::size_t, std::size_t, const PccdSettings&,
    const FullOptSettings&, bool, double, std::ostream&, const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<double>(const Matrix<double>&, const std::vector<double>&, const PccdRdm&)>, Matrix<double>);
template FullOptResult runFullOptimizationPccd<double, SymmetricEri<double>>(
    const Matrix<double>&, const SymmetricEri<double>&, const std::vector<double>&,
    const std::vector<double>&, const std::vector<std::size_t>&, const std::vector<std::size_t>&,
    std::size_t, std::size_t, std::size_t, std::size_t, const PccdSettings&,
    const FullOptSettings&, bool, double, std::ostream&, const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<double>(const Matrix<double>&, const std::vector<double>&, const PccdRdm&)>, Matrix<double>);
template FullOptResult runFullOptimizationPccd<std::complex<double>, Tensor4<std::complex<double>>>(
    const Matrix<std::complex<double>>&, const Tensor4<std::complex<double>>&, const std::vector<double>&,
    const std::vector<double>&, const std::vector<std::size_t>&, const std::vector<std::size_t>&,
    std::size_t, std::size_t, std::size_t, std::size_t, const PccdSettings&,
    const FullOptSettings&, bool, double, std::ostream&, const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<std::complex<double>>(const Matrix<std::complex<double>>&, const std::vector<double>&, const PccdRdm&)>, Matrix<std::complex<double>>);
template FullOptResult runFullOptimizationPccd<std::complex<double>, CholeskyEri<std::complex<double>>>(
    const Matrix<std::complex<double>>&, const CholeskyEri<std::complex<double>>&, const std::vector<double>&,
    const std::vector<double>&, const std::vector<std::size_t>&, const std::vector<std::size_t>&,
    std::size_t, std::size_t, std::size_t, std::size_t, const PccdSettings&,
    const FullOptSettings&, bool, double, std::ostream&, const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<std::complex<double>>(const Matrix<std::complex<double>>&, const std::vector<double>&, const PccdRdm&)>, Matrix<std::complex<double>>);
template FullOptResult runFullOptimizationPccd<std::complex<double>, SymmetricEri<std::complex<double>>>(
    const Matrix<std::complex<double>>&, const SymmetricEri<std::complex<double>>&, const std::vector<double>&,
    const std::vector<double>&, const std::vector<std::size_t>&, const std::vector<std::size_t>&,
    std::size_t, std::size_t, std::size_t, std::size_t, const PccdSettings&,
    const FullOptSettings&, bool, double, std::ostream&, const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<std::complex<double>>(const Matrix<std::complex<double>>&, const std::vector<double>&, const PccdRdm&)>, Matrix<std::complex<double>>);

// USE_RI's own FULL_OPTIMIZATION occupation-optimizer extension: the RI-MO Eri types.
template FullOptResult runFullOptimizationPccd<double, RiNonRelSpinMoEri>(
    const Matrix<double>&, const RiNonRelSpinMoEri&, const std::vector<double>&,
    const std::vector<double>&, const std::vector<std::size_t>&, const std::vector<std::size_t>&,
    std::size_t, std::size_t, std::size_t, std::size_t, const PccdSettings&,
    const FullOptSettings&, bool, double, std::ostream&, const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<double>(const Matrix<double>&, const std::vector<double>&, const PccdRdm&)>, Matrix<double>);
template FullOptResult runFullOptimizationPccd<std::complex<double>, RiMoEri>(
    const Matrix<std::complex<double>>&, const RiMoEri&, const std::vector<double>&,
    const std::vector<double>&, const std::vector<std::size_t>&, const std::vector<std::size_t>&,
    std::size_t, std::size_t, std::size_t, std::size_t, const PccdSettings&,
    const FullOptSettings&, bool, double, std::ostream&, const std::vector<std::size_t>&, std::size_t, const UkbDirectSource*,
    std::function<Matrix<std::complex<double>>(const Matrix<std::complex<double>>&, const std::vector<double>&, const PccdRdm&)>, Matrix<std::complex<double>>);

// =====================================================================
// CASSCF: makeCasModel (MCSCF/CasModel.h) + runFullOptimization, covering NON_REL / X2C / C4_SPINOR like pCCD above. The no-pair
// (n_negative > 0) branch trims to the positive-energy block, shifting the core/active index lists, and embeds the result back.
// =====================================================================
template <typename T, typename Eri>
FullOptResult runFullOptimizationCas(const Matrix<T>& h, const Eri& eri, const std::vector<std::size_t>& core,
                                     const std::vector<std::size_t>& active, std::size_t n_active_electrons,
                                     const std::vector<int>& active_spin, std::size_t n_total,
                                     const FullOptSettings& settings, bool kramers_restricted,
                                     double nuclear_repulsion_energy, std::ostream& log,
                                     const std::vector<std::size_t>& spin_partner, std::size_t n_negative,
                                     const CasciOptions& ci_options, const std::vector<double>* initial_state, bool ci_only) {
  if (n_negative > 0) {
    log << "\n  No-pair treatment: the " << n_negative << " negative-energy indices take no part in the optimization, so the loop runs on the\n"
           "  positive-energy block alone (" << n_total - n_negative << " spinors) and the result is embedded back.\n";
    std::vector<std::size_t> shifted_core = core, shifted_active = active;
    for (auto* list : {&shifted_core, &shifted_active})
      for (std::size_t& idx : *list) {
        if (idx < n_negative) throw std::runtime_error("CASSCF: a core or active spinor lies in the negative-energy branch");
        idx -= n_negative;
      }
    return embedTrimmedResult(
        runFullOptimizationCas<T>(positiveBlock(h, n_negative), positiveBlock(eri, n_negative), shifted_core, shifted_active,
                                  n_active_electrons, active_spin, n_total - n_negative, withRoundoffScale(settings, h, n_negative),
                                  kramers_restricted, nuclear_repulsion_energy, log, spin_partner, 0, ci_options, initial_state, ci_only),
        n_negative, n_total);
  }
  const auto model = makeCasModel<T, Eri>(core, active, n_active_electrons, active_spin, n_total, ci_options);
  std::vector<double> state;
  if (initial_state != nullptr) state = *initial_state;  // CASSCF restart: the CI start vector (model state convention)
  // Min-max (FULL_OPTIMIZATION_4C_NEG) call: runFullOptimization rotates h/eri by the no-pair minimum's rotation before the loop,
  // so the starting CI is solved in that rotated basis (see the pCCD twin of this block).
  std::optional<Matrix<T>> h_warm;
  std::optional<Eri> eri_warm;
  if (settings.saddle.n_negative > 0) {
    const std::size_t n = h.rows();
    if (settings.saddle.start_rotation.rows() != n || settings.saddle.start_rotation.cols() != n) {
      throw std::runtime_error("FULL_OPTIMIZATION_4C_NEG: the starting rotation has the wrong dimension");
    }
    Matrix<T> u0(n, n);
    for (std::size_t i = 0; i < n * n; ++i) {
      if constexpr (std::is_same_v<T, double>) u0.data()[i] = settings.saddle.start_rotation.data()[i].real();
      else u0.data()[i] = settings.saddle.start_rotation.data()[i];
    }
    h_warm = oneElectronRotated(h, u0);
    eri_warm = rotateEri(eri, u0);
  }
  const auto warm_up = model.optimize_occupations(h_warm ? *h_warm : h, eri_warm ? *eri_warm : eri, state);
  if (!warm_up.warning.empty()) log << "  " << warm_up.warning << "\n";
  if (ci_only) {
    // CASCI: the first CI solve on the fixed starting orbitals, no orbital optimization
    FullOptResult r;
    r.checks_passed = true;
    r.converged = warm_up.converged;
    r.iterations = 0;
    r.occupations = warm_up.occupations;
    r.occupation_state = state;
    r.electronic_energy = model.energy(h, eri, warm_up.occupations);
    log << "\n  CASCI: single CI solve on the fixed starting orbitals (no orbital optimization).\n"
        << "\n";
    printEnergyLine(log, 4, "Final total energy", r.electronic_energy + nuclear_repulsion_energy);
    if (!std::isnan(settings.reference_total_energy)) {
      printEnergyLine(log, 4, settings.reference_label, r.electronic_energy + nuclear_repulsion_energy - settings.reference_total_energy);
    }
    double h_onebody = 0.0;
    if (model.one_body_energy && model.one_body_energy(h_onebody)) {
      // GAUNT TRUE: Vee (Coulomb) at the same CI state (the model's cached RDMs) with the Dirac-Coulomb integrals alone.
      double vee_gaunt = std::numeric_limits<double>::quiet_NaN();
      if (const auto eri_coulomb = coulombPartOf(eri, settings)) {
        vee_gaunt = (r.electronic_energy - h_onebody) - model.energy(Matrix<T>(h.rows(), h.cols(), T{}), *eri_coulomb, warm_up.occupations);
      }
      printEnergyComponents(log, 4, h_onebody, r.electronic_energy - h_onebody, nuclear_repulsion_energy, vee_gaunt);
    }
    log << "  Active-space natural occupation numbers:\n";
    model.print_occupations(r.occupations, log);
    return r;
  }
  FullOptResult result = runFullOptimization<T, Eri>(h, eri, warm_up.occupations, state, model, settings, kramers_restricted,
                                                     nuclear_repulsion_energy, log, spin_partner, /*n_negative=*/0);
  return result;
}

#define RERDMFT_INSTANTIATE_CAS(TT, EE)                                                                                          \
  template FullOptResult runFullOptimizationCas<TT, EE>(                                                                       \
      const Matrix<TT>&, const EE&, const std::vector<std::size_t>&, const std::vector<std::size_t>&, std::size_t,           \
      const std::vector<int>&, std::size_t, const FullOptSettings&, bool, double, std::ostream&, const std::vector<std::size_t>&, \
      std::size_t, const CasciOptions&, const std::vector<double>*, bool);
RERDMFT_INSTANTIATE_CAS(double, Tensor4<double>)
RERDMFT_INSTANTIATE_CAS(double, CholeskyEri<double>)
RERDMFT_INSTANTIATE_CAS(double, SymmetricEri<double>)
RERDMFT_INSTANTIATE_CAS(double, RiNonRelSpinMoEri)
RERDMFT_INSTANTIATE_CAS(std::complex<double>, Tensor4<std::complex<double>>)
RERDMFT_INSTANTIATE_CAS(std::complex<double>, CholeskyEri<std::complex<double>>)
RERDMFT_INSTANTIATE_CAS(std::complex<double>, SymmetricEri<std::complex<double>>)
RERDMFT_INSTANTIATE_CAS(std::complex<double>, RiMoEri)
#undef RERDMFT_INSTANTIATE_CAS

}  // namespace rerdmft

namespace rerdmft {

std::shared_ptr<const SymmetricEri<std::complex<double>>> coulombPartOf(const SymmetricEri<std::complex<double>>&, const FullOptSettings& s) {
  using Ptr = std::shared_ptr<const SymmetricEri<std::complex<double>>>;
  if (const Ptr* p = std::any_cast<Ptr>(&s.coulomb_eri); p && *p) return *p;
  return nullptr;
}
std::shared_ptr<const CholeskyEri<std::complex<double>>> coulombPartOf(const CholeskyEri<std::complex<double>>& eri, const FullOptSettings&) {
  if (eri.nNegative() == 0) return nullptr;
  return std::make_shared<const CholeskyEri<std::complex<double>>>(eri.coulombPart());
}
std::shared_ptr<const RiMoEri> coulombPartOf(const RiMoEri& eri, const FullOptSettings&) {
  if (eri.nGauntRows() == 0) return nullptr;
  return std::make_shared<const RiMoEri>(eri.coulombPart());
}

}  // namespace rerdmft

#ifndef RERDMFT_UTILS_CHOLESKYERI_H
#define RERDMFT_UTILS_CHOLESKYERI_H

#include <complex>
#include <cstddef>
#include <vector>

#include "Matrix.h"
#include "SymmetricEri.h"
#include "Tensor4.h"

namespace rerdmft {

// A two-electron integral tensor in physics notation, eri(a,b,c,d) = <ab|cd>, kept as CHOLESKY
// VECTORS of the Coulomb metric instead of as a dense n^4 tensor, with element access on demand.
//
// The PSD (Hermitian, positive semidefinite) matrix is the Coulomb matrix
//   G[(C,A),(B,D)] = (CA|BD) = eri(A,B,C,D)
// over the pair indices x = (C,A), y = (B,D) -- NOT the (AB),(CD) bra-ket grouping that
// Utils/Cholesky_Decomposition.h's basis-transform helpers use. In the AO/spinor basis the
// Coulomb grouping has rank O(n) (Nchol ~ a few times n_AO; for closed-shell spin-orbitals it
// is the SPATIAL rank), whereas the bra-ket grouping is generally close to full rank O(n^2) --
// the reason the MO-transform Cholesky path shows little compression. With
//   G = sum_L V_L conj(V_L)^T   (choleskyDecomposeEri applied to G):
//   eri(a,b,c,d) = sum_L V_L(c,a) conj(V_L(b,d)),
// so V_L(x,y) behaves like the matrix <x|O_L|y> of an operator O_L, and an orbital rotation
// C_new = C U acts on each vector as
//   V'_L = U^T V_L conj(U)       (bra legs conjugated: <a'b'|c'd'> = sum conj(U_aa') conj(U_bb')
//                                 U_cc' U_dd' <ab|cd>, physics notation).
// An orbital rotation therefore costs O(Nchol n^3), an element O(Nchol), and the storage is
// O(Nchol n^2) -- against O(n^5) for a dense rotation and O(n^4) storage. Every function of the
// RDMFT model layer that takes `const Tensor4<T>& eri` is templated on the tensor type and
// accepts this class (it needs only dim0..dim3 and operator()).
//
// The truncation error of the decomposition is set by `threshold` (Cholesky_Decomposition.h);
// rotations do NOT add to it (a unitary change of basis acts exactly on every vector).
template <typename T>
class CholeskyEri {
 public:
  CholeskyEri() = default;

  // Decomposes a dense tensor (which must have the Hermitian symmetry <ab|cd> = conj <dc|ba> and
  // be PSD in the Coulomb grouping, as any physical two-electron tensor is).
  // `max_batch`: see choleskyDecomposeEri (smaller = slower but more robust).
  static CholeskyEri fromDense(const Tensor4<T>& eri, double threshold = 1e-10, std::size_t max_batch = 64);
  // From vectors V_L(x,y) (each n x n) already in the convention above.
  static CholeskyEri fromVectors(const std::vector<Matrix<T>>& vectors);

  // Indefinite metric (Dirac-Coulomb-Gaunt): the Gaunt current channels enter the integral with a MINUS sign, which a PSD
  // Cholesky factorization cannot carry. The vectors [0, nVectors() - nNegative()) enter as above; the last nNegative() enter as
  //   eri(a,b,c,d) = sum_{L positive} V_L(c,a) conj(V_L(b,d)) - sum_{L negative} V_L(c,a) conj(V_L(b,d)).
  // A copy of this tensor with `negative` appended as the negative-signature vectors (same dimension n).
  CholeskyEri withNegative(const std::vector<Matrix<T>>& negative) const;
  std::size_t nNegative() const { return nneg_; }
  // The same tensor WITHOUT the negative-signature vectors (the Dirac-Coulomb part of a Dirac-Coulomb-Gaunt tensor); a copy.
  CholeskyEri coulombPart() const;

  std::size_t dim0() const { return n_; }
  std::size_t dim1() const { return n_; }
  std::size_t dim2() const { return n_; }
  std::size_t dim3() const { return n_; }
  std::size_t nVectors() const { return nchol_; }
  // Raw storage w[(x*n + y)*nVectors() + L] = V_L(x,y) (CC/Uccsd.h contracts the vectors with ZGEMM directly). Consumers that
  // contract bra and ket vectors must apply the sign of the trailing nNegative() vectors (see nNegative()).
  const std::vector<T>& rawVectors() const { return w_; }

  // <ab|cd>, O(Nchol).
  T operator()(std::size_t a, std::size_t b, std::size_t c, std::size_t d) const;

  // The integrals in the rotated basis C_new = C U (U unitary, n x n): V' = U^T V conj(U).
  CholeskyEri rotated(const Matrix<T>& u) const;

  // The vectors restricted to the index block [offset, n): V'_L(x,y) = V_L(x+offset, y+offset).
  CholeskyEri restricted(std::size_t offset) const;

  // The dense tensor, O(Nchol n^4) time and O(n^4) memory -- for tests and one-off checks only.
  Tensor4<T> toDense() const;

 private:
  std::size_t n_ = 0;
  std::size_t nchol_ = 0;
  std::size_t nneg_ = 0;  // trailing vectors with negative signature
  // w_[(x*n + y)*nchol + L] = V_L(x,y): the L-sum of an element is a contiguous dot product.
  std::vector<T> w_;
};

// A dense view of either representation (DEBUG-only validation code that needs a Tensor4): the tensor
// itself, or the Cholesky vectors expanded to a dense n^4 array (a temporary).
template <typename T>
const Tensor4<T>& denseOf(const Tensor4<T>& eri) { return eri; }
template <typename T>
Tensor4<T> denseOf(const CholeskyEri<T>& eri) { return eri.toDense(); }

template <typename T>
Tensor4<T> denseOf(const SymmetricEri<T>& eri) {
  const std::size_t n = eri.dim0();
  Tensor4<T> t(n, n, n, n);
  for (std::size_t a = 0; a < n; ++a)
    for (std::size_t b = 0; b < n; ++b)
      for (std::size_t c = 0; c < n; ++c)
        for (std::size_t d = 0; d < n; ++d) t(a, b, c, d) = eri(a, b, c, d);
  return t;
}

// A unique-element store from Cholesky vectors (only the a <= c elements are evaluated: O(N_chol n^4 / 2)),
// for the opt-in diagnostics that need integrals without a dense n^4 array.
template <typename T>
SymmetricEri<T> symmetricFromCholesky(const CholeskyEri<T>& eri) {
  const std::size_t n = eri.dim0();
  SymmetricEri<T> out(n);
  for (std::size_t a = 0; a < n; ++a)
    for (std::size_t c = a; c < n; ++c)
      for (std::size_t b = 0; b < n; ++b)
        for (std::size_t d = 0; d < n; ++d) out.set(a, b, c, d, eri(a, b, c, d));
  return out;
}

}  // namespace rerdmft

#endif  // RERDMFT_UTILS_CHOLESKYERI_H

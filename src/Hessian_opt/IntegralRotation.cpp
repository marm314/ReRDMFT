#include "IntegralRotation.h"

#include <algorithm>
#include <complex>
#include <vector>
#include <stdexcept>

#include "Cholesky_Decomposition.h"

namespace rerdmft {

namespace {

// std::conj(double) returns std::complex<double>, not double -- these
// overloads keep the T = double instantiation real (see
// Hessian_opt/OrbitalGradient.cpp for the same, established pattern).
double conjugate(double x) { return x; }
std::complex<double> conjugate(std::complex<double> x) { return std::conj(x); }

}  // namespace

template <typename T>
RotatedIntegrals<T> rotateIntegrals(const Matrix<T>& h, const Tensor4<T>& eri,
                                     const Matrix<T>& u) {
  const std::size_t n = h.rows();
  if (h.cols() != n || u.rows() != n || u.cols() != n) {
    throw std::runtime_error("rotateIntegrals: inconsistent input dimensions");
  }

  RotatedIntegrals<T> result;

  // h_rot = U^dagger h U.
  Matrix<T> uh(n, n, T{});
  for (std::size_t a = 0; a < n; ++a) {
    for (std::size_t q = 0; q < n; ++q) {
      T sum{};
      for (std::size_t b = 0; b < n; ++b) sum += h(a, b) * u(b, q);
      uh(a, q) = sum;
    }
  }
  result.h = Matrix<T>(n, n, T{});
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      T sum{};
      for (std::size_t a = 0; a < n; ++a) sum += conjugate(u(a, p)) * uh(a, q);
      result.h(p, q) = sum;
    }
  }

  // Direct four-leg transform (physics notation <ab|cd>: legs d, c carry U, legs b, a carry conj(U) -- the same convention the Cholesky
  // route used, V' = U^dagger V conj(U) per vector). Exact for ANY Hermitian tensor: with GAUNT the MO integrals are not positive
  // semi-definite, so a Cholesky decomposition (which this used before) cannot represent them.
  Matrix<T> uc(n, n, T{});
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) uc(i, j) = conjugate(u(i, j));
  const std::size_t n3 = n * n * n;
  std::vector<T> cur(eri.data(), eri.data() + n3 * n), tmp(n3 * n);
  const Matrix<T>* legs[4] = {&u, &u, &uc, &uc};
  for (int leg = 0; leg < 4; ++leg) {
    const Matrix<T>& w = *legs[leg];
#pragma omp parallel for
    for (std::size_t x = 0; x < n3; ++x) {
      T* row = &tmp[x * n];
      for (std::size_t s = 0; s < n; ++s) row[s] = T{};
      for (std::size_t d = 0; d < n; ++d) {
        const T cv = cur[x * n + d];
        for (std::size_t s = 0; s < n; ++s) row[s] += cv * w(d, s);
      }
    }
#pragma omp parallel for
    for (std::size_t s = 0; s < n; ++s)
      for (std::size_t x = 0; x < n3; ++x) cur[s * n3 + x] = tmp[x * n + s];
  }
  result.eri = Tensor4<T>(n, n, n, n);
  std::copy(cur.begin(), cur.end(), result.eri.data());
  return result;
}

template RotatedIntegrals<double> rotateIntegrals(const Matrix<double>&, const Tensor4<double>&,
                                                   const Matrix<double>&);
template RotatedIntegrals<std::complex<double>> rotateIntegrals(
    const Matrix<std::complex<double>>&, const Tensor4<std::complex<double>>&,
    const Matrix<std::complex<double>>&);

}  // namespace rerdmft

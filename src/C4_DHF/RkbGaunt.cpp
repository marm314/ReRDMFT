#include "RkbGaunt.h"

#include "BlasThreads.h"
#include "ElectronRepulsion.h"
#include "LinearAlgebra.h"

#include <cblas.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace rerdmft {

namespace {
using C = std::complex<double>;

// Pauli matrices sigma_k, k = 0,1,2 (x,y,z).
const std::array<std::array<std::array<C, 2>, 2>, 3>& pauli() {
  static const std::array<std::array<std::array<C, 2>, 2>, 3> p = {{
      {{{C(0, 0), C(1, 0)}, {C(1, 0), C(0, 0)}}},
      {{{C(0, 0), C(0, -1)}, {C(0, 1), C(0, 0)}}},
      {{{C(1, 0), C(0, 0)}, {C(0, 0), C(-1, 0)}}},
  }};
  return p;
}
}  // namespace

SymmetricEri<std::complex<double>> rkbGauntTwoElectronIntegrals(const Matrix<double>& t_ls,
                                                                 const Matrix<std::complex<double>>& v_total,
                                                                 std::size_t nl, std::size_t ns) {
  const std::size_t npair = nl * ns;
  const std::size_t n = v_total.cols();
  if (t_ls.rows() != npair || t_ls.cols() != npair) {
    throw std::runtime_error("rkbGauntTwoElectronIntegrals: the LS tensor is not (nl*ns) x (nl*ns)");
  }
  if (v_total.rows() != 2 * nl + 2 * ns) {
    throw std::runtime_error("rkbGauntTwoElectronIntegrals: v_total must have 2*nl + 2*ns rows (UKB basis [La, Lb, Sa, Sb])");
  }
  const std::size_t n2 = n * n;

  Matrix<C> tc(npair, npair);
  for (std::size_t i = 0; i < npair; ++i)
    for (std::size_t j = 0; j < npair; ++j) tc(i, j) = C(t_ls(i, j), 0.0);

  // G(AC, BD) = <AB|CD>_G accumulated over k = x,y,z.
  Matrix<C> g(n2, n2, C{});
  Matrix<C> om(n2, npair);
  Matrix<C> z(n2, npair);
  for (std::size_t k = 0; k < 3; ++k) {
    const auto& sg = pauli()[k];
    // Sk_sigma(a, C) = sum_s sigma^k_{sigma s} Vs_s(a, C): [sigma][a*n + C].
    std::vector<C> sk(2 * ns * n, C{});
#pragma omp parallel for
    for (std::size_t a = 0; a < ns; ++a)
      for (std::size_t c = 0; c < n; ++c)
        for (std::size_t sigma = 0; sigma < 2; ++sigma) {
          C acc{};
          for (std::size_t s = 0; s < 2; ++s) acc += sg[sigma][s] * v_total(2 * nl + s * ns + a, c);
          sk[(sigma * ns + a) * n + c] = acc;
        }
#pragma omp parallel for
    for (std::size_t a_idx = 0; a_idx < n; ++a_idx) {
      for (std::size_t c_idx = 0; c_idx < n; ++c_idx) {
        C* row = &om(a_idx * n + c_idx, 0);
        for (std::size_t mu = 0; mu < nl; ++mu)
          for (std::size_t a = 0; a < ns; ++a) {
            C acc{};
            for (std::size_t sigma = 0; sigma < 2; ++sigma) {
              acc += std::conj(v_total(sigma * nl + mu, a_idx)) * sk[(sigma * ns + a) * n + c_idx] +
                     std::conj(sk[(sigma * ns + a) * n + a_idx]) * v_total(sigma * nl + mu, c_idx);
            }
            row[mu * ns + a] = acc;
          }
      }
    }
    // Z = Omega T ;  G -= Z Omega^T  (plain transpose: the second electron's current carries no conjugate).
    const C one(1.0, 0.0), zero(0.0, 0.0), minus(-1.0, 0.0);
    cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(n2), static_cast<int>(npair),
                static_cast<int>(npair), &one, om.data(), static_cast<int>(npair), tc.data(),
                static_cast<int>(npair), &zero, z.data(), static_cast<int>(npair));
    cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(n2), static_cast<int>(n2),
                static_cast<int>(npair), &minus, z.data(), static_cast<int>(npair), om.data(),
                static_cast<int>(npair), &one, g.data(), static_cast<int>(n2));
  }

  // Into the unique-element store: <ab|cd> = G(a*n+c, b*n+d). Visiting a <= c, every (b,d) sets both stored orientations.
  SymmetricEri<C> eri(n);
  for (std::size_t a = 0; a < n; ++a)
    for (std::size_t c = a; c < n; ++c)
      for (std::size_t b = 0; b < n; ++b)
        for (std::size_t d = 0; d < n; ++d) eri.set(a, b, c, d, g(a * n + c, b * n + d));
  return eri;
}

Matrix<std::complex<double>> rkbGauntFockMatrix(const SymmetricEri<std::complex<double>>& eri,
                                                 const Matrix<std::complex<double>>& p) {
  const std::size_t n = eri.dim0();
  if (p.rows() != n || p.cols() != n) throw std::runtime_error("rkbGauntFockMatrix: density dimension does not match the integrals");
  Matrix<C> f(n, n, C{});
#pragma omp parallel for collapse(2) schedule(dynamic)
  for (std::size_t a = 0; a < n; ++a)
    for (std::size_t c = 0; c < n; ++c) {
      C acc{};
      for (std::size_t b = 0; b < n; ++b)
        for (std::size_t d = 0; d < n; ++d) acc += p(d, b) * (eri(a, b, c, d) - eri(a, b, d, c));
      f(a, c) = acc;
    }
  return f;
}


GauntFactors buildGauntFactors(const std::vector<BasisFunction>& large_basis, const std::vector<BasisFunction>& small_basis,
                               const Matrix<std::complex<double>>& v_total, double threshold) {
  const std::size_t nl = large_basis.size(), ns = small_basis.size(), npair = nl * ns;
  std::vector<double> diag(npair);
#pragma omp parallel for schedule(dynamic)
  for (std::size_t p = 0; p < npair; ++p) {
    const BasisFunction& mu = large_basis[p / ns];
    const BasisFunction& a = small_basis[p % ns];
    diag[p] = twoElectronQuadruplet(mu, a, mu, a);
  }
  std::vector<std::vector<double>> rows;
  std::vector<double> row(npair);
  while (rows.size() < npair) {
    std::size_t piv = 0;
    for (std::size_t p = 1; p < npair; ++p)
      if (diag[p] > diag[piv]) piv = p;
    if (diag[piv] < threshold) break;
    const BasisFunction& mu_p = large_basis[piv / ns];
    const BasisFunction& a_p = small_basis[piv % ns];
#pragma omp parallel for schedule(dynamic)
    for (std::size_t q = 0; q < npair; ++q) row[q] = twoElectronQuadruplet(mu_p, a_p, large_basis[q / ns], small_basis[q % ns]);
    for (const auto& prev : rows) {
      const double f = prev[piv];
      if (f != 0.0)
        for (std::size_t q = 0; q < npair; ++q) row[q] -= f * prev[q];
    }
    const double inv = 1.0 / std::sqrt(diag[piv]);
    for (std::size_t q = 0; q < npair; ++q) row[q] *= inv;
    for (std::size_t q = 0; q < npair; ++q) diag[q] -= row[q] * row[q];
    diag[piv] = 0.0;
    rows.push_back(row);
  }
  GauntFactors g;
  g.nl = nl;
  g.ns = ns;
  g.v_total = v_total;
  g.x_fac = Matrix<double>(rows.size(), npair, 0.0);
  for (std::size_t l = 0; l < rows.size(); ++l) std::copy(rows[l].begin(), rows[l].end(), g.x_fac.data() + l * npair);
  return g;
}

std::size_t compressGauntFactors(Matrix<double>& x_fac, double rel_tol) {
  const std::size_t n_fac = x_fac.rows(), width = x_fac.cols();
  if (n_fac == 0 || rel_tol <= 0.0) return n_fac;
  Matrix<double> gram(n_fac, n_fac);
  cblas_dsyrk(CblasRowMajor, CblasUpper, CblasNoTrans, static_cast<int>(n_fac), static_cast<int>(width), 1.0, x_fac.data(),
              static_cast<int>(width), 0.0, gram.data(), static_cast<int>(n_fac));
  for (std::size_t i = 0; i < n_fac; ++i)
    for (std::size_t j = 0; j < i; ++j) gram(i, j) = gram(j, i);
  const auto eig = diagonalizeSymmetric(gram);  // ascending
  const double lmax = eig.eigenvalues.back();
  std::size_t first = 0;
  while (first < n_fac && eig.eigenvalues[first] <= rel_tol * lmax) ++first;
  const std::size_t keep = n_fac - first;
  if (keep == n_fac) return n_fac;
  // X' = Q_r^T X (keep x width), Q_r = last `keep` eigenvector columns.
  Matrix<double> q_r(n_fac, keep);
  for (std::size_t i = 0; i < n_fac; ++i)
    for (std::size_t c = 0; c < keep; ++c) q_r(i, c) = eig.eigenvectors(i, first + c);
  Matrix<double> out(keep, width);
  cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, static_cast<int>(keep), static_cast<int>(width), static_cast<int>(n_fac), 1.0,
              q_r.data(), static_cast<int>(keep), x_fac.data(), static_cast<int>(width), 0.0, out.data(), static_cast<int>(width));
  x_fac = std::move(out);
  return keep;
}

Matrix<std::complex<double>> rkbGauntPairVectors(const Matrix<double>& x_fac, const Matrix<std::complex<double>>& c_ukb,
                                                  std::size_t nl, std::size_t ns, std::size_t first, std::size_t count) {
  const std::size_t n = c_ukb.cols();
  if (c_ukb.rows() != 2 * nl + 2 * ns) throw std::runtime_error("rkbGauntPairVectors: c_ukb must have 2*nl + 2*ns rows");
  if (x_fac.cols() != nl * ns) throw std::runtime_error("rkbGauntPairVectors: factor width is not nl*ns");
  if (first + count > x_fac.rows()) throw std::runtime_error("rkbGauntPairVectors: chunk exceeds the number of factors");
  Matrix<C> out(3 * count, n * n, C{});
  if (count == 0 || n == 0) return out;

  // Vl_stack = [Vl_alpha; Vl_beta] (2nl x n), contiguous rows 0 .. 2nl of c_ukb.
  const C one(1.0, 0.0), zero(0.0, 0.0);
  for (std::size_t k = 0; k < 3; ++k) {
    const auto& sg = pauli()[k];
    // Sk_sigma(a, C) = sum_s sigma^k_{sigma s} Vs_s(a, C), stacked [sigma][a][C]: (2ns x n).
    Matrix<C> sk(2 * ns, n, C{});
    for (std::size_t sigma = 0; sigma < 2; ++sigma)
      for (std::size_t a = 0; a < ns; ++a)
        for (std::size_t c = 0; c < n; ++c) {
          C acc{};
          for (std::size_t s = 0; s < 2; ++s) acc += sg[sigma][s] * c_ukb(2 * nl + s * ns + a, c);
          sk(sigma * ns + a, c) = acc;
        }
    // Channels are independent: parallel over L with serial BLAS inside (the region supplies the parallelism), thread-local buffers.
    SerialBlasScope serial_blas;
#pragma omp parallel
    {
      Matrix<C> t1(2 * nl, n);
      Matrix<C> m(n, n);
      Matrix<C> xc(nl, ns);
#pragma omp for schedule(dynamic)
      for (std::size_t l = 0; l < count; ++l) {
        const double* xl = x_fac.data() + (first + l) * nl * ns;
        for (std::size_t i = 0; i < nl * ns; ++i) xc.data()[i] = C(xl[i], 0.0);
        // T1_sigma = X_L Sk_sigma  (nl x ns)(ns x n) -> rows sigma*nl .. of t1.
        for (std::size_t sigma = 0; sigma < 2; ++sigma)
          cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(nl), static_cast<int>(n), static_cast<int>(ns),
                      &one, xc.data(), static_cast<int>(ns), sk.data() + sigma * ns * n, static_cast<int>(n), &zero,
                      t1.data() + sigma * nl * n, static_cast<int>(n));
        // M = Vl_stack^dagger T1_stack : (n x 2nl)(2nl x n).
        cblas_zgemm(CblasRowMajor, CblasConjTrans, CblasNoTrans, static_cast<int>(n), static_cast<int>(n),
                    static_cast<int>(2 * nl), &one, c_ukb.data(), static_cast<int>(n), t1.data(), static_cast<int>(n), &zero,
                    m.data(), static_cast<int>(n));
        C* row = out.data() + (k * count + l) * n * n;
        for (std::size_t i = 0; i < n; ++i)
          for (std::size_t j = 0; j < n; ++j) row[i * n + j] = m(i, j) + std::conj(m(j, i));
      }
    }
  }
  return out;
}

namespace {
// Reference route for a general (non-Hermitian) density: forms every W and the two dense n x n products per channel.
Matrix<std::complex<double>> gauntFockFromFactorsDenseW(const Matrix<double>& x_fac, const Matrix<std::complex<double>>& v_total,
                                                         std::size_t nl, std::size_t ns,
                                                         const Matrix<std::complex<double>>& p) {
  const std::size_t n = v_total.cols();
  if (p.rows() != n || p.cols() != n) throw std::runtime_error("rkbGauntFockFromFactors: density dimension does not match v_total");
  const std::size_t n_fac = x_fac.rows();
  Matrix<C> f(n, n, C{});
  if (n_fac == 0) return f;
  // Chunk so that the 3*chunk W matrices stay around 256 MB.
  const std::size_t bytes_per_l = 3 * n * n * sizeof(C);
  const std::size_t chunk = std::max<std::size_t>(1, std::min<std::size_t>(n_fac, (256ull << 20) / std::max<std::size_t>(1, bytes_per_l)));
  const C one(1.0, 0.0), zero(0.0, 0.0);
  Matrix<C> wp(n, n), wpw(n, n);
  for (std::size_t first = 0; first < n_fac; first += chunk) {
    const std::size_t count = std::min(chunk, n_fac - first);
    const Matrix<C> w = rkbGauntPairVectors(x_fac, v_total, nl, ns, first, count);
    for (std::size_t r = 0; r < 3 * count; ++r) {
      const C* wr = w.data() + r * n * n;
      // J: Tr(W P) = sum_{BD} W(B,D) P(D,B).
      C tr{};
      for (std::size_t b = 0; b < n; ++b)
        for (std::size_t d = 0; d < n; ++d) tr += wr[b * n + d] * p(d, b);
      // K: W P W.
      cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(n), static_cast<int>(n), static_cast<int>(n), &one,
                  wr, static_cast<int>(n), p.data(), static_cast<int>(n), &zero, wp.data(), static_cast<int>(n));
      cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(n), static_cast<int>(n), static_cast<int>(n), &one,
                  wp.data(), static_cast<int>(n), wr, static_cast<int>(n), &zero, wpw.data(), static_cast<int>(n));
      for (std::size_t i = 0; i < n * n; ++i) f.data()[i] -= wr[i] * tr - wpw.data()[i];
    }
  }
  return f;
}
}  // namespace

// Hermitian P = sum_i s_i y_i y_i^dagger (eigen-decomposition, |lambda| > 1e-12 max, rank r ~ n_occ for an SCF density). With
// W Hermitian, W P W = sum_i s_i (W y_i)(W y_i)^dagger and Tr(W P) = sum_i s_i y_i^dagger (W y_i), so a channel never needs W itself:
//   Z = W Y = Vl^dagger (X Sk Y) + Sk^dagger (X^T Vl Y) = G_k R_L,   G_k = [Vl^dagger | Sk^dagger] (n x N),  N = 2nl + 2ns,
//   R_L = [X Sk Y ; X^T Vl Y] (N x r)  (two real dgemm per sigma, SY = Sk Y and VY = Vl Y shared by every L).
// The channels of a chunk are stacked (R_L side by side) so G_k R is ONE large zgemm and K += (Z S) Z^dagger another; cost per
// (k, L) is ~ n (N + n) r instead of the ~ 3 n^3 + n^2 N of forming W and the two dense products. The Hartree-like term is linear in
// X_L with a scalar weight tr_{kL}, so it is ONE W built from X_eff,k = sum_L tr_{kL} X_L.
Matrix<std::complex<double>> rkbGauntFockFromFactors(const Matrix<double>& x_fac, const Matrix<std::complex<double>>& v_total,
                                                      std::size_t nl, std::size_t ns,
                                                      const Matrix<std::complex<double>>& p) {
  const std::size_t n = v_total.cols();
  if (p.rows() != n || p.cols() != n) throw std::runtime_error("rkbGauntFockFromFactors: density dimension does not match v_total");
  const std::size_t n_fac = x_fac.rows();
  if (n_fac == 0) return Matrix<C>(n, n, C{});
  if (v_total.rows() != 2 * nl + 2 * ns || x_fac.cols() != nl * ns) {
    throw std::runtime_error("rkbGauntFockFromFactors: v_total / factor dimensions do not match nl, ns");
  }

  // A non-Hermitian density has no square-root factorization: keep the general (dense-W) route for it.
  double pnorm = 0.0, asym = 0.0;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      pnorm = std::max(pnorm, std::abs(p(i, j)));
      asym = std::max(asym, std::abs(p(i, j) - std::conj(p(j, i))));
    }
  if (asym > 1e-10 * std::max(pnorm, 1e-300)) return gauntFockFromFactorsDenseW(x_fac, v_total, nl, ns, p);

  const auto eig = diagonalizeHermitian(p);
  double lmax = 0.0;
  for (const double l : eig.eigenvalues) lmax = std::max(lmax, std::abs(l));
  std::vector<std::size_t> keep;
  for (std::size_t i = 0; i < n; ++i)
    if (std::abs(eig.eigenvalues[i]) > 1e-12 * lmax) keep.push_back(i);
  const std::size_t r = keep.size();
  Matrix<C> f(n, n, C{});
  if (r == 0) return f;
  Matrix<C> y(n, r);
  std::vector<double> sgn(r);
  bool has_negative = false;
  for (std::size_t c = 0; c < r; ++c) {
    const double lam = eig.eigenvalues[keep[c]];
    sgn[c] = lam < 0.0 ? -1.0 : 1.0;
    has_negative = has_negative || lam < 0.0;
    const double sq = std::sqrt(std::abs(lam));
    for (std::size_t a = 0; a < n; ++a) y(a, c) = eig.eigenvectors(a, keep[c]) * sq;
  }

  const std::size_t n_all = 2 * nl + 2 * ns;
  const C one(1.0, 0.0), zero(0.0, 0.0);
  // VY = Vl Y (2nl x r): the first 2nl rows of v_total are contiguous.
  Matrix<C> vy(2 * nl, r);
  cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(2 * nl), static_cast<int>(r), static_cast<int>(n), &one,
              v_total.data(), static_cast<int>(n), y.data(), static_cast<int>(r), &zero, vy.data(), static_cast<int>(r));

  // Chunk of channels: R (N x m r) + Z (n x m r) around 512 MB.
  const std::size_t per_l = (n_all + n) * r * sizeof(C);
  const std::size_t chunk = std::max<std::size_t>(1, std::min<std::size_t>(n_fac, (512ull << 20) / std::max<std::size_t>(1, per_l)));

  Matrix<C> kacc(n, n, C{});
  std::vector<std::vector<double>> x_eff(3, std::vector<double>(nl * ns, 0.0));
  for (std::size_t k = 0; k < 3; ++k) {
    const auto& sg = pauli()[k];
    // Sk_sigma(a, C) = sum_s sigma^k_{sigma s} Vs_s(a, C): (2ns x n).
    Matrix<C> sk(2 * ns, n, C{});
    for (std::size_t sigma = 0; sigma < 2; ++sigma)
      for (std::size_t a = 0; a < ns; ++a)
        for (std::size_t c = 0; c < n; ++c) {
          C acc{};
          for (std::size_t s = 0; s < 2; ++s) acc += sg[sigma][s] * v_total(2 * nl + s * ns + a, c);
          sk(sigma * ns + a, c) = acc;
        }
    // G_k = [Vl^dagger | Sk^dagger]  (n x N).
    Matrix<C> gk(n, n_all);
    for (std::size_t a = 0; a < n; ++a) {
      for (std::size_t j = 0; j < 2 * nl; ++j) gk(a, j) = std::conj(v_total(j, a));
      for (std::size_t j = 0; j < 2 * ns; ++j) gk(a, 2 * nl + j) = std::conj(sk(j, a));
    }
    Matrix<C> sy(2 * ns, r);
    cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(2 * ns), static_cast<int>(r), static_cast<int>(n), &one,
                sk.data(), static_cast<int>(n), y.data(), static_cast<int>(r), &zero, sy.data(), static_cast<int>(r));

    for (std::size_t first = 0; first < n_fac; first += chunk) {
      const std::size_t m = std::min(chunk, n_fac - first);
      const std::size_t width = m * r;  // complex columns of R and Z
      Matrix<C> rbig(n_all, width);
      {
        // R_L blocks (real X times complex SY / VY seen as real matrices with 2r columns); BLAS serial inside the region.
        SerialBlasScope serial_blas;
#pragma omp parallel for schedule(static)
        for (std::size_t l = 0; l < m; ++l) {
          const double* xl = x_fac.data() + (first + l) * nl * ns;
          double* base = reinterpret_cast<double*>(rbig.data()) + 2 * l * r;
          const int ldc = static_cast<int>(2 * width);
          for (std::size_t sigma = 0; sigma < 2; ++sigma) {
            // top: X (nl x ns) * SY_sigma (ns x 2r)
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(nl), static_cast<int>(2 * r), static_cast<int>(ns),
                        1.0, xl, static_cast<int>(ns), reinterpret_cast<const double*>(sy.data()) + sigma * ns * 2 * r,
                        static_cast<int>(2 * r), 0.0, base + (sigma * nl) * 2 * width, ldc);
            // bottom: X^T (ns x nl) * VY_sigma (nl x 2r)
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, static_cast<int>(ns), static_cast<int>(2 * r), static_cast<int>(nl),
                        1.0, xl, static_cast<int>(ns), reinterpret_cast<const double*>(vy.data()) + sigma * nl * 2 * r,
                        static_cast<int>(2 * r), 0.0, base + (2 * nl + sigma * ns) * 2 * width, ldc);
          }
        }
      }
      Matrix<C> zbig(n, width);
      cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(n), static_cast<int>(width), static_cast<int>(n_all), &one,
                  gk.data(), static_cast<int>(n_all), rbig.data(), static_cast<int>(width), &zero, zbig.data(),
                  static_cast<int>(width));
      // tr_{kL} = sum_i s_i y_i^dagger (W y_i)  (real: W Hermitian) and X_eff,k += tr X_L.
      std::vector<double> tr(m, 0.0);
#pragma omp parallel for schedule(static)
      for (std::size_t l = 0; l < m; ++l) {
        double acc = 0.0;
        for (std::size_t c = 0; c < r; ++c) {
          C d{};
          for (std::size_t a = 0; a < n; ++a) d += std::conj(y(a, c)) * zbig(a, l * r + c);
          acc += sgn[c] * d.real();
        }
        tr[l] = acc;
      }
      for (std::size_t l = 0; l < m; ++l) {
        const double* xl = x_fac.data() + (first + l) * nl * ns;
        for (std::size_t i = 0; i < nl * ns; ++i) x_eff[k][i] += tr[l] * xl[i];
      }
      // K += (Z S) Z^dagger.
      if (has_negative) {
        Matrix<C> zs = zbig;
#pragma omp parallel for schedule(static)
        for (std::size_t a = 0; a < n; ++a)
          for (std::size_t l = 0; l < m; ++l)
            for (std::size_t c = 0; c < r; ++c) zs(a, l * r + c) *= sgn[c];
        cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasConjTrans, static_cast<int>(n), static_cast<int>(n), static_cast<int>(width), &one,
                    zs.data(), static_cast<int>(width), zbig.data(), static_cast<int>(width), &one, kacc.data(), static_cast<int>(n));
      } else {
        cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasConjTrans, static_cast<int>(n), static_cast<int>(n), static_cast<int>(width), &one,
                    zbig.data(), static_cast<int>(width), zbig.data(), static_cast<int>(width), &one, kacc.data(), static_cast<int>(n));
      }
    }
  }
  // J-like term: sum_L tr_{kL} W^k_L = W^k[X_eff,k].
  for (std::size_t k = 0; k < 3; ++k) {
    Matrix<double> xe(1, nl * ns);
    std::copy(x_eff[k].begin(), x_eff[k].end(), xe.data());
    const Matrix<C> w = rkbGauntPairVectors(xe, v_total, nl, ns, 0, 1);
    const C* wk = w.data() + k * n * n;  // rows ordered k*count + l, count = 1
    for (std::size_t i = 0; i < n * n; ++i) f.data()[i] -= wk[i];
  }
  for (std::size_t i = 0; i < n * n; ++i) f.data()[i] += kacc.data()[i];
  return f;
}

Matrix<std::complex<double>> ukbGauntFockDirect(const std::vector<BasisFunction>& large_basis,
                                                 const std::vector<BasisFunction>& small_basis,
                                                 const Matrix<std::complex<double>>& p) {
  const std::size_t nl = large_basis.size(), ns = small_basis.size(), npair = nl * ns, n = 2 * nl + 2 * ns;
  if (p.rows() != n || p.cols() != n) throw std::runtime_error("ukbGauntFockDirect: density must be (2nl+2ns) square");
  // UKB index of (type, spin, spatial x): Large [s*nl + x], Small [2nl + s*ns + x].
  const auto li = [&](std::size_t s, std::size_t x) { return s * nl + x; };
  const auto si = [&](std::size_t s, std::size_t x) { return 2 * nl + s * ns + x; };

  int n_threads = 1;
#ifdef _OPENMP
  n_threads = omp_get_max_threads();
#endif
  std::vector<Matrix<C>> local(static_cast<std::size_t>(n_threads), Matrix<C>(n, n, C{}));

  // Adds the contributions of one T value t = (chi_mu s_a | chi_nu s_b) with pair P = (mu,a) as the first pair and Q = (nu,b) as the second.
  const auto accumulate = [&](Matrix<C>& f, std::size_t mu, std::size_t a, std::size_t nu, std::size_t b, double t) {
    // index of the member of a pair: orientation o = 0 -> (first = Large, second = Small), o = 1 -> (first = Small, second = Large).
    const auto first = [&](int o, std::size_t s, std::size_t xl, std::size_t xs) { return o == 0 ? li(s, xl) : si(s, xs); };
    const auto second = [&](int o, std::size_t s, std::size_t xl, std::size_t xs) { return o == 0 ? si(s, xs) : li(s, xl); };
    for (int op = 0; op < 2; ++op)
      for (int oq = 0; oq < 2; ++oq) {
        // Hartree-like: (u1,u3) = pair P (orientation op), (u2,u4) = pair Q (orientation oq).
        // F(u1(s1),u3(s3)) -= t (2 P(u4(s1),u2(s3)) - d_{s1s3} sum_s P(u4(s),u2(s))).
        {
          C tr{};
          for (std::size_t s = 0; s < 2; ++s) tr += p(second(oq, s, nu, b), first(oq, s, nu, b));  // P(u4(s), u2(s))
          for (std::size_t s1 = 0; s1 < 2; ++s1)
            for (std::size_t s3 = 0; s3 < 2; ++s3) {
              const C pv = p(second(oq, s1, nu, b), first(oq, s3, nu, b));  // P(u4(s1), u2(s3))
              f(first(op, s1, mu, a), second(op, s3, mu, a)) -= t * (2.0 * pv - (s1 == s3 ? tr : C{}));
            }
        }
        // Exchange-like: (u1,u4) = pair P (orientation op), (u2,u3) = pair Q (orientation oq).
        // F(u1(s1),u3(s3)) += t (2 d_{s1s3} sum_s P(u4(s),u2(s)) - P(u4(s1),u2(s3))).
        {
          C tr{};
          for (std::size_t s = 0; s < 2; ++s) tr += p(second(op, s, mu, a), first(oq, s, nu, b));  // P(u4(s), u2(s))
          for (std::size_t s1 = 0; s1 < 2; ++s1)
            for (std::size_t s3 = 0; s3 < 2; ++s3) {
              const C pv = p(second(op, s1, mu, a), first(oq, s3, nu, b));  // P(u4(s1), u2(s3))
              f(first(op, s1, mu, a), second(oq, s3, nu, b)) += t * ((s1 == s3 ? 2.0 * tr : C{}) - pv);
            }
        }
      }
  };

#pragma omp parallel
  {
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    Matrix<C>& f = local[static_cast<std::size_t>(tid)];
#pragma omp for schedule(dynamic)
    for (std::size_t pp = 0; pp < npair; ++pp) {
      const std::size_t mu = pp / ns, a = pp % ns;
      for (std::size_t qq = pp; qq < npair; ++qq) {
        const std::size_t nu = qq / ns, b = qq % ns;
        const double t = twoElectronQuadruplet(large_basis[mu], small_basis[a], large_basis[nu], small_basis[b]);
        accumulate(f, mu, a, nu, b, t);
        if (qq != pp) accumulate(f, nu, b, mu, a, t);
      }
    }
  }
  Matrix<C> out(n, n, C{});
  for (const auto& f : local)
    for (std::size_t i = 0; i < n * n; ++i) out.data()[i] += f.data()[i];
  return out;
}

Matrix<std::complex<double>> rkbGauntFockDirect(const std::vector<BasisFunction>& large_basis,
                                                 const std::vector<BasisFunction>& small_basis,
                                                 const Matrix<std::complex<double>>& v_total,
                                                 const Matrix<std::complex<double>>& density_rkb) {
  const Matrix<C> p_ukb = v_total * (density_rkb * dagger(v_total));
  return dagger(v_total) * (ukbGauntFockDirect(large_basis, small_basis, p_ukb) * v_total);
}

void ukbGauntGenFockAdd(const std::vector<BasisFunction>& large_basis, const std::vector<BasisFunction>& small_basis,
                        const std::vector<Matrix<std::complex<double>>>& densities,
                        std::vector<Matrix<std::complex<double>>>& j, std::vector<Matrix<std::complex<double>>>& k2,
                        std::vector<Matrix<std::complex<double>>>& k1) {
  const std::size_t nl = large_basis.size(), ns = small_basis.size(), npair = nl * ns, n = 2 * nl + 2 * ns;
  const std::size_t nd = densities.size();
  if (j.size() != nd || k2.size() != nd || k1.size() != nd) throw std::runtime_error("ukbGauntGenFockAdd: output lists must match the densities");
  const auto li = [&](std::size_t s, std::size_t x) { return s * nl + x; };
  const auto si = [&](std::size_t s, std::size_t x) { return 2 * nl + s * ns + x; };
  const auto first = [&](int o, std::size_t s, std::size_t xl, std::size_t xs) { return o == 0 ? li(s, xl) : si(s, xs); };
  const auto second = [&](int o, std::size_t s, std::size_t xl, std::size_t xs) { return o == 0 ? si(s, xs) : li(s, xl); };

  // One T value t = (chi_mu s_a | chi_nu s_b), pair P = (mu,a) first, Q = (nu,b) second, contracted with ONE density.
  const auto accumulate = [&](const Matrix<C>& d, Matrix<C>& jj, Matrix<C>& kk2, Matrix<C>& kk1, std::size_t mu, std::size_t a,
                              std::size_t nu, std::size_t b, double t) {
    for (int op = 0; op < 2; ++op)
      for (int oq = 0; oq < 2; ++oq) {
        // J: (u1,u3) = P(op), (u2,u4) = Q(oq):  J(u1(s1),u3(s3)) -= t (2 D(u4(s1),u2(s3)) - d_{s1s3} sum_s D(u4(s),u2(s))).
        {
          C tr{};
          for (std::size_t s = 0; s < 2; ++s) tr += d(second(oq, s, nu, b), first(oq, s, nu, b));
          for (std::size_t s1 = 0; s1 < 2; ++s1)
            for (std::size_t s3 = 0; s3 < 2; ++s3) {
              const C dv = d(second(oq, s1, nu, b), first(oq, s3, nu, b));
              jj(first(op, s1, mu, a), second(op, s3, mu, a)) -= t * (2.0 * dv - (s1 == s3 ? tr : C{}));
            }
        }
        // K2: (u1,u4) = P(op), (u2,u3) = Q(oq):  K2(u1(s1),u3(s3)) -= t (2 d_{s1s3} sum_s D(u4(s),u2(s)) - D(u4(s1),u2(s3))).
        {
          C tr{};
          for (std::size_t s = 0; s < 2; ++s) tr += d(second(op, s, mu, a), first(oq, s, nu, b));
          for (std::size_t s1 = 0; s1 < 2; ++s1)
            for (std::size_t s3 = 0; s3 < 2; ++s3) {
              const C dv = d(second(op, s1, mu, a), first(oq, s3, nu, b));
              kk2(first(op, s1, mu, a), second(oq, s3, nu, b)) -= t * ((s1 == s3 ? 2.0 * tr : C{}) - dv);
            }
        }
        // K1: (u1,u3) = P(op), (u2,u4) = Q(oq):  K1(u1(s1),u2(s2)) -= t (2 D(u3(s2),u4(s1)) - D(u3(s1),u4(s2))).
        for (std::size_t s1 = 0; s1 < 2; ++s1)
          for (std::size_t s2 = 0; s2 < 2; ++s2) {
            const C v = 2.0 * d(second(op, s2, mu, a), second(oq, s1, nu, b)) - d(second(op, s1, mu, a), second(oq, s2, nu, b));
            kk1(first(op, s1, mu, a), first(oq, s2, nu, b)) -= t * v;
          }
      }
  };

  // Row batches of the (P,Q) triangle: T computed once per batch (parallel over quadruplets), then contracted with every density
  // (parallel over densities: each owns its own accumulators, no reduction).
  const std::size_t batch = std::max<std::size_t>(1, std::min<std::size_t>(npair, (64ull << 20) / std::max<std::size_t>(1, npair * sizeof(double))));
  std::vector<double> tb(batch * npair);
  for (std::size_t p0 = 0; p0 < npair; p0 += batch) {
    const std::size_t rows = std::min(batch, npair - p0);
#pragma omp parallel for collapse(2) schedule(dynamic, 16)
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t qq = 0; qq < npair; ++qq) {
        const std::size_t pp = p0 + r;
        if (qq < pp) continue;
        tb[r * npair + qq] = twoElectronQuadruplet(large_basis[pp / ns], small_basis[pp % ns], large_basis[qq / ns], small_basis[qq % ns]);
      }
#pragma omp parallel for schedule(dynamic)
    for (std::size_t k = 0; k < nd; ++k) {
      for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t pp = p0 + r, mu = pp / ns, a = pp % ns;
        for (std::size_t qq = pp; qq < npair; ++qq) {
          const std::size_t nu = qq / ns, b = qq % ns;
          const double t = tb[r * npair + qq];
          accumulate(densities[k], j[k], k2[k], k1[k], mu, a, nu, b, t);
          if (qq != pp) accumulate(densities[k], j[k], k2[k], k1[k], nu, b, mu, a, t);
        }
      }
    }
  }
  (void)n;
}

}  // namespace rerdmft

#include "RiMoEri.h"
#include "RkbGaunt.h"

#include <cblas.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <stdexcept>

namespace rerdmft {

namespace {
using C = std::complex<double>;

// B_block(P,p,q) = sum_{mu',nu' in this block's physical AO range} conj(c_block(mu',p)) *
// c_block(nu',q) * eri3_block(mu',nu',P), for ONE of the 4 UKB spin/spatial blocks. `c_block` is
// n_phys x n_total (this block's own AO rows of c_ukb); `eri3_block` is eri3_LL or eri3_SS, shape
// (n_aux, n_phys*n_phys), row P holding the contiguous n_phys x n_phys (mu',nu'|P) block (same
// convention as AO_ints/ThreeCenterIntegrals.h). Returned shape (n_aux, n_total*n_total), added
// into the caller's running sum across all 4 blocks.
Matrix<C> transformBlock(const Matrix<double>& eri3_block, std::size_t n_phys, const Matrix<C>& c_block,
                          std::size_t n_total) {
  const std::size_t n_aux = eri3_block.rows();
  Matrix<C> b_block(n_aux, n_total * n_total, C{});
  if (n_phys == 0 || n_total == 0) return b_block;

  // conj(c_block)^T == dagger(c_block), split into real/imaginary parts so the first (real-AO)
  // half-transform can use plain DGEMM.
  const Matrix<C> c_dagger = dagger(c_block);  // n_total x n_phys
  Matrix<double> c_dagger_re(n_total, n_phys), c_dagger_im(n_total, n_phys);
  for (std::size_t i = 0; i < n_total; ++i)
    for (std::size_t j = 0; j < n_phys; ++j) {
      c_dagger_re(i, j) = c_dagger(i, j).real();
      c_dagger_im(i, j) = c_dagger(i, j).imag();
    }

#pragma omp parallel for schedule(dynamic)
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* slice = eri3_block.data() + p * n_phys * n_phys;

    // T_P = dagger(c_block) @ slice_P : (n_total x n_phys) @ (n_phys x n_phys) -> n_total x n_phys.
    Matrix<double> t_re(n_total, n_phys, 0.0), t_im(n_total, n_phys, 0.0);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(n_total), static_cast<int>(n_phys),
                static_cast<int>(n_phys), 1.0, c_dagger_re.data(), static_cast<int>(n_phys), slice,
                static_cast<int>(n_phys), 0.0, t_re.data(), static_cast<int>(n_phys));
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(n_total), static_cast<int>(n_phys),
                static_cast<int>(n_phys), 1.0, c_dagger_im.data(), static_cast<int>(n_phys), slice,
                static_cast<int>(n_phys), 0.0, t_im.data(), static_cast<int>(n_phys));
    Matrix<C> t_p(n_total, n_phys);
    for (std::size_t i = 0; i < n_total; ++i)
      for (std::size_t j = 0; j < n_phys; ++j) t_p(i, j) = C(t_re(i, j), t_im(i, j));

    // B_P = T_P @ c_block : (n_total x n_phys) @ (n_phys x n_total) -> n_total x n_total, written
    // directly into b_block's row p (contiguous n_total*n_total slice).
    const C alpha(1.0, 0.0), beta(0.0, 0.0);
    cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(n_total), static_cast<int>(n_total),
                static_cast<int>(n_phys), &alpha, t_p.data(), static_cast<int>(n_phys), c_block.data(),
                static_cast<int>(n_total), &beta, b_block.data() + p * n_total * n_total, static_cast<int>(n_total));
  }
  return b_block;
}

}  // namespace

RiMoEri buildRiMoEri(const RiDirectEriSource& eri, const Matrix<C>& c_ukb) {
  const std::size_t nl = eri.nl, ns = eri.ns;
  const std::size_t n_ukb = 2 * nl + 2 * ns;
  if (c_ukb.rows() != n_ukb) {
    throw std::runtime_error("buildRiMoEri: c_ukb row count does not match 2*nLarge+2*nSmall");
  }
  const std::size_t n_total = c_ukb.cols();
  const std::array<std::size_t, 4> offset = {0, nl, 2 * nl, 2 * nl + ns};
  const std::array<std::size_t, 4> fsize = {nl, nl, ns, ns};

  const std::size_t n_aux = eri.eri3_LL.rows();
  const std::size_t n_gaunt = eri.eri3_LS.rows();  // Dirac-Coulomb-Gaunt: 3 current channels per factor, appended below the Coulomb rows
  const std::size_t n2 = n_total * n_total;
  // One allocation for the Coulomb rows AND the Gaunt rows: nothing is copied afterwards (the old route held b_full, the Gaunt W and
  // b_all at once, ~3x the final size at the peak).
  Matrix<C> b_all(n_aux + 3 * n_gaunt, n2, C{});
  for (int f = 0; f < 4; ++f) {
    const std::size_t fu = static_cast<std::size_t>(f);
    Matrix<C> c_block(fsize[fu], n_total);
    for (std::size_t a = 0; a < fsize[fu]; ++a)
      for (std::size_t p = 0; p < n_total; ++p) c_block(a, p) = c_ukb(offset[fu] + a, p);
    const Matrix<double>& eri3_block = (f < 2) ? eri.eri3_LL : eri.eri3_SS;
    const Matrix<C> b_block = transformBlock(eri3_block, fsize[fu], c_block, n_total);
    for (std::size_t i = 0; i < n_aux * n2; ++i) b_all.data()[i] += b_block.data()[i];
  }
  if (n_gaunt > 0) {
    // The 3*n_gaunt Gaunt current channels W^k_P enter the integral with a MINUS sign, -sum W(A,C) W(B,D) = sum (iW)(A,C) (iW)(B,D), and
    // b_ is contracted BILINEARLY (no conjugate), so the channels are simply appended as rows i*W: every consumer of b_ (operator(),
    // rotated, positiveBlock, the GEMM Fock/Hessian kernels) then sees the total V_C + V_G with no change. Built in chunks of
    // factors (~256 MB of W), row k*n_gaunt + first + l.
    const std::size_t chunk = std::max<std::size_t>(1, std::min<std::size_t>(n_gaunt, (256ull << 20) / (3 * n2 * sizeof(C))));
    const C im(0.0, 1.0);
    for (std::size_t first = 0; first < n_gaunt; first += chunk) {
      const std::size_t count = std::min(chunk, n_gaunt - first);
      const Matrix<C> w = rkbGauntPairVectors(eri.eri3_LS, c_ukb, nl, ns, first, count);
      for (std::size_t k = 0; k < 3; ++k)
        for (std::size_t l = 0; l < count; ++l) {
          const C* src = w.data() + (k * count + l) * n2;
          C* dst = b_all.data() + (n_aux + k * n_gaunt + first + l) * n2;
          for (std::size_t i = 0; i < n2; ++i) dst[i] = im * src[i];
        }
    }
    RiMoEri out(n_total, std::move(b_all));
    out.setGauntRows(3 * n_gaunt);
    return out;
  }
  return RiMoEri(n_total, std::move(b_all));
}

RiMoEri RiMoEri::rotated(const Matrix<C>& u) const {
  if (u.rows() != n_total_ || u.cols() != n_total_) {
    throw std::runtime_error("RiMoEri::rotated: u dimensions do not match n_total");
  }
  const std::size_t n_aux = b_.rows();
  Matrix<C> b_new(n_aux, n_total_ * n_total_, C{});
  const Matrix<C> u_dagger = dagger(u);
#pragma omp parallel for schedule(dynamic)
  for (std::size_t p = 0; p < n_aux; ++p) {
    const C* slice = b_.data() + p * n_total_ * n_total_;
    Matrix<C> t_p(n_total_, n_total_);
    const C alpha(1.0, 0.0), beta(0.0, 0.0);
    // T_P = U^dagger @ B_P : (n_total x n_total) @ (n_total x n_total).
    cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(n_total_), static_cast<int>(n_total_),
                static_cast<int>(n_total_), &alpha, u_dagger.data(), static_cast<int>(n_total_), slice,
                static_cast<int>(n_total_), &beta, t_p.data(), static_cast<int>(n_total_));
    // B'_P = T_P @ U : written directly into b_new's row p.
    cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(n_total_), static_cast<int>(n_total_),
                static_cast<int>(n_total_), &alpha, t_p.data(), static_cast<int>(n_total_), u.data(),
                static_cast<int>(n_total_), &beta, b_new.data() + p * n_total_ * n_total_, static_cast<int>(n_total_));
  }
  RiMoEri out(n_total_, std::move(b_new));
  out.n_gaunt_rows_ = n_gaunt_rows_;
  return out;
}

RiMoEri RiMoEri::positiveBlock(std::size_t off) const {
  const std::size_t m = n_total_ - off;
  const std::size_t n_aux = b_.rows();
  Matrix<C> b_new(n_aux, m * m);
  for (std::size_t p = 0; p < n_aux; ++p)
    for (std::size_t a = 0; a < m; ++a)
      for (std::size_t c = 0; c < m; ++c) b_new(p, a * m + c) = b_(p, (a + off) * n_total_ + (c + off));
  RiMoEri out(m, std::move(b_new));
  out.n_gaunt_rows_ = n_gaunt_rows_;
  return out;
}

}  // namespace rerdmft

namespace rerdmft {
RiMoEri RiMoEri::coulombPart() const {
  if (n_gaunt_rows_ == 0) return *this;
  const std::size_t rows = b_.rows() - n_gaunt_rows_;
  Matrix<C> b_c(rows, n_total_ * n_total_, C{});
  std::copy(b_.data(), b_.data() + rows * n_total_ * n_total_, b_c.data());
  return RiMoEri(n_total_, std::move(b_c));
}
}  // namespace rerdmft

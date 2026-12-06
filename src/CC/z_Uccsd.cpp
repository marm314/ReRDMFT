#include "z_Uccsd.h"

#include <cblas.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <random>
#include <sstream>

namespace rerdmft {

namespace {

using cplx = CcScalar;
using Vec = std::vector<cplx>;

// Re sum conj(a) b: the real inner product with respect to which the CPHF operator is self-adjoint.
double rdot(const Vec& a, const Vec& b) {
  double s = 0.0;
  for (std::size_t k = 0; k < a.size(); ++k) s += a[k].real() * b[k].real() + a[k].imag() * b[k].imag();
  return s;
}

}  // namespace

CcGeneralizedFock::CcGeneralizedFock(const std::vector<int>& cls, bool all_pairs)
    : n_(cls.size()), all_pairs_(all_pairs), xlist_(cls.size()), g_(cls.size() * cls.size(), cplx{}) {
  for (std::size_t y = 0; y < n_; ++y)
    for (std::size_t x = 0; x < n_; ++x) {
      if (x == y) continue;
      const bool ov = (cls[x] == 0) != (cls[y] == 0);
      const bool core_active = (cls[x] == 2 && cls[y] == 1) || (cls[x] == 1 && cls[y] == 2);
      if (all_pairs_ || ov || core_active) xlist_[y].push_back(x);
    }
}

void CcGeneralizedFock::add(std::vector<cplx>& local, std::size_t P, std::size_t Q, std::size_t R, std::size_t S, cplx gamma,
                            const cplx* slab) const {
  (void)P;
  const std::size_t n = n_;
  for (std::size_t x : xlist_[R]) local[x * n + R] += gamma * (slab[(Q * n + x) * n + S] - slab[(Q * n + S) * n + x]);
  for (std::size_t x : xlist_[S]) local[x * n + S] -= gamma * (slab[(Q * n + x) * n + R] - slab[(Q * n + R) * n + x]);
}

void CcGeneralizedFock::merge(const std::vector<cplx>& local) {
  for (std::size_t k = 0; k < g_.size(); ++k) g_[k] += local[k];
}

CcRelaxedResult computeRelaxedOneRdm(const Matrix<CcScalar>& h_mo, const CcIntegrals& ints, const std::vector<std::size_t>& glob,
                                     const std::vector<int>& cls, const Matrix<CcScalar>& gamma, const std::vector<cplx>& gf2,
                                     bool gf2_all_pairs, const CcRelaxedSettings& settings, std::ostream& log) {
  (void)log;
  CcRelaxedResult res;
  res.gamma = gamma;
  const std::size_t n = glob.size();
  const bool debug = std::getenv("RERDMFT_CC_RDM_DEBUG") != nullptr;

  std::vector<std::size_t> occl, virl, corel, actl;  // file indices
  for (std::size_t p = 0; p < n; ++p) {
    if (cls[p] == 0) virl.push_back(p);
    else {
      occl.push_back(p);
      (cls[p] == 2 ? corel : actl).push_back(p);
    }
  }
  const std::size_t no = occl.size(), v = virl.size(), nc = corel.size(), na = actl.size(), nv = v * no, nca = nc * na;
  const auto globOf = [&](const std::vector<std::size_t>& l) {
    std::vector<std::size_t> g(l.size());
    for (std::size_t k = 0; k < l.size(); ++k) g[k] = glob[l[k]];
    return g;
  };
  if (no == 0 || v == 0) {
    res.message = "no occupied-virtual rotations";
    return res;
  }

  // ---- memory: kernels <aj||ib>, <ab||ij> (+ the core-active ones) and the three raw blocks used to build them ----
  {
    const double dnv = static_cast<double>(nv), dno = static_cast<double>(no), dv = static_cast<double>(v);
    const double bytes = 16.0 * (2.0 * dnv * dnv + 2.0 * static_cast<double>(nca) * dnv + 3.0 * dno * dno * dv * dv);
    if (bytes > settings.max_memory_gb * 1024.0 * 1024.0 * 1024.0) {
      std::ostringstream m;
      m << "the Z-vector kernels need " << std::fixed << std::setprecision(2) << bytes / (1024.0 * 1024.0 * 1024.0)
        << " GiB (> CC_RDM_MAXMEM = " << settings.max_memory_gb << " GB)";
      res.message = m.str();
      return res;
    }
  }

  // ---- generalized Fock matrix GF_xy = sum_p h_px gamma_py + GF2_xy, orbital gradient w_xy = GF_xy - conj(GF_yx) ----
  const auto GF = [&](std::size_t x, std::size_t y) {
    cplx s = gf2[x * n + y];
    for (std::size_t p = 0; p < n; ++p) s += h_mo(glob[p], glob[x]) * gamma(p, y);
    return s;
  };
  const auto W = [&](std::size_t x, std::size_t y) { return GF(x, y) - std::conj(GF(y, x)); };

  Vec s_ov(nv), s_c(nca);
  for (std::size_t a = 0; a < v; ++a)
    for (std::size_t i = 0; i < no; ++i) {
      const cplx w = W(virl[a], occl[i]);
      res.max_w_ov = std::max(res.max_w_ov, std::abs(w));
      s_ov[a * no + i] = 2.0 * std::conj(w);
    }
  for (std::size_t c = 0; c < nc; ++c)
    for (std::size_t i = 0; i < na; ++i) {
      const cplx w = W(corel[c], actl[i]);
      res.max_w_core_active = std::max(res.max_w_core_active, std::abs(w));
      s_c[c * na + i] = 2.0 * std::conj(w);
    }
  if (gf2_all_pairs) {
    res.max_w_invariant = 0.0;
    for (std::size_t x = 0; x < n; ++x)
      for (std::size_t y = 0; y < x; ++y)
        if (cls[x] == cls[y]) res.max_w_invariant = std::max(res.max_w_invariant, std::abs(W(x, y)));
  }

  // ---- Fock matrix over (occupied, virtual): F_pq = h_pq + sum_k <pk||qk> ----
  Vec Foo(no * no), Fvv(v * v);
  std::vector<double> eps_o(no), eps_v(v);
  {
    std::vector<std::size_t> L = occl;
    L.insert(L.end(), virl.begin(), virl.end());
    const std::vector<std::size_t> Lg = globOf(L);
    const std::size_t nl = L.size();
    Vec F(nl * nl), jb(nl * nl), kb(nl * nl);
    for (std::size_t p = 0; p < nl; ++p)
      for (std::size_t q = 0; q < nl; ++q) F[p * nl + q] = h_mo(Lg[p], Lg[q]);
    for (std::size_t k = 0; k < no; ++k) {
      ints.physicsBlock(Lg, {Lg[k]}, Lg, {Lg[k]}, jb.data());  // <p k | q k>
      ints.physicsBlock(Lg, {Lg[k]}, {Lg[k]}, Lg, kb.data());  // <p k | k q>
      for (std::size_t m = 0; m < nl * nl; ++m) F[m] += jb[m] - kb[m];
    }
    double f_ov = 0.0;
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t j = 0; j < no; ++j) Foo[i * no + j] = F[i * nl + j];
    for (std::size_t a = 0; a < v; ++a)
      for (std::size_t b = 0; b < v; ++b) Fvv[a * v + b] = F[(no + a) * nl + no + b];
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t a = 0; a < v; ++a) f_ov = std::max(f_ov, std::abs(F[i * nl + no + a]));
    for (std::size_t i = 0; i < no; ++i) eps_o[i] = Foo[i * no + i].real();
    for (std::size_t a = 0; a < v; ++a) eps_v[a] = Fvv[a * v + a].real();
    if (f_ov > 1e-6) {
      std::ostringstream m;
      m << "the reference is not a HF solution (max |F_ov| = " << std::scientific << std::setprecision(2) << f_ov << ")";
      res.message = m.str();
      return res;
    }
  }
  std::vector<double> D(nv);  // preconditioner / orbital-energy differences eps_a - eps_i
  for (std::size_t a = 0; a < v; ++a)
    for (std::size_t i = 0; i < no; ++i) D[a * no + i] = eps_v[a] - eps_o[i];
  if (*std::min_element(D.begin(), D.end()) <= 0.0) {
    res.message = "non-positive eps_a - eps_i (the reference is not an aufbau HF solution)";
    return res;
  }

  // ---- kernels K1_{(ai),(bj)} = <aj||ib>, K2_{(ai),(bj)} = <ab||ij> ----
  const std::vector<std::size_t> og = globOf(occl), vg = globOf(virl), cg = globOf(corel), ag = globOf(actl);
  Vec K1(nv * nv), K2(nv * nv);
  {
    Vec A1(v * no * no * v), A2(v * no * v * no), B(v * v * no * no);
    ints.physicsBlock(vg, og, og, vg, A1.data());  // [a][j][i][b] = <aj|ib>
    ints.physicsBlock(vg, og, vg, og, A2.data());  // [a][j][b][i] = <aj|bi>
    ints.physicsBlock(vg, vg, og, og, B.data());   // [a][b][i][j] = <ab|ij>
#pragma omp parallel for collapse(2) schedule(static)
    for (std::ptrdiff_t a = 0; a < static_cast<std::ptrdiff_t>(v); ++a)
      for (std::size_t i = 0; i < no; ++i)
        for (std::size_t b = 0; b < v; ++b)
          for (std::size_t j = 0; j < no; ++j) {
            const std::size_t row = static_cast<std::size_t>(a) * no + i, col = b * no + j;
            K1[row * nv + col] = A1[((static_cast<std::size_t>(a) * no + j) * no + i) * v + b] -
                                 A2[((static_cast<std::size_t>(a) * no + j) * v + b) * no + i];
            K2[row * nv + col] = B[((static_cast<std::size_t>(a) * v + b) * no + i) * no + j] -
                                 B[((static_cast<std::size_t>(a) * v + b) * no + j) * no + i];
          }
  }
  // core-active: Kc1_{(ci),(bj)} = <cj||ib>, Kc2_{(ci),(bj)} = <cb||ij>   (B(kappa)_ci = Kc1 kappa + Kc2 conj(kappa))
  Vec Kc1(nca * nv), Kc2(nca * nv);
  std::vector<double> Dc(nca, 1.0);
  if (nca > 0) {
    Vec C1a(nc * no * na * v), C1b(nc * no * v * na), C2a(nc * v * na * no), C2b(nc * v * no * na);
    ints.physicsBlock(cg, og, ag, vg, C1a.data());  // [c][j][i][b] = <cj|ib>
    ints.physicsBlock(cg, og, vg, ag, C1b.data());  // [c][j][b][i] = <cj|bi>
    ints.physicsBlock(cg, vg, ag, og, C2a.data());  // [c][b][i][j] = <cb|ij>
    ints.physicsBlock(cg, vg, og, ag, C2b.data());  // [c][b][j][i] = <cb|ji>
    for (std::size_t c = 0; c < nc; ++c)
      for (std::size_t i = 0; i < na; ++i)
        for (std::size_t b = 0; b < v; ++b)
          for (std::size_t j = 0; j < no; ++j) {
            const std::size_t row = c * na + i, col = b * no + j;
            Kc1[row * nv + col] = C1a[((c * no + j) * na + i) * v + b] - C1b[((c * no + j) * v + b) * na + i];
            Kc2[row * nv + col] = C2a[((c * v + b) * na + i) * no + j] - C2b[((c * v + b) * no + j) * na + i];
          }
    // eps_c - eps_i from the occupied Fock diagonal (corel/actl are subsets of occl, in the same order)
    std::vector<double> eps_of(n, 0.0);
    for (std::size_t k = 0; k < no; ++k) eps_of[occl[k]] = eps_o[k];
    double min_gap = 1e300;
    for (std::size_t c = 0; c < nc; ++c)
      for (std::size_t i = 0; i < na; ++i) {
        Dc[c * na + i] = eps_of[corel[c]] - eps_of[actl[i]];
        min_gap = std::min(min_gap, std::abs(Dc[c * na + i]));
      }
    if (min_gap < 1e-6) {
      res.message = "a frozen-core spinor is degenerate with an active occupied spinor (canonical core-active response undefined)";
      return res;
    }
  }

  // ---- operators ----
  const cplx one(1.0, 0.0);
  const auto applyT = [&](const Vec& x, Vec& y) {
    for (std::size_t a = 0; a < v; ++a)
      for (std::size_t i = 0; i < no; ++i) {
        cplx s{};
        for (std::size_t b = 0; b < v; ++b) s += Fvv[a * v + b] * x[b * no + i];
        for (std::size_t j = 0; j < no; ++j) s -= x[a * no + j] * Foo[j * no + i];
        y[a * no + i] = s;
      }
    cblas_zgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(nv), static_cast<int>(nv), &one, K1.data(), static_cast<int>(nv), x.data(), 1,
                &one, y.data(), 1);
    Vec xc(nv);
    for (std::size_t k = 0; k < nv; ++k) xc[k] = std::conj(x[k]);
    cblas_zgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(nv), static_cast<int>(nv), &one, K2.data(), static_cast<int>(nv), xc.data(), 1,
                &one, y.data(), 1);
  };
  const auto applyB = [&](const Vec& x, Vec& y) {  // y (nca) = Kc1 x + Kc2 conj(x)
    std::fill(y.begin(), y.end(), cplx{});
    if (nca == 0) return;
    cblas_zgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(nca), static_cast<int>(nv), &one, Kc1.data(), static_cast<int>(nv), x.data(), 1,
                &one, y.data(), 1);
    Vec xc(nv);
    for (std::size_t k = 0; k < nv; ++k) xc[k] = std::conj(x[k]);
    cblas_zgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(nca), static_cast<int>(nv), &one, Kc2.data(), static_cast<int>(nv), xc.data(), 1,
                &one, y.data(), 1);
  };
  const auto applyBt = [&](const Vec& u, Vec& out) {  // out (nv) = Kc1^H u + Kc2^T conj(u)
    std::fill(out.begin(), out.end(), cplx{});
    if (nca == 0) return;
    cblas_zgemv(CblasRowMajor, CblasConjTrans, static_cast<int>(nca), static_cast<int>(nv), &one, Kc1.data(), static_cast<int>(nv), u.data(), 1,
                &one, out.data(), 1);
    Vec uc(nca);
    for (std::size_t k = 0; k < nca; ++k) uc[k] = std::conj(u[k]);
    cblas_zgemv(CblasRowMajor, CblasTrans, static_cast<int>(nca), static_cast<int>(nv), &one, Kc2.data(), static_cast<int>(nv), uc.data(), 1,
                &one, out.data(), 1);
  };

  if (debug) {  // T and B^dagger must be the adjoints of T and B with respect to Re sum conj(a) b
    std::mt19937 gen(12345);
    std::normal_distribution<double> nd;
    const auto rnd = [&](std::size_t m) {
      Vec x(m);
      for (cplx& e : x) e = cplx(nd(gen), nd(gen));
      return x;
    };
    const Vec x = rnd(nv), u = rnd(nv);
    Vec Tx(nv), Tu(nv);
    applyT(x, Tx);
    applyT(u, Tu);
    res.max_asymmetry = std::abs(rdot(u, Tx) - rdot(Tu, x));
    if (nca > 0) {
      const Vec uc = rnd(nca);
      Vec Bx(nca), Btu(nv);
      applyB(x, Bx);
      applyBt(uc, Btu);
      res.max_asymmetry = std::max(res.max_asymmetry, std::abs(rdot(uc, Bx) - rdot(Btu, x)));
    }
  }

  // ---- right-hand side: T z = -s_eff,  s_eff = s_ov + B^dagger z_c,  z_c = -s_c / (eps_c - eps_i) ----
  Vec z_c(nca);
  for (std::size_t k = 0; k < nca; ++k) z_c[k] = -s_c[k] / Dc[k];
  Vec s_eff = s_ov, bt(nv);
  applyBt(z_c, bt);
  for (std::size_t k = 0; k < nv; ++k) s_eff[k] += bt[k];

  // ---- preconditioned conjugate gradient on the real-linear operator T ----
  Vec x(nv, cplx{}), r(nv), zv(nv), p(nv), Tp(nv);
  for (std::size_t k = 0; k < nv; ++k) r[k] = -s_eff[k];
  const auto precond = [&](const Vec& in, Vec& out) {
    for (std::size_t k = 0; k < nv; ++k) out[k] = in[k] / D[k];
  };
  precond(r, zv);
  p = zv;
  double rz = rdot(r, zv);
  res.residual = std::sqrt(rdot(r, r));
  for (int it = 1; it <= settings.max_iterations && res.residual > settings.convergence; ++it) {
    applyT(p, Tp);
    const double pTp = rdot(p, Tp);
    if (!(pTp > 0.0)) {
      res.message = "the HF orbital Hessian is not positive definite (unstable reference)";
      return res;
    }
    const double alpha = rz / pTp;
    for (std::size_t k = 0; k < nv; ++k) {
      x[k] += alpha * p[k];
      r[k] -= alpha * Tp[k];
    }
    res.residual = std::sqrt(rdot(r, r));
    res.iterations = it;
    precond(r, zv);
    const double rz_new = rdot(r, zv);
    const double beta = rz_new / rz;
    rz = rz_new;
    for (std::size_t k = 0; k < nv; ++k) p[k] = zv[k] + beta * p[k];
  }
  res.converged = res.residual <= settings.convergence;
  res.z_norm = std::sqrt(rdot(x, x));

  // ---- relaxed density: gamma^z_ai = 1/2 conj(z_ai), gamma^z_ia = 1/2 z_ai (and the same for the core-active pairs) ----
  for (std::size_t a = 0; a < v; ++a)
    for (std::size_t i = 0; i < no; ++i) {
      const cplx z = x[a * no + i];
      res.gamma(virl[a], occl[i]) += 0.5 * std::conj(z);
      res.gamma(occl[i], virl[a]) += 0.5 * z;
    }
  for (std::size_t c = 0; c < nc; ++c)
    for (std::size_t i = 0; i < na; ++i) {
      const cplx z = z_c[c * na + i];
      res.gamma(corel[c], actl[i]) += 0.5 * std::conj(z);
      res.gamma(actl[i], corel[c]) += 0.5 * z;
    }
  res.done = true;
  return res;
}

}  // namespace rerdmft

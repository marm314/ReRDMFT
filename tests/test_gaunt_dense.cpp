// Validates the dense Gaunt two-electron integrals (C4_DHF/RkbGaunt.h's rkbGauntTwoElectronIntegrals) against an independent
// brute-force evaluation of the closed form  <u1 u2|u3 u4>_G = -(2 d_{s1 s4} d_{s2 s3} - d_{s1 s3} d_{s2 s4}) T(x1 x3 | x2 x4)  in the
// UKB spinor basis, embedded into the RKB basis with the same v_total as the integral-direct/RI sources; plus the structural
// properties a Gaunt tensor must have (exchange <AB|CD> = <BA|DC>, Hermiticity <AB|CD> = conj <CD|AB>, which the SymmetricEri store
// would otherwise hide, are checked on the brute-force values), and the LS tensor's own symmetries.
// Build/run: make test_gaunt_dense
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "ElectronRepulsion.h"
#include "Input.h"
#include "Integrals.h"
#include "LinearAlgebra.h"
#include "Matrix.h"
#include "MolecularBasis.h"
#include "RkbGaunt.h"
#include "RkbHamiltonian.h"
#include "RkbTransformation.h"
#include "SmallComponentBasis.h"
#include "SphericalTransform.h"

using namespace rerdmft;
using C = std::complex<double>;

namespace {
int g_failures = 0, g_checks = 0;
void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::printf("  FAIL: %s\n", what.c_str());
  }
}

struct Ctx {
  std::size_t nl = 0, ns = 0, n = 0;
  std::vector<BasisFunction> large, small;
  Matrix<C> v_total;
};

Ctx buildCtx(std::vector<BasisFunction> large_in) {
  Ctx ctx;
  normalizeCartesianBasis(large_in);
  ctx.large = large_in;
  SmallComponentBasis small_basis;
  small_basis.build(ctx.large);
  ctx.small = small_basis.functions();
  ctx.nl = ctx.large.size();
  ctx.ns = ctx.small.size();
  const Matrix<C> rkb_coeff_cart = rkbCoefficients(ctx.large, small_basis.termIndex());
  const SphericalTransformResult sph = buildSphericalTransform(ctx.large);
  const Matrix<double>& t = sph.transform;
  const Matrix<C> v_sph = sphericalLargeEmbedding(t, 2 * ctx.ns);
  const Matrix<C> rkb_coeff_final = dagger(spinDuplicateComplex(t)) * rkb_coeff_cart;
  ctx.v_total = v_sph * rkbEmbeddingMatrix(rkb_coeff_final);
  ctx.n = ctx.v_total.cols();
  return ctx;
}

// <u1 u2|u3 u4>_G on UKB indices (rows of v_total): 0..nl-1 La, nl..2nl-1 Lb, 2nl.. Sa, 2nl+ns.. Sb.
struct UkbIdx {
  bool large;
  int spin;
  std::size_t x;
};
UkbIdx decode(const Ctx& c, std::size_t u) {
  if (u < c.nl) return {true, 0, u};
  if (u < 2 * c.nl) return {true, 1, u - c.nl};
  if (u < 2 * c.nl + c.ns) return {false, 0, u - 2 * c.nl};
  return {false, 1, u - 2 * c.nl - c.ns};
}

// <u1 u2|u3 u4>_G directly in the UKB basis (formula (G1)), no embedding.
C ukbGauntElement(const Ctx& c, const Matrix<double>& t_ls, std::size_t u1, std::size_t u2, std::size_t u3, std::size_t u4) {
  const UkbIdx i1 = decode(c, u1), i2 = decode(c, u2), i3 = decode(c, u3), i4 = decode(c, u4);
  if (i1.large == i3.large || i2.large == i4.large) return C{};
  const double spin = 2.0 * (i1.spin == i4.spin && i2.spin == i3.spin ? 1.0 : 0.0) - (i1.spin == i3.spin && i2.spin == i4.spin ? 1.0 : 0.0);
  if (spin == 0.0) return C{};
  const std::size_t mu1 = i1.large ? i1.x : i3.x, a1 = i1.large ? i3.x : i1.x;
  const std::size_t mu2 = i2.large ? i2.x : i4.x, a2 = i2.large ? i4.x : i2.x;
  return C(-spin * t_ls(mu1 * c.ns + a1, mu2 * c.ns + a2), 0.0);
}

C bruteGaunt(const Ctx& c, const Matrix<double>& t_ls, std::size_t A, std::size_t B, std::size_t Cc, std::size_t D) {
  const std::size_t nu = c.v_total.rows();
  C total{};
  for (std::size_t u1 = 0; u1 < nu; ++u1) {
    const C v1 = std::conj(c.v_total(u1, A));
    if (v1 == C{}) continue;
    const UkbIdx i1 = decode(c, u1);
    for (std::size_t u3 = 0; u3 < nu; ++u3) {
      const C v3 = c.v_total(u3, Cc);
      if (v3 == C{}) continue;
      const UkbIdx i3 = decode(c, u3);
      if (i1.large == i3.large) continue;
      const std::size_t mu1 = i1.large ? i1.x : i3.x, a1 = i1.large ? i3.x : i1.x;
      for (std::size_t u2 = 0; u2 < nu; ++u2) {
        const C v2 = std::conj(c.v_total(u2, B));
        if (v2 == C{}) continue;
        const UkbIdx i2 = decode(c, u2);
        for (std::size_t u4 = 0; u4 < nu; ++u4) {
          const C v4 = c.v_total(u4, D);
          if (v4 == C{}) continue;
          const UkbIdx i4 = decode(c, u4);
          if (i2.large == i4.large) continue;
          const double spin = 2.0 * (i1.spin == i4.spin && i2.spin == i3.spin ? 1.0 : 0.0) -
                              (i1.spin == i3.spin && i2.spin == i4.spin ? 1.0 : 0.0);
          if (spin == 0.0) continue;
          const std::size_t mu2 = i2.large ? i2.x : i4.x, a2 = i2.large ? i4.x : i2.x;
          total -= v1 * v2 * v3 * v4 * spin * t_ls(mu1 * c.ns + a1, mu2 * c.ns + a2);
        }
      }
    }
  }
  return total;
}

void runSystem(const std::string& name, std::vector<BasisFunction> large) {
  const Ctx ctx = buildCtx(std::move(large));
  std::printf("[%s] nl_cart=%zu ns=%zu n_rkb=%zu\n", name.c_str(), ctx.nl, ctx.ns, ctx.n);
  const Matrix<double> t_ls = twoElectronIntegralsLargeSmall(ctx.large, ctx.small);
  // T's own symmetries / a spot value against libcint.
  double asym = 0.0, worst_spot = 0.0;
  for (std::size_t p = 0; p < t_ls.rows(); ++p)
    for (std::size_t q = 0; q < t_ls.cols(); ++q) asym = std::max(asym, std::abs(t_ls(p, q) - t_ls(q, p)));
  check(asym == 0.0, name + ": T(P,Q) = T(Q,P)");
  for (std::size_t trial = 0; trial < 12; ++trial) {
    const std::size_t p = (trial * 7 + 1) % t_ls.rows(), q = (trial * 13 + 5) % t_ls.cols();
    const double ref = twoElectronQuadruplet(ctx.large[p / ctx.ns], ctx.small[p % ctx.ns], ctx.large[q / ctx.ns], ctx.small[q % ctx.ns]);
    worst_spot = std::max(worst_spot, std::abs(ref - t_ls(p, q)));
  }
  check(worst_spot < 1e-13, name + ": T matches libcint quadruplets");

  const SymmetricEri<C> g = rkbGauntTwoElectronIntegrals(t_ls, ctx.v_total, ctx.nl, ctx.ns);
  std::mt19937 rng(12345);
  std::uniform_int_distribution<std::size_t> pick(0, ctx.n - 1);
  double worst = 0.0, worst_exchange = 0.0, worst_herm = 0.0, scale = 0.0;
  for (int trial = 0; trial < 60; ++trial) {
    const std::size_t a = pick(rng), b = pick(rng), c = pick(rng), d = pick(rng);
    const C ref = bruteGaunt(ctx, t_ls, a, b, c, d);
    worst = std::max(worst, std::abs(ref - g(a, b, c, d)));
    scale = std::max(scale, std::abs(ref));
    worst_exchange = std::max(worst_exchange, std::abs(ref - bruteGaunt(ctx, t_ls, b, a, d, c)));
    worst_herm = std::max(worst_herm, std::abs(ref - std::conj(bruteGaunt(ctx, t_ls, c, d, a, b))));
  }
  std::printf("  max|brute|=%.3e  max|brute-dense|=%.3e  exchange=%.3e  hermitian=%.3e\n", scale, worst, worst_exchange, worst_herm);
  check(scale > 1e-8, name + ": the sampled Gaunt integrals are not trivially zero");
  check(worst < 1e-10 * std::max(1.0, scale), name + ": dense RKB Gaunt tensor matches the brute-force UKB formula");
  check(worst_exchange < 1e-10 * std::max(1.0, scale), name + ": <AB|CD>_G = <BA|DC>_G (brute force)");
  check(worst_herm < 1e-10 * std::max(1.0, scale), name + ": <AB|CD>_G = conj <CD|AB>_G (brute force)");

  // ---- Factorized representations (Cholesky / RI share these): T = X^T X, W channels, Fock matrices.
  const GauntFactors gf = buildGauntFactors(ctx.large, ctx.small, ctx.v_total, 1e-12);
  double tdev = 0.0;
  for (std::size_t p = 0; p < t_ls.rows(); ++p)
    for (std::size_t q = 0; q < t_ls.cols(); ++q) {
      double s = 0.0;
      for (std::size_t l = 0; l < gf.x_fac.rows(); ++l) s += gf.x_fac(l, p) * gf.x_fac(l, q);
      tdev = std::max(tdev, std::abs(s - t_ls(p, q)));
    }
  std::printf("  Cholesky of T: %zu factors for %zu pairs, max|T - X^T X| = %.3e\n", gf.x_fac.rows(), t_ls.rows(), tdev);
  check(tdev < 1e-10, name + ": pivoted Cholesky factors reproduce T");
  // -sum_{k,L} W^k_L(A,C) W^k_L(B,D) == dense <AB|CD>_G, with W built in the RKB basis (c_ukb = v_total).
  const Matrix<C> w = rkbGauntPairVectors(gf.x_fac, ctx.v_total, ctx.nl, ctx.ns, 0, gf.x_fac.rows());
  double wdev = 0.0, whermitian = 0.0;
  for (int trial = 0; trial < 60; ++trial) {
    const std::size_t a = pick(rng), b = pick(rng), c = pick(rng), d = pick(rng);
    C s{};
    for (std::size_t r = 0; r < w.rows(); ++r) s -= w(r, a * ctx.n + c) * w(r, b * ctx.n + d);
    wdev = std::max(wdev, std::abs(s - g(a, b, c, d)));
    for (std::size_t r = 0; r < w.rows(); r += 7) whermitian = std::max(whermitian, std::abs(w(r, a * ctx.n + c) - std::conj(w(r, c * ctx.n + a))));
  }
  check(wdev < 1e-9, name + ": -sum W W from the factors reproduces the dense tensor");
  check(whermitian < 1e-12, name + ": the Gaunt channels W are Hermitian");
  // A random Hermitian density: factor-based, direct and dense Fock matrices agree.
  Matrix<C> pr(ctx.n, ctx.n, C{});
  std::uniform_real_distribution<double> uni(-1.0, 1.0);
  for (std::size_t i = 0; i < ctx.n; ++i)
    for (std::size_t j = 0; j <= i; ++j) {
      const C v = i == j ? C(uni(rng), 0.0) : C(uni(rng), uni(rng));
      pr(i, j) = v;
      pr(j, i) = std::conj(v);
    }
  const Matrix<C> f_dense = rkbGauntFockMatrix(g, pr);
  const Matrix<C> f_fac = rkbGauntFockFromFactors(gf.x_fac, ctx.v_total, ctx.nl, ctx.ns, pr);
  const Matrix<C> f_dir = rkbGauntFockDirect(ctx.large, ctx.small, ctx.v_total, pr);
  double dev_fac = 0.0, dev_dir = 0.0, fscale = 0.0;
  for (std::size_t i = 0; i < ctx.n; ++i)
    for (std::size_t j = 0; j < ctx.n; ++j) {
      dev_fac = std::max(dev_fac, std::abs(f_dense(i, j) - f_fac(i, j)));
      dev_dir = std::max(dev_dir, std::abs(f_dense(i, j) - f_dir(i, j)));
      fscale = std::max(fscale, std::abs(f_dense(i, j)));
    }
  std::printf("  Fock (random Hermitian P): max|F|=%.3e  factors-dense=%.3e  direct-dense=%.3e\n", fscale, dev_fac, dev_dir);
  check(fscale > 1e-6, name + ": the Gaunt Fock of a random density is not trivially zero");
  check(dev_fac < 1e-9 * std::max(1.0, fscale), name + ": Fock from the Cholesky factors matches dense");
  check(dev_dir < 1e-9 * std::max(1.0, fscale), name + ": integral-direct Fock matches dense");

  // ---- Integral-direct GenFock primitives for NON-Hermitian densities (UKB basis): J, K2 (exchange form), K1 (pair-transfer).
  const std::size_t nu = 2 * ctx.nl + 2 * ctx.ns;
  std::vector<Matrix<C>> dens(2, Matrix<C>(nu, nu, C{}));
  for (auto& d : dens)
    for (std::size_t i = 0; i < nu; ++i)
      for (std::size_t j = 0; j < nu; ++j) d(i, j) = C(uni(rng), uni(rng));
  std::vector<Matrix<C>> jj(2, Matrix<C>(nu, nu, C{})), kk2 = jj, kk1 = jj;
  ukbGauntGenFockAdd(ctx.large, ctx.small, dens, jj, kk2, kk1);
  // Reference from the brute-force UKB formula (G1): W(u1,u2,u3,u4) = bruteUkb(...).
  const auto wuk = [&](std::size_t u1, std::size_t u2, std::size_t u3, std::size_t u4) { return ukbGauntElement(ctx, t_ls, u1, u2, u3, u4); };
  double dj = 0.0, dk2 = 0.0, dk1 = 0.0, sj = 0.0;
  for (int trial = 0; trial < 40; ++trial) {
    const std::size_t u1 = pick(rng) % nu, u3 = pick(rng) % nu;
    for (std::size_t kd = 0; kd < 2; ++kd) {
      C rj{}, rk2{}, rk1{};
      for (std::size_t u2 = 0; u2 < nu; ++u2)
        for (std::size_t u4 = 0; u4 < nu; ++u4) {
          rj += wuk(u1, u2, u3, u4) * dens[kd](u4, u2);
          rk2 += wuk(u1, u2, u4, u3) * dens[kd](u4, u2);
          rk1 += wuk(u1, u3, u2, u4) * dens[kd](u2, u4);  // K1(u1,u3) = sum_{u2,u4} W(u1,u3,u2,u4) D(u2,u4)
        }
      dj = std::max(dj, std::abs(rj - jj[kd](u1, u3)));
      dk2 = std::max(dk2, std::abs(rk2 - kk2[kd](u1, u3)));
      dk1 = std::max(dk1, std::abs(rk1 - kk1[kd](u1, u3)));
      sj = std::max(sj, std::abs(rj));
    }
  }
  std::printf("  GenFock primitives (non-Hermitian D): |J|~%.2e  J=%.2e K2=%.2e K1=%.2e\n", sj, dj, dk2, dk1);
  check(sj > 1e-8, name + ": the GenFock J contraction is not trivially zero");
  check(dj < 1e-10 * std::max(1.0, sj), name + ": direct GenFock J matches the brute-force UKB formula");
  check(dk2 < 1e-10 * std::max(1.0, sj), name + ": direct GenFock K2 (exchange form) matches the brute-force UKB formula");
  check(dk1 < 1e-10 * std::max(1.0, sj), name + ": direct GenFock K1 (pair-transfer) matches the brute-force UKB formula");
}

std::vector<BasisFunction> uniformShellSystem(int l) {
  std::vector<BasisFunction> basis;
  auto addShell = [&](const std::string& elem, int shell_l, double x, double y, double z, double exponent) {
    for (const CartesianExponents& c : cartesianComponents(shell_l)) {
      BasisFunction fn;
      fn.element = elem;
      fn.x = x;
      fn.y = y;
      fn.z = z;
      fn.l = shell_l;
      fn.cartesian = c;
      fn.exponents = {exponent};
      fn.coefficients = {1.0};
      basis.push_back(fn);
    }
  };
  addShell("C", l, 0.0, 0.0, 0.0, 1.0);
  addShell("H", 0, 0.0, 0.0, 1.4, 0.8);
  return basis;
}
}  // namespace

int main() {
  runSystem("pure-s (2-center)", uniformShellSystem(0));
  runSystem("pure-p (2-center)", uniformShellSystem(1));
  runSystem("pure-d (2-center)", uniformShellSystem(2));  // Cartesian-to-spherical reduction (6 -> 5) inside v_total
  std::printf("\n%d / %d checks passed\n", g_checks - g_failures, g_checks);
  return g_failures == 0 ? 0 : 1;
}

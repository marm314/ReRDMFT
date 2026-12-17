#include "ElectronRepulsion.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

// libcint is a C library and its headers do not guard themselves with
// `extern "C"`, so that is done here to get correct (unmangled) linkage.
extern "C" {
#include <cint.h>
}

namespace rerdmft {

// (pq|rs) for one specific quadruplet of individually-normalized cartesian
// AOs, each placed at its own real atomic center. Built as a minimal,
// independent 4-shell/4-atom libcint system per quadruplet (rather than a
// shared multi-shell system), for the same reason as Integrals.cpp's
// overlapPair: each cartesian AO carries its own individually rescaled
// contraction coefficients once normalizeCartesianBasis has run, so
// distinct cartesian components of one physical shell (e.g. d_xx vs d_xy)
// no longer share a single coefficient set that libcint's shell model
// requires.
double twoElectronQuadruplet(const BasisFunction& p, const BasisFunction& q,
                              const BasisFunction& r, const BasisFunction& s) {
  const int p_index = cartesianComponentIndex(p.l, p.cartesian);
  const int q_index = cartesianComponentIndex(q.l, q.cartesian);
  const int r_index = cartesianComponentIndex(r.l, r.cartesian);
  const int s_index = cartesianComponentIndex(s.l, s.cartesian);

  const BasisFunction* fns[4] = {&p, &q, &r, &s};

  FINT atm[4 * ATM_SLOTS] = {0};
  FINT bas[4 * BAS_SLOTS] = {0};
  FINT n_prim[4];
  for (int i = 0; i < 4; ++i) {
    n_prim[i] = static_cast<FINT>(fns[i]->exponents.size());
    atm[i * ATM_SLOTS + CHARGE_OF] = 0;
    atm[i * ATM_SLOTS + PTR_COORD] = PTR_ENV_START + 3 * i;
    bas[i * BAS_SLOTS + ATOM_OF] = i;
    bas[i * BAS_SLOTS + ANG_OF] = fns[i]->l;
    bas[i * BAS_SLOTS + NPRIM_OF] = n_prim[i];
    bas[i * BAS_SLOTS + NCTR_OF] = 1;
  }

  FINT env_offset = PTR_ENV_START + 3 * 4;
  for (int i = 0; i < 4; ++i) {
    bas[i * BAS_SLOTS + PTR_EXP] = env_offset;
    env_offset += n_prim[i];
    bas[i * BAS_SLOTS + PTR_COEFF] = env_offset;
    env_offset += n_prim[i];
  }

  std::vector<double> env(static_cast<std::size_t>(env_offset), 0.0);
  for (int i = 0; i < 4; ++i) {
    const std::size_t coord = static_cast<std::size_t>(atm[i * ATM_SLOTS + PTR_COORD]);
    env[coord + 0] = fns[i]->x;
    env[coord + 1] = fns[i]->y;
    env[coord + 2] = fns[i]->z;
    for (FINT k = 0; k < n_prim[i]; ++k) {
      env[static_cast<std::size_t>(bas[i * BAS_SLOTS + PTR_EXP] + k)] =
          fns[i]->exponents[static_cast<std::size_t>(k)];
      env[static_cast<std::size_t>(bas[i * BAS_SLOTS + PTR_COEFF] + k)] =
          fns[i]->coefficients[static_cast<std::size_t>(k)];
    }
  }

  FINT shls[4] = {0, 1, 2, 3};
  const FINT ni = CINTcgto_cart(0, bas);
  const FINT nj = CINTcgto_cart(1, bas);
  const FINT nk = CINTcgto_cart(2, bas);
  const FINT nl = CINTcgto_cart(3, bas);
  std::vector<double> buf(static_cast<std::size_t>(ni) * static_cast<std::size_t>(nj) *
                           static_cast<std::size_t>(nk) * static_cast<std::size_t>(nl));
  cint2e_cart(buf.data(), shls, atm, 4, bas, 4, env.data(), nullptr);

  // libcint's 2e integrals are returned as a (ni,nj,nk,nl) block in Fortran
  // order (the first index varies fastest), the same convention as every
  // other libcint buffer this project reads (see Integrals.cpp,
  // NablaIntegrals.cpp).
  const std::size_t entry =
      static_cast<std::size_t>(p_index) +
      static_cast<std::size_t>(ni) *
          (static_cast<std::size_t>(q_index) +
           static_cast<std::size_t>(nj) *
               (static_cast<std::size_t>(r_index) + static_cast<std::size_t>(nk) * static_cast<std::size_t>(s_index)));
  return buf[entry];
}

ShellQuartetBlock twoElectronShellQuartet(const std::vector<BasisFunction>& basis, const ShellInfo& shell_p,
                                           const ShellInfo& shell_q, const ShellInfo& shell_r,
                                           const ShellInfo& shell_s) {
  const ShellInfo* shells[4] = {&shell_p, &shell_q, &shell_r, &shell_s};
  // Shell-level libcint setup, using each shell's FIRST member as the representative -- any member
  // would give the identical atm/bas/env (none of it ever reads .cartesian), since all share the
  // same center/l/exponents, differing only in the per-component coefficient rescaling this
  // function corrects for afterward.
  const BasisFunction* reps[4];
  for (int i = 0; i < 4; ++i) reps[i] = &basis[shells[i]->first];

  FINT atm[4 * ATM_SLOTS] = {0};
  FINT bas[4 * BAS_SLOTS] = {0};
  FINT n_prim[4];
  for (int i = 0; i < 4; ++i) {
    n_prim[i] = static_cast<FINT>(reps[i]->exponents.size());
    atm[i * ATM_SLOTS + CHARGE_OF] = 0;
    atm[i * ATM_SLOTS + PTR_COORD] = PTR_ENV_START + 3 * i;
    bas[i * BAS_SLOTS + ATOM_OF] = i;
    bas[i * BAS_SLOTS + ANG_OF] = reps[i]->l;
    bas[i * BAS_SLOTS + NPRIM_OF] = n_prim[i];
    bas[i * BAS_SLOTS + NCTR_OF] = 1;
  }

  FINT env_offset = PTR_ENV_START + 3 * 4;
  for (int i = 0; i < 4; ++i) {
    bas[i * BAS_SLOTS + PTR_EXP] = env_offset;
    env_offset += n_prim[i];
    bas[i * BAS_SLOTS + PTR_COEFF] = env_offset;
    env_offset += n_prim[i];
  }

  std::vector<double> env(static_cast<std::size_t>(env_offset), 0.0);
  for (int i = 0; i < 4; ++i) {
    const std::size_t coord = static_cast<std::size_t>(atm[i * ATM_SLOTS + PTR_COORD]);
    env[coord + 0] = reps[i]->x;
    env[coord + 1] = reps[i]->y;
    env[coord + 2] = reps[i]->z;
    for (FINT k = 0; k < n_prim[i]; ++k) {
      env[static_cast<std::size_t>(bas[i * BAS_SLOTS + PTR_EXP] + k)] =
          reps[i]->exponents[static_cast<std::size_t>(k)];
      env[static_cast<std::size_t>(bas[i * BAS_SLOTS + PTR_COEFF] + k)] =
          reps[i]->coefficients[static_cast<std::size_t>(k)];
    }
  }

  FINT shls[4] = {0, 1, 2, 3};
  ShellQuartetBlock out;
  out.ni = CINTcgto_cart(0, bas);
  out.nj = CINTcgto_cart(1, bas);
  out.nk = CINTcgto_cart(2, bas);
  out.nl = CINTcgto_cart(3, bas);
  out.data.assign(static_cast<std::size_t>(out.ni) * static_cast<std::size_t>(out.nj) *
                       static_cast<std::size_t>(out.nk) * static_cast<std::size_t>(out.nl),
                   0.0);
  cint2e_cart(out.data.data(), shls, atm, 4, bas, 4, env.data(), nullptr);

  // Per-component relative scale (relative to each shell's own representative, index 0 within the
  // shell): coefficients[0]/representative.coefficients[0], the same ratio for every primitive
  // since normalizeCartesianBasis's rescaling is a single uniform scalar per component.
  auto relativeScales = [&](const ShellInfo& shell) {
    std::vector<double> scale(shell.count, 1.0);
    const double ref = basis[shell.first].coefficients[0];
    for (std::size_t k = 0; k < shell.count; ++k) {
      scale[k] = basis[shell.first + k].coefficients[0] / ref;
    }
    return scale;
  };
  const std::vector<double> scale_p = relativeScales(shell_p);
  const std::vector<double> scale_q = relativeScales(shell_q);
  const std::vector<double> scale_r = relativeScales(shell_r);
  const std::vector<double> scale_s = relativeScales(shell_s);

  for (int l = 0; l < out.nl; ++l) {
    for (int k = 0; k < out.nk; ++k) {
      const double sk_sl = scale_r[static_cast<std::size_t>(k)] * scale_s[static_cast<std::size_t>(l)];
      for (int j = 0; j < out.nj; ++j) {
        const double sj_sk_sl = scale_q[static_cast<std::size_t>(j)] * sk_sl;
        for (int i = 0; i < out.ni; ++i) {
          const std::size_t idx = static_cast<std::size_t>(i) +
                                   static_cast<std::size_t>(out.ni) *
                                       (static_cast<std::size_t>(j) +
                                        static_cast<std::size_t>(out.nj) *
                                            (static_cast<std::size_t>(k) +
                                             static_cast<std::size_t>(out.nk) * static_cast<std::size_t>(l)));
          out.data[idx] *= scale_p[static_cast<std::size_t>(i)] * sj_sk_sl;
        }
      }
    }
  }
  return out;
}

// sqrt((pq|pq)) for every unordered pair {p,q} of `basis`, in PackedTwoElectronTensor's own
// triangular index (hi*(hi+1)/2 + lo) -- the per-pair "diagonal" the Schwarz prescreen bounds
// |(pq|rs)| <= sqrt_diag[pq] * sqrt_diag[rs] against. O(n^2) quadruplets, cheap relative to the
// O(n^4) loop it gates. Clamped at 0 before the sqrt: (pq|pq) is exactly the Coulomb
// self-repulsion of the real charge distribution p*q and is mathematically >= 0, but a
// near-degenerate/near-zero-overlap pair can round to a tiny negative double.
std::vector<double> sqrtPairDiagonal(const std::vector<BasisFunction>& basis) {
  const std::size_t n = basis.size();
  std::vector<double> sqrt_diag(n * (n + 1) / 2, 0.0);
#pragma omp parallel for schedule(dynamic)
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = p; q < n; ++q) {
      const double value = twoElectronQuadruplet(basis[p], basis[q], basis[p], basis[q]);
      sqrt_diag[q * (q + 1) / 2 + p] = std::sqrt(std::max(0.0, value));
    }
  }
  return sqrt_diag;
}

Tensor4<double> twoElectronIntegrals(const std::vector<BasisFunction>& basis, double screening_threshold) {
  const std::size_t n = basis.size();
  Tensor4<double> result(n, n, n, n);
  const std::vector<double> sqrt_diag = screening_threshold > 0.0 ? sqrtPairDiagonal(basis) : std::vector<double>();

  // Each (p,q) with p<=q owns a disjoint set of 8 output positions (the
  // canonical-representative selection below never revisits a symmetry
  // class), and twoElectronQuadruplet builds an entirely local libcint
  // system per call (no shared, mutably-touched state, and `opt` is
  // nullptr) -- so different threads handling different p's never race,
  // either on reads or on Tensor4 writes. schedule(dynamic) balances the
  // shrinking q-range (and, within it, the libcint cost, which grows with
  // angular momentum) across threads.
#pragma omp parallel for schedule(dynamic)
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = p; q < n; ++q) {
      const double sqrt_diag_pq = screening_threshold > 0.0 ? sqrt_diag[q * (q + 1) / 2 + p] : 0.0;
      for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t s = r; s < n; ++s) {
          const std::size_t pq = p * n + q;
          const std::size_t rs = r * n + s;
          if (rs < pq) continue;  // (pq|rs) == (rs|pq); do the (pq)<=(rs) half.
          if (screening_threshold > 0.0 && sqrt_diag_pq * sqrt_diag[s * (s + 1) / 2 + r] < screening_threshold) {
            continue;  // |(pq|rs)| <= sqrt_diag_pq * sqrt_diag_rs < threshold: leave it at 0.
          }

          const double value = eriSign() * twoElectronQuadruplet(basis[p], basis[q], basis[r], basis[s]);

          result(p, q, r, s) = value;
          result(q, p, r, s) = value;
          result(p, q, s, r) = value;
          result(q, p, s, r) = value;
          result(r, s, p, q) = value;
          result(s, r, p, q) = value;
          result(r, s, q, p) = value;
          result(s, r, q, p) = value;
        }
      }
    }
  }
  return result;
}

PackedTwoElectronTensor twoElectronIntegralsPacked(const std::vector<BasisFunction>& basis,
                                                    double screening_threshold) {
  const std::size_t n = basis.size();
  PackedTwoElectronTensor result(n);
  const std::vector<double> sqrt_diag = screening_threshold > 0.0 ? sqrtPairDiagonal(basis) : std::vector<double>();

  // Same reasoning as twoElectronIntegrals: each canonical (p,q,r,s) with
  // p<=q, r<=s, (pq)<=(rs) maps to exactly one triangular slot (no two
  // canonical representatives ever collide), so parallelizing over (p,q)
  // is safe -- and here there is no redundant write-out to 8 positions at
  // all, since PackedTwoElectronTensor::set already resolves any of the
  // 8 equivalent argument orders to that same slot.
#pragma omp parallel for schedule(dynamic)
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = p; q < n; ++q) {
      const double sqrt_diag_pq = screening_threshold > 0.0 ? sqrt_diag[q * (q + 1) / 2 + p] : 0.0;
      for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t s = r; s < n; ++s) {
          const std::size_t pq = p * n + q;
          const std::size_t rs = r * n + s;
          if (rs < pq) continue;  // (pq|rs) == (rs|pq); do the (pq)<=(rs) half.
          if (screening_threshold > 0.0 &&
              sqrt_diag_pq * sqrt_diag[s * (s + 1) / 2 + r] < screening_threshold) {
            continue;  // |(pq|rs)| <= sqrt_diag_pq * sqrt_diag_rs < threshold: leave it at 0.
          }

          const double value = eriSign() * twoElectronQuadruplet(basis[p], basis[q], basis[r], basis[s]);
          result.set(p, q, r, s, value);
        }
      }
    }
  }
  return result;
}

Tensor4<double> twoElectronIntegralsCross(const std::vector<BasisFunction>& basis_pq,
                                           const std::vector<BasisFunction>& basis_rs,
                                           double screening_threshold) {
  const std::size_t n_pq = basis_pq.size();
  const std::size_t n_rs = basis_rs.size();
  Tensor4<double> result(n_pq, n_pq, n_rs, n_rs);
  const std::vector<double> sqrt_diag_pq =
      screening_threshold > 0.0 ? sqrtPairDiagonal(basis_pq) : std::vector<double>();
  const std::vector<double> sqrt_diag_rs =
      screening_threshold > 0.0 ? sqrtPairDiagonal(basis_rs) : std::vector<double>();

  // Same reasoning as twoElectronIntegrals: each (p,q) with p<=q owns a
  // disjoint set of output positions, so parallelizing over it is safe.
#pragma omp parallel for schedule(dynamic)
  for (std::size_t p = 0; p < n_pq; ++p) {
    for (std::size_t q = p; q < n_pq; ++q) {
      const double sqrt_diag_pq_val = screening_threshold > 0.0 ? sqrt_diag_pq[q * (q + 1) / 2 + p] : 0.0;
      for (std::size_t r = 0; r < n_rs; ++r) {
        for (std::size_t s = r; s < n_rs; ++s) {
          if (screening_threshold > 0.0 &&
              sqrt_diag_pq_val * sqrt_diag_rs[s * (s + 1) / 2 + r] < screening_threshold) {
            continue;  // |(pq|rs)| <= sqrt_diag_pq * sqrt_diag_rs < threshold: leave it at 0.
          }
          const double value =
              eriSign() * twoElectronQuadruplet(basis_pq[p], basis_pq[q], basis_rs[r], basis_rs[s]);

          result(p, q, r, s) = value;
          result(q, p, r, s) = value;
          result(p, q, s, r) = value;
          result(q, p, s, r) = value;
        }
      }
    }
  }
  return result;
}

CrossPackedTwoElectronTensor twoElectronIntegralsCrossPacked(const std::vector<BasisFunction>& basis_pq,
                                                              const std::vector<BasisFunction>& basis_rs,
                                                              double screening_threshold) {
  const std::size_t n_pq = basis_pq.size();
  const std::size_t n_rs = basis_rs.size();
  CrossPackedTwoElectronTensor result(n_pq, n_rs);
  const std::vector<double> sqrt_diag_pq =
      screening_threshold > 0.0 ? sqrtPairDiagonal(basis_pq) : std::vector<double>();
  const std::vector<double> sqrt_diag_rs =
      screening_threshold > 0.0 ? sqrtPairDiagonal(basis_rs) : std::vector<double>();

  // Same reasoning as twoElectronIntegralsCross: each canonical (p,q,r,s) with p<=q, r<=s maps to
  // exactly one slot (no two canonical representatives ever collide), so parallelizing over (p,q)
  // is safe -- and here there is no redundant write-out to 4 positions, since
  // CrossPackedTwoElectronTensor::set already resolves either argument order to the same slot.
#pragma omp parallel for schedule(dynamic)
  for (std::size_t p = 0; p < n_pq; ++p) {
    for (std::size_t q = p; q < n_pq; ++q) {
      const double sqrt_diag_pq_val = screening_threshold > 0.0 ? sqrt_diag_pq[q * (q + 1) / 2 + p] : 0.0;
      for (std::size_t r = 0; r < n_rs; ++r) {
        for (std::size_t s = r; s < n_rs; ++s) {
          if (screening_threshold > 0.0 &&
              sqrt_diag_pq_val * sqrt_diag_rs[s * (s + 1) / 2 + r] < screening_threshold) {
            continue;  // |(pq|rs)| <= sqrt_diag_pq * sqrt_diag_rs < threshold: leave it at 0.
          }
          const double value =
              eriSign() * twoElectronQuadruplet(basis_pq[p], basis_pq[q], basis_rs[r], basis_rs[s]);
          result.set(p, q, r, s, value);
        }
      }
    }
  }
  return result;
}

Matrix<double> twoElectronIntegralsLargeSmall(const std::vector<BasisFunction>& large_basis,
                                               const std::vector<BasisFunction>& small_basis) {
  const std::size_t nl = large_basis.size();
  const std::size_t ns = small_basis.size();
  const std::size_t npair = nl * ns;
  Matrix<double> t(npair, npair);
  // Row P = (mu,a) owns T(P, Q) and T(Q, P) for every Q >= P: disjoint writes per thread (the same argument as
  // twoElectronIntegrals), and twoElectronQuadruplet holds no shared state.
#pragma omp parallel for schedule(dynamic)
  for (std::size_t p = 0; p < npair; ++p) {
    const BasisFunction& mu = large_basis[p / ns];
    const BasisFunction& a = small_basis[p % ns];
    for (std::size_t q = p; q < npair; ++q) {
      const double value = twoElectronQuadruplet(mu, a, large_basis[q / ns], small_basis[q % ns]);
      t(p, q) = value;
      t(q, p) = value;
    }
  }
  return t;
}

}  // namespace rerdmft

#ifndef RERDMFT_OCC_OPT_PNOF_GAUNT_TEX_CHECK_H
#define RERDMFT_OCC_OPT_PNOF_GAUNT_TEX_CHECK_H

// Diagnostic (RERDMFT_GAUNT_TEX_CHECK, dense C4_SPINOR + GAUNT): compares the Gaunt part of the PNOF energy as the CODE evaluates
// it -- the literal geminal-pair integrals of PNOFs.cpp (pnofPairIntegrals, no time-reversal relation assumed) -- with doc/rel_pnofs.tex
// (Eq. 64 reduced to the explicit energy, Sec. "The Gaunt (J^G) block"):
//   E = sum_a n_a (2h_aa + J_aa + J^G_aa + L^G_aa)
//       + sum_{a!=b} (n_a n_b - Delta_ab) [2 J_ab - (K_ab - K^G_ab) - (L_ab - L^G_ab)]
//       + sum_{a!=b} Pi_ab [K_ab + K^G_ab + L_ab + L^G_ab],
// J^G_ij = <ij|alpha.alpha|ij>, K^G_ij = <ij|alpha.alpha|ji>, L^G_ij = <ibar j|alpha.alpha|j ibar>. The project's Gaunt integral is
// <AB|CD>_G = -<AB|alpha.alpha|CD>, so  J^G_ij = -G(i,j,i,j), K^G_ij = -G(i,j,j,i), L^G_ij = -G(ibar,j,j,ibar).
// With (n_a n_b - Delta_ab) = two_rdm_x(a,b) and Pi_ab = two_rdm_l1(a,b) = two_rdm_l2(a,b) (their definitions in PNOFs.h), the tex Gaunt
// part of E is  sum_a n_a (J^G_aa + L^G_aa) + sum_{a!=b} (x_ab + l1_ab)(K^G_ab + L^G_ab).  Evaluated at fixed (arbitrary, Kramers-paired)
// spinors and occupations, so it tests the EQUATIONS, not an optimization.

#include <algorithm>
#include <cmath>
#include <complex>
#include <ostream>
#include <string>
#include <vector>

#include "Matrix.h"
#include "PNOFs.h"
#include "pCCD.h"
#include "SymmetricEri.h"

namespace rerdmft {

// `full` = Coulomb + Gaunt MO integrals, `gaunt` = Gaunt only (same orbitals, same index space); `first` = index of the first spinor of
// the (adjacent) Kramers pairs (i, i+1) used as geminals: one frozen pair then two coupled subspaces (principal + one virtual each).
inline bool pnofGauntTexCheck(std::ostream& out, const SymmetricEri<std::complex<double>>& full,
                              const SymmetricEri<std::complex<double>>& gaunt, std::size_t first) {
  using C = std::complex<double>;
  const std::size_t n = full.dim();
  SymmetricEri<C> coulomb = full;
  coulomb.addScaled(gaunt, C(-1.0));
  const Matrix<C> h_zero(n, n, C{});

  std::vector<PnofGeminal> gem;
  const auto pair_i = [&](std::size_t k) { return first + 2 * k; };
  gem.push_back(PnofGeminal{pair_i(0), pair_i(0) + 1, 0, true, false});
  gem.push_back(PnofGeminal{pair_i(1), pair_i(1) + 1, 1, true});
  gem.push_back(PnofGeminal{pair_i(2), pair_i(2) + 1, 1, false});
  gem.push_back(PnofGeminal{pair_i(3), pair_i(3) + 1, 2, true});
  gem.push_back(PnofGeminal{pair_i(4), pair_i(4) + 1, 2, false});
  const double nv[5] = {1.0, 0.93, 0.07, 0.85, 0.15};
  std::vector<double> occ(n, 0.0);
  for (std::size_t a = 0; a < gem.size(); ++a) occ[gem[a].i] = occ[gem[a].ibar] = nv[a];

  const auto re = [](const C& z) { return z.real(); };
  bool all_ok = true;
  out << "  doc/rel_pnofs.tex Gaunt equations vs code (fixed spinors " << first << ".." << first + 9 << ", 1 frozen + 2 coupled subspaces)\n";
  const struct { PnofFunctional f; const char* name; } list[] = {{PnofFunctional::kPnof5, "PNOF5"}, {PnofFunctional::kPnof7, "PNOF7"},
                                                                   {PnofFunctional::kPnof7s, "PNOF7S"}, {PnofFunctional::kGnof, "GNOF"}};
  for (const auto& item : list) {
    const PnofTwoRdm rdm = buildPnofTwoRdm(item.f, gem, occ, true);
    const double e_full = pnofElectronicEnergy(item.f, h_zero, full, occ, gem, rdm, true);
    const double e_coul = pnofElectronicEnergy(item.f, h_zero, coulomb, occ, gem, rdm, true);
    const double e_g_code = e_full - e_coul;

    double e_g_tex = 0.0, max_struct = 0.0, max_imag = 0.0, e_g_diag = 0.0, e_g_off = 0.0;
    for (std::size_t a = 0; a < gem.size(); ++a) {
      const std::size_t i = gem[a].i, ib = gem[a].ibar;
      const C jg = -gaunt(i, i, i, i), lg = -gaunt(ib, i, i, ib);
      max_imag = std::max({max_imag, std::abs(jg.imag()), std::abs(lg.imag())});
      const double diag = occ[i] * (re(jg) + re(lg));
      e_g_tex += diag;
      e_g_diag += diag;
      for (std::size_t b = 0; b < gem.size(); ++b) {
        if (a == b) continue;
        const std::size_t j = gem[b].i;
        const C kg = -gaunt(i, j, j, i), lgab = -gaunt(ib, j, j, ib);
        max_imag = std::max({max_imag, std::abs(kg.imag()), std::abs(lgab.imag())});
        const double off = (rdm.two_rdm_x(a, b) + rdm.two_rdm_l1(a, b)) * (re(kg) + re(lgab));
        e_g_tex += off;
        e_g_off += off;
        max_struct = std::max({max_struct, std::abs(rdm.two_rdm_h(a, b) - 2.0 * rdm.two_rdm_x(a, b)),
                               std::abs(rdm.two_rdm_l1(a, b) - rdm.two_rdm_l2(a, b))});
      }
    }
    const double diff = e_g_code - e_g_tex;
    const bool ok = std::abs(diff) < 1e-10 && max_struct < 1e-12;
    all_ok = all_ok && ok;
    char buf[640];
    std::snprintf(buf, sizeof buf,
                  "    %-7s E_Gaunt(code) = %+.12e   E_Gaunt(tex) = %+.12e   diff = %+.2e   [tex diagonal %+.3e, off-diagonal %+.3e]  "
                  "structure |h-2x|,|l1-l2| = %.1e  max|Im| = %.1e  %s\n",
                  item.name, e_g_code, e_g_tex, diff, e_g_diag, e_g_off, max_struct, max_imag, ok ? "[PASS]" : "[FAIL]");
    out << buf;
  }
  return all_ok;
}


// doc/kr_pccd.tex, Eqs. (eps), (G), (W) -- valid for any time-reversal-even interaction (Coulomb, Gaunt, Breit), written LITERALLY:
//   eps_p = 2 h_pp + V_p,   V_p  = <p pb||p pb>,   G_pq = <p pb||q qb>,
//   W_pq  = sum_{P in {p,pb}} sum_{Q in {q,qb}} <PQ||PQ>,        <AB||CD> = <AB|CD> - <AB|DC>,
// compared with buildPccdCoefficients (which uses time-reversal-averaged forms) on the same integrals (Coulomb + Gaunt) and spinors.
inline bool pccdGauntTexCheck(std::ostream& out, const SymmetricEri<std::complex<double>>& full, std::size_t first, std::size_t n_pairs) {
  using C = std::complex<double>;
  const std::size_t n = full.dim();
  Matrix<C> h(n, n, C{});
  std::vector<std::size_t> reps(n_pairs), bar(n_pairs);
  for (std::size_t k = 0; k < n_pairs; ++k) {
    reps[k] = first + 2 * k;
    bar[k] = first + 2 * k + 1;
  }
  const PccdCoefficients c = buildPccdCoefficients<C>(h, full, reps, bar, 0, n_pairs / 2, n_pairs - n_pairs / 2);
  const auto asym = [&](std::size_t a, std::size_t b, std::size_t cc, std::size_t d) { return full(a, b, cc, d) - full(a, b, d, cc); };
  double d_eps = 0.0, d_g = 0.0, d_w = 0.0, scale_g = 0.0, scale_w = 0.0, im = 0.0;
  for (std::size_t p = 0; p < n_pairs; ++p) {
    const C v = asym(reps[p], bar[p], reps[p], bar[p]);
    im = std::max(im, std::abs(v.imag()));
    d_eps = std::max(d_eps, std::abs(c.eps[p] - v.real()));
    for (std::size_t q = 0; q < n_pairs; ++q) {
      if (q == p) continue;
      const C g = asym(reps[p], bar[p], reps[q], bar[q]);
      C w{};
      for (const std::size_t P : {reps[p], bar[p]})
        for (const std::size_t Q : {reps[q], bar[q]}) w += asym(P, Q, P, Q);
      im = std::max({im, std::abs(g.imag()), std::abs(w.imag())});
      d_g = std::max(d_g, std::abs(c.g(p, q) - g.real()));
      d_w = std::max(d_w, std::abs(c.w(p, q) - w.real()));
      scale_g = std::max(scale_g, std::abs(g.real()));
      scale_w = std::max(scale_w, std::abs(w.real()));
    }
  }
  // The code averages time-reversal-equivalent terms, the tex form is literal: they differ by the TR violation of the spinors (SCF
  // convergence), which max|Im| of the literal sums measures -- hence the tolerance 20*max|Im| (>= 1e-12).
  const double tol = std::max(1e-12, 20.0 * im);
  const bool ok = d_eps < tol && d_g < tol && d_w < tol;
  char buf[400];
  std::snprintf(buf, sizeof buf,
                "  doc/kr_pccd.tex eps/G/W vs code (%zu Kramers pairs from spinor %zu): max|d eps| = %.1e  max|d G| = %.1e (max|G| %.1e)  "
                "max|d W| = %.1e (max|W| %.1e)  max|Im| = %.1e  %s\n",
                n_pairs, first, d_eps, d_g, scale_g, d_w, scale_w, im, ok ? "[PASS]" : "[FAIL]");
  out << buf;
  return ok;
}

}  // namespace rerdmft

#endif

// Utils/SQP regression test: occupation-like problems min f(n), sum n = 1, lb <= n <= ub, with f containing the
// -K sqrt(n_i n_j) pair terms of the PNOF functionals. Their Hessian is indefinite/degenerate at tiny n (n ~ 1e-6, d2f ~ n^-3/2),
// which used to make solveBoxEqualityQp cycle (release/re-pin of a bound variable) and solveSqp accept rejected line-search trials.
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "LBFGS.h"
#include "Matrix.h"
#include "SQP.h"

using namespace rerdmft;

namespace {
int g_failures = 0, g_checks = 0;
void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::printf("  [FAIL] %s\n", what.c_str());
  } else {
    std::printf("  [PASS] %s\n", what.c_str());
  }
}

struct Problem {
  std::vector<double> e;
  Matrix<double> k;
  double value(const std::vector<double>& n) const {
    double f = 0.0;
    for (std::size_t i = 0; i < n.size(); ++i) {
      f += e[i] * n[i];
      for (std::size_t j = i + 1; j < n.size(); ++j) f -= 2.0 * k(i, j) * std::sqrt(n[i] * n[j]);
    }
    return f;
  }
  std::vector<double> gradient(const std::vector<double>& n) const {
    std::vector<double> g(n.size());
    for (std::size_t i = 0; i < n.size(); ++i) {
      g[i] = e[i];
      for (std::size_t j = 0; j < n.size(); ++j)
        if (j != i) g[i] -= k(i, j) * std::sqrt(n[j] / n[i]);
    }
    return g;
  }
  Matrix<double> hessian(const std::vector<double>& n) const {
    const std::size_t m = n.size();
    Matrix<double> h(m, m, 0.0);
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t j = 0; j < m; ++j) {
        if (i == j) {
          for (std::size_t l = 0; l < m; ++l)
            if (l != i) h(i, i) += 0.5 * k(i, l) * std::sqrt(n[l]) * std::pow(n[i], -1.5);
        } else {
          h(i, j) = -k(i, j) * 0.5 / std::sqrt(n[i] * n[j]);
        }
      }
    return h;
  }
};

void run(const std::string& name, const Problem& p, std::vector<double> x0, double lbv) {
  const std::size_t m = x0.size();
  Matrix<double> a(1, m, 1.0);
  const std::vector<double> b{1.0}, lb(m, lbv), ub(m, 1.0 - lbv);
  const auto res = solveSqp([&](const std::vector<double>& x) { return p.value(x); },
                            [&](const std::vector<double>& x) { return p.gradient(x); },
                            [&](const std::vector<double>& x) { return p.hessian(x); }, a, b, lb, ub, x0);
  // Reference: unconstrained L-BFGS in the smooth parametrization n_i = z_i^2 / sum z^2 (bounds enforced afterwards by clamping the
  // comparison: the reference must not be better than the bounded optimum by more than the bound allows).
  const auto to_n = [&](const std::vector<double>& z) {
    std::vector<double> n(z.size());
    double s = 0.0;
    for (double v : z) s += v * v;
    for (std::size_t i = 0; i < z.size(); ++i) n[i] = std::max(lbv, z[i] * z[i] / s);
    double t = 0.0;
    for (double v : n) t += v;
    for (double& v : n) v /= t;
    return n;
  };
  const auto ref = solveLbfgs([&](const std::vector<double>& z) { return p.value(to_n(z)); },
                              [&](const std::vector<double>& z) {
                                std::vector<double> gz(z.size());
                                const double h = 1e-7;
                                for (std::size_t i = 0; i < z.size(); ++i) {
                                  auto zp = z, zm = z;
                                  zp[i] += h;
                                  zm[i] -= h;
                                  gz[i] = (p.value(to_n(zp)) - p.value(to_n(zm))) / (2.0 * h);
                                }
                                return gz;
                              },
                              [&] {
                                std::vector<double> z(m);
                                for (std::size_t i = 0; i < m; ++i) z[i] = std::sqrt(x0[i]);
                                return z;
                              }());
  const double f_ref = p.value(to_n(ref.x));
  double sum = 0.0, minx = 1.0;
  for (double v : res.x) {
    sum += v;
    minx = std::min(minx, v);
  }
  std::printf("[%s] SQP: converged=%d iterations=%d f=%.12f   reference f=%.12f\n", name.c_str(), (int)res.converged, res.iterations,
              res.objective_value, f_ref);
  check(res.converged, name + ": SQP reports convergence");
  check(std::abs(sum - 1.0) < 1e-10, name + ": sum n = 1");
  check(minx >= lbv - 1e-12, name + ": bounds respected");
  check(res.objective_value <= f_ref + 1e-8, name + ": SQP energy not above the independent reference");
}
}  // namespace

int main() {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (int trial = 0; trial < 6; ++trial) {
    const std::size_t m = 4 + 2 * static_cast<std::size_t>(trial);
    Problem p;
    p.e.resize(m);
    p.k = Matrix<double>(m, m, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
      p.e[i] = -1.0 + 1.5 * static_cast<double>(i) + 0.3 * u(rng);  // principal pair low, virtuals raised
      for (std::size_t j = 0; j < i; ++j) p.k(i, j) = p.k(j, i) = (i == 1 && j == 0) ? 0.25 : 0.02 * u(rng);
    }
    std::vector<double> x0(m);
    double s = 0.0;
    for (std::size_t i = 0; i < m; ++i) s += (x0[i] = std::pow(0.5, static_cast<double>(i) + 1.0));
    for (double& v : x0) v /= s;
    run("PNOF-like m=" + std::to_string(m), p, x0, 1e-6);
  }
  std::printf("\n%d / %d checks passed\n", g_checks - g_failures, g_checks);
  return g_failures == 0 ? 0 : 1;
}

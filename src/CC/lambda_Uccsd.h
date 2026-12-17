#ifndef RERDMFT_CC_LAMBDA_UCCSD_H
#define RERDMFT_CC_LAMBDA_UCCSD_H

#include <cmath>
#include <cstddef>
#include <functional>
#include <iomanip>
#include <limits>
#include <ostream>
#include <sstream>
#include <string>

#include "Matrix.h"
#include "OutputFormat.h"
#include "Uccsd.h"
#include "gauss_rdm.h"
#include "z_Uccsd.h"

namespace rerdmft {

// Left-hand (Lambda) equations of the complex spin-orbital CCSD and the one-/two-particle density matrices built from
// (T, Lambda) -- doc/uccsd.tex, Section 9. The equations are PySCF's gccsd_lambda.py / gccsd_rdm.py in this note's
// conventions, validated against PySCF with complex orbitals (Lagrangian stationarity, finite differences of the energy
// with respect to h and to the integrals).
struct CcRdmSettings {
  int max_iterations = 100;  // Lambda iterations
  double convergence = 1e-8; // Lambda amplitude-change threshold is 100 * convergence (as for T)
  int diis_size = 8;
  double level_shift = 0.0;
  double threshold = 1e-10;  // matrix elements with |value| below this are not written
  std::string dm1_path, dm2_path;
  bool write_2rdm = false;  // CC_RDM_2RDM: also write the 2-RDM files (MO and Gaussian basis); FALSE = 1-RDM only
  const CartesianSpinors* gauss = nullptr;  // when set, the density matrices are also written in the Gaussian primitive basis
  GaussRdmSettings gauss_settings;
  // Called with the converged 1-RDM gamma_pq = <a_p^+ a_q> over the output spinors (the order of the density matrix files)
  // and the CCSD total energy, once the molecular-basis files are written (main.cpp's AIMPAC WFN of the CC density).
  std::function<void(const Matrix<CcScalar>&, double, std::ostream&)> on_gamma1;
  // CC_RELAXED_1RDM: also solve the Z-vector equation (CC/z_Uccsd.h) and write the orbital-relaxed 1-RDM to relaxed_dm1_path (and, with
  // `gauss`, relaxed_gauss_dm1_path); on_gamma1_relaxed receives it like on_gamma1 receives the unrelaxed one.
  bool relaxed_1rdm = false;
  std::string relaxed_dm1_path, relaxed_gauss_dm1_path;
  CcRelaxedSettings relaxed;
  std::function<void(const Matrix<CcScalar>&, double, std::ostream&)> on_gamma1_relaxed;
  // GAUNT TRUE: the Dirac-Coulomb part of the integrals; with it the 2-RDM is also streamed against these integrals, giving Vee (Coulomb)
  // of the report (Vee (Gaunt) = Vee - Vee (Coulomb)). Not owned.
  const CcIntegrals* coulomb_ints = nullptr;
  double reference_total_energy = 0.0;  // SCF total energy (E_0 + nuclear repulsion), to report the total energy from the densities
};

// Global spinor index (position in the one-electron/integral index space) of every output spinor, in output order.
std::vector<std::size_t> fileOrderGlobals(const CcOrbitalSpaces& spaces);

struct CcRdmResult {
  bool lambda_converged = false;
  int lambda_iterations = 0;
  std::size_t n_dm1 = 0, n_dm2 = 0;  // records written (excluding the terminating zero record)
  double trace_dm1 = 0.0;            // sum_p gamma_pp (the number of electrons)
  bool have_2rdm_energy = false;     // the 2-RDM elements were visited (written or streamed): trace_dm2/e_elec_rdm are meaningful
  double e_elec_rdm = 0.0;           // sum h gamma + 1/2 sum <pq|rs> Gamma, from the elements actually written (no nuclear repulsion)
  double e_elec_cc = 0.0;            // Re(E_0 + E_c) of the converged amplitudes
  double e_total_rdm = 0.0;          // e_elec_rdm + nuclear repulsion (= reference_total_energy - E_0)
  double trace_dm2 = 0.0;            // sum_pq Gamma_pqpq (= N(N-1))
  double e_onebody = 0.0;            // Re sum h gamma (h-onebody)
  double vee_coulomb = std::numeric_limits<double>::quiet_NaN();  // 2-RDM against CcRdmSettings::coulomb_ints (NaN: not requested)
  double nuclear_repulsion = 0.0;    // reference_total_energy - E_0
  double n_electrons = 0.0;          // number of occupied reference spinors (frozen core included)
};

// One-particle density gamma_pq = <a_p^+ a_q> (Hermitian part) written as records (int32 p, int32 q, float64 re, float64 im) and
// two-particle density Gamma_pqrs = <a_p^+ a_q^+ a_s a_r> as (int32 p, q, r, s, float64 re, float64 im) for p<q, r<s only
// (antisymmetry gives the rest); indices are 1-based in Kramers-pair order (CcOrbitalSpaces::file_index); each file ends with
// an all-zero record. Frozen-core spinors are included (their mean-field contributions). Energy: E = sum h_pq gamma_pq +
// 1/2 sum <pq|rs> Gamma_pqrs.
CcRdmResult runUccsdRdm(const Matrix<CcScalar>& h_mo, const CcIntegrals& ints, const CcOrbitalSpaces& spaces,
                        const UccsdResult& amplitudes, const CcRdmSettings& settings, std::ostream& log);

// h-onebody / Vee / N-N breakdown of the UCCSD total energy from the Lambda (relaxed) 1-/2-RDM: h-onebody = Re Tr(h gamma),
// Vee = E_total - h-onebody - N-N (it agrees with the two-body part of the 2-RDM energy).
inline void printCcEnergyDecomposition(std::ostream& log, const CcRdmResult& rdm, double total_energy) {
  const double exact = 0.5 * rdm.n_electrons * (rdm.n_electrons - 1.0);
  const double vee = total_energy - rdm.e_onebody - rdm.nuclear_repulsion;
  printEnergyComponents(log, 2, rdm.e_onebody, vee, rdm.nuclear_repulsion,
                        std::isnan(rdm.vee_coulomb) ? std::numeric_limits<double>::quiet_NaN() : vee - rdm.vee_coulomb);
  if (rdm.have_2rdm_energy) {
    printEnergyLine(log, 2, "Tr(2-RDM)", 0.5 * rdm.trace_dm2, "");
    printEnergyLine(log, 2, "exact N(N-1)/2", exact, "");
    printScientificLine(log, 2, "Tr(2-RDM) - exact", 0.5 * rdm.trace_dm2 - exact);
  }
  log << std::fixed << std::setprecision(10);
}

// UCCSD followed by the Lambda equations and the density matrix files (main.cpp's CC_RDM path); same report as
// runUccsdReport plus the CC_RDM block.
template <typename T, typename Eri>
UccsdResult runUccsdRdmReport(const std::string& label, const Matrix<T>& h_mo, const Eri& eri, std::size_t eri_shift,
                              const CcOrbitalSpaces& spaces, const UccsdSettings& settings, const CcRdmSettings& rdm_settings,
                              double scf_total_energy, std::ostream& log) {
  Matrix<CcScalar> h(h_mo.rows(), h_mo.cols());
  for (std::size_t i = 0; i < h_mo.rows(); ++i)
    for (std::size_t j = 0; j < h_mo.cols(); ++j) h(i, j) = CcScalar(h_mo(i, j));
  const auto source = makeCcIntegrals(eri, eri_shift);
  log << "\n=== UCCSD (" << label << ") ===\n";
  const UccsdResult result = runUccsd(h, *source, spaces.occ_frozen, spaces.occ_active, spaces.vir, settings, log);
  printEnergyLine(log, 2, "UMP2 correlation energy", result.e_mp2);
  printEnergyLine(log, 2, "UMP2 total energy", scf_total_energy + result.e_mp2);
  printEnergyLine(log, 2, "UCCSD correlation energy", result.e_corr, result.converged ? " Hartree" : " Hartree   (NOT CONVERGED)");
  printEnergyLine(log, 2, "SCF total energy", scf_total_energy);
  printEnergyLine(log, 2, "UCCSD total energy", scf_total_energy + result.e_corr);
  if (result.converged) {
    // The density matrices are built first (their report goes to a buffer) so that the energy components can follow the energies directly.
    CcRdmSettings rs = rdm_settings;
    rs.reference_total_energy = scf_total_energy;
    std::ostringstream rdm_log;
    const CcRdmResult rdm = runUccsdRdm(h, *source, spaces, result, rs, rdm_log);
    printCcEnergyDecomposition(log, rdm, scf_total_energy + result.e_corr);
    log << rdm_log.str();
  }
  else log << "  CC_RDM skipped: the amplitudes did not converge\n";
  return result;
}

}  // namespace rerdmft

#endif  // RERDMFT_CC_LAMBDA_UCCSD_H

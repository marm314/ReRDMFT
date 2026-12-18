#ifndef RERDMFT_INPUT_H
#define RERDMFT_INPUT_H

#include <iosfwd>
#include <string>
#include <vector>

#include "PhysicalConstants.h"

namespace rerdmft {

// Coordinates are in Bohr (atomic units), regardless of the input file's
// units (see Input::read).
struct Atom {
  std::string symbol;
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

// Parses the ReRDMFT input file and stores the run parameters: number of
// electrons, gaussian basis set file name, and molecular geometry. The
// input file's geometry is in Angstrom by default (UNIT_LENGTH); it is
// converted to Bohr on read.
class Input {
 public:
  void read(const std::string& filename);

  int n_electrons() const { return n_electrons_; }
  const std::string& basis_file() const { return basis_file_; }
  const std::vector<Atom>& geometry() const { return geometry_; }
  // Optional; defaults to "ANGS" when UNIT_LENGTH is absent. Which units the GEOMETRY block's
  // coordinates are given in: "ANGS" (Angstrom, converted to Bohr on read via the CODATA Bohr
  // radius) or "BOHR"/"AU" (already atomic units, no conversion). Applied after the whole input
  // file is parsed, so UNIT_LENGTH may appear before or after GEOMETRY. geometry() is always in
  // Bohr regardless of this setting.
  const std::string& unit_length() const { return unit_length_; }
  // Optional; defaults to false when the DEBUG keyword is absent from the
  // input file. When true, the program prints detailed basis and matrix
  // diagnostics; otherwise it only prints a concise summary.
  bool debug() const { return debug_; }
  // Optional; defaults to the standard CODATA value (PhysicalConstants.h)
  // when the SPEED_OF_LIGHT keyword is absent. Overriding it (e.g. to a
  // very large number) lets you probe the nonrelativistic limit
  // (c -> infinity) or otherwise vary relativistic effects.
  double speed_of_light() const { return speed_of_light_; }
  // Optional; defaults to false when the NON_RELATIVISTIC keyword is
  // absent. When true, additionally builds and diagonalizes the
  // nonrelativistic Schrodinger core Hamiltonian in the Large-component AO
  // basis (SchrodingerKinetic.h), printing its eigenvalues for comparison
  // against the relativistic ones.
  bool non_relativistic() const { return non_relativistic_; }
  // Optional; defaults to true (today's long-standing behavior, bit-identical unless explicitly
  // turned off). Scoped to NON_RELATIVISTIC alone -- X2C/C4_SPINOR always use a spherical
  // large-component basis (DIRAC-style, no option; see Utils/SphericalTransform.h). When FALSE,
  // NON_RELATIVISTIC instead runs its entire one/two-electron pipeline in the spherical large-AO
  // basis too (same buildSphericalTransform/transformAoCholeskyToSpherical machinery X2C uses),
  // removing l>=2 Cartesian contaminant combinations from ITS results as well.
  bool cartesian() const { return cartesian_; }
  // Optional; defaults to false. Diagonal (Jacobi) preconditioning for the RKB Small-component
  // overlap's S^-1/2 (Linear_Algebra/LinearAlgebra.h's inverseSqrtHermitian, main.cpp's x_small) --
  // added for a heavy-element uncontracted basis (Xe/dyall.v2z) while the Small-component basis was
  // still uKB (pooled, near-duplicate exponents across shells). With true analytic RKB (one Small
  // partner per Large function, no pooling) plus the spherical/LOWGEN large-component reduction, a
  // basis-only diagnostic on Xe/dyall.v2z shows s_small is no longer anywhere near singular (smallest
  // eigenvalue ~0.35, nine orders of magnitude above the 1e-8 LOWGEN threshold) either way, and DIRAC
  // itself (dirone.F's LOWGEN) diagonalizes its own overlaps raw, with no such rescaling at all --
  // so this defaults OFF now. Kept as a keyword (not deleted) in case a more extreme basis than
  // dyall.v2z ever needs it back.
  bool precondition_small_overlap() const { return precondition_small_overlap_; }
  // Optional; defaults to false when the C4_SPINOR keyword is absent.
  // When true, additionally builds the full 4-component Dirac-Hartree-Fock
  // two-electron Coulomb repulsion tensor in the RKB spinor basis
  // (C4_DHF/RkbTwoElectron.h) -- opt-in since both its time and memory
  // cost scale steeply with basis size.
  bool c4_spinor() const { return c4_spinor_; }
  // Optional; defaults to false when the X2C keyword is absent. When
  // true:
  //   1. Prints the one-electron X2C decoupling report
  //      (X2C_DHF/X2C_decoupling.h): the eigenvalues of the
  //      orthonormalized bare RKB Dirac Hamiltonian H_RKB_ortho, in two
  //      columns (Kramers pairs side by side), plus the Kramers-pair
  //      splitting check, and the exact vs. approximate X2C Hamiltonian
  //      eigenvalue comparison (X2C_DHF/X2C_hamiltonian.h).
  //   2. Runs an approximate X2C Hartree-Fock SCF (X2C_DHF/X2C_HF.h):
  //      the one-electron core Hamiltonian is the EXACT X2C Hamiltonian
  //      (X2C_DHF/X2C_hamiltonian.h's h_x2c, built ONCE from the bare
  //      one-electron RKB Hamiltonian -- no picture-change correction
  //      of any kind, one-electron or two-electron), the two-electron
  //      part is the ORDINARY (real, non-relativistic) Large-component
  //      Coulomb integrals, and the Fock matrix is orthogonalized at
  //      EVERY iteration using only the plain large-component overlap
  //      (X_Large), never the exact renormalization metric Lambda --
  //      so this is a genuinely approximate treatment, not exact
  //      X2C-DHF. The density matrix's coefficients are C = X_Large * U
  //      (U = the eigenvectors diagonalizing Fock_ortho).
  //   3. After the SCF converges, transforms h_x2c and the Large-
  //      component spin-orbital two-electron integrals into the
  //      converged X2C-HF MO basis (X2C_DHF/X2C_MoTransform.h) and runs
  //      the SAME Hessian_opt gradient/Hessian test suite as C4_SPINOR
  //      does for DHF (RDMFT-ansatz gradient always on; under DEBUG,
  //      the X2C-HF-specific efficient gradient
  //      (X2C_DHF/X2C_OrbitalGradient.h), a finite-difference
  //      gradient/Hessian check) -- see hessian_mean_field() below for the corresponding
  //      full-Hessian-diagonalization diagnostic.
  // This whole report/SCF is printed between the NON_RELATIVISTIC and
  // C4_SPINOR (4-component DHF) final reports, regardless of whether
  // either of those keywords is itself on. With DEBUG also true, extra
  // detail is added throughout: the decoupling step's own Kramers
  // eigenvector-partner-deviation and generalized-eigenproblem-residual
  // checks, per-iteration orbital energies within the X2C-HF SCF history,
  // a residual check confirming C = X_Large * U genuinely solves
  // F C = S_Large C E (validating the coefficient formula above), and
  // everything listed in point 3 above.
  // H_RKB_ortho/h_x2c themselves are always built regardless (H_RKB_
  // ortho is needed as the C4_DHF SCF's own initial guess whenever
  // C4_SPINOR is on); this keyword only gates running/printing the
  // above. Independent of C4_SPINOR.
  bool x2c() const { return x2c_; }
  // Optional; defaults to TRUE. X2C: the SCF/functional core is the renormalized X2C-1e Hamiltonian R^dagger h_x2c R
  // (X2C_hamiltonian.h); FALSE uses the raw h_x2c with the plain large-component overlap (no renormalization).
  bool x2c_norm() const { return x2c_norm_; }
  // Optional; defaults to false when the HESSIAN_MEAN_FIELD keyword is absent. When true, for every method that is
  // on (NON_RELATIVISTIC, X2C, C4_SPINOR) the FULL cheap (Hartree/exchange-ansatz,
  // Hessian_opt/HartreeExchangeHessian.h) real-step orbital-rotation Hessian of the converged HF/DHF solution
  // (integer occupations) is built over the whole spin-orbital/spinor space and fully diagonalized, reporting whether
  // it is a genuine minimum (NON_REL, X2C: no negative eigenvalues expected) or a saddle point (C4_DHF: the
  // negative-energy branch is included, negative eigenvalues expected). Independent of DEBUG -- its own opt-in
  // diagnostic, since the dense Hessian and its diagonalization cost O(n^5)/O(n^6) and need the dense two-electron
  // tensor.
  bool hessian_mean_field() const { return hessian_mean_field_; }
  // Optional; defaults to false when the FCIDUMP keyword is absent. Only meaningful for
  // NON_RELATIVISTIC (the only case currently supported): when true, after that method's RDMFT
  // functional evaluation (occupation optimization, and FULL_OPTIMIZATION's orbital rotation if
  // that ran too), writes an FCIDUMP file (Utils/Fcidump.h) of the one- and two-electron MO
  // integrals in the spin-up channel, in the SAME orbital order the RDMFT calculation itself used
  // (spin-restricted, so spin-down is identical) -- for handing off to an external CI/DMRG/FCI
  // code. Requires FUNCTIONAL (there is otherwise no RDMFT orbital order to speak of).
  bool fcidump() const { return fcidump_; }
  // Optional; defaults to false when the AIMPAC keyword is absent. When true, after the RDMFT
  // functional evaluation (occupation optimization, and FULL_OPTIMIZATION's orbital rotation if
  // that ran too), writes an AIMPAC/AIMAll-style WFN file (Utils/AIMPAC.h) of the 1-RDM's natural
  // orbitals, expressed over the molecule's normalized Cartesian Gaussian primitives: WFN.NON_REL,
  // WFN.X2C or WFN.4C depending on which method produced it. Requires FUNCTIONAL (there is
  // otherwise no 1-RDM to write).
  bool aimpac() const { return aimpac_; }
  // Optional; defaults to FALSE. FUNCTIONAL PCCD FULL_OPTIMIZATION: one amplitude-solve diagnostic line per macro-iteration in the
  // live file (works with USE_RI and FUNCTIONAL_INIT CORE, unlike DEBUG).
  bool pccd_debug() const { return pccd_debug_; }
  // Optional; defaults to false when the UCCSD keyword is absent. When true, right after the NON_REL / X2C /
  // C4_SPINOR Hartree-Fock (or Dirac-Hartree-Fock) SCF, runs coupled cluster singles and doubles with complex
  // spin-orbitals/spinors (CC/Uccsd.h, doc/uccsd.tex) on the converged reference, using the same two-electron
  // integral representation as the rest of the run (USE_RI by default, CHOLESKY, or dense unique elements).
  // For C4_SPINOR only the positive-energy spinors enter (no-pair).
  bool uccsd() const { return uccsd_; }
  // Optional; defaults to FALSE. GAUNT TRUE adds the Gaunt interaction -(alpha_1.alpha_2)/r12 to the Coulomb repulsion in the
  // C4_SPINOR (4-component) calculation: Dirac-Coulomb-Gaunt instead of Dirac-Coulomb. Needs C4_SPINOR TRUE; NON_RELATIVISTIC and X2C
  // runs requested in the same input stay Coulomb-only. Works with every two-electron representation (dense, CHOLESKY, USE_RI,
  // SCF_DIRECT_4C, FUNCTIONAL_DIRECT_4C) and with every stage (SCF, FUNCTIONAL/FULL_OPTIMIZATION, UCCSD, CASSCF, READ_RESTART, DEBUG).
  bool gaunt() const { return gaunt_; }
  // Optional; defaults to false. CASSCF TRUE runs a complete-active-space SCF (src/MCSCF) right after the NON_REL / X2C /
  // C4_SPINOR SCF, starting from its orbitals: a determinant CI over CASSCF_ELECTRONS electrons in the CASSCF_SPINORS spinors just
  // above the (NELEC - CASSCF_ELECTRONS) lowest ones (energy order; 4C: positive-energy spinors only), with ADAM orbital rotations
  // between the core, active and virtual classes and a CI re-solve each macro-iteration. Mutually exclusive with FUNCTIONAL and UCCSD.
  bool casscf() const { return casscf_; }
  // CASCI TRUE (with CASSCF TRUE): only the first CI solve, on the fixed SCF (or CASSCF_INIT CORE / restart) orbitals; no orbital optimization.
  bool casci() const { return casci_; }
  // CASSCF_4C_NEG (CASSCF + C4_SPINOR): min-max stage after the no-pair CASSCF, always ADAM descent-ascent (the CAS model has no Hessian-vector for NEO).
  bool casscf_4c_neg() const { return casscf_4c_neg_; }
  // CASSCF_RDM TRUE: write the CASSCF 1-/2-RDM files (molecular and Gaussian basis, same formats as CC_RDM).
  // FUNCTIONAL_RDM TRUE: the same for a FUNCTIONAL's RDMFT 1-/2-RDM.
  bool casscf_rdm() const { return casscf_rdm_; }
  // HF_RDM TRUE (NON_REL / X2C / C4_SPINOR): write the Hartree-Fock (DHF) 1-/2-RDM right after the SCF, files hf_<input>_<level>_MO.* and _GAU.*
  // (and _GAU_gaunt.dm2 with GAUNT); the settings mean what CASSCF_RDM_THRESHOLD/_GAUSSIAN/_MAXMEM/_CNORM1 mean.
  bool hf_rdm() const { return hf_rdm_; }
  double hf_rdm_threshold() const { return hf_rdm_threshold_; }
  bool hf_rdm_gaussian() const { return hf_rdm_gaussian_; }
  double hf_rdm_maxmem() const { return hf_rdm_maxmem_; }
  bool hf_rdm_cnorm1() const { return hf_rdm_cnorm1_; }
  bool functional_rdm() const { return functional_rdm_; }
  // Output settings of the two RDM writers (same meaning and defaults as CC_RDM_THRESHOLD/_GAUSSIAN/_MAXMEM/_CNORM1, which are UCCSD's).
  double casscf_rdm_threshold() const { return casscf_rdm_threshold_; }
  bool casscf_rdm_gaussian() const { return casscf_rdm_gaussian_; }
  double casscf_rdm_maxmem() const { return casscf_rdm_maxmem_; }
  bool casscf_rdm_cnorm1() const { return casscf_rdm_cnorm1_; }
  double functional_rdm_threshold() const { return functional_rdm_threshold_; }
  bool functional_rdm_gaussian() const { return functional_rdm_gaussian_; }
  double functional_rdm_maxmem() const { return functional_rdm_maxmem_; }
  bool functional_rdm_cnorm1() const { return functional_rdm_cnorm1_; }
  int casscf_electrons() const { return casscf_electrons_; }  // active electrons (even)
  // CI start vector: SYMMETRIC (closed-shell determinant, alpha/beta- or Kramers-pair-symmetric: even S only) or LOWEST (lowest
  // diagonal determinant, Ms = 0 for NON_REL; reaches triplets but can break the spin/Kramers symmetry the rotations assume)
  const std::string& casscf_ci_start() const { return casscf_ci_start_; }
  // Time-reversal-even CI projection (X2C/C4_SPINOR). Unset: on for the spinor stages (the CI alone does not keep the Kramers pairs
  // equal), off for NON_REL; an explicit value applies to the spinor stages (TRUE is an error with NON_REL alone).
  bool casscf_ci_time_reversal_set() const { return casscf_ci_time_reversal_set_; }
  bool casscf_ci_time_reversal() const { return casscf_ci_time_reversal_; }
  bool casscf_ci_stagnation() const { return casscf_ci_stagnation_; }        // accept a CI that stagnates in a near-degenerate cluster
  int casscf_ci_keep() const { return casscf_ci_keep_; }                      // Ritz vectors kept at a Davidson restart (1 = collapse)
  const std::string& casscf_init() const { return casscf_init_; }  // SCF (default) or CORE: starting orbitals of the CASSCF
  // True when the post-SCF stage (FUNCTIONAL via FUNCTIONAL_INIT, or CASSCF via CASSCF_INIT) starts from the core-Hamiltonian
  // eigenvectors instead of the SCF orbitals.
  bool core_start() const { return (functional_init_ == "CORE" && has_functional_) || (casscf_ && casscf_init_ == "CORE"); }
  int casscf_spinors() const { return casscf_spinors_; }      // active spinors / spin-orbitals (even)
  // Optional; defaults to 0. Number of lowest occupied spinors (spin-orbitals) kept frozen in the UCCSD
  // (even; each Kramers/spin pair counts as two). Only meaningful with UCCSD TRUE.
  int cc_frozen_core() const { return cc_frozen_core_; }
  // Optional; defaults to false. Requires UCCSD TRUE. After the UCCSD amplitudes converge, solves the Lambda equations and writes
  // the one- and two-particle density matrices of the complex spin-orbital CCSD (CC/lambda_Uccsd.h) to <input>.dm1 and
  // <input>.dm2 (with the method name appended, <input>_nonrel/_x2c/_4c, when more than one method runs): binary records
  // (int32 p, q[, r, s], float64 re, im), 1-based indices in Kramers-pair order, p<q and r<s for the 2-RDM, terminated by an
  // all-zero record.
  bool cc_rdm() const { return cc_rdm_; }
  // Optional; defaults to FALSE. With CC_RDM TRUE, also compute and write the 2-RDM (<input>_MO.dm2, _GAU.dm2); FALSE = 1-RDM only.
  bool cc_rdm_2rdm() const { return cc_rdm_2rdm_; }
  // Optional; defaults to 1e-10. Density-matrix elements with a smaller absolute value are not written.
  double cc_rdm_threshold() const { return cc_rdm_threshold_; }
  // Optional; defaults to TRUE. With CC_RDM TRUE, also write the densities in the basis of the Gaussian primitives
  // (<input>_GAU.basis / .dm1 / .dm2, the formats of RHO2_OPS); the molecular-basis files are <input>_MO.dm1 / .dm2.
  bool cc_rdm_gaussian() const { return cc_rdm_gaussian_; }
  // Optional; defaults to 4. Memory budget (GB) of the block buffers of the transform to the Gaussian primitive basis.
  double cc_rdm_maxmem() const { return cc_rdm_maxmem_; }
  // Optional; defaults to FALSE. TRUE: the Gaussian-basis 2-RDM contains the normalization of the primitives (RHO2_OPS: $CNORM1);
  // FALSE: normalized primitives (the RHO2_OPS default, which multiplies by the normalization itself).
  bool cc_rdm_cnorm1() const { return cc_rdm_cnorm1_; }
  // Optional; defaults to FALSE; requires CC_RDM. Also solve the Z-vector equation (orbital response of the HF reference) and write the
  // orbital-relaxed 1-RDM: <input>_relaxed_MO.dm1, <input>_relaxed_GAU.dm1 (and the AIMPAC WFN of that density with AIMPAC).
  bool cc_relaxed_1rdm() const { return cc_relaxed_1rdm_; }
  // Optional; defaults to 100. Maximum number of UCCSD amplitude iterations.
  int cc_max_iterations() const { return cc_max_iterations_; }
  // Optional; defaults to 1e-8. UCCSD convergence threshold on the correlation-energy change; the amplitude-vector
  // change must additionally fall below 100 times this value.
  double cc_convergence() const { return cc_convergence_; }
  // Optional; defaults to 8. Number of amplitude vectors kept by the UCCSD DIIS (< 2 disables it).
  int cc_diis_size() const { return cc_diis_size_; }
  // Optional; defaults to 0. Level shift (Hartree) applied to the UCCSD amplitude denominators.
  double cc_level_shift() const { return cc_level_shift_; }
  // Optional; defaults to 0.4 when the MIXING keyword is absent. Linear
  // density-matrix mixing weight for the C4_DHF SCF loop (C4_DHF/C4_DHF.h):
  // the density fed into the next iteration's Fock build is
  // mixing*P_new + (1-mixing)*P_current. Must be in (0, 1].
  double mixing() const { return mixing_; }
  // Optional; defaults to TRUE when the DIIS keyword is absent. TRUE: the three Hartree-Fock SCF
  // loops (NON_REL, X2C, C4_SPINOR) use Pulay's DIIS (Utils/DIIS.h) on the Fock matrix -- error
  // F P S - S P F in the AO basis -- instead of the linear density mixing (MIXING is then
  // ignored). DIIS FALSE selects the linear density mixing with weight MIXING.
  bool diis() const { return diis_; }
  // Optional; defaults to FALSE when GNOF_FROZEN_DYNAMIC is absent. FUNCTIONAL GNOF/GNOFM only: FALSE leaves the frozen
  // (n=1) pairs out of GNOF's dynamic inter-pair coupling, so a frozen pair couples to the others only through n_i n_j
  // (paper Eq. 29 / PyNOF); TRUE keeps them in the coupling with the virtual pairs (this code's behavior before 2026-11-29).
  bool gnof_frozen_dynamic() const { return gnof_frozen_dynamic_; }
  // Optional; defaults to 5 when DIIS_SIZE is absent. Number of (error, Fock) pairs DIIS keeps.
  // Must be at least 2. Only used with DIIS TRUE.
  int diis_size() const { return diis_size_; }
  // The history length handed to the SCF loops: diis_size() with DIIS TRUE, else 0 (linear
  // mixing, DIIS FALSE).
  int scf_diis_size() const { return diis_ ? diis_size_ : 0; }
  // Optional; defaults to 100 when MAX_ITERATIONS is absent. Maximum
  // number of C4_DHF SCF cycles (C4_DHF/C4_DHF.h) before giving up
  // (converged is false in that case, but the last cycle's results are
  // still returned). Must be positive.
  int max_iterations() const { return max_iterations_; }
  // Optional; defaults to 1e-8 Hartree when ENERGY_TOLERANCE is absent.
  // The C4_DHF SCF loop's energy-change convergence threshold. Combined
  // with density_tolerance() by OR (see its note): converged as soon as
  // EITHER one is satisfied, not only when both are. Must be positive.
  double energy_tolerance() const { return energy_tolerance_; }
  // Optional; defaults to 1e-6 when DENSITY_TOLERANCE is absent. The
  // C4_DHF SCF loop's density-change convergence threshold. Combined with
  // energy_tolerance() by OR: the SCF loop calls itself converged (after
  // at least one iteration) as soon as EITHER the density change or the
  // energy change falls below its own tolerance. Must be positive.
  double density_tolerance() const { return density_tolerance_; }
  // Optional; defaults to FALSE when the CHOLESKY keyword is absent --
  // the original direct 4-leg transform is the default everywhere. When
  // TRUE, every two-electron integral basis TRANSFORMATION in this
  // project (NON_REL's AO->MO transform, C4_DHF's RKB-spinor AO->MO
  // transform, X2C_DHF's Large-spin-orbital AO->MO transform, and
  // C4_DHF/RkbTwoElectron.cpp's own unrestricted- to restricted-kinetic-
  // balance Small-basis projection) instead goes through a pivoted
  // Cholesky decomposition of the SOURCE tensor first (Utils/
  // Cholesky_Decomposition.h), transforming only the resulting (often
  // far fewer) Cholesky VECTORS instead of the full O(n^4) tensor, then
  // reconstructing in the new basis. This helps when the source tensor
  // actually compresses (e.g. the UKB->RKB Small-basis projection); the
  // AO/spinor->MO transforms often show little to no rank reduction (the
  // complex spinor pair-space lacks the symmetry real AO integrals have),
  // so CHOLESKY TRUE is opt-in rather than default. Numerically
  // negligible accuracy cost when enabled, controlled by the
  // decomposition's own internal threshold (tight enough that CHOLESKY
  // TRUE reproduces CHOLESKY FALSE's converged energies to the full
  // displayed precision, not merely approximately).
  bool cholesky() const { return cholesky_; }
  // Residual-diagonal cutoff for the pivoted Cholesky decomposition above
  // (Utils/Cholesky_Decomposition.h's own `threshold` parameter) -- below
  // this, a pivot is considered numerical noise and decomposition stops.
  // Defaults to 1e-10, tight enough in practice that CHOLESKY TRUE
  // reproduces CHOLESKY FALSE's converged energies to full displayed
  // precision on every tested example; exposed as a keyword so the user
  // can loosen it (fewer Cholesky vectors, faster, less accurate) or
  // tighten it (more vectors, slower, closer to exact) without a rebuild.
  // Only meaningful when CHOLESKY is TRUE.
  double cholesky_threshold() const { return cholesky_threshold_; }
  double gaunt_compression_threshold() const { return gaunt_compression_threshold_; }
  // Optional; defaults to TRUE. Only meaningful when CHOLESKY is TRUE: selects how the pivoted
  // Cholesky decomposition reads its Coulomb pair matrix (Utils/Cholesky_Decomposition.h's
  // PairMatrixSource). TRUE: every quadruplet is evaluated ON DEMAND, as the decomposition needs
  // it (C4_DHF/RkbCholesky.cpp's OnDemandUnionCoulombPairs; Utils/AoCholesky.cpp's analogous
  // single-basis class for NON_RELATIVISTIC/X2C) -- no packed/dense AO tensor is EVER
  // materialized, trading speed (each quadruplet can be recomputed across different pivots) for a
  // memory footprint of O(n^2) (the Schwarz diagonals) instead of O(n^4). FALSE: the classic
  // route -- build the full packed (LL|LL)/(LL|SS)/(SS|SS) (or single-basis) AO tensor once, then
  // decompose it; faster whenever that tensor actually fits in memory, which is every basis in
  // examples/ except Xe/dyall.v2z (whose own (SS|SS) alone needs ~85 GB and crashed with
  // std::bad_alloc before this on-demand path existed). Defaulting to TRUE makes that crash
  // structurally impossible by default; examples/ sets this FALSE explicitly wherever CHOLESKY
  // TRUE is used, to keep the existing fast runtimes, except one small worked example that keeps
  // the default to demonstrate the on-demand path itself.
  bool on_demand_eri() const { return on_demand_eri_; }
  // Smart-conditional default (Input.cpp, applied after the whole file is parsed): TRUE whenever
  // C4_SPINOR TRUE and none of READ_RESTART/DEBUG/HESSIAN_MEAN_FIELD are set (the combinations
  // this is mutually exclusive with -- see below); FALSE otherwise, silently -- a plain
  // NON_REL/X2C-only input, or a C4_SPINOR + READ_RESTART/DEBUG/HESSIAN_MEAN_FIELD one, needs no
  // explicit override to keep working. An EXPLICIT `SCF_DIRECT_4C TRUE` against one of those
  // conflicts still throws (Input.cpp), same safety net as before this keyword had a smart
  // default; an explicit `SCF_DIRECT_4C FALSE` always just works, same as always.
  //
  // C4_DHF/C4_SPINOR only: the DHF SCF iterations build the Fock matrix fully integral-direct
  // (UKB/UkbFockMatrixDirect.h's ukbFockTwoElectronDirect) -- no two-electron representation
  // (dense, packed, or Cholesky vectors) is ever held during the SCF. After convergence, if
  // FUNCTIONAL/FULL_OPTIMIZATION needs MO-basis integrals, the post-SCF representation follows
  // CHOLESKY alone (dense if CHOLESKY FALSE, RkbCholesky-based if TRUE) -- SCF_DIRECT_4C only
  // changes how the SCF loop itself gets its Fock matrices.
  bool scf_direct_4c() const { return scf_direct_4c_; }
  // Smart-conditional default (Input.cpp): TRUE whenever C4_SPINOR TRUE and FUNCTIONAL is given
  // (the two conditions an explicit TRUE would otherwise need, see below); FALSE otherwise,
  // silently. An explicit `FUNCTIONAL_POS_CHO_4C TRUE` without one of those still throws
  // (Input.cpp); an explicit FALSE always just works.
  //
  // With CHOLESKY TRUE: FUNCTIONAL/FULL_OPTIMIZATION's positive-energy-only MO Cholesky vectors
  // are built via C4_DHF/RkbCholesky.h's rkbCholeskyToMoFused -- the SAME AO-pair decomposition
  // RkbCholesky::build runs, but each accepted AO-pair vector is RKB-projected and MO-transformed
  // immediately (as a local temporary) instead of ever materializing the full RkbCholesky struct
  // (O(N_chol_AO * n_large^2), the remaining memory bottleneck for a heavy element's functional
  // optimization) -- same validated math as RkbCholesky::build + rkbCholeskyToMo, just a
  // different lifetime for the intermediate AO-basis vectors. Only applies when
  // FULL_OPTIMIZATION_4C_NEG will NOT run (that stage still needs the untrimmed, negative+positive
  // transform, which still goes through RkbCholesky unchanged) -- harmless but has no effect if
  // combined with it. With CHOLESKY FALSE this keyword has no effect either way (the dense
  // two-electron path, main.cpp's buildC4SpinorEri + rkbMoTwoElectronSymmetric, already never
  // touches RkbCholesky's AO-basis vectors, for FULL_OPTIMIZATION_4C_NEG too).
  bool functional_pos_cho_4c() const { return functional_pos_cho_4c_; }
  // Optional; defaults to FALSE (unlike FUNCTIONAL_POS_CHO_4C, no smart-conditional default --
  // every existing input keeps doing EXACTLY what it did before unless this is explicitly turned
  // on). C4_SPINOR + FULL_OPTIMIZATION only: the ADAM orbital-rotation sub-loop builds the
  // generalized Fock (and, via the classic double-counting trace identity verified this session,
  // the energy ADAM's own accept/converge logic needs) DIRECTLY from UKB AO integrals
  // (Hessian_opt/UkbPnofFock.h/UkbJkOnlyFock.h/UkbPccdFock.h) at the CURRENT orbitals, instead of
  // reading them off a stored (dense/Cholesky/SymmetricEri) MO-basis two-electron tensor that the
  // old path re-expresses in the rotated basis on every single ADAM step
  // (IntegralRotation.h's rotateIntegralsExact, O(n^5)). That per-step re-expression is skipped
  // entirely while ADAM is driving (nothing reads it until the step right after ADAM finishes,
  // occupation re-optimization) and resynced with ONE such call once ADAM's run ends -- same final
  // numbers, far fewer O(n^5) rotations per macro-iteration (Full_opt/FullOptimization.cpp's
  // UkbDirectRotationProblem). Occupation re-optimization, logging and every other part of the
  // macro loop are completely unaffected -- see FULL_OPTIMIZATION's own existing stored-integral
  // path, untouched.
  //
  // NEO is not yet supported with this set (no UKB-direct orbital-rotation Hessian exists yet):
  // ORBITAL_OPTIMIZER NEO or ADAM_NEO together with FUNCTIONAL_DIRECT_4C TRUE throws (Input.cpp),
  // as does FULL_OPTIMIZATION_4C_NEG TRUE (the min-max stage always needs NEO). Requires C4_SPINOR
  // TRUE, FUNCTIONAL and FULL_OPTIMIZATION TRUE (there is otherwise no ADAM orbital-rotation
  // sub-loop for this to change).
  bool functional_direct_4c() const { return functional_direct_4c_; }
  // Optional; defaults to "PAUTO". Selects which automatic resolution-of-identity (RI) auxiliary
  // basis construction recipe USE_RI uses (Yang, Rendell, Frisch, J. Chem. Phys. 127, 074102
  // (2007); MOLGW's own `init_auxil_basis_set_auto`, m_basis_set.f90): "AUTO" doubles each orbital
  // shell's own exponent/angular momentum (self-products only); "PAUTO" additionally considers
  // every PAIR of orbital shells (including a shell with itself), i.e. the full set of
  // exponents/angular momenta that genuine orbital PRODUCTS phi_i*phi_j produce, not just
  // self-products -- a richer candidate set, validated (project memory
  // project-ri-pauto-kr-validation) to give ~4e-5 Hartree RI accuracy for Kr/dyall-v2z, both
  // Large-only and Small-component-only sectors, with MOLGW's own default f_sam=1.5/lmaxinc=1
  // (not yet exposed as separate keywords here). Only meaningful when USE_RI is TRUE (the aux
  // basis this selects is built only then, internally, for whichever method(s) are active -- no
  // separate report-only mode exists any more; the earlier AUX_BASIS keyword was removed once
  // USE_RI actually started consuming the aux basis instead of merely reporting it).
  const std::string& aux_basis_type() const { return aux_basis_type_; }
  // Optional; defaults to FALSE, explicit opt-in only (no smart default -- every existing input
  // keeps doing exactly what it did before unless this is explicitly turned on). Valid for any of
  // NON_RELATIVISTIC/X2C/C4_SPINOR (independently -- set for ALL of whichever are active in the
  // same run); incompatible with READ_RESTART/DEBUG/HESSIAN_MEAN_FIELD (same reasons as
  // SCF_DIRECT_4C -- see Input.cpp). When TRUE, that method's own SCF loop builds its Fock
  // matrices from a pre-built RI (resolution-of-identity) 3-center tensor (AO_ints/
  // ThreeCenterIntegrals.h; NON_REL/X2C: NON_REL/NonRelFockMatrixRi.h/X2C_DHF/X2C_FockMatrixRi.h,
  // a single real Large-AO-only sector, no small component at all; C4_SPINOR: UKB/
  // UkbFockMatrixRi.h, UKB/AO basis, (LL|Q)/(SS|Q) only) instead of the dense/packed/Cholesky
  // two-electron representation -- for C4_SPINOR specifically, also instead of SCF_DIRECT_4C's
  // fully integral-direct kernel. The aux basis used is built internally from AUX_BASIS_TYPE's
  // recipe (independently per method: NON_REL/X2C from the Large-component orbital basis alone;
  // C4_SPINOR from the full UKB basis, Large AND Small components together). Mutually exclusive
  // with SCF_DIRECT_4C (C4_SPINOR only): an explicit `SCF_DIRECT_4C TRUE` alongside `USE_RI TRUE`
  // throws; SCF_DIRECT_4C's own smart default is silently overridden to FALSE instead. See project
  // memory project-ri-pauto-kr-validation for the derivation (no (LS|Q) 3-center integral type is
  // ever needed for C4_SPINOR; the RI tensors are built in UKB/AO basis, never RKB, to avoid the
  // UKB->RKB transform's own cost -- see project-ukb-direct-genfock-scheme).
  //
  // ALSO extends automatically to FUNCTIONAL + FULL_OPTIMIZATION's ADAM orbital-rotation sub-loop,
  // for every active method, covering all three RDMFT functional families (PNOF, JK_only, pCCD --
  // no separate keyword needed): the sub-loop's generalized Fock is built from the SAME RI
  // 3-center tensor transformed into the CURRENT orbital basis fresh every ADAM step
  // (Hessian_opt/RiPnofFock.h/RiJkOnlyFock.h/RiPccdFock.h, via UKB/RiMoEri.h for C4_SPINOR and its
  // NON_REL/X2C counterparts), instead of either a stored MO-basis tensor re-expressed in the
  // rotated basis every step (O(n^5)) or (C4_SPINOR only) FUNCTIONAL_DIRECT_4C's on-demand AO
  // integrals (O(n^4)-shaped). Mutually exclusive with an explicit FUNCTIONAL_DIRECT_4C TRUE (two
  // different strategies for the same C4_SPINOR sub-loop); same FULL_OPTIMIZATION_4C_NEG/
  // ORBITAL_OPTIMIZER NEO restriction as FUNCTIONAL_DIRECT_4C (no RI-based orbital-rotation
  // Hessian exists yet either). Validated on LiH/6-31G (C4_SPINOR DHF, PNOF/GNOF, JK_only/MULLER)
  // and Ne/cc-pVDZ (C4_SPINOR DHF, pCCD) against the dense FULL_OPTIMIZATION result -- see project
  // memory project-ri-pauto-kr-validation.
  //
  // Does not change anything about the two-electron representation used for anything ELSE
  // (post-convergence MO transforms, the occupation-only optimizer, etc.) -- those still follow
  // CHOLESKY alone, same as SCF_DIRECT_4C/FUNCTIONAL_DIRECT_4C.
  bool use_ri() const { return use_ri_; }
  // Optional; defaults to 1e-6 (DIRAC's own STOL(1)). The large-component LOWGEN safety net's
  // threshold (Utils/LinearAlgebra.h's canonicalOrthogonalize): below this eigenvalue, a direction
  // in the large-component overlap is genuinely DROPPED rather than kept-and-inverted, catching
  // residual linear dependence beyond whatever deterministic reduction (X2C/C4_SPINOR's spherical
  // one; NON_RELATIVISTIC's own, only with CARTESIAN FALSE) already removes. Used identically by
  // NON_RELATIVISTIC (on s_large_cart, CARTESIAN TRUE or FALSE), X2C and C4_SPINOR (on their own
  // spherical large-component overlap) -- the SAME value, one keyword, all three call sites.
  double x_lin_dep_thrs_l() const { return x_lin_dep_thrs_l_; }
  // Optional; defaults to 1e-8 (DIRAC's own STOL(2)). The RKB small-component overlap's own LOWGEN
  // threshold (canonicalOrthogonalizeHermitian) -- only meaningful for X2C/C4_SPINOR, which are the
  // only methods with a small component. Tighter than X_LIN_DEP_THRS_L by convention (DIRAC's own
  // choice): the small-component overlap is generally better-conditioned once the large side's own
  // reduction is already in effect (see doc/RKB.tex's own empirical note on this).
  double x_lin_dep_thrs_s() const { return x_lin_dep_thrs_s_; }
  // Optional; defaults to FALSE. TRUE: the HF/DHF SCF of every requested method (NON_RELATIVISTIC, X2C,
  // C4_SPINOR) is skipped; RESTART.NON_REL / RESTART.X2C / RESTART.4C (written by an earlier run, possibly
  // at another geometry -- a potential-energy-curve scan) supply the MO coefficients and the occupation numbers
  // (gammas for the PNOF functionals). The orbitals are Loewdin-orthonormalized in the current overlap if needed,
  // their Kramers pairing is verified (and repaired) and the FUNCTIONAL calculation (FULL_OPTIMIZATION, ...) starts
  // from them. Requires a FUNCTIONAL; the diagnostics that need SCF results are skipped.
  bool read_restart() const { return read_restart_; }
  // Optional; defaults to "SD" when FUNCTIONAL is absent. Selects which
  // JK-only density matrix functional approximation (Occ_opt/JK_only.h,
  // Table 1 of Rodriguez-Mayorga et al., PCCP (2017)) main.cpp's
  // buildFunctionalReport evaluates on the converged HF/DHF orbitals --
  // one of SD, MBB (or MULLER), BBC2, CA, RHFB, CGA, ML, MLSIC, GU, POWER,
  // MULLER_AS (case-insensitive; validated against this exact list, throws
  // otherwise). Stored as a plain string rather than Occ_opt's own
  // JkFunctional enum so that Input.h stays independent of Occ_opt.
  // The default here is never actually USED for that evaluation --
  // see has_functional() below, which gates the whole step on the
  // keyword being explicitly present.
  const std::string& functional() const { return functional_; }
  // True iff the FUNCTIONAL keyword was explicitly present in the input
  // file (as opposed to functional() just reading its default "SD").
  // main.cpp's fractional-occupation RDMFT functional evaluation
  // (Fermi-Dirac smearing + Occ_opt/JK_only.h, printed right after each
  // "Total ... energy" line) runs ONLY when this is true -- with no
  // FUNCTIONAL keyword given, there is no RDMFT functional to evaluate,
  // so the whole step (and its extra cost) is skipped entirely.
  bool has_functional() const { return has_functional_; }
  // Optional; defaults to 1000.0 (Kelvin) when TEMPERATURE is absent.
  // The ELECTRONIC temperature used to smear the converged HF/DHF
  // orbital energies into fractional Fermi-Dirac occupations
  // (Occ_opt/FermiDirac.h) -- only used when occupation_init() selects
  // "FERMI_DIRAC" (see below); ignored (but still validated as
  // positive) otherwise. Must be positive.
  double temperature() const { return temperature_; }
  // Optional; defaults to "PROPORTIONAL" when OCCUPATION_INIT is
  // absent. Selects how main.cpp's buildFunctionalReport generates the
  // initial fractional occupation numbers functional() is evaluated at
  // / an SQP occupation-number optimization (Utils/SQP.h) starts
  // from -- one of PROPORTIONAL (Occ_opt/OccupationInit.h's aufbau
  // reference, redistributed proportionally into the interior box;
  // temperature-independent, the DEFAULT) or FERMI_DIRAC (smeared at
  // temperature() instead). Case-insensitive, validated against this
  // exact list, throws otherwise. Stored as a plain string rather than
  // Occ_opt's own OccupationInitMethod enum, for the same reason
  // functional() is (Input.h stays independent of Occ_opt). Only
  // meaningful when has_functional() is true.
  const std::string& occupation_init() const { return occupation_init_; }
  // Optional; "SCF" (default) or "CORE". Which orbitals the FUNCTIONAL stage starts from: the
  // converged HF/DHF SCF orbitals, or the eigenvectors of the one-electron (core) Hamiltonian
  // (NON_REL, X2C or 4-component). The SCF itself still runs and reports its energy either way;
  // only the orbitals handed to the functional (and their orbital energies) change. Requires a
  // FUNCTIONAL; not combined with READ_RESTART (the restart file supplies the orbitals).
  const std::string& functional_init() const { return functional_init_; }
  // Optional; defaults to 0 when JK_FROZEN_PAIRS is absent. Only meaningful for a JK-only
  // FUNCTIONAL (Occ_opt/JK_only.h) -- a PNOF name uses pnof_subspaces()/pnof_coupling() instead,
  // this is ignored (but still validated) for those. Freezes the 2*JK_FROZEN_PAIRS LOWEST-energy
  // spin-orbitals/spinors (aufbau order, the same convention as PNOF's own core/subspace
  // partitioning) at EXACTLY occupation 1 -- a genuine constant, never an occupation-optimization
  // variable, not merely an initial guess -- leaving the rest of the SCF's orbitals (positive-
  // energy branch only, for C4_SPINOR: the negative-energy branch stays excluded exactly as
  // today, counted separately from this window) split between jk_active_pairs() below (the
  // fractional-occupation window) and, above that, a deep-virtual block pinned at exactly 0. The
  // default 0 reproduces today's behavior exactly (every orbital competes for occupation). See
  // jk_active_pairs() for the companion keyword and the validation the two are checked together
  // with (main.cpp, where the basis size needed to validate them is known).
  int jk_frozen_pairs() const { return jk_frozen_pairs_; }
  // Optional; defaults to -1 (sentinel: "all remaining orbitals", today's behavior) when
  // JK_ACTIVE_PAIRS is absent. Only meaningful for a JK-only FUNCTIONAL, together with
  // jk_frozen_pairs() above: the NEXT 2*JK_ACTIVE_PAIRS spin-orbitals/spinors by energy (right
  // above the 2*JK_FROZEN_PAIRS frozen ones) are the fractional-occupation SQP window, with
  // sum(n) = NELEC - 2*JK_FROZEN_PAIRS; every orbital above that window is deep virtual, pinned
  // at exactly 0 (excluded from the SQP entirely), mirroring PNOF's own deep-core/deep-virtual
  // split. Counted in PAIRS (spin-orbital/spinor's own degenerate partner, exactly
  // pnof_subspaces()'s own convention) rather than individual electrons/orbitals so that no
  // separate "must be even" validation is ever needed -- 2*JK_FROZEN_PAIRS and 2*JK_ACTIVE_PAIRS
  // are even by construction. Must be at least 1 when explicitly given (an active window of zero
  // pairs, i.e. no fractional occupation at all, is not a meaningful JK-only calculation);
  // basis-size feasibility (2*(JK_FROZEN_PAIRS+JK_ACTIVE_PAIRS) <= the available orbitals, and
  // 0 < NELEC - 2*JK_FROZEN_PAIRS < 2*JK_ACTIVE_PAIRS for an interior-feasible SQP box) is
  // checked in main.cpp, once the basis size is known.
  int jk_active_pairs() const { return jk_active_pairs_; }
  // Optional; defaults to 0 when PCCD_FROZEN_PAIRS is absent. Only meaningful for FUNCTIONAL
  // PCCD -- the pCCD counterpart of jk_frozen_pairs() above, SAME convention (aufbau-ordered,
  // counted in pairs, pinned at exactly occupation 1, never a t-/z-amplitude variable: a
  // frozen-core pCCD pair, not an occupation-optimization one -- there is no occupation
  // optimization to freeze out of in the first place).
  int pccd_frozen_pairs() const { return pccd_frozen_pairs_; }
  // Optional; defaults to -1 (sentinel: "all remaining orbitals") when PCCD_ACTIVE_PAIRS is
  // absent. Only meaningful for FUNCTIONAL PCCD, together with pccd_frozen_pairs() above: the
  // NEXT 2*PCCD_ACTIVE_PAIRS spin-orbitals/spinors by energy become the t-/z-amplitude window
  // (split by main.cpp into occupied/virtual pairs at NELEC - 2*PCCD_FROZEN_PAIRS electrons);
  // every orbital above that window is deep virtual, excluded entirely (not even a frozen-at-0
  // pair pCCD ever builds coefficients for). Counted in pairs, same reasoning as
  // jk_active_pairs()'s own comment. Must be at least 1 when explicitly given.
  int pccd_active_pairs() const { return pccd_active_pairs_; }
  // Optional; defaults to "DIIS" when PCCD_AMPLITUDE_SOLVER is absent. Selects how
  // Occ_opt/pCCD.h's solvePccdTAmplitudes/solvePccdZAmplitudes drive the t-/z-amplitude residue
  // equations to zero: NEWTON (exact Newton-Raphson, rebuilding and directly solving the
  // analytic Jacobian every iteration -- quadratically convergent; also DIIS's fallback) or LBFGS
  // (Utils/LBFGS.h minimizing 0.5*||residual||^2 with the exact chain-rule gradient, no
  // Jacobian ever solved). Case-insensitive, validated against this exact list, throws
  // otherwise. Only meaningful for FUNCTIONAL PCCD.
  const std::string& pccd_amplitude_solver() const { return pccd_amplitude_solver_; }
  // Optional; defaults to "ZERO" when PCCD_AMPLITUDE_GUESS is absent. Starting t-amplitudes of a pCCD run without
  // amplitudes from READ_RESTART: ZERO (t = 0); MP2 (t_ia = -R_ia(0) / D_ia, the uncoupled first-order amplitude with
  // D_ia the diagonal of the t-Jacobian at t = 0, damped by 1 - exp(-1e8 D^2) against vanishing denominators); PNOF
  // (needs READ_RESTART from a PNOF file: t_ia = -sqrt(n_a / n_i) for the PNOF-coupled occupied/virtual pairs, 0 elsewhere).
  const std::string& pccd_amplitude_guess() const { return pccd_amplitude_guess_; }
  // Optional; defaults to 1 when PNOF_SUBSPACES is absent. How many
  // independent PNOF-style (Piris) coupling subspaces to build
  // (Occ_opt/Orb_subspaces.h), one per occupied orbital PAIR outward
  // from HOMO: PNOF_SUBSPACES 1 (the default) builds just the HOMO
  // subspace, PNOF_SUBSPACES 2 additionally builds a separate HOMO-1
  // subspace, and so on -- where "pair" means a spin-orbital/spinor's
  // own degenerate partner (NON_REL's alpha/beta partner, or X2C/
  // C4_DHF's Kramers partner). Each subspace's own SIZE (how many
  // unoccupied pairs it couples its occupied pair to) is set by
  // pnof_coupling() below. The default PNOF_SUBSPACES=1 combined with
  // pnof_coupling()'s own default of 2 is a genuine, meaningful
  // configuration (plain HOMO/LUMO perfect pairing), not a "disabled"
  // sentinel -- building the subspace table is currently the only thing
  // this keyword feeds; it is not yet wired into the FUNCTIONAL/SQP
  // occupation-optimization step itself, so nothing actually USES this
  // value yet regardless of what it is set to. Must be at least 1; if
  // combined with pnof_coupling() into a combination that asks for more
  // occupied or unoccupied orbitals than the basis actually has,
  // Occ_opt/Orb_subspaces.h's buildOrbitalSubspaces throws a
  // std::runtime_error explaining exactly how many were requested vs.
  // how many are available.
  int pnof_subspaces() const { return pnof_subspaces_; }
  // Optional; defaults to 2 when PNOF_COUPLING is absent. The SIZE of
  // each PNOF subspace above, counted in orbital PAIRS: 1 occupied pair
  // + (PNOF_COUPLING - 1) unoccupied pairs. PNOF_COUPLING 2 (the
  // default) is plain perfect pairing (each subspace's occupied pair
  // coupled to exactly one unoccupied pair, e.g. HOMO with LUMO alone);
  // PNOF_COUPLING 3 couples each occupied pair to its TWO closest
  // unoccupied pairs instead (e.g. HOMO with BOTH LUMO and LUMO+1), and
  // so on. When pnof_subspaces() > 1, every subspace's unoccupied pairs
  // are a DISJOINT block (see Occ_opt/Orb_subspaces.h) -- e.g.
  // PNOF_SUBSPACES 2 + PNOF_COUPLING 3 couples HOMO with {LUMO,LUMO+1}
  // and, separately, HOMO-1 with {LUMO+2,LUMO+3}. Must be at least 2;
  // see pnof_subspaces()'s own comment for what happens if the
  // requested combination exceeds the basis's available orbitals.
  int pnof_coupling() const { return pnof_coupling_; }
  // Optional; defaults to FALSE. PNOF occupation-number optimization
  // (main.cpp's buildPnofFunctionalReport) defaults to L-BFGS over the
  // UNCONSTRAINED gamma angles (Utils/LBFGS.h + Occ_opt/PNOFs.h's
  // trigonometric parameterization, standalone_donof's own approach) --
  // SQP_PNOF_OCC TRUE switches to the box+equality-constrained SQP
  // solver (Utils/SQP.h) over the occupations directly instead. The two
  // methods solve the SAME problem and agree to full displayed precision
  // whenever both converge cleanly (see README.md's own PNOF section);
  // gamma/LBFGS is the default because it needs no explicit constraint
  // handling at all (gamma already guarantees sum(n)=1 and 0<n<1 for any
  // real angle) and has empirically converged at least as reliably.
  bool sqp_pnof_occ() const { return sqp_pnof_occ_; }

  // FULL_OPTIMIZATION: after the occupation-number optimization at the
  // HF/X2C/C4_DHF orbitals, validate the ADAM/Kramers-restriction machinery
  // and then macro-iterate ADAM orbital rotations and occupation re-
  // optimization to convergence (Full_opt/FullOptimization.h). NON_REL, X2C,
  // and C4_SPINOR (rotations restricted to the positive-energy spinors only
  // -- see full_optimization_4c_neg() below). MAX_MACRO_ITERATIONS,
  // MACRO_ENERGY_TOLERANCE (the Fortran's tolE) and
  // ORBITAL_GRADIENT_TOLERANCE (ADAM's 10**-itolLambda) control it.
  bool full_optimization() const { return full_optimization_; }
  int max_macro_iterations() const { return max_macro_iterations_; }
  double macro_energy_tolerance() const { return macro_energy_tolerance_; }
  double orbital_gradient_tolerance() const { return orbital_gradient_tolerance_; }
  // Optional; defaults to "ADAM" when ORBITAL_OPTIMIZER is absent. Which method drives the
  // orbital-rotation step of the FULL_OPTIMIZATION macro loop: "ADAM" (DoNOF's first-order
  // optimizer), "NEO" (Utils/NEO.h's matrix-free, second-order trust-region Newton method), or
  // "ADAM_NEO" (Full_opt/FullOptimization.h's own FullOptSettings::OrbitalOptimizer::kAdamNeo):
  // the first ADAM_NEO_INITIAL_ADAM_ITERATIONS (3) macro-iterations are always ADAM; after that, ADAM while the previous macro-iteration's |dE| is still above ADAM_NEO_SWITCH_TOLERANCE,
  // NEO once it drops below that, switching back to ADAM whenever it grows above it again --
  // re-decided every macro-iteration, works with CHOLESKY TRUE or FALSE (same NEO machinery
  // either way, including the CHOLESKY TRUE dense-tensor-per-Newton-step cache).
  const std::string& orbital_optimizer() const { return orbital_optimizer_; }
  // Optional; defaults to "ADAM" (as CASSCF_4C_NEG). Which method drives the FULL_OPTIMIZATION_4C_NEG min-max stage: "NEO" (saddle-order
  // Newton) "ADAM" (gradient descent-ascent: the gradient of every occupied-positive x negative-energy rotation
  // enters with flipped sign and is scaled by the electron-positron curvature, see FullOptSettings::SaddleStage) or "ADAM_NEO"
  // (ADAM descent-ascent, switching to NEO by |dE| exactly like ORBITAL_OPTIMIZER ADAM_NEO and its ADAM_NEO_* keywords).
  const std::string& minmax_orbital_optimizer() const { return minmax_orbital_optimizer_; }
  // Optional; defaults to 20 when NEO_MAX_ITERATIONS is absent. Only meaningful with
  // ORBITAL_OPTIMIZER NEO: the hard cap on Newton steps ONE macro-iteration's orbital-rotation
  // descent may take (Full_opt/FullOptimization.h's own FullOptSettings::neo_max_iterations --
  // see its comment for why this is a fixed generous budget, not an ADAM-style growing one, and
  // why cutting it short can lock the whole macro loop into a worse final answer with no way
  // back). Lower it only to bound run time on a system you already expect to be slow to converge;
  // raising it is safe and just changes how long a pathological macro-iteration is allowed to run.
  int neo_max_iterations() const { return neo_max_iterations_; }
  // Optional; defaults to 2e-3 Hartree when ADAM_NEO_SWITCH_TOLERANCE is absent. Only meaningful with
  // ORBITAL_OPTIMIZER ADAM_NEO: the |dE| threshold between macro-iterations that switches the driver from ADAM
  // to NEO (once |dE| falls to or below this) and back to ADAM (once it rises above it again) -- see
  // ORBITAL_OPTIMIZER's own comment and Full_opt/FullOptimization.h's OrbitalOptimizer::kAdamNeo.
  double adam_neo_switch_tolerance() const { return adam_neo_switch_tolerance_; }
  // Optional; defaults to 3 when ADAM_NEO_INITIAL_ADAM_ITERATIONS is absent (0 allowed). Only meaningful with
  // ORBITAL_OPTIMIZER ADAM_NEO: the number of initial macro-iterations that are always ADAM, before the |dE|
  // selector (ADAM_NEO_SWITCH_TOLERANCE) takes over.
  int adam_neo_initial_adam_iterations() const { return adam_neo_initial_adam_iterations_; }
  // Optional; defaults to 3 when ADAM_NEO_MIN_ADAM_ITERATIONS is absent (0 allowed). Only meaningful with
  // ORBITAL_OPTIMIZER ADAM_NEO: once the loop is on ADAM it stays there for at least this many consecutive
  // macro-iterations before the |dE| selector may switch to NEO, so ADAM can walk down its restart ladder.
  int adam_neo_min_adam_iterations() const { return adam_neo_min_adam_iterations_; }
  // Optional. NEO's Davidson stagnation stop (Utils/NEO.h NeoStepOptions::stagnation_*): after at least
  // NEO_DAVIDSON_STAGNATION_MIN_ITERATIONS Davidson iterations, a solve gives up (reported not converged) when its
  // residual is still above NEO_DAVIDSON_STAGNATION_FACTOR times its value NEO_DAVIDSON_STAGNATION_WINDOW iterations earlier.
  // NEO_DAVIDSON_STAGNATION_WINDOW 0 disables the rule.
  int neo_stagnation_window() const { return neo_stagnation_window_; }
  int neo_stagnation_min_iterations() const { return neo_stagnation_min_iterations_; }
  double neo_stagnation_factor() const { return neo_stagnation_factor_; }
  // Optional; defaults to FALSE. Only meaningful with ORBITAL_OPTIMIZER NEO or ADAM_NEO: when
  // true, after each macro-iteration loop converges (or hits MAX_MACRO_ITERATIONS) with NEO having
  // run last, performs a matrix-free block Davidson diagonalization (Utils/NEO.h's
  // neoLowestHessianEigenpairs) of the lowest 3 orbital-rotation Hessian eigenvalues at that point
  // to confirm it is a genuine minimum (0 negative eigenvalues), and automatically escapes along the
  // most negative eigenvector and re-optimizes if it is instead a saddle (up to 3 attempts). This
  // costs extra Hessian-vector products on top of the Newton steps already taken, so it defaults to
  // off; turn it on when you specifically want that verification (it is unrelated to DEBUG TRUE's
  // own dense diagonalization check, which is exact but only affordable for small systems).
  bool check_hess_neo() const { return check_hess_neo_; }
  // Optional; defaults to FALSE. Only meaningful with FULL_OPTIMIZATION TRUE (NON_RELATIVISTIC,
  // X2C or C4_SPINOR alike -- the same macro-iteration loop, Full_opt/FullOptimization.cpp,
  // drives all three). The occupation-number optimization that runs ONCE at the starting
  // (HF/DHF) orbitals, before the macro loop begins, is unaffected -- occupations still get a
  // sensible starting value. When true, the macro loop itself never re-optimizes them again:
  // each macro-iteration only re-optimizes the orbitals at those fixed occupations, so
  // FULL_OPTIMIZATION becomes a pure orbital optimization at fixed (already-optimized)
  // occupation numbers instead of its usual alternation of the two.
  bool fixed_occupancies() const { return fixed_occupancies_; }
  // Optional; defaults to FALSE. Requires FUNCTIONAL. Before the occupation-number optimization
  // that normally runs once at the starting HF/DHF orbitals, reads a plain-text file named
  // "OCC.in" in the working directory (one line per geminal/pair: "<index> <occupation>") and
  // uses those occupations DIRECTLY instead -- the optimizer (SQP/LBFGS for PNOF, SQP for
  // JK_only) does not run at all for that stage. For PNOF, `index` is the SUBSPACE number
  // (0..PNOF_SUBSPACES-1): the file needs exactly PNOF_SUBSPACES groups of PNOF_COUPLING lines
  // each, in file order within a group (first line of a group is that subspace's principal
  // geminal), summing to 1 per subspace (renormalized if not exact); core (frozen) geminals are
  // NOT listed, they stay fixed at 1 as usual. For JK_only functionals `index` is ignored (any
  // value) -- only the occupation column matters, one line per Kramers/spin-tied active pair, in
  // the same order the active window itself uses, summing to NELEC - 2*JK_FROZEN_PAIRS. If
  // READ_RESTART is also TRUE, orbitals still come from the RESTART file as usual, but these
  // occupations override the RESTART file's own. FULL_OPTIMIZATION's own macro loop (if it runs)
  // is unaffected -- combine with FIXED_OCCUPANCIES TRUE to also keep it from re-optimizing them.
  // FUNCTIONAL PCCD: the lines are the amplitude window's occupations (occupied lowest..HOMO, then virtuals) and build the
  // starting t, z (pccdAmplitudesFromOccupations), solved as usual; env RERDMFT_PCCD_FIX_AMPLITUDES keeps them fixed instead.
  bool read_occupancies() const { return read_occupancies_; }
  // Optional; defaults to FALSE. Only meaningful for C4_SPINOR + FULL_OPTIMIZATION: once the
  // positive-energy-only optimization has converged, runs the genuine min-max saddle-point stage
  // (Talman 1986; Saue, ChemPhysChem 12, 3077 (2011)): rotations that also mix the occupied
  // positive-energy spinors with the negative-energy branch, NEO to the saddle point (order from the
  // occupations > 1e-6) alternating with a full occupation re-minimization -- see README.md's
  // "FULL_OPTIMIZATION_4C_NEG: the min-max stage" and Full_opt/FullOptimization.h's SaddleStage.
  bool full_optimization_4c_neg() const { return full_optimization_4c_neg_; }

  // Prints the current value of EVERY input variable (one per line, after
  // the geometry), so a run's output records exactly what was in effect.
  // MAINTENANCE: whenever a new input keyword/member is added to Input,
  // add it to Input::print in Input.cpp too.
  void print(std::ostream& out) const;

 private:
  int n_electrons_ = 0;
  std::string basis_file_;
  std::string unit_length_ = "ANGS";
  std::vector<Atom> geometry_;
  bool debug_ = false;
  double speed_of_light_ = kSpeedOfLight;
  bool non_relativistic_ = false;
  bool cartesian_ = true;
  bool precondition_small_overlap_ = false;
  bool c4_spinor_ = false;
  bool x2c_ = false;
  bool x2c_norm_ = true;
  bool hessian_mean_field_ = false;
  bool fcidump_ = false;
  bool aimpac_ = false;
  bool pccd_debug_ = false;
  bool uccsd_ = false;
  bool gaunt_ = false;
  bool casscf_ = false;
  bool casci_ = false;
  bool casscf_4c_neg_ = false;
  bool casscf_rdm_ = false;
  bool hf_rdm_ = false, hf_rdm_gaussian_ = true, hf_rdm_cnorm1_ = false, hf_rdm_options_set_ = false;
  double hf_rdm_threshold_ = 1e-10, hf_rdm_maxmem_ = 4.0;
  bool functional_rdm_ = false;
  double casscf_rdm_threshold_ = 1e-10, functional_rdm_threshold_ = 1e-10;
  bool casscf_rdm_gaussian_ = true, functional_rdm_gaussian_ = true;
  double casscf_rdm_maxmem_ = 4.0, functional_rdm_maxmem_ = 4.0;
  bool casscf_rdm_cnorm1_ = false, functional_rdm_cnorm1_ = false;
  bool casscf_rdm_options_set_ = false, functional_rdm_options_set_ = false;
  int casscf_electrons_ = 0;
  int casscf_spinors_ = 0;
  std::string casscf_init_ = "SCF";
  std::string casscf_ci_start_ = "SYMMETRIC";
  bool casscf_ci_time_reversal_ = false;
  bool casscf_ci_time_reversal_set_ = false;
  bool casscf_ci_stagnation_ = false;
  int casscf_ci_keep_ = 4;
  bool cc_rdm_ = false;
  bool cc_rdm_2rdm_ = false;
  double cc_rdm_threshold_ = 1e-10;
  bool cc_rdm_gaussian_ = true;
  double cc_rdm_maxmem_ = 4.0;
  bool cc_rdm_cnorm1_ = false;
  bool cc_relaxed_1rdm_ = false;
  int cc_frozen_core_ = 0;
  int cc_max_iterations_ = 100;
  double cc_convergence_ = 1e-8;
  int cc_diis_size_ = 8;
  double cc_level_shift_ = 0.0;
  double mixing_ = 0.4;
  bool diis_ = true;
  bool gnof_frozen_dynamic_ = false;
  int diis_size_ = 5;
  int max_iterations_ = 100;
  double energy_tolerance_ = 1e-8;
  double density_tolerance_ = 1e-6;
  bool cholesky_ = false;
  bool cholesky_explicit_ = false;  // TRUE iff the keyword literally appeared in the input
  double cholesky_threshold_ = 1e-10;
  double gaunt_compression_threshold_ = 1e-12;  // GAUNT_COMPRESSION_THRESHOLD: relative eigenvalue cutoff of the RI Gaunt factors (0 = off)
  bool on_demand_eri_ = true;
  bool scf_direct_4c_ = false;
  bool scf_direct_4c_explicit_ = false;        // TRUE iff the keyword literally appeared in the input
  bool functional_pos_cho_4c_ = false;
  bool functional_pos_cho_4c_explicit_ = false;  // TRUE iff the keyword literally appeared in the input
  bool functional_direct_4c_ = false;
  std::string aux_basis_type_ = "PAUTO";
  bool use_ri_ = false;
  bool use_ri_explicit_ = false;  // TRUE iff the keyword literally appeared in the input
  double x_lin_dep_thrs_l_ = 1e-6;
  double x_lin_dep_thrs_s_ = 1e-8;
  bool read_restart_ = false;
  std::string functional_ = "SD";
  bool has_functional_ = false;
  double temperature_ = 1000.0;
  std::string occupation_init_ = "PROPORTIONAL";
  std::string functional_init_ = "SCF";
  int jk_frozen_pairs_ = 0;
  int jk_active_pairs_ = -1;
  int pnof_subspaces_ = 1;
  int pnof_coupling_ = 2;
  bool sqp_pnof_occ_ = false;
  bool full_optimization_ = false;
  int max_macro_iterations_ = 1000;
  double macro_energy_tolerance_ = 1e-9;
  double orbital_gradient_tolerance_ = 1e-5;
  std::string orbital_optimizer_ = "ADAM";
  std::string minmax_orbital_optimizer_ = "ADAM";
  int neo_max_iterations_ = 20;
  double adam_neo_switch_tolerance_ = 2e-3;
  int adam_neo_initial_adam_iterations_ = 3;
  int adam_neo_min_adam_iterations_ = 3;
  int neo_stagnation_window_ = 5;
  int neo_stagnation_min_iterations_ = 10;
  double neo_stagnation_factor_ = 0.5;
  bool check_hess_neo_ = false;
  bool fixed_occupancies_ = false;
  bool read_occupancies_ = false;
  bool full_optimization_4c_neg_ = false;
  int pccd_frozen_pairs_ = 0;
  int pccd_active_pairs_ = -1;
  std::string pccd_amplitude_solver_ = "DIIS";
  std::string pccd_amplitude_guess_ = "ZERO";
};

}  // namespace rerdmft

#endif  // RERDMFT_INPUT_H

#ifndef RERDMFT_FULLOPTIMIZATION_H
#define RERDMFT_FULLOPTIMIZATION_H

#include <any>
#include <complex>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "HartreeExchangeHessian.h"
#include "IntegralRotation.h"
#include "JK_only.h"
#include "Casci.h"
#include "CholeskyEri.h"
#include "Matrix.h"
#include "SymmetricEri.h"
#include "PNOFs.h"
#include "pCCD.h"
#include "Tensor4.h"
#include "NonRelSpinRiMoEri.h"
#include "RiMoEri.h"
#include "UkbFockMatrixDirect.h"
#include "UkbFockMatrixRi.h"

namespace rerdmft {

// FULL (macro-iteration) RDMFT optimization at the level of the MO-basis
// integrals: alternate
//   1) ADAM (Utils/ADAM.h, the DoNOF orbital optimizer) over the orbital
//      rotations at FIXED occupation numbers, then
//   2) re-optimization of the occupation numbers at the new (fixed)
//      orbitals, exactly as done once before this loop starts,
// until the energy stops changing -- the structure of standalone_donof's
// m_noft_driver/m_optorb loop: converged when |E - E_old| < tolE AND ADAM
// did not request a restart (a failed ADAM run lowers its learning rate
// and asks for more iterations instead).
//
// Scope: NON_REL (real spin-orbitals) and X2C (complex spinors, orbital
// rotations restricted to the time-reversal-symmetric Kramers-restricted
// subspace via Utils/KramersRestriction.h). NOT for the 4-component path.
// Everything acts on the (h, eri) MO integrals passed in, rotating them
// with the EXACT O(n^5) leg transform (`rotateIntegralsExact`) -- no
// AO-basis re-transformation is ever needed.

// Which method drives the orbital-rotation step of the macro loop (ORBITAL_OPTIMIZER keyword). kAdamNeo: start
// each macro-iteration with ADAM while the previous one's |dE| is still large, switch to NEO once it drops below
// ADAM_NEO_SWITCH_TOLERANCE, and switch back to ADAM whenever it grows above that again -- re-decided fresh every
// macro-iteration from the immediately preceding one's own |dE| (see FullOptSettings::adam_neo_switch_tolerance
// and runFullOptimization's own `run_neo`).
enum class OrbitalOptimizer { kAdam, kNeo, kAdamNeo };

struct FullOptResult;

struct FullOptSettings {
  bool enabled = false;
  // GAUNT TRUE, dense integrals: the Dirac-Coulomb part of the MO integrals (before the Gaunt tensor was added), in the same basis as
  // the integrals handed to the run, as a std::shared_ptr<const SymmetricEri<std::complex<double>>>. With it the final report splits
  // Vee into Vee (Coulomb) + Vee (Gaunt) (the Coulomb part = the same energy at the same orbitals/occupations/amplitudes with these
  // integrals). The Cholesky and RI containers carry their Gaunt vectors/rows themselves (CholeskyEri::coulombPart, RiMoEri::coulombPart).
  std::any coulomb_eri;
  // FUNCTIONAL_INIT CORE: the functional stage starts from the core-Hamiltonian orbitals (output labels only).
  bool core_start = false;
  // GNOF_FROZEN_DYNAMIC (Input): carried here because this struct is already the Input -> PNOF report channel.
  bool gnof_frozen_dynamic = false;
  // PCCD_AMPLITUDE_GUESS (ZERO | MP2 | PNOF): starting t-amplitudes of a pCCD run without restart amplitudes.
  std::string pccd_amplitude_guess = "ZERO";
  // READ_OCCUPANCIES with FUNCTIONAL PCCD: OCC.in's window occupations; non-empty = the starting t, z are built from them
  // (pccdAmplitudesFromOccupations) and then solved the standard way. With `pccd_fix_amplitudes` (environment variable
  // RERDMFT_PCCD_FIX_AMPLITUDES) they are instead never solved (PccdSettings::fixed_window_occupations).
  std::vector<double> pccd_fixed_occupations;
  bool pccd_fix_amplitudes = false;
  // Periodic RESTART checkpoint: every `checkpoint_interval` macro-iterations (10, 20, 30, ...) the loop hands a snapshot of its
  // current state (occupations, occupation state, accumulated rotation, energy) to `checkpoint`, if set; the caller writes the RESTART file.
  int checkpoint_interval = 10;
  std::function<void(const FullOptResult&)> checkpoint;
  // Reference total energy (CASSCF: the SCF or restart-file energy): when set, the final-energy block also gives the energy relative to it.
  double reference_total_energy = std::numeric_limits<double>::quiet_NaN();
  std::string reference_label = "Relative to the SCF energy";
  // Functionals: printed right after the h-onebody / Vee / N-N block of the final energy (the trace of the 2-RDM against N(N-1)/2).
  // It receives the occupations of the FULL orbital space (the no-pair trimming is undone before the call) and the occupation state (pCCD t, z).
  std::function<void(const std::vector<double>&, const std::vector<double>&, std::ostream&)> print_two_rdm_trace;  // (occupations, occupation state, log)
  int max_macro_iterations = 1000;
  double energy_tolerance = 1e-9;     // tolE of the Fortran
  double gradient_tolerance = 1e-5;   // 10**-itolLambda of the Fortran
  // CHOLESKY TRUE: the loop keeps the two-electron integrals as Cholesky vectors of the Coulomb
  // metric (Utils/CholeskyEri.h) instead of a dense n^4 tensor: rotations act on the vectors,
  // elements are evaluated on demand.
  bool cholesky = false;
  double cholesky_threshold = 1e-10;
  // DEBUG TRUE: also run the validation checks that need dense two-electron integrals (exact-vs-Cholesky
  // rotation, Kramers/spin structure of the integrals, Hessian-diagonal finite difference); without it
  // only tests that work on the (Cholesky) representation itself run.
  bool debug = false;
  bool pccd_debug = false;  // PCCD_DEBUG: pCCD amplitude-solve diagnostics in the live file
  // ADAM (default) or NEO (Utils/NEO.h, second-order trust-region Newton, matrix-free
  // Hessian-vector products -- Hessian_opt/JkOnlyHessian.h's/HartreeExchangeHessian.h's
  // ...JointHessianVector or a plain symmetrized per-element sum for real orbitals, see
  // RdmftModel::hessian_vector). Falls back to ADAM with a printed note when the model has no
  // hessian_vector (a Cholesky-vector model: CHOLESKY TRUE has no cheap per-element Hessian).
  // NEO targets the GROUND STATE (target_order = 0, a minimum) here, except in the C4_SPINOR min-max
  // stage (`saddle` below), where it targets the saddle point with a dynamic order. Every macro-iteration's Newton descent is run to ITS OWN full convergence
  // (ORBITAL_GRADIENT_TOLERANCE), up to `neo_max_iterations` Newton steps -- NOT an ADAM-style
  // small-then-growing budget: that was tried and measured to only ever hurt, never help. Cutting
  // a Newton descent short mid-iteration hands the next occupation re-optimization a
  // not-actually-stationary orbital point, and on some PNOF/GNOF systems (found by comparing
  // against ADAM, e.g. lih_pnof7's X2C branch: 2e-5 Ha off, truncated, vs machine precision, not
  // truncated) that locks the whole macro loop into a WORSE final answer with no way back --
  // ADAM's own many small, cheap steps never have this failure mode, since a partial ADAM step is
  // still along the true (not budget-cut) direction. A single generous `neo_max_iterations` avoids
  // it: NEO is a quadratically convergent Newton method, so genuinely needing more than a few tens
  // of steps per macro-iteration would itself be a sign of trouble. User-settable via the
  // NEO_MAX_ITERATIONS keyword (Input.h) -- lowering it below the default risks exactly the
  // truncated-descent failure mode described above; see its own comment. Default 20 (was 100): on the Kr pCCD
  // C4_SPINOR run 20 steps proved sufficient -- the next occupation re-optimization / orbital pass picks up what a
  // budget-cut descent leaves, and the extra steps only cost time.
  OrbitalOptimizer orbital_optimizer = OrbitalOptimizer::kAdam;
  int neo_max_iterations = 20;
  // ORBITAL_OPTIMIZER ADAM_NEO only: the |dE| threshold (Hartree) that switches the driver -- see
  // OrbitalOptimizer's own comment. User-settable via the ADAM_NEO_SWITCH_TOLERANCE keyword (Input.h).
  double adam_neo_switch_tolerance = 2e-3;
  // ORBITAL_OPTIMIZER ADAM_NEO only: the first this-many macro-iterations are always ADAM; the |dE| selector only
  // acts afterwards. User-settable via ADAM_NEO_INITIAL_ADAM_ITERATIONS (Input.h).
  int adam_neo_initial_adam_iterations = 3;
  // ORBITAL_OPTIMIZER ADAM_NEO only: after a NEO -> ADAM handoff, at least this many consecutive macro-iterations stay on
  // ADAM before the |dE| selector may switch back to NEO (ADAM's restart ladder -- lower learning rate, more steps --
  // needs several runs to find a usable rate; a failed run reports dE = 0, which would otherwise bounce straight back).
  // User-settable via ADAM_NEO_MIN_ADAM_ITERATIONS (Input.h).
  int adam_neo_min_adam_iterations = 3;
  // NEO Davidson stagnation stop; see NeoStepOptions::stagnation_* (Utils/NEO.h) and the NEO_DAVIDSON_STAGNATION_* keywords.
  int neo_stagnation_window = 5;
  int neo_stagnation_min_iterations = 10;
  double neo_stagnation_factor = 0.5;
  // Post-loop Davidson Hessian check (minimum vs. saddle) after a macro-iteration loop that ended on
  // NEO, plus the automatic saddle-escape it drives -- see the check's own comment at its call site.
  // User-settable via the CHECK_HESS_NEO keyword (Input.h); off by default, since it costs extra
  // Hessian-vector products beyond the Newton steps already taken.
  bool check_hess_neo = false;
  // User-settable via the FIXED_OCCUPANCIES keyword (Input.h); off by default. When true, the
  // macro-iteration loop below never calls model.optimize_occupations again once it starts --
  // occupations stay exactly at whatever the pre-loop optimization (at the starting HF/DHF
  // orbitals) left them, and only the orbitals are re-optimized each macro-iteration.
  bool fixed_occupancies = false;
  // Largest |h| entry of the UNTRIMMED integrals (set by the no-pair trimming entry points; 0 = unknown): the roundoff of the
  // orbital-gradient sums scales with it, so the time-reversal symmetry checks allow ~1000 eps times it.
  double roundoff_scale = 0.0;
  // C4_SPINOR min-max stage (FULL_OPTIMIZATION_4C_NEG): when saddle.n_negative > 0 the loop is the
  // genuine relativistic min-max problem (Talman 1986; Saue, ChemPhysChem 12, 3077 (2011)) instead of
  // a minimization. The caller passes the FULL integrals (negative block included, entry point
  // n_negative = 0 -- no positive-block trim), the occupations/state of the no-pair minimum, and here
  // the rotation of that minimum: the integrals are first rotated by `start_rotation` (C_start = C_dhf *
  // start_rotation), so the loop starts exactly at the no-pair minimum. Orbital rotations then include
  // the positive <-> negative pairs, NEO is used whatever `orbital_optimizer` says, its target order is
  // the number of (occupied positive, negative) rotation parameters -- occupied = occupation >
  // `occupied_threshold` -- and the Hessian check at the end expects exactly that many negative
  // eigenvalues. Occupations stay confined to the positive branch (the model's own window). The
  // returned total_rotation is start_rotation * (rotation found here).
  struct SaddleStage {
    // ADAM instead of NEO (MINMAX_ORBITAL_OPTIMIZER ADAM): gradient descent-ascent. The gradient of every (occupied positive,
    // negative-energy) rotation is sign-flipped and both it and the step are divided by sqrt(4 c^2 occupation), i.e. ADAM runs
    // in variables scaled by the square root of the electron-positron curvature; the run merit is 0.5 |scaled gradient|^2.
    bool use_adam = false;
    // MINMAX_ORBITAL_OPTIMIZER ADAM_NEO (use_adam is also set): the ADAM descent-ascent hands over to NEO per macro-iteration by |dE|,
    // with the ORBITAL_OPTIMIZER ADAM_NEO rule and its ADAM_NEO_* settings.
    bool adam_neo = false;
    // NEO min-max: a trial point more than this (Hartree) below the no-pair minimum's energy is rejected (variational collapse guard, see
    // NeoOrbitalProblem::setEnergyFloor); the min-max energy lies above the no-pair minimum, so a legitimate step never goes this low.
    double collapse_guard = 1.0e-2;
    double speed_of_light = 137.036;  // the run's c (SPEED_OF_LIGHT): the electron-positron curvature is ~ -4 c^2 n
    std::size_t n_negative = 0;  // size of the negative-energy branch (indices [0, n_negative)); 0 = off
    Matrix<std::complex<double>> start_rotation;
    double occupied_threshold = 1e-6;
    // NEO's dynamic saddle order: maximize along every gradient-coupled Hessian direction more negative
    // than this (electron-positron curvatures are ~ -4 c^2 n_i, i.e. far below it for any occupied spinor).
    double curvature_cutoff = 1e-2;
    // Electronic energy of the no-pair minimum the stage starts from (NaN = unknown): the rotated integrals must reproduce it.
    double start_energy = std::numeric_limits<double>::quiet_NaN();
  } saddle;
};

// GAUNT TRUE: the Dirac-Coulomb part of the integrals `eri` (same basis, no rotation), or nullptr when there is nothing to split off
// (no Gaunt, NON_REL/X2C, dense integrals without FullOptSettings::coulomb_eri). Used by the reports to print Vee (Coulomb) + Vee (Gaunt).
template <typename E>
std::shared_ptr<const E> coulombPartOf(const E&, const FullOptSettings&) { return nullptr; }
std::shared_ptr<const SymmetricEri<std::complex<double>>> coulombPartOf(const SymmetricEri<std::complex<double>>& eri, const FullOptSettings& s);
std::shared_ptr<const CholeskyEri<std::complex<double>>> coulombPartOf(const CholeskyEri<std::complex<double>>& eri, const FullOptSettings& s);
std::shared_ptr<const RiMoEri> coulombPartOf(const RiMoEri& eri, const FullOptSettings& s);

// FUNCTIONAL_DIRECT_4C (C4_SPINOR only, Input.h): the fixed UKB-basis data an ADAM orbital-rotation
// run needs to build the generalized Fock directly from UKB AO integrals (Hessian_opt/
// UkbPnofFock.h/UkbJkOnlyFock.h/UkbPccdFock.h) instead of a stored MO-basis two-electron tensor --
// see RdmftModel::ukb_direct_fock/ukb_direct_c0's own comment for how makeJkOnlyModel/
// makePnofModel/makePccdModel turn this into those two fields, and UkbDirectRotationProblem
// (FullOptimization.cpp) for how the ADAM sub-loop then uses them. Always std::complex<double>,
// like UkbDirectEriSource itself -- this bundle is never meaningful for T = double (NON_REL).
// `h_rkb`/`eri` are the UKB-basis one-electron Hamiltonian and AO integral source, NEVER rotated
// (fixed for the whole calculation); `c0` is the natural-spinor coefficient matrix mapping that
// UKB basis into the SAME basis the caller's `h`/`eri` (runFullOptimization*'s own MO-basis
// arguments) are expressed in, AT THE POINT this call starts.
// RI_4C (C4_SPINOR only): the SAME role as the AO-direct fields above, but building the
// generalized Fock from a pre-built RI 3-center tensor (UKB/UkbFockMatrixRi.h's
// RiDirectEriSource) instead of recomputing AO integrals fresh every ADAM step -- see
// Hessian_opt/RiPnofFock.h/RiJkOnlyFock.h/RiPccdFock.h for the per-functional closures
// makeJkOnlyModel/makePnofModel/makePccdModel build from this when `use_ri` is set. Mutually
// exclusive with the AO-direct path above (`use_ri` selects one or the other; `eri` is simply
// unused/default when `use_ri` is true, and vice versa) -- `h_rkb`/`c0` are shared either way.
struct UkbDirectSource {
  Matrix<std::complex<double>> h_rkb;
  UkbDirectEriSource eri;
  Matrix<std::complex<double>> c0;
  bool use_ri = false;
  RiDirectEriSource ri;
};

struct RdmftOccupationResult {
  std::vector<double> occupations;   // full (n_total) occupation vector
  double electronic_energy = 0.0;
  bool converged = false;
  int iterations = 0;
  std::string warning;  // non-empty: the amplitude solve did not converge ("WARNING: ...")
};

// The functional-specific pieces the macro loop needs, all expressed for
// integrals (h, eri) in the CURRENT orbital basis. Built by makeJkOnlyModel /
// makePnofModel below (the same energy/gradient/occupation optimizer that
// the fixed-orbital occupation optimization in main.cpp uses).
template <typename T, typename Eri = Tensor4<T>>
struct RdmftModel {
  // Electronic energy (no nuclear repulsion) at fixed occupations.
  std::function<double(const Matrix<T>&, const Eri&, const std::vector<double>&)> energy;
  // Orbital-rotation gradient matrix (OrbitalGradient.h's orbitalGradient: g_pq,
  // lower triangle p >= q) at fixed occupations.
  std::function<Matrix<T>(const Matrix<T>&, const Eri&, const std::vector<double>&)> gradient;
  // Re-optimizes the occupation numbers at fixed integrals. `state` is the
  // model's own warm-start variable (JK_only: active occupations; PNOF
  // L-BFGS: gamma angles; PNOF SQP: frontier occupations), updated in place.
  std::function<RdmftOccupationResult(const Matrix<T>&, const Eri&, std::vector<double>&)>
      optimize_occupations;
  // Optional (PNOF): the energy through the Kramers/spin-pair-SYMMETRIC shortcut
  // (Occ_opt/PNOFs.h's pnofElectronicEnergy), valid only while the integrals keep
  // that symmetry. The end-of-run check compares it with `energy`: agreement
  // shows the rotated integrals still have the pairing symmetry.
  std::function<double(const Matrix<T>&, const Eri&, const std::vector<double>&)>
      symmetric_shortcut_energy;
  // Prints a full occupation vector in the SAME format main.cpp uses right after the
  // first occupation optimization (JK_only: index/occupation table, two Kramers columns
  // for X2C; PNOF: one line per geminal, core frozen at 1). Called after the macro loop.
  // One-electron energy of the final state when it is not sum_p n_p h_pp (CASSCF: the active 1-RDM is not diagonal); returns false if unavailable.
  std::function<bool(double&)> one_body_energy;
  std::function<void(const std::vector<double>&, std::ostream&)> print_occupations;
  // Orbital-rotation Hessian-VECTOR product w = H v at fixed occupations, over the SAME pair list
  // `hessianPairIndices(h.rows())` jointOrbitalGradient/the joint Hessian builders use --
  // ROW-based (Hessian_opt/JkOnlyHessian.h's/HartreeExchangeHessian.h's ...JointHessianVector, or
  // a plain per-element sum for real orbitals): v/w never cost more than O(n_pairs) memory, the
  // O(n_pairs^2 x n) element cost is paid on every call (no dense matrix is ever cached) -- this
  // is what Utils/NEO.h's NeoProblem::hessianVector needs. T = double: v/w size = n_pairs (real,
  // t only). T = complex<double>: v/w size = 2*n_pairs (joint [t;y], complex spinors). Works for
  // `Eri = Tensor4<T>` AND `Eri = CholeskyEri<T>` (the underlying element/joint-vector functions
  // only ever touch `eri` through `operator()` and `dim0..dim3()`, which CholeskyEri provides
  // too) -- CHOLESKY TRUE no longer disables NEO.
  std::function<std::vector<double>(const Matrix<T>&, const Eri&, const std::vector<double>&,
                                     const std::vector<double>&)>
      hessian_vector;
  // The SAME computation as `hessian_vector`, but ALWAYS over `Tensor4<T>` regardless of `Eri`
  // (set alongside `hessian_vector` unconditionally). When `Eri = CholeskyEri<T>`,
  // `CholeskyEri::operator()` costs O(n_chol) per element instead of O(1), and a single Newton
  // step's Davidson solve calls `hessian_vector` many times -- NeoOrbitalProblem instead
  // materializes ONE dense Tensor4 per accepted step (`CholeskyEri::toDense()`, O(n_chol n^4),
  // paid once) and calls this field for every one of that step's Hessian-vector products, which
  // are then as cheap as the native-Tensor4 case. When `Eri` already IS `Tensor4<T>` this is the
  // identical computation as `hessian_vector` (kept as a separate field only for a uniform call
  // site in NeoOrbitalProblem, not because the two ever differ there).
  std::function<std::vector<double>(const Matrix<T>&, const Tensor4<T>&, const std::vector<double>&,
                                     const std::vector<double>&)>
      hessian_vector_dense;
  // The DIAGONAL of the Hessian `hessian_vector` applies (size n_pairs for real T, 2*n_pairs -- joint
  // [t;y] -- for complex T), O(n_pairs) element evaluations. NEO's Davidson preconditioner
  // (NeoProblem::hessianDiagonal); `hessian_diagonal_dense` is the always-Tensor4 twin used with
  // NeoOrbitalProblem's dense-tensor cache, exactly like `hessian_vector_dense`.
  std::function<std::vector<double>(const Matrix<T>&, const Eri&, const std::vector<double>&)>
      hessian_diagonal;
  std::function<std::vector<double>(const Matrix<T>&, const Tensor4<T>&, const std::vector<double>&)>
      hessian_diagonal_dense;
  // The DENSE, symmetrized joint orbital-rotation Hessian matrix over the same pair list as `hessian_vector` (size n_pairs
  // for real T, 2*n_pairs -- [t; y] -- for complex T), built element by element from the dense two-electron tensor
  // (Hessian_opt's jkOnlyHessianMatrix / jkOnlyJointHessianMatrix / pnofHessianMatrix / pnofJointHessianMatrix). Used only
  // by the DEBUG saddle-type check of the min-max stage, which diagonalizes it exactly.
  std::function<Matrix<double>(const Matrix<T>&, const Tensor4<T>&, const std::vector<double>&)> hessian_matrix;
  // FUNCTIONAL_DIRECT_4C (C4_SPINOR only): when set, runFullOptimization's ADAM orbital-rotation
  // sub-loop (UkbDirectRotationProblem) builds the generalized Fock from `c_current` (the UKB-basis
  // coefficient matrix AT THE CURRENT trial orbitals, c_current = ukb_direct_c0 * accumulated
  // rotation) and `occupations` DIRECTLY via UKB AO integrals, instead of reading `gradient`/
  // `energy` above (which need a stored, per-step-rotated MO-basis eri). Built by makeJkOnlyModel/
  // makePnofModel/makePccdModel's own `ukb_direct` parameter (a UkbDirectSource, see its own
  // comment); both fields stay default-empty (and runFullOptimization behaves EXACTLY as before)
  // unless that parameter is passed. The energy ADAM needs is NOT read from a separate closure --
  // UkbDirectRotationProblem derives it from the SAME Fock's diagonal via the classic
  // double-counting trace identity E = 0.5 * sum_q [occupations[q]*Re(h_mo(q,q)) + Re(F(q,q))],
  // verified this session against HartreeExchangeGradient.cpp's hartreeExchangeFockMatrix/
  // hartreeExchangeEnergy on random, deliberately NON-symmetric two_rdm_h/x/l1/l2 data (which both
  // PNOF's and pCCD's energy/Fock already go through unchanged, and JK_only's own jkOnlyFockMatrix/
  // jkOnlyEnergy mirror verbatim) -- holds to float precision with or without the l1/l2 term, so no
  // second UKB-direct integral pass is ever needed just to get the energy.
  std::function<Matrix<T>(const Matrix<T>& c_current, const std::vector<double>& occupations)> ukb_direct_fock;
  Matrix<T> ukb_direct_c0;
  // RI_4C only (set alongside `ukb_direct_fock` whenever it was built from `use_ri`'s branch):
  // loosens the start-up cross-check's tolerance against the stored-tensor gradient from the
  // tight 1e-6 absolute (appropriate for FUNCTIONAL_DIRECT_4C's EXACT recomputation of the same
  // integrals) to a 1e-3 RELATIVE bound -- RI is a genuine, deliberate approximation, observed at
  // a consistent ~2e-4 relative level across both PNOF and JK_only (LiH/6-31G, 2026-10-06), so
  // 1e-3 leaves comfortable headroom while still catching a genuinely broken RI build (orders of
  // magnitude off) rather than only ever a float-roundoff-scale one.
  bool ukb_direct_ri = false;
};

// JK_only functionals (Occ_opt/JK_only.h): SQP over the active occupations
// with sum(n) = n_electrons (Occ_opt/OccupationEnergy.h + Utils/SQP.h),
// window [n_inactive_below, n_inactive_below + n_active). `n_frozen` (JK_FROZEN_PAIRS*2):
// the n_frozen spin-orbitals/spinors immediately BELOW n_inactive_below (i.e. indices
// [n_inactive_below - n_frozen, n_inactive_below)) are pinned at EXACTLY occupation 1 (a genuine
// constant, never an SQP variable) rather than the caller's own negative-energy-branch/deep-virtual
// exclusion below THAT -- `n_electrons` here is already NELEC minus those 2*JK_FROZEN_PAIRS frozen
// electrons (the caller's job: main.cpp's buildFunctionalReport computes and validates both).
// `two_columns`: print the occupations as even/odd Kramers pairs side by side (X2C),
// otherwise one orbital per line (NON_REL). `n_negative` (C4_DHF only): MUST equal whatever
// n_negative runFullOptimization/RotationProblem is given -- it only affects which pair list the
// Hessian-vector callbacks capture (via lowerPairs(n_total, n_negative), the SAME pairs()
// RotationProblem/NeoOrbitalProblem then rotate over), not the occupation window itself.
// `ukb_direct` (FUNCTIONAL_DIRECT_4C, C4_SPINOR only): when non-null, sets the returned model's
// `ukb_direct_fock`/`ukb_direct_c0` (see RdmftModel's own comment) from the SAME `functional`/`f_l`
// this call already builds the ordinary `gradient`/`energy` closures from. Default null: every
// other caller is unaffected.
template <typename T, typename Eri = Tensor4<T>>
RdmftModel<T, Eri> makeJkOnlyModel(JkFunctional functional, std::size_t f_l, double n_electrons,
                              std::size_t n_total, std::size_t n_frozen,
                              std::size_t n_inactive_below,
                              std::size_t n_active, bool two_columns = false,
                              std::size_t n_negative = 0,
                              const UkbDirectSource* ukb_direct = nullptr,
                                      std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock = nullptr,
                                      Matrix<T> extra_direct_c0 = Matrix<T>());

// PNOF functionals (Occ_opt/PNOFs.h): `geminals`/`n_core` as built by
// buildPnofGeminals (indices already converted to actual array indices);
// `sqp_occupations` selects the SQP branch (SQP_PNOF_OCC TRUE), otherwise
// L-BFGS over the unconstrained gamma angles. `n_negative`: see makeJkOnlyModel's own comment.
// `ukb_direct`: see makeJkOnlyModel's own comment.
template <typename T, typename Eri = Tensor4<T>>
RdmftModel<T, Eri> makePnofModel(PnofFunctional functional, std::vector<PnofGeminal> geminals,
                            std::size_t n_core, int pnof_subspaces, int pnof_coupling,
                            bool relativistic, bool sqp_occupations, std::size_t n_total,
                            std::size_t n_negative = 0,
                            const UkbDirectSource* ukb_direct = nullptr,
                                      std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock = nullptr,
                                      Matrix<T> extra_direct_c0 = Matrix<T>());

// pCCD (Occ_opt/pCCD.h + Hessian_opt/PccdFock.h), NON_REL (T = double) ONLY for now: unlike
// JK_only/PNOF, pCCD's 2-RDM (D_pq/Q_pq) is NOT a closed-form function of the occupations alone
// -- it depends on the converged t-/z-amplitudes, which must be RE-SOLVED whenever the integrals
// change. `model.optimize_occupations` therefore re-solves the amplitudes at the macro loop's
// (possibly rotated) integrals and caches the resulting PccdRdm (a shared, mutable cache
// captured by every closure) for `model.energy`/`model.gradient` to read -- occupations (hence
// the 2-RDM) stay FIXED during the ADAM/NEO orbital-rotation phase, exactly like PNOF/JK_only's
// own `occ`-only closures, just with the extra RDM state threaded through the cache instead of
// recomputed from `occ` on every call. `state` (the warm start `optimize_occupations` updates in
// place) is the flattened [t; z] amplitude matrices (size 2*n_occ*n_vir), zero-initialized on the
// very first call. No hessian_vector/hessian_matrix/symmetric_shortcut_energy are set (left at
// their empty defaults): NEO falls back to ADAM with a printed note (FullOptSettings' own
// documented behavior for a model with no hessian_vector), and the DEBUG symmetric-shortcut
// cross-check is simply skipped (both already-supported, non-error code paths -- see
// runFullOptimization's own guards). `reps`/`bar`/`n_core`/`n_occ`/`n_vir` are the SAME combined
// (core ++ active-occupied ++ active-virtual) pair lists `buildPccdCoefficients`/`buildPccdFullTwoRdm`
// take, resolved to actual array indices by the caller exactly like PNOF's own geminals.
// `ukb_direct`: see makeJkOnlyModel's own comment -- the closure built here additionally reads the
// SAME shared amplitude cache `optimize_occupations` fills (`cache->rdm`), exactly like `gradient`/
// `energy` above, so it always sees the amplitudes from the most recent occupation
// re-optimization.
template <typename T, typename Eri = Tensor4<T>>
RdmftModel<T, Eri> makePccdModel(std::vector<std::size_t> reps, std::vector<std::size_t> bar,
                                  std::size_t n_core, std::size_t n_occ, std::size_t n_vir,
                                  std::size_t n_total, PccdSettings amplitude_settings,
                                  const UkbDirectSource* ukb_direct = nullptr,
                                      std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&, const PccdRdm&)>
                                          extra_direct_pccd_fock = nullptr,
                                      Matrix<T> extra_direct_c0 = Matrix<T>());

// Exact rotation of the MO integrals into the basis C_new = C_old * U:
// h' = U^dagger h U, eri'(pqrs) = sum conj(U_ap) conj(U_bq) U_cr U_ds
// eri(abcd) (physics notation <ab|cd>, bra legs conjugated) -- four successive one-leg O(n^5) transforms, no Cholesky
// truncation (unlike IntegralRotation.h's rotateIntegrals, whose 1e-10
// decomposition threshold is comparable to the 1e-9 energy tolerance of
// this loop).
template <typename T>
RotatedIntegrals<T> rotateIntegralsExact(const Matrix<T>& h, const Tensor4<T>& eri,
                                         const Matrix<T>& u);

struct FullOptResult {
  bool checks_passed = false;
  bool converged = false;
  int iterations = 0;
  double electronic_energy = 0.0;   // at the final orbitals/occupations
  double gradient_max = 0.0;        // max |g_pq| (p > q) at the final point
  std::vector<double> occupations;  // final full occupation vector
  // Final warm-start variable of the occupation optimizer (JK_only: active occupations; PNOF:
  // frontier occupations for SQP, gamma angles for L-BFGS).
  std::vector<double> occupation_state;
  // Accumulated orbital rotation of the macro loop, C_final = C_start * total_rotation (n x n,
  // stored complex also for real orbitals). EMPTY when the loop did not run (a validation check
  // failed): the orbitals are then the starting ones.
  Matrix<std::complex<double>> total_rotation;
};

// Runs (a) the validation of the ADAM/Kramers-restriction machinery on the
// actual data -- exact rotation vs the Cholesky one, orbital gradient vs
// finite differences of the energy, and (kramers_restricted) occupation
// equality within Kramers pairs, time-reversal symmetry of the gradient
// and of a probe rotation -- and, only if all pass, (b) the macro loop.
// `occupations`/`state` are the result of the occupation optimization
// already done at the starting orbitals. `kramers_restricted` (X2C):
// requires complex T and consecutive Kramers pairs (2k, 2k+1). Progress is
// written to `log`.
// `spin_partner` (real T only, NON_REL): partner[i] = the opposite-spin twin of
// spin-orbital i (block layout: k <-> n_spatial + k). If non-empty the orbital
// optimization is SPIN-RESTRICTED: the gradient entries of the alpha pair (p,q)
// and its beta twin are averaged before every ADAM step (they are equal up to
// roundoff, but ADAM normalizes each entry by its own magnitude and would
// amplify that roundoff into independent alpha/beta steps of size ~ the learning
// rate for redundant rotations), so both spins rotate identically and the
// pair-symmetric energy shortcut of the occupation optimizer stays valid.
// `n_negative` (complex T only, C4_DHF): size of the negative-energy (Dirac sea) branch,
// occupying indices [0, n_negative) -- when > 0, every orbital-rotation PAIR touching one of
// those indices is excluded from the parameter space entirely (never just left at zero
// gradient: dropped from pairs() itself), so the optimizer only ever rotates among the
// positive-energy spinors. This keeps the no-pair approximation exact throughout (the
// negative-energy columns of the accumulated rotation stay bit-for-bit unchanged -- see
// project notes) and turns what would otherwise be Talman (1986)/Saue (ChemPhysChem 2011)'s
// min-max saddle-point characterization of relativistic SCF into an ordinary MINIMIZATION
// (target_order = 0 is then correct for NEO), at the cost of never exploring the -- physically
// spurious, no-pair-violating -- negative-curvature directions that saddle has.
template <typename T, typename Eri = Tensor4<T>>
FullOptResult runFullOptimization(const Matrix<T>& h, const Eri& eri,
                                  const std::vector<double>& occupations,
                                  const std::vector<double>& state, const RdmftModel<T, Eri>& model,
                                  const FullOptSettings& settings, bool kramers_restricted,
                                  double nuclear_repulsion_energy, std::ostream& log,
                                  const std::vector<std::size_t>& spin_partner = {},
                                  std::size_t n_negative = 0);

// Entry points used by main.cpp: same as building the model and calling runFullOptimization, but
// honouring FullOptSettings::cholesky (the dense MO integrals are decomposed into Cholesky vectors
// and the loop runs on them). `spin_partner`/`n_negative` as in runFullOptimization -- `n_negative`
// is what lets C4_DHF pass its own negative-energy branch size once FULL_OPTIMIZATION is wired for
// it, with NON_REL/X2C's default 0 leaving them unaffected.
template <typename T>
FullOptResult runFullOptimizationJk(const Matrix<T>& h, const Tensor4<T>& eri,
                                    const std::vector<double>& occupations,
                                    const std::vector<double>& state, JkFunctional functional,
                                    std::size_t f_l, double n_electrons, std::size_t n_total,
                                    std::size_t n_frozen, std::size_t n_inactive_below,
                                    std::size_t n_active,
                                    bool two_columns, const FullOptSettings& settings,
                                    bool kramers_restricted, double nuclear_repulsion_energy,
                                    std::ostream& log,
                                    const std::vector<std::size_t>& spin_partner = {},
                                    std::size_t n_negative = 0,
                                    const UkbDirectSource* ukb_direct = nullptr,
                                      std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock = nullptr,
                                      Matrix<T> extra_direct_c0 = Matrix<T>());

template <typename T>
FullOptResult runFullOptimizationPnof(const Matrix<T>& h, const Tensor4<T>& eri,
                                      const std::vector<double>& occupations,
                                      const std::vector<double>& state, PnofFunctional functional,
                                      const std::vector<PnofGeminal>& geminals, std::size_t n_core,
                                      int pnof_subspaces, int pnof_coupling, bool relativistic,
                                      bool sqp_occupations, std::size_t n_total,
                                      const FullOptSettings& settings, bool kramers_restricted,
                                      double nuclear_repulsion_energy, std::ostream& log,
                                      const std::vector<std::size_t>& spin_partner = {},
                                      std::size_t n_negative = 0,
                                      const UkbDirectSource* ukb_direct = nullptr,
                                      std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock = nullptr,
                                      Matrix<T> extra_direct_c0 = Matrix<T>());

// makePccdModel + runFullOptimization -- see makePccdModel's own header comment. Now covers
// NON_REL (T = double), X2C_HF and C4_DHF (T = std::complex<double>) alike: `kramers_restricted`/
// `n_negative`/`spin_partner` follow runFullOptimizationPnof's own conventions exactly (the
// no-pair/C4_DHF trim-and-embed below mirrors its n_negative>0 branch, shifting `reps`/`bar` by
// -n_negative instead of a PnofGeminal's `.i`/`.ibar`). Templated over `T` and `Eri`
// (Tensor4/CholeskyEri/SymmetricEri, explicit instantiations in the .cpp for both T=double and
// T=std::complex<double>) -- one template body covers every SCF path, unlike the JK_only/PNOF
// entry points' separate per-Eri overloads (those exist only because PnofGeminal shifting needs
// its own code per call; `reps`/`bar` shifting is generic over T/Eri already).
template <typename T, typename Eri = Tensor4<T>>
FullOptResult runFullOptimizationPccd(const Matrix<T>& h, const Eri& eri,
                                      const std::vector<double>& occupations,
                                      const std::vector<double>& state,
                                      const std::vector<std::size_t>& reps,
                                      const std::vector<std::size_t>& bar, std::size_t n_core,
                                      std::size_t n_occ, std::size_t n_vir, std::size_t n_total,
                                      const PccdSettings& amplitude_settings,
                                      const FullOptSettings& settings, bool kramers_restricted,
                                      double nuclear_repulsion_energy, std::ostream& log,
                                      const std::vector<std::size_t>& spin_partner = {},
                                      std::size_t n_negative = 0,
                                      const UkbDirectSource* ukb_direct = nullptr,
                                      std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&, const PccdRdm&)>
                                          extra_direct_pccd_fock = nullptr,
                                      Matrix<T> extra_direct_c0 = Matrix<T>());


// CASSCF (MCSCF/CasModel.h): the same macro loop with a CI solve in place of the occupation re-optimization. `core`/`active` are index
// lists into the (h, eri) basis (positive-energy block already identified by `n_negative`, exactly like pCCD's reps/bar: the
// loop runs on the trimmed block and the result is embedded back); `n_active_electrons` electrons in |active| spinors;
// `active_spin` (NON_REL only, optional) the alpha/beta label of each active index for the Ms = 0 starting determinant.
// Covers NON_REL / X2C / C4_SPINOR with every Eri type, like runFullOptimizationPccd.
template <typename T, typename Eri = Tensor4<T>>
FullOptResult runFullOptimizationCas(const Matrix<T>& h, const Eri& eri, const std::vector<std::size_t>& core,
                                     const std::vector<std::size_t>& active, std::size_t n_active_electrons,
                                     const std::vector<int>& active_spin, std::size_t n_total,
                                     const FullOptSettings& settings, bool kramers_restricted,
                                     double nuclear_repulsion_energy, std::ostream& log,
                                     const std::vector<std::size_t>& spin_partner = {}, std::size_t n_negative = 0,
                                     const CasciOptions& ci_options = {}, const std::vector<double>* initial_state = nullptr,
                                     bool ci_only = false);

// The same two entry points for integrals that ALREADY are Cholesky vectors (AO vectors transformed to the
// MO basis, Utils/AoCholesky.h): no dense tensor is formed, decomposed or verified here.
template <typename T>
FullOptResult runFullOptimizationJk(const Matrix<T>& h, const CholeskyEri<T>& eri,
                                    const std::vector<double>& occupations,
                                    const std::vector<double>& state, JkFunctional functional,
                                    std::size_t f_l, double n_electrons, std::size_t n_total,
                                    std::size_t n_frozen, std::size_t n_inactive_below,
                                    std::size_t n_active,
                                    bool two_columns, const FullOptSettings& settings,
                                    bool kramers_restricted, double nuclear_repulsion_energy,
                                    std::ostream& log,
                                    const std::vector<std::size_t>& spin_partner = {},
                                    std::size_t n_negative = 0,
                                      const UkbDirectSource* ukb_direct = nullptr,
                                      std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock = nullptr,
                                      Matrix<T> extra_direct_c0 = Matrix<T>());

template <typename T>
FullOptResult runFullOptimizationPnof(const Matrix<T>& h, const CholeskyEri<T>& eri,
                                      const std::vector<double>& occupations,
                                      const std::vector<double>& state, PnofFunctional functional,
                                      const std::vector<PnofGeminal>& geminals, std::size_t n_core,
                                      int pnof_subspaces, int pnof_coupling, bool relativistic,
                                      bool sqp_occupations, std::size_t n_total,
                                      const FullOptSettings& settings, bool kramers_restricted,
                                      double nuclear_repulsion_energy, std::ostream& log,
                                      const std::vector<std::size_t>& spin_partner = {},
                                      std::size_t n_negative = 0,
                                      const UkbDirectSource* ukb_direct = nullptr,
                                      std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock = nullptr,
                                      Matrix<T> extra_direct_c0 = Matrix<T>());

// The same two entry points for integrals that are held as a unique-element store (Utils/SymmetricEri.h): no dense tensor is formed.
template <typename T>
FullOptResult runFullOptimizationJk(const Matrix<T>& h, const SymmetricEri<T>& eri,
                                    const std::vector<double>& occupations,
                                    const std::vector<double>& state, JkFunctional functional,
                                    std::size_t f_l, double n_electrons, std::size_t n_total,
                                    std::size_t n_frozen, std::size_t n_inactive_below,
                                    std::size_t n_active,
                                    bool two_columns, const FullOptSettings& settings,
                                    bool kramers_restricted, double nuclear_repulsion_energy,
                                    std::ostream& log,
                                    const std::vector<std::size_t>& spin_partner = {},
                                    std::size_t n_negative = 0,
                                      const UkbDirectSource* ukb_direct = nullptr,
                                      std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock = nullptr,
                                      Matrix<T> extra_direct_c0 = Matrix<T>());

template <typename T>
FullOptResult runFullOptimizationPnof(const Matrix<T>& h, const SymmetricEri<T>& eri,
                                      const std::vector<double>& occupations,
                                      const std::vector<double>& state, PnofFunctional functional,
                                      const std::vector<PnofGeminal>& geminals, std::size_t n_core,
                                      int pnof_subspaces, int pnof_coupling, bool relativistic,
                                      bool sqp_occupations, std::size_t n_total,
                                      const FullOptSettings& settings, bool kramers_restricted,
                                      double nuclear_repulsion_energy, std::ostream& log,
                                      const std::vector<std::size_t>& spin_partner = {},
                                      std::size_t n_negative = 0,
                                      const UkbDirectSource* ukb_direct = nullptr,
                                      std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock = nullptr,
                                      Matrix<T> extra_direct_c0 = Matrix<T>());

// USE_RI's own FULL_OPTIMIZATION occupation-optimizer extension: the RI-MO Eri entry points
// (UKB/RiMoEri.h's RiMoEri, shared by X2C and C4_SPINOR; NON_REL/NonRelSpinRiMoEri.h's
// RiNonRelSpinMoEri, NON_REL only) -- see Full_opt/FullOptimization.cpp's own definitions for
// why `T` stays a genuine template parameter even though each Eri type only ever makes sense for
// one concrete T.
template <typename T>
FullOptResult runFullOptimizationJk(const Matrix<T>& h, const RiMoEri& eri,
                                    const std::vector<double>& occupations,
                                    const std::vector<double>& state, JkFunctional functional,
                                    std::size_t f_l, double n_electrons, std::size_t n_total,
                                    std::size_t n_frozen, std::size_t n_inactive_below,
                                    std::size_t n_active,
                                    bool two_columns, const FullOptSettings& settings,
                                    bool kramers_restricted, double nuclear_repulsion_energy,
                                    std::ostream& log,
                                    const std::vector<std::size_t>& spin_partner = {},
                                    std::size_t n_negative = 0,
                                      const UkbDirectSource* ukb_direct = nullptr,
                                      std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock = nullptr,
                                      Matrix<T> extra_direct_c0 = Matrix<T>());

template <typename T>
FullOptResult runFullOptimizationPnof(const Matrix<T>& h, const RiMoEri& eri,
                                      const std::vector<double>& occupations,
                                      const std::vector<double>& state, PnofFunctional functional,
                                      const std::vector<PnofGeminal>& geminals, std::size_t n_core,
                                      int pnof_subspaces, int pnof_coupling, bool relativistic,
                                      bool sqp_occupations, std::size_t n_total,
                                      const FullOptSettings& settings, bool kramers_restricted,
                                      double nuclear_repulsion_energy, std::ostream& log,
                                      const std::vector<std::size_t>& spin_partner = {},
                                      std::size_t n_negative = 0,
                                      const UkbDirectSource* ukb_direct = nullptr,
                                      std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock = nullptr,
                                      Matrix<T> extra_direct_c0 = Matrix<T>());

template <typename T>
FullOptResult runFullOptimizationJk(const Matrix<T>& h, const RiNonRelSpinMoEri& eri,
                                    const std::vector<double>& occupations,
                                    const std::vector<double>& state, JkFunctional functional,
                                    std::size_t f_l, double n_electrons, std::size_t n_total,
                                    std::size_t n_frozen, std::size_t n_inactive_below,
                                    std::size_t n_active,
                                    bool two_columns, const FullOptSettings& settings,
                                    bool kramers_restricted, double nuclear_repulsion_energy,
                                    std::ostream& log,
                                    const std::vector<std::size_t>& spin_partner = {},
                                    std::size_t n_negative = 0,
                                      const UkbDirectSource* ukb_direct = nullptr,
                                      std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock = nullptr,
                                      Matrix<T> extra_direct_c0 = Matrix<T>());

template <typename T>
FullOptResult runFullOptimizationPnof(const Matrix<T>& h, const RiNonRelSpinMoEri& eri,
                                      const std::vector<double>& occupations,
                                      const std::vector<double>& state, PnofFunctional functional,
                                      const std::vector<PnofGeminal>& geminals, std::size_t n_core,
                                      int pnof_subspaces, int pnof_coupling, bool relativistic,
                                      bool sqp_occupations, std::size_t n_total,
                                      const FullOptSettings& settings, bool kramers_restricted,
                                      double nuclear_repulsion_energy, std::ostream& log,
                                      const std::vector<std::size_t>& spin_partner = {},
                                      std::size_t n_negative = 0,
                                      const UkbDirectSource* ukb_direct = nullptr,
                                      std::function<Matrix<T>(const Matrix<T>&, const std::vector<double>&)> extra_direct_fock = nullptr,
                                      Matrix<T> extra_direct_c0 = Matrix<T>());

}  // namespace rerdmft

#endif  // RERDMFT_FULLOPTIMIZATION_H

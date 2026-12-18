#include "Input.h"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "StringUtils.h"

namespace rerdmft {

namespace {

// CODATA Bohr radius: 1 Bohr = 0.52917721067 Angstrom. Geometries in the
// input file are given in Angstrom by default (the common convention for a
// readable input format; UNIT_LENGTH BOHR or AU opts out of this) but
// integral evaluation requires atomic units, so atomic coordinates are
// converted to Bohr once the whole file has been parsed and are stored (and
// used everywhere else in the program) in Bohr.
constexpr double kAngstromToBohr = 1.0 / 0.52917721067;

// Parses a boolean value token, accepting an optional '=' before it (with
// or without surrounding whitespace, e.g. "DEBUG True", "DEBUG = True",
// "DEBUG=True") since that reads naturally for a flag like DEBUG.
bool parseBool(std::istringstream& stream, int line_number, const std::string& keyword) {
  std::string token;
  if (!(stream >> token)) {
    throw std::runtime_error("line " + std::to_string(line_number) + ": expected a value after " +
                              keyword);
  }
  if (!token.empty() && token[0] == '=') {
    token.erase(0, 1);
    if (token.empty() && !(stream >> token)) {
      throw std::runtime_error("line " + std::to_string(line_number) +
                                ": expected a value after " + keyword + " =");
    }
  }
  const std::string upper = toUpper(token);
  if (upper == "TRUE" || upper == "1" || upper == "YES") return true;
  if (upper == "FALSE" || upper == "0" || upper == "NO") return false;
  throw std::runtime_error("line " + std::to_string(line_number) + ": invalid boolean value '" +
                            token + "' for " + keyword);
}

// Parses a double value token, accepting an optional '=' before it (with or
// without surrounding whitespace), same as parseBool.
double parseDouble(std::istringstream& stream, int line_number, const std::string& keyword) {
  std::string token;
  if (!(stream >> token)) {
    throw std::runtime_error("line " + std::to_string(line_number) + ": expected a value after " +
                              keyword);
  }
  if (!token.empty() && token[0] == '=') {
    token.erase(0, 1);
    if (token.empty() && !(stream >> token)) {
      throw std::runtime_error("line " + std::to_string(line_number) +
                                ": expected a value after " + keyword + " =");
    }
  }
  try {
    return std::stod(token);
  } catch (const std::exception&) {
    throw std::runtime_error("line " + std::to_string(line_number) +
                              ": invalid floating point value '" + token + "' for " + keyword);
  }
}

// Parses an integer value token, accepting an optional '=' before it (with
// or without surrounding whitespace), same as parseBool/parseDouble.
int parseInt(std::istringstream& stream, int line_number, const std::string& keyword) {
  std::string token;
  if (!(stream >> token)) {
    throw std::runtime_error("line " + std::to_string(line_number) + ": expected a value after " +
                              keyword);
  }
  if (!token.empty() && token[0] == '=') {
    token.erase(0, 1);
    if (token.empty() && !(stream >> token)) {
      throw std::runtime_error("line " + std::to_string(line_number) +
                                ": expected a value after " + keyword + " =");
    }
  }
  try {
    return std::stoi(token);
  } catch (const std::exception&) {
    throw std::runtime_error("line " + std::to_string(line_number) + ": invalid integer value '" +
                              token + "' for " + keyword);
  }
}

}  // namespace

void Input::read(const std::string& filename) {
  std::ifstream file(filename);
  if (!file.is_open()) {
    throw std::runtime_error("could not open input file '" + filename + "'");
  }

  bool has_n_electrons = false;
  bool has_basis_file = false;

  std::string raw_line;
  int line_number = 0;
  while (std::getline(file, raw_line)) {
    ++line_number;
    const std::string line = stripComment(raw_line);
    if (line.empty()) continue;

    std::istringstream iss(line);
    std::string keyword;
    iss >> keyword;
    keyword = toUpper(keyword);

    if (keyword == "NELEC" || keyword == "NELECTRONS") {
      if (!(iss >> n_electrons_)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": expected an integer after " + keyword);
      }
      has_n_electrons = true;
    } else if (keyword == "BASIS") {
      if (!(iss >> basis_file_)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": expected a file name after BASIS");
      }
      has_basis_file = true;
    } else if (keyword == "UNIT_LENGTH") {
      std::string token;
      if (!(iss >> token)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": expected ANGS, BOHR or AU after UNIT_LENGTH");
      }
      unit_length_ = toUpper(token);
      if (unit_length_ != "ANGS" && unit_length_ != "BOHR" && unit_length_ != "AU") {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": UNIT_LENGTH must be ANGS, BOHR or AU");
      }
    } else if (keyword == "DEBUG") {
      debug_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "NON_RELATIVISTIC") {
      non_relativistic_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "C4_SPINOR") {
      c4_spinor_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "X2C") {
      x2c_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "X2C_NORM") {
      x2c_norm_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "HESSIAN_MEAN_FIELD") {
      hessian_mean_field_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "FCIDUMP") {
      fcidump_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "AIMPAC") {
      aimpac_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "PCCD_DEBUG") {
      pccd_debug_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "UCCSD") {
      uccsd_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "GAUNT") {
      gaunt_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "CASSCF") {
      casscf_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "CASSCF_4C_NEG") {
      casscf_4c_neg_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "CASCI") {
      casci_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "HF_RDM") {
      hf_rdm_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "HF_RDM_THRESHOLD") {
      hf_rdm_threshold_ = parseDouble(iss, line_number, keyword);
      if (!(hf_rdm_threshold_ >= 0.0)) throw std::runtime_error("line " + std::to_string(line_number) + ": HF_RDM_THRESHOLD must be non-negative");
      hf_rdm_options_set_ = true;
    } else if (keyword == "HF_RDM_GAUSSIAN") {
      hf_rdm_gaussian_ = parseBool(iss, line_number, keyword);
      hf_rdm_options_set_ = true;
    } else if (keyword == "HF_RDM_MAXMEM") {
      hf_rdm_maxmem_ = parseDouble(iss, line_number, keyword);
      if (!(hf_rdm_maxmem_ > 0.0)) throw std::runtime_error("line " + std::to_string(line_number) + ": HF_RDM_MAXMEM must be positive");
      hf_rdm_options_set_ = true;
    } else if (keyword == "HF_RDM_CNORM1") {
      hf_rdm_cnorm1_ = parseBool(iss, line_number, keyword);
      hf_rdm_options_set_ = true;
    } else if (keyword == "CASSCF_RDM") {
      casscf_rdm_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "FUNCTIONAL_RDM") {
      functional_rdm_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "CASSCF_RDM_THRESHOLD" || keyword == "FUNCTIONAL_RDM_THRESHOLD") {
      const double v = parseDouble(iss, line_number, keyword);
      if (!(v >= 0.0)) throw std::runtime_error("line " + std::to_string(line_number) + ": " + keyword + " must be non-negative");
      (keyword[0] == 'C' ? casscf_rdm_threshold_ : functional_rdm_threshold_) = v;
      (keyword[0] == 'C' ? casscf_rdm_options_set_ : functional_rdm_options_set_) = true;
    } else if (keyword == "CASSCF_RDM_GAUSSIAN" || keyword == "FUNCTIONAL_RDM_GAUSSIAN") {
      (keyword[0] == 'C' ? casscf_rdm_gaussian_ : functional_rdm_gaussian_) = parseBool(iss, line_number, keyword);
      (keyword[0] == 'C' ? casscf_rdm_options_set_ : functional_rdm_options_set_) = true;
    } else if (keyword == "CASSCF_RDM_MAXMEM" || keyword == "FUNCTIONAL_RDM_MAXMEM") {
      const double v = parseDouble(iss, line_number, keyword);
      if (!(v > 0.0)) throw std::runtime_error("line " + std::to_string(line_number) + ": " + keyword + " must be positive");
      (keyword[0] == 'C' ? casscf_rdm_maxmem_ : functional_rdm_maxmem_) = v;
      (keyword[0] == 'C' ? casscf_rdm_options_set_ : functional_rdm_options_set_) = true;
    } else if (keyword == "CASSCF_RDM_CNORM1" || keyword == "FUNCTIONAL_RDM_CNORM1") {
      (keyword[0] == 'C' ? casscf_rdm_cnorm1_ : functional_rdm_cnorm1_) = parseBool(iss, line_number, keyword);
      (keyword[0] == 'C' ? casscf_rdm_options_set_ : functional_rdm_options_set_) = true;
    } else if (keyword == "CASSCF_ELECTRONS") {
      casscf_electrons_ = parseInt(iss, line_number, keyword);
      if (casscf_electrons_ < 2 || casscf_electrons_ % 2 != 0) {
        throw std::runtime_error("line " + std::to_string(line_number) + ": CASSCF_ELECTRONS must be a positive even number");
      }
    } else if (keyword == "CASSCF_SPINORS") {
      casscf_spinors_ = parseInt(iss, line_number, keyword);
      if (casscf_spinors_ < 2 || casscf_spinors_ % 2 != 0 || casscf_spinors_ > 64) {
        throw std::runtime_error("line " + std::to_string(line_number) + ": CASSCF_SPINORS must be an even number between 2 and 64");
      }
    } else if (keyword == "CC_RDM") {
      cc_rdm_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "CC_RDM_2RDM") {
      cc_rdm_2rdm_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "CC_RDM_THRESHOLD") {
      cc_rdm_threshold_ = parseDouble(iss, line_number, keyword);
      if (!(cc_rdm_threshold_ >= 0.0)) {
        throw std::runtime_error("line " + std::to_string(line_number) + ": CC_RDM_THRESHOLD must be non-negative");
      }
    } else if (keyword == "CC_RDM_GAUSSIAN") {
      cc_rdm_gaussian_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "CC_RDM_MAXMEM") {
      cc_rdm_maxmem_ = parseDouble(iss, line_number, keyword);
      if (!(cc_rdm_maxmem_ > 0.0)) throw std::runtime_error("line " + std::to_string(line_number) + ": CC_RDM_MAXMEM must be positive");
    } else if (keyword == "CC_RDM_CNORM1") {
      cc_rdm_cnorm1_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "CC_RELAXED_1RDM") {
      cc_relaxed_1rdm_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "CC_FROZEN_CORE") {
      cc_frozen_core_ = parseInt(iss, line_number, keyword);
      if (cc_frozen_core_ < 0 || cc_frozen_core_ % 2 != 0) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": CC_FROZEN_CORE must be a non-negative even number of spinors");
      }
    } else if (keyword == "CC_MAX_ITERATIONS") {
      cc_max_iterations_ = parseInt(iss, line_number, keyword);
      if (cc_max_iterations_ < 1) {
        throw std::runtime_error("line " + std::to_string(line_number) + ": CC_MAX_ITERATIONS must be >= 1");
      }
    } else if (keyword == "CC_CONVERGENCE") {
      cc_convergence_ = parseDouble(iss, line_number, keyword);
      if (!(cc_convergence_ > 0.0)) {
        throw std::runtime_error("line " + std::to_string(line_number) + ": CC_CONVERGENCE must be positive");
      }
    } else if (keyword == "CC_DIIS_SIZE") {
      cc_diis_size_ = parseInt(iss, line_number, keyword);
    } else if (keyword == "CC_LEVEL_SHIFT") {
      cc_level_shift_ = parseDouble(iss, line_number, keyword);
    } else if (keyword == "MIXING") {
      mixing_ = parseDouble(iss, line_number, keyword);
      if (!(mixing_ > 0.0 && mixing_ <= 1.0)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": MIXING must be in (0, 1]");
      }
    } else if (keyword == "GNOF_FROZEN_DYNAMIC") {
      gnof_frozen_dynamic_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "DIIS") {
      diis_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "DIIS_SIZE") {
      diis_size_ = parseInt(iss, line_number, keyword);
      if (!(diis_size_ >= 2)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": DIIS_SIZE must be at least 2");
      }
    } else if (keyword == "MAX_ITERATIONS") {
      max_iterations_ = parseInt(iss, line_number, keyword);
      if (!(max_iterations_ > 0)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": MAX_ITERATIONS must be positive");
      }
    } else if (keyword == "ENERGY_TOLERANCE") {
      energy_tolerance_ = parseDouble(iss, line_number, keyword);
      if (!(energy_tolerance_ > 0.0)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": ENERGY_TOLERANCE must be positive");
      }
    } else if (keyword == "DENSITY_TOLERANCE") {
      density_tolerance_ = parseDouble(iss, line_number, keyword);
      if (!(density_tolerance_ > 0.0)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": DENSITY_TOLERANCE must be positive");
      }
    } else if (keyword == "CHOLESKY") {
      cholesky_ = parseBool(iss, line_number, keyword);
      cholesky_explicit_ = true;
    } else if (keyword == "ON_DEMAND_ERI") {
      on_demand_eri_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "SCF_DIRECT_4C") {
      scf_direct_4c_ = parseBool(iss, line_number, keyword);
      scf_direct_4c_explicit_ = true;
    } else if (keyword == "FUNCTIONAL_POS_CHO_4C") {
      functional_pos_cho_4c_ = parseBool(iss, line_number, keyword);
      functional_pos_cho_4c_explicit_ = true;
    } else if (keyword == "FUNCTIONAL_DIRECT_4C") {
      functional_direct_4c_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "AUX_BASIS_TYPE") {
      std::string token;
      if (!(iss >> token)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": expected AUTO or PAUTO after AUX_BASIS_TYPE");
      }
      aux_basis_type_ = toUpper(token);
      if (aux_basis_type_ != "AUTO" && aux_basis_type_ != "PAUTO") {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": AUX_BASIS_TYPE must be AUTO or PAUTO");
      }
    } else if (keyword == "USE_RI") {
      use_ri_ = parseBool(iss, line_number, keyword);
      use_ri_explicit_ = true;
    } else if (keyword == "X_LIN_DEP_THRS_L") {
      x_lin_dep_thrs_l_ = parseDouble(iss, line_number, keyword);
      if (!(x_lin_dep_thrs_l_ > 0.0)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": X_LIN_DEP_THRS_L must be positive");
      }
    } else if (keyword == "X_LIN_DEP_THRS_S") {
      x_lin_dep_thrs_s_ = parseDouble(iss, line_number, keyword);
      if (!(x_lin_dep_thrs_s_ > 0.0)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": X_LIN_DEP_THRS_S must be positive");
      }
    } else if (keyword == "CARTESIAN") {
      cartesian_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "PRECONDITION_SMALL_OVERLAP") {
      precondition_small_overlap_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "READ_RESTART") {
      read_restart_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "GAUNT_COMPRESSION_THRESHOLD") {
      gaunt_compression_threshold_ = parseDouble(iss, line_number, keyword);
      if (!(gaunt_compression_threshold_ >= 0.0)) {
        throw std::runtime_error("Input error at line " + std::to_string(line_number) +
                                  ": GAUNT_COMPRESSION_THRESHOLD must be non-negative");
      }
    } else if (keyword == "CHOLESKY_THRESHOLD") {
      cholesky_threshold_ = parseDouble(iss, line_number, keyword);
      if (!(cholesky_threshold_ > 0.0)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": CHOLESKY_THRESHOLD must be positive");
      }
    } else if (keyword == "FUNCTIONAL") {
      std::string token;
      if (!(iss >> token)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": expected a functional name after FUNCTIONAL");
      }
      std::string upper = toUpper(token);
      // MULLER is accepted as a synonym for MBB (Table 1's own name,
      // Muller/Buijse-Baerends) -- the literature commonly calls this
      // functional by either name.
      if (upper == "MULLER") upper = "MBB";
      static const std::vector<std::string> kKnownFunctionals = {
          "SD",    "MBB",   "BBC2",     "CA",    "RHFB",   "CGA",   "ML",
          "MLSIC", "GU",    "POWER",    "MULLER_AS",
          "PNOF5", "PNOF7", "PNOF7S", "GNOF", "GNOFM", "PCCD"};
      if (std::find(kKnownFunctionals.begin(), kKnownFunctionals.end(), upper) ==
          kKnownFunctionals.end()) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": unrecognized FUNCTIONAL '" + token +
                                  "' (expected one of SD, MBB (or MULLER), BBC2, CA, RHFB, CGA, ML, "
                                  "MLSIC, GU, POWER, MULLER_AS, PNOF5, PNOF7, PNOF7S, GNOF, GNOFM, "
                                  "PCCD)");
      }
      functional_ = upper;
      has_functional_ = true;
    } else if (keyword == "TEMPERATURE") {
      temperature_ = parseDouble(iss, line_number, keyword);
      if (!(temperature_ > 0.0)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": TEMPERATURE must be positive");
      }
    } else if (keyword == "OCCUPATION_INIT") {
      std::string token;
      if (!(iss >> token)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": expected a method name after OCCUPATION_INIT");
      }
      const std::string upper = toUpper(token);
      static const std::vector<std::string> kKnownMethods = {"PROPORTIONAL", "FERMI_DIRAC"};
      if (std::find(kKnownMethods.begin(), kKnownMethods.end(), upper) == kKnownMethods.end()) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": unrecognized OCCUPATION_INIT '" + token +
                                  "' (expected one of PROPORTIONAL, FERMI_DIRAC)");
      }
      occupation_init_ = upper;
    } else if (keyword == "FUNCTIONAL_INIT") {
      std::string token;
      if (!(iss >> token)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": expected SCF or CORE after FUNCTIONAL_INIT");
      }
      const std::string upper = toUpper(token);
      if (upper != "SCF" && upper != "CORE") {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": unrecognized FUNCTIONAL_INIT '" + token + "' (expected SCF or CORE)");
      }
      functional_init_ = upper;
    } else if (keyword == "CASSCF_CI_START") {
      std::string token;
      if (!(iss >> token)) {
        throw std::runtime_error("line " + std::to_string(line_number) + ": expected SYMMETRIC or LOWEST after CASSCF_CI_START");
      }
      const std::string upper = toUpper(token);
      if (upper != "SYMMETRIC" && upper != "LOWEST") {
        throw std::runtime_error("line " + std::to_string(line_number) + ": unrecognized CASSCF_CI_START '" + token +
                                  "' (expected SYMMETRIC or LOWEST)");
      }
      casscf_ci_start_ = upper;
    } else if (keyword == "CASSCF_CI_TIME_REVERSAL") {
      casscf_ci_time_reversal_ = parseBool(iss, line_number, keyword);
      casscf_ci_time_reversal_set_ = true;
    } else if (keyword == "CASSCF_CI_STAGNATION") {
      casscf_ci_stagnation_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "CASSCF_CI_KEEP") {
      casscf_ci_keep_ = parseInt(iss, line_number, keyword);
      if (casscf_ci_keep_ < 1 || casscf_ci_keep_ > 16) {
        throw std::runtime_error("line " + std::to_string(line_number) + ": CASSCF_CI_KEEP must be between 1 and 16");
      }
    } else if (keyword == "CASSCF_INIT") {
      std::string token;
      if (!(iss >> token)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": expected SCF or CORE after CASSCF_INIT");
      }
      const std::string upper = toUpper(token);
      if (upper != "SCF" && upper != "CORE") {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": unrecognized CASSCF_INIT '" + token + "' (expected SCF or CORE)");
      }
      casscf_init_ = upper;
    } else if (keyword == "JK_FROZEN_PAIRS") {
      jk_frozen_pairs_ = parseInt(iss, line_number, keyword);
      if (jk_frozen_pairs_ < 0) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": JK_FROZEN_PAIRS must be at least 0");
      }
    } else if (keyword == "JK_ACTIVE_PAIRS") {
      jk_active_pairs_ = parseInt(iss, line_number, keyword);
      if (jk_active_pairs_ < 1) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": JK_ACTIVE_PAIRS must be at least 1");
      }
    } else if (keyword == "PNOF_SUBSPACES") {
      pnof_subspaces_ = parseInt(iss, line_number, keyword);
      if (pnof_subspaces_ < 1) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": PNOF_SUBSPACES must be at least 1");
      }
    } else if (keyword == "PNOF_COUPLING") {
      pnof_coupling_ = parseInt(iss, line_number, keyword);
      if (pnof_coupling_ < 2) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": PNOF_COUPLING must be at least 2");
      }
    } else if (keyword == "SQP_PNOF_OCC") {
      sqp_pnof_occ_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "FULL_OPTIMIZATION") {
      full_optimization_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "MAX_MACRO_ITERATIONS") {
      max_macro_iterations_ = parseInt(iss, line_number, keyword);
      if (!(max_macro_iterations_ > 0)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": MAX_MACRO_ITERATIONS must be positive");
      }
    } else if (keyword == "MACRO_ENERGY_TOLERANCE") {
      macro_energy_tolerance_ = parseDouble(iss, line_number, keyword);
      if (!(macro_energy_tolerance_ > 0.0)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": MACRO_ENERGY_TOLERANCE must be positive");
      }
    } else if (keyword == "ORBITAL_GRADIENT_TOLERANCE") {
      orbital_gradient_tolerance_ = parseDouble(iss, line_number, keyword);
      if (!(orbital_gradient_tolerance_ > 0.0)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": ORBITAL_GRADIENT_TOLERANCE must be positive");
      }
    } else if (keyword == "ORBITAL_OPTIMIZER") {
      std::string token;
      if (!(iss >> token)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": expected ADAM or NEO after ORBITAL_OPTIMIZER");
      }
      orbital_optimizer_ = toUpper(token);
      if (orbital_optimizer_ != "ADAM" && orbital_optimizer_ != "NEO" && orbital_optimizer_ != "ADAM_NEO") {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": ORBITAL_OPTIMIZER must be ADAM, NEO or ADAM_NEO");
      }
    } else if (keyword == "MINMAX_ORBITAL_OPTIMIZER") {
      std::string token;
      if (!(iss >> token)) {
        throw std::runtime_error("line " + std::to_string(line_number) + ": expected ADAM, NEO or ADAM_NEO after MINMAX_ORBITAL_OPTIMIZER");
      }
      minmax_orbital_optimizer_ = toUpper(token);
      if (minmax_orbital_optimizer_ != "ADAM" && minmax_orbital_optimizer_ != "NEO" &&
          minmax_orbital_optimizer_ != "ADAM_NEO") {
        throw std::runtime_error("line " + std::to_string(line_number) + ": MINMAX_ORBITAL_OPTIMIZER must be ADAM, NEO or ADAM_NEO");
      }
    } else if (keyword == "NEO_MAX_ITERATIONS") {
      neo_max_iterations_ = parseInt(iss, line_number, keyword);
      if (!(neo_max_iterations_ > 0)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": NEO_MAX_ITERATIONS must be positive");
      }
    } else if (keyword == "ADAM_NEO_SWITCH_TOLERANCE") {
      adam_neo_switch_tolerance_ = parseDouble(iss, line_number, keyword);
      if (!(adam_neo_switch_tolerance_ > 0.0)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": ADAM_NEO_SWITCH_TOLERANCE must be positive");
      }
    } else if (keyword == "ADAM_NEO_INITIAL_ADAM_ITERATIONS") {
      adam_neo_initial_adam_iterations_ = parseInt(iss, line_number, keyword);
      if (adam_neo_initial_adam_iterations_ < 0) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": ADAM_NEO_INITIAL_ADAM_ITERATIONS must be non-negative");
      }
    } else if (keyword == "ADAM_NEO_MIN_ADAM_ITERATIONS") {
      adam_neo_min_adam_iterations_ = parseInt(iss, line_number, keyword);
      if (adam_neo_min_adam_iterations_ < 0) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": ADAM_NEO_MIN_ADAM_ITERATIONS must be non-negative");
      }
    } else if (keyword == "NEO_DAVIDSON_STAGNATION_WINDOW") {
      neo_stagnation_window_ = parseInt(iss, line_number, keyword);
      if (neo_stagnation_window_ < 0) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": NEO_DAVIDSON_STAGNATION_WINDOW must be non-negative (0 disables the rule)");
      }
    } else if (keyword == "NEO_DAVIDSON_STAGNATION_MIN_ITERATIONS") {
      neo_stagnation_min_iterations_ = parseInt(iss, line_number, keyword);
      if (neo_stagnation_min_iterations_ < 0) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": NEO_DAVIDSON_STAGNATION_MIN_ITERATIONS must be non-negative");
      }
    } else if (keyword == "NEO_DAVIDSON_STAGNATION_FACTOR") {
      neo_stagnation_factor_ = parseDouble(iss, line_number, keyword);
      if (!(neo_stagnation_factor_ > 0.0)) {
        throw std::runtime_error("line " + std::to_string(line_number) + ": NEO_DAVIDSON_STAGNATION_FACTOR must be positive");
      }
    } else if (keyword == "CHECK_HESS_NEO") {
      check_hess_neo_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "FIXED_OCCUPANCIES") {
      fixed_occupancies_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "READ_OCCUPANCIES") {
      read_occupancies_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "FULL_OPTIMIZATION_4C_NEG") {
      full_optimization_4c_neg_ = parseBool(iss, line_number, keyword);
    } else if (keyword == "PCCD_FROZEN_PAIRS") {
      pccd_frozen_pairs_ = parseInt(iss, line_number, keyword);
      if (pccd_frozen_pairs_ < 0) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": PCCD_FROZEN_PAIRS must be at least 0");
      }
    } else if (keyword == "PCCD_ACTIVE_PAIRS") {
      pccd_active_pairs_ = parseInt(iss, line_number, keyword);
      if (pccd_active_pairs_ < 1) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": PCCD_ACTIVE_PAIRS must be at least 1");
      }
    } else if (keyword == "PCCD_AMPLITUDE_SOLVER") {
      std::string token;
      if (!(iss >> token)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": expected NEWTON, LBFGS, DIIS, KRYLOV or LM after PCCD_AMPLITUDE_SOLVER");
      }
      pccd_amplitude_solver_ = toUpper(token);
      if (pccd_amplitude_solver_ != "NEWTON" && pccd_amplitude_solver_ != "LBFGS" && pccd_amplitude_solver_ != "DIIS" &&
          pccd_amplitude_solver_ != "KRYLOV" && pccd_amplitude_solver_ != "LM") {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": PCCD_AMPLITUDE_SOLVER must be NEWTON, LBFGS, DIIS, KRYLOV or LM");
      }
    } else if (keyword == "PCCD_AMPLITUDE_GUESS") {
      std::string token;
      if (!(iss >> token)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": expected ZERO, MP2 or PNOF after PCCD_AMPLITUDE_GUESS");
      }
      pccd_amplitude_guess_ = toUpper(token);
      if (pccd_amplitude_guess_ != "ZERO" && pccd_amplitude_guess_ != "MP2" && pccd_amplitude_guess_ != "PNOF") {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": PCCD_AMPLITUDE_GUESS must be ZERO, MP2 or PNOF");
      }
    } else if (keyword == "SPEED_OF_LIGHT") {
      speed_of_light_ = parseDouble(iss, line_number, keyword);
      if (!(speed_of_light_ > 0.0)) {
        throw std::runtime_error("line " + std::to_string(line_number) +
                                  ": SPEED_OF_LIGHT must be positive");
      }
    } else if (keyword == "GEOMETRY") {
      geometry_.clear();
      while (std::getline(file, raw_line)) {
        ++line_number;
        const std::string geom_line = stripComment(raw_line);
        if (geom_line.empty()) continue;
        if (toUpper(geom_line) == "END") break;

        std::istringstream geom_iss(geom_line);
        Atom atom;
        if (!(geom_iss >> atom.symbol >> atom.x >> atom.y >> atom.z)) {
          throw std::runtime_error(
              "line " + std::to_string(line_number) +
              ": expected '<symbol> <x> <y> <z>' in GEOMETRY block");
        }
        geometry_.push_back(atom);
      }
    } else {
      throw std::runtime_error("line " + std::to_string(line_number) +
                                ": unrecognized keyword '" + keyword + "'");
    }
  }

  if (!has_n_electrons) {
    throw std::runtime_error("missing required keyword NELEC");
  }
  if (!has_basis_file) {
    throw std::runtime_error("missing required keyword BASIS");
  }
  if (geometry_.empty()) {
    throw std::runtime_error("missing or empty GEOMETRY block");
  }
  if (fcidump_ && !non_relativistic_) {
    throw std::runtime_error("FCIDUMP TRUE requires NON_RELATIVISTIC TRUE (the only case currently supported)");
  }
  if (fcidump_ && !has_functional_ && !casscf_) {
    throw std::runtime_error("FCIDUMP TRUE requires FUNCTIONAL or CASSCF (there is otherwise no optimized orbital order to write)");
  }
  if (read_occupancies_ && !has_functional_) {
    throw std::runtime_error("READ_OCCUPANCIES TRUE requires FUNCTIONAL (there are otherwise no occupations to read into)");
  }
  // Smart-conditional defaults: SCF_DIRECT_4C/FUNCTIONAL_POS_CHO_4C default to TRUE, but only in
  // the specific cases where they're actually applicable and non-conflicting -- an input that
  // never mentions either keyword at all (the overwhelming majority: every NON_REL/X2C-only run,
  // and every C4_SPINOR run combined with READ_RESTART/DEBUG/HESSIAN_MEAN_FIELD or no FUNCTIONAL)
  // keeps working exactly as before, with no explicit override needed. An EXPLICIT TRUE against
  // one of those conflicts still hits the throws right below, unchanged -- this only changes what
  // happens when the keyword is left unset.
  if (!scf_direct_4c_explicit_) {
    scf_direct_4c_ = c4_spinor_ && !read_restart_ && !debug_ && !hessian_mean_field_;
  }
  if (!functional_pos_cho_4c_explicit_) {
    functional_pos_cho_4c_ = c4_spinor_ && has_functional_;
  }
  // USE_RI: smart default TRUE -- the project's own preferred kernel whenever it is actually
  // applicable (at least one of NON_RELATIVISTIC/X2C/C4_SPINOR) and the user has not ALREADY
  // expressed a preference for a different two-electron representation, explicitly, via any of
  // CHOLESKY/SCF_DIRECT_4C/FUNCTIONAL_DIRECT_4C (an explicit TRUE for the latter two; CHOLESKY
  // defers on either explicit value, since even an explicit CHOLESKY FALSE is a deliberate choice
  // of the dense path) -- or via DEBUG/HESSIAN_MEAN_FIELD/FULL_OPTIMIZATION_4C_NEG/
  // ORBITAL_OPTIMIZER NEO, none of which RI supports (same restrictions as before, just checked
  // here too so the smart default never silently picks something that would throw right below).
  // READ_RESTART is no longer in this list: main.cpp's READ_RESTART branch builds its own RI
  // aux basis/3-center tensor fresh at the CURRENT geometry (never anything cached from the
  // restart file) and feeds it through the exact same RiNonRelSpinMoEri/RiMoEri/UkbDirectSource
  // machinery the non-restart path uses, so a potential-energy-curve scan (run one geometry, keep
  // RESTART.*, change the geometry, set READ_RESTART TRUE) now gets RI too, by default, just like
  // every other run. An EXPLICIT USE_RI TRUE against any of the unsupported combinations below
  // still hits the throws right there, unchanged -- this only changes what happens when USE_RI is
  // left unset.
  if (!use_ri_explicit_) {
    use_ri_ = (non_relativistic_ || x2c_ || c4_spinor_) && !cholesky_explicit_ &&
              !debug_ && !hessian_mean_field_ && !functional_direct_4c_ &&
              !(scf_direct_4c_explicit_ && scf_direct_4c_);
  }
  // Valid for any of NON_RELATIVISTIC/X2C/C4_SPINOR (independently -- a run combining more than
  // one, e.g. the common NON_RELATIVISTIC + X2C + C4_SPINOR comparison pattern, gets RI for ALL
  // of the ones that are set). For C4_SPINOR specifically, it is a second, mutually exclusive
  // alternative to SCF_DIRECT_4C for the SAME thing (how the C4_DHF SCF loop itself builds its
  // Fock matrices) -- an explicit SCF_DIRECT_4C TRUE alongside it is an ambiguous request and
  // throws; SCF_DIRECT_4C's own smart DEFAULT (not an explicit TRUE) is silently overridden
  // instead, since USE_RI is the more specific, explicitly requested choice.
  if (cc_rdm_ && !uccsd_) {
    throw std::runtime_error("CC_RDM TRUE requires UCCSD TRUE (the density matrices are built from the UCCSD amplitudes)");
  }
  if (cc_relaxed_1rdm_ && !cc_rdm_) {
    throw std::runtime_error("CC_RELAXED_1RDM TRUE requires CC_RDM TRUE (the relaxation adds the Z-vector response to the Lambda 1-RDM)");
  }
  if (gaunt_) {
    if (!c4_spinor_) throw std::runtime_error("GAUNT TRUE requires C4_SPINOR TRUE (the Gaunt interaction only exists at the 4-component level)");
    // Every representation carries the Gaunt term: dense, Cholesky (signed vectors), RI ((LS|P) channels), SCF_DIRECT_4C and
    // FUNCTIONAL_DIRECT_4C (integral-direct kernels), READ_RESTART, DEBUG, HESSIAN_MEAN_FIELD.
  }
  if (pccd_amplitude_guess_ == "PNOF" && !read_restart_) {
    throw std::runtime_error("PCCD_AMPLITUDE_GUESS PNOF requires READ_RESTART TRUE (it builds t from the PNOF occupations of the restart file)");
  }
  if (functional_init_ == "CORE") {
    if (!has_functional_) {
      throw std::runtime_error("FUNCTIONAL_INIT CORE requires a FUNCTIONAL (it selects the functional stage's starting orbitals)");
    }
    if (read_restart_) {
      throw std::runtime_error("FUNCTIONAL_INIT CORE with READ_RESTART TRUE is not supported (the restart file supplies the orbitals)");
    }
    if (debug_ || hessian_mean_field_) {
      throw std::runtime_error("FUNCTIONAL_INIT CORE is not supported together with DEBUG/HESSIAN_MEAN_FIELD (they validate or build on the HF orbitals)");
    }
  }
  if (uccsd_) {
    if (!(non_relativistic_ || x2c_ || c4_spinor_)) {
      throw std::runtime_error("UCCSD TRUE requires at least one of NON_RELATIVISTIC/X2C/C4_SPINOR TRUE (it runs on their SCF reference)");
    }
    if (read_restart_) {
      throw std::runtime_error("UCCSD TRUE with READ_RESTART TRUE is not supported (UCCSD runs on a converged SCF reference)");
    }
  }
  if (hf_rdm_options_set_ && !hf_rdm_) throw std::runtime_error("HF_RDM_* settings require HF_RDM TRUE");
  if (hf_rdm_ && read_restart_) throw std::runtime_error("HF_RDM with READ_RESTART TRUE is not supported (the HF density comes from the SCF)");
  if (casscf_rdm_options_set_ && !casscf_rdm_) throw std::runtime_error("CASSCF_RDM_* settings require CASSCF_RDM TRUE");
  if (functional_rdm_options_set_ && !functional_rdm_) throw std::runtime_error("FUNCTIONAL_RDM_* settings require FUNCTIONAL_RDM TRUE");
  if (casscf_rdm_ && !casscf_) throw std::runtime_error("CASSCF_RDM TRUE requires CASSCF TRUE");
  if (functional_rdm_ && !has_functional_) throw std::runtime_error("FUNCTIONAL_RDM TRUE requires a FUNCTIONAL");
  if ((casscf_rdm_ || functional_rdm_) && read_restart_) {
    throw std::runtime_error("CASSCF_RDM/FUNCTIONAL_RDM with READ_RESTART TRUE is not supported yet (the RDM files are written by the SCF-start runs)");
  }
  if (casscf_4c_neg_ && !casscf_) throw std::runtime_error("CASSCF_4C_NEG TRUE requires CASSCF TRUE");
  if (casci_ && !casscf_) {
    throw std::runtime_error("CASCI TRUE requires CASSCF TRUE (it defines the active space and the starting orbitals; CASCI then stops after the first CI solve)");
  }
  if ((casscf_electrons_ > 0 || casscf_spinors_ > 0 || casscf_init_ != "SCF" || casscf_ci_start_ != "SYMMETRIC" ||
       casscf_ci_time_reversal_set_ || casscf_ci_stagnation_ || casscf_ci_keep_ != 4) && !casscf_) {
    throw std::runtime_error("CASSCF_ELECTRONS/CASSCF_SPINORS/CASSCF_INIT/CASSCF_CI_* require CASSCF TRUE");
  }
  if (casscf_ && casscf_ci_time_reversal_set_ && casscf_ci_time_reversal_ && !(x2c_ || c4_spinor_)) {
    throw std::runtime_error("CASSCF_CI_TIME_REVERSAL TRUE needs complex spinors (X2C or C4_SPINOR)");
  }
  if (casscf_ && casscf_init_ == "CORE" && (debug_ || hessian_mean_field_)) {
    throw std::runtime_error("CASSCF_INIT CORE is not supported together with DEBUG/HESSIAN_MEAN_FIELD (they validate or build on the HF orbitals)");
  }
  if (casscf_) {
    if (!(non_relativistic_ || x2c_ || c4_spinor_)) {
      throw std::runtime_error("CASSCF TRUE requires at least one of NON_RELATIVISTIC/X2C/C4_SPINOR TRUE (it starts from their SCF orbitals)");
    }
    if (has_functional_ || uccsd_) {
      throw std::runtime_error("CASSCF TRUE is mutually exclusive with FUNCTIONAL and UCCSD (run them as separate calculations)");
    }
    if (full_optimization_ || full_optimization_4c_neg_) {
      throw std::runtime_error("CASSCF TRUE does not combine with FULL_OPTIMIZATION/FULL_OPTIMIZATION_4C_NEG (it has its own orbital optimization; use CASSCF_4C_NEG for its min-max stage)");
    }
    if (casscf_4c_neg_ && !c4_spinor_) throw std::runtime_error("CASSCF_4C_NEG TRUE requires C4_SPINOR TRUE");
    if (casscf_4c_neg_ && casci_) throw std::runtime_error("CASCI TRUE has no orbital optimization, so CASSCF_4C_NEG TRUE does not apply");
    if (read_restart_ && casscf_init_ == "CORE") {
      throw std::runtime_error("CASSCF_INIT CORE with READ_RESTART TRUE is not supported (the restart file supplies the orbitals)");
    }
    if (read_restart_ && (debug_ || hessian_mean_field_)) {
      throw std::runtime_error("CASSCF with READ_RESTART TRUE is not supported together with DEBUG/HESSIAN_MEAN_FIELD");
    }
    if (casscf_electrons_ == 0 || casscf_spinors_ == 0) {
      throw std::runtime_error("CASSCF TRUE requires CASSCF_ELECTRONS and CASSCF_SPINORS");
    }
    if (casscf_electrons_ > casscf_spinors_) {
      throw std::runtime_error("CASSCF_ELECTRONS cannot exceed CASSCF_SPINORS");
    }
    if (casscf_electrons_ > n_electrons_ || (n_electrons_ - casscf_electrons_) % 2 != 0) {
      throw std::runtime_error("CASSCF_ELECTRONS must not exceed NELEC, and NELEC - CASSCF_ELECTRONS (the core electrons) must be even");
    }
  }
  if (use_ri_ && !(non_relativistic_ || x2c_ || c4_spinor_)) {
    throw std::runtime_error(
        "USE_RI TRUE requires at least one of NON_RELATIVISTIC/X2C/C4_SPINOR TRUE (there is "
        "otherwise no SCF loop for it to change)");
  }
  if (use_ri_ && debug_) {
    throw std::runtime_error(
        "USE_RI TRUE with DEBUG TRUE is not supported (DEBUG's dense-vs-Cholesky/RI comparisons need an actual "
        "dense two-electron tensor, which USE_RI never builds)");
  }
  if (use_ri_ && hessian_mean_field_) {
    throw std::runtime_error(
        "USE_RI TRUE with HESSIAN_MEAN_FIELD TRUE is not supported (HESSIAN_MEAN_FIELD needs an actual dense "
        "two-electron tensor, which USE_RI never builds)");
  }
  if (use_ri_ && c4_spinor_ && scf_direct_4c_explicit_ && scf_direct_4c_) {
    throw std::runtime_error(
        "USE_RI TRUE and an explicit SCF_DIRECT_4C TRUE are two different, mutually exclusive SCF kernels -- set "
        "SCF_DIRECT_4C FALSE explicitly (or leave it unset) to use USE_RI there");
  }
  if (use_ri_ && c4_spinor_) {
    scf_direct_4c_ = false;  // USE_RI takes over the C4_DHF SCF loop's own Fock build instead (main.cpp's dispatch).
  }
  if (scf_direct_4c_ && !c4_spinor_) {
    throw std::runtime_error("SCF_DIRECT_4C TRUE requires C4_SPINOR TRUE (it only replaces the C4_DHF/C4_SPINOR Fock build)");
  }
  if (scf_direct_4c_ && read_restart_) {
    throw std::runtime_error(
        "SCF_DIRECT_4C TRUE with READ_RESTART TRUE is not yet supported (the restart branch has its own, separate "
        "dense/Cholesky Fock-build logic that SCF_DIRECT_4C has not been wired into)");
  }
  if (scf_direct_4c_ && debug_) {
    throw std::runtime_error(
        "SCF_DIRECT_4C TRUE with DEBUG TRUE is not supported (DEBUG's dense-vs-Cholesky comparison needs an actual "
        "dense two-electron tensor, which SCF_DIRECT_4C never builds)");
  }
  if (scf_direct_4c_ && hessian_mean_field_) {
    throw std::runtime_error(
        "SCF_DIRECT_4C TRUE with HESSIAN_MEAN_FIELD TRUE is not supported (HESSIAN_MEAN_FIELD needs an actual dense "
        "two-electron tensor, which SCF_DIRECT_4C never builds)");
  }
  if (functional_pos_cho_4c_ && !c4_spinor_) {
    throw std::runtime_error(
        "FUNCTIONAL_POS_CHO_4C TRUE requires C4_SPINOR TRUE (it only replaces the C4_DHF/C4_SPINOR "
        "FUNCTIONAL OPTIMIZATION's positive-energy MO Cholesky-vector build)");
  }
  if (functional_pos_cho_4c_ && !has_functional_) {
    throw std::runtime_error(
        "FUNCTIONAL_POS_CHO_4C TRUE requires FUNCTIONAL (there is otherwise no FUNCTIONAL OPTIMIZATION step "
        "to build positive-energy MO Cholesky vectors for)");
  }
  // No CHOLESKY requirement: with CHOLESKY TRUE, FUNCTIONAL_POS_CHO_4C fuses RkbCholesky::build +
  // rkbCholeskyToMo (see main.cpp); with CHOLESKY FALSE it is a harmless no-op -- the dense
  // two-electron tensor path (buildC4SpinorEri + rkbMoTwoElectronSymmetric) already never touches
  // RkbCholesky's AO-basis vectors at all, including for FULL_OPTIMIZATION_4C_NEG (its own dense
  // MINMAX fallback, c4_mo_sym/full_sym_factory in main.cpp).
  if (functional_direct_4c_ && !c4_spinor_) {
    throw std::runtime_error(
        "FUNCTIONAL_DIRECT_4C TRUE requires C4_SPINOR TRUE (it only replaces the C4_DHF/C4_SPINOR "
        "ADAM orbital-rotation sub-loop's gradient/energy source)");
  }
  if (functional_direct_4c_ && !has_functional_) {
    throw std::runtime_error(
        "FUNCTIONAL_DIRECT_4C TRUE requires FUNCTIONAL (there is otherwise no FUNCTIONAL "
        "OPTIMIZATION/FULL_OPTIMIZATION step for it to change)");
  }
  if (functional_direct_4c_ && !full_optimization_) {
    throw std::runtime_error(
        "FUNCTIONAL_DIRECT_4C TRUE requires FULL_OPTIMIZATION TRUE (there is otherwise no ADAM "
        "orbital-rotation sub-loop for it to change)");
  }
  if (functional_direct_4c_ && full_optimization_4c_neg_) {
    throw std::runtime_error(
        "FUNCTIONAL_DIRECT_4C TRUE with FULL_OPTIMIZATION_4C_NEG TRUE is not supported (the min-max "
        "stage always needs NEO with a Hessian-vector callback, which the UKB-direct path does not "
        "have yet)");
  }
  if (functional_direct_4c_ &&
      (orbital_optimizer_ == "NEO" || orbital_optimizer_ == "ADAM_NEO")) {
    throw std::runtime_error(
        "FUNCTIONAL_DIRECT_4C TRUE with ORBITAL_OPTIMIZER " + orbital_optimizer_ +
        " is not supported yet (no UKB-direct orbital-rotation Hessian exists for NEO to use) -- "
        "use ORBITAL_OPTIMIZER ADAM (the default) instead");
  }
  // USE_RI automatically extends to FUNCTIONAL + FULL_OPTIMIZATION's ADAM orbital-rotation
  // sub-loop too, for every active method (NON_RELATIVISTIC/X2C/C4_SPINOR), with NO separate
  // keyword needed. Same restrictions as FUNCTIONAL_DIRECT_4C, for the identical reason (no
  // RI-based orbital-rotation Hessian exists yet either), plus an explicit conflict check against
  // FUNCTIONAL_DIRECT_4C itself (two different, mutually exclusive strategies for the SAME
  // C4_SPINOR ADAM sub-loop).
  if (use_ri_ && functional_direct_4c_) {
    throw std::runtime_error(
        "USE_RI TRUE and FUNCTIONAL_DIRECT_4C TRUE are two different, mutually exclusive strategies for "
        "the SAME ADAM orbital-rotation sub-loop -- set FUNCTIONAL_DIRECT_4C FALSE (or leave it unset) "
        "to use USE_RI there instead");
  }
  // USE_RI + FULL_OPTIMIZATION_4C_NEG: previously blocked ("the min-max stage always needs NEO
  // with a Hessian-vector callback, which the RI-based path does not have yet"), now open -- NEO
  // has an RI-based Hessian-vector (see the note below), and `ri_dhf_mo_eri`/`ri_c4_mo_eri_r`
  // (main.cpp) are ALREADY built over the FULL, untrimmed RKB space (needed for the ground-state
  // path's own `positiveBlock` trim), so no separate untrimmed-rebuild factory is even needed --
  // unlike CHOLESKY's own `full_chol_factory`, which must rebuild from scratch since its
  // ground-state vectors are trimmed/recompressed at build time. Min-max only ever runs under
  // C4_SPINOR regardless (main.cpp gates it on `label=="C4_DHF"`), so this has no effect for a
  // NON_RELATIVISTIC/X2C-only run either way. See [[project-ri-hessian-neo-design]] Stage 7.
  // NON_RELATIVISTIC/C4_SPINOR/X2C all now have an RI-based orbital-rotation Hessian-vector --
  // NON_RELATIVISTIC via RiNonRelSpinMoEri (its spin-selection rule embedded as a block-diagonal
  // B, exact, not an approximation), C4_SPINOR/X2C via RiMoEri (X2C reuses the exact same
  // UkbDirectSource/RiMoEri machinery C4_SPINOR does). See
  // [[project-ri-hessian-neo-design]] Stages 5-6. No remaining USE_RI+NEO/ADAM_NEO restriction
  // for any of the three methods.
  // Applied here, after the whole file is parsed, so UNIT_LENGTH may appear before or after
  // GEOMETRY: "BOHR"/"AU" coordinates are already atomic units, no conversion needed.
  if (unit_length_ == "ANGS") {
    for (Atom& atom : geometry_) {
      atom.x *= kAngstromToBohr;
      atom.y *= kAngstromToBohr;
      atom.z *= kAngstromToBohr;
    }
  }
}

void Input::print(std::ostream& out) const {
  const std::ios_base::fmtflags saved_flags = out.flags();
  const std::streamsize saved_precision = out.precision();
  out << std::defaultfloat << std::setprecision(10);
  const auto flag = [](bool value) { return value ? "TRUE" : "FALSE"; };
  const auto line = [&out](const char* name) -> std::ostream& {
    return out << "  " << std::left << std::setw(22) << name << std::right << " ";
  };

  out << "Input variables (current status):\n";
  line("NELEC") << n_electrons_ << "\n";
  line("BASIS") << basis_file_ << "\n";
  line("UNIT_LENGTH") << unit_length_ << "\n";
  line("DEBUG") << flag(debug_) << "\n";
  line("NON_RELATIVISTIC") << flag(non_relativistic_) << "\n";
  line("C4_SPINOR") << flag(c4_spinor_) << "\n";
  line("X2C") << flag(x2c_) << "\n";
  line("X2C_NORM") << flag(x2c_norm_) << "\n";
  line("HESSIAN_MEAN_FIELD") << flag(hessian_mean_field_) << "\n";
  line("FCIDUMP") << flag(fcidump_) << "\n";
  line("AIMPAC") << flag(aimpac_) << "\n";
  line("UCCSD") << flag(uccsd_) << "\n";
  line("GAUNT") << flag(gaunt_) << "\n";
  line("CASSCF") << flag(casscf_) << "\n";
  line("CASSCF_4C_NEG") << flag(casscf_4c_neg_) << "\n";
  line("CASCI") << flag(casci_) << "\n";
  line("HF_RDM") << flag(hf_rdm_) << "\n";
  line("HF_RDM_THRESHOLD") << hf_rdm_threshold_ << "\n";
  line("HF_RDM_GAUSSIAN") << flag(hf_rdm_gaussian_) << "\n";
  line("HF_RDM_MAXMEM") << hf_rdm_maxmem_ << "\n";
  line("HF_RDM_CNORM1") << flag(hf_rdm_cnorm1_) << "\n";
  line("CASSCF_RDM") << flag(casscf_rdm_) << "\n";
  line("CASSCF_RDM_THRESHOLD") << casscf_rdm_threshold_ << "\n";
  line("CASSCF_RDM_GAUSSIAN") << flag(casscf_rdm_gaussian_) << "\n";
  line("CASSCF_RDM_MAXMEM") << casscf_rdm_maxmem_ << "\n";
  line("CASSCF_RDM_CNORM1") << flag(casscf_rdm_cnorm1_) << "\n";
  line("FUNCTIONAL_RDM") << flag(functional_rdm_) << "\n";
  line("FUNCTIONAL_RDM_THRESHOLD") << functional_rdm_threshold_ << "\n";
  line("FUNCTIONAL_RDM_GAUSSIAN") << flag(functional_rdm_gaussian_) << "\n";
  line("FUNCTIONAL_RDM_MAXMEM") << functional_rdm_maxmem_ << "\n";
  line("FUNCTIONAL_RDM_CNORM1") << flag(functional_rdm_cnorm1_) << "\n";
  line("CASSCF_ELECTRONS") << casscf_electrons_ << "\n";
  line("CASSCF_SPINORS") << casscf_spinors_ << "\n";
  line("CASSCF_INIT") << casscf_init_ << "\n";
  line("CASSCF_CI_START") << casscf_ci_start_ << "\n";
  line("CASSCF_CI_TIME_REVERSAL") << (casscf_ci_time_reversal_set_ ? flag(casscf_ci_time_reversal_) : std::string("AUTO (TRUE for X2C/C4_SPINOR)")) << "\n";
  line("CASSCF_CI_STAGNATION") << flag(casscf_ci_stagnation_) << "\n";
  line("CASSCF_CI_KEEP") << casscf_ci_keep_ << "\n";
  line("CC_RDM") << flag(cc_rdm_) << "\n";
  line("CC_RDM_2RDM") << flag(cc_rdm_2rdm_) << "\n";
  line("CC_RDM_THRESHOLD") << cc_rdm_threshold_ << "\n";
  line("CC_RDM_GAUSSIAN") << flag(cc_rdm_gaussian_) << "\n";
  line("CC_RDM_MAXMEM") << cc_rdm_maxmem_ << "\n";
  line("CC_RDM_CNORM1") << flag(cc_rdm_cnorm1_) << "\n";
  line("CC_RELAXED_1RDM") << flag(cc_relaxed_1rdm_) << "\n";
  line("CC_FROZEN_CORE") << cc_frozen_core_ << "\n";
  line("CC_MAX_ITERATIONS") << cc_max_iterations_ << "\n";
  line("CC_CONVERGENCE") << cc_convergence_ << "\n";
  line("CC_DIIS_SIZE") << cc_diis_size_ << "\n";
  line("CC_LEVEL_SHIFT") << cc_level_shift_ << "\n";
  line("MIXING") << mixing_ << "\n";
  line("GNOF_FROZEN_DYNAMIC") << flag(gnof_frozen_dynamic_) << "\n";
  line("DIIS") << flag(diis_) << "\n";
  line("DIIS_SIZE") << diis_size_ << "\n";
  line("MAX_ITERATIONS") << max_iterations_ << "\n";
  line("ENERGY_TOLERANCE") << energy_tolerance_ << "\n";
  line("DENSITY_TOLERANCE") << density_tolerance_ << "\n";
  line("CHOLESKY") << flag(cholesky_) << "\n";
  line("ON_DEMAND_ERI") << flag(on_demand_eri_) << "\n";
  line("SCF_DIRECT_4C") << flag(scf_direct_4c_) << "\n";
  line("FUNCTIONAL_POS_CHO_4C") << flag(functional_pos_cho_4c_) << "\n";
  line("FUNCTIONAL_DIRECT_4C") << flag(functional_direct_4c_) << "\n";
  line("AUX_BASIS_TYPE") << aux_basis_type_ << "\n";
  line("USE_RI") << flag(use_ri_) << "\n";
  line("X_LIN_DEP_THRS_L") << x_lin_dep_thrs_l_ << "\n";
  line("X_LIN_DEP_THRS_S") << x_lin_dep_thrs_s_ << "\n";
  line("CARTESIAN") << flag(cartesian_) << "\n";
  line("PRECONDITION_SMALL_OVERLAP") << flag(precondition_small_overlap_) << "\n";
  line("CHOLESKY_THRESHOLD") << cholesky_threshold_ << "\n";
  line("GAUNT_COMPRESSION_THRESHOLD") << gaunt_compression_threshold_ << "\n";
  line("READ_RESTART") << flag(read_restart_) << "\n";
  line("FUNCTIONAL") << functional_ << (has_functional_ ? "" : " (default; not set in input)")
                      << "\n";
  line("TEMPERATURE") << temperature_ << "\n";
  line("OCCUPATION_INIT") << occupation_init_ << "\n";
  line("FUNCTIONAL_INIT") << functional_init_ << "\n";
  line("JK_FROZEN_PAIRS") << jk_frozen_pairs_ << "\n";
  line("JK_ACTIVE_PAIRS") << jk_active_pairs_
                           << (jk_active_pairs_ < 0 ? " (default; all remaining orbitals)" : "")
                           << "\n";
  line("PNOF_SUBSPACES") << pnof_subspaces_ << "\n";
  line("PNOF_COUPLING") << pnof_coupling_ << "\n";
  line("SQP_PNOF_OCC") << flag(sqp_pnof_occ_) << "\n";
  line("FULL_OPTIMIZATION") << flag(full_optimization_) << "\n";
  line("MAX_MACRO_ITERATIONS") << max_macro_iterations_ << "\n";
  line("MACRO_ENERGY_TOLERANCE") << macro_energy_tolerance_ << "\n";
  line("ORBITAL_GRADIENT_TOLERANCE") << orbital_gradient_tolerance_ << "\n";
  line("ORBITAL_OPTIMIZER") << orbital_optimizer_ << "\n";
  line("MINMAX_ORBITAL_OPTIMIZER") << minmax_orbital_optimizer_ << "\n";
  line("NEO_MAX_ITERATIONS") << neo_max_iterations_ << "\n";
  line("ADAM_NEO_SWITCH_TOLERANCE") << adam_neo_switch_tolerance_ << "\n";
  line("ADAM_NEO_INITIAL_ADAM_ITERATIONS") << adam_neo_initial_adam_iterations_ << "\n";
  line("ADAM_NEO_MIN_ADAM_ITERATIONS") << adam_neo_min_adam_iterations_ << "\n";
  line("NEO_DAVIDSON_STAGNATION_WINDOW") << neo_stagnation_window_ << "\n";
  line("NEO_DAVIDSON_STAGNATION_MIN_ITERATIONS") << neo_stagnation_min_iterations_ << "\n";
  line("NEO_DAVIDSON_STAGNATION_FACTOR") << neo_stagnation_factor_ << "\n";
  line("CHECK_HESS_NEO") << flag(check_hess_neo_) << "\n";
  line("FIXED_OCCUPANCIES") << flag(fixed_occupancies_) << "\n";
  line("READ_OCCUPANCIES") << flag(read_occupancies_) << "\n";
  line("FULL_OPTIMIZATION_4C_NEG") << flag(full_optimization_4c_neg_) << "\n";
  line("SPEED_OF_LIGHT") << speed_of_light_ << "\n";
  line("PCCD_FROZEN_PAIRS") << pccd_frozen_pairs_ << "\n";
  line("PCCD_ACTIVE_PAIRS") << pccd_active_pairs_
                             << (pccd_active_pairs_ < 0 ? " (default; all remaining orbitals)" : "")
                             << "\n";
  line("PCCD_AMPLITUDE_SOLVER") << pccd_amplitude_solver_ << "\n";
  line("PCCD_DEBUG") << flag(pccd_debug_) << "\n";
  line("PCCD_AMPLITUDE_GUESS") << pccd_amplitude_guess_ << "\n";

  out.flags(saved_flags);
  out.precision(saved_precision);
}

}  // namespace rerdmft

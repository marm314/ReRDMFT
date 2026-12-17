#ifndef RERDMFT_UTILS_GAUNTMODE_H
#define RERDMFT_UTILS_GAUNTMODE_H

namespace rerdmft {

// Process-wide switch, set once by main.cpp right after the input is read: TRUE when the run's 4-component two-electron integrals
// include the Gaunt interaction (GAUNT TRUE). The geminal-representative shortcuts of the PNOF family (Occ_opt/PNOFs.cpp) evaluate
// the Hartree, exchange and pairing integrals of a geminal pair from ONE representative orbital per geminal and rely on Coulomb-only
// Kramers relations (e.g. J(i,jbar) = J(i,j): a Kramers partner has the same charge density). The Gaunt term is current-current:
// J_G(i,jbar) = -J_G(i,j), <i ibar|j jbar>_G = -K_G(i,j), and the Kramers-partner transition integral <i ibar|ibar i>_G is nonzero.
// With this flag the shortcuts evaluate those integrals literally (still exact for Coulomb, where they reduce to the old values).
// A process-wide flag cannot be lost through the many copies/rotations/trims of the integral containers; Coulomb-only code paths are
// bit-for-bit unchanged while it is FALSE.
inline bool& gauntMode() {
  static bool mode = false;
  return mode;
}

}  // namespace rerdmft

#endif  // RERDMFT_UTILS_GAUNTMODE_H

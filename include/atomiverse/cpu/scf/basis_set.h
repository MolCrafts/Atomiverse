/// @file cpu/scf/basis_set.h
/// @brief Public basis-set identifier for Gaussian methods.
///
/// Atom lists, shell lists, and integral packs are **not** public types —
/// they are private workspace inside concrete methods (`RHF`, `UHF`, …).
#pragma once

#include "atomiverse/cpu/scf/basis_data/basis_table.h"

namespace ATV::cpu::scf
{

/// @brief Identifier for a Gaussian basis set.
enum class BasisSet
{
    STO3G,               ///< Minimal STO-3G (s/sp). Production baseline.
    Pople631G,           ///< 6-31G split-valence (no polarization).
    Pople631Gs,          ///< 6-31G* (d polarization on heavy atoms).
    Pople631pGs,         ///< 6-31+G* (heavy-atom diffuse sp + d polarization).
    Def2SVP,             ///< def2-SVP (Ahlrichs split-valence polarized).
    Def2TZVP,            ///< def2-TZVP (triple-zeta).
    AugCcPVDZ,           ///< aug-cc-pVDZ (Dunning DZ + diffuse augmentation).
    CcPVDZ,              ///< cc-pVDZ (Dunning DZ). Table covers H and O.
    Def2TZVPPD,          ///< def2-TZVPPD (diffuse triple-zeta with polarization).
    Def2TZVPPDCartesian, ///< Same def2-TZVPPD contractions in Cartesian AOs.
    MINIX,               ///< Spherical minimal basis for HF-3c (H–Xe).
    Def2MSVP,            ///< Spherical def2-mSVP with automatic def2-ECP for Rb–La and Hf–Rn.
    Def2mTZVP,           ///< Spherical def2-mTZVP orbitals for B97-3c (H–Yb, Hf–Rn and Th–Lr).
};

/// @brief Human-readable name for a BasisSet (logs / reports).
[[nodiscard]] const char* basis_set_name(BasisSet basis);

/// @brief Identifier for a density-fitting auxiliary basis set.
///
/// Only the def2 **universal JKFIT** family is available; it serves both `RI::J` and `RI::JK`. The
/// exchange fit (RI-K) requires it (a Coulomb-only JFIT basis leaves K errors an order of magnitude
/// above the μHa/atom target; Weigend, PCCP 4, 4285 (2002), DOI 10.1039/B204199P). For the Coulomb fit
/// alone it costs a slightly larger auxiliary dimension at the same accuracy (Weigend, PCCP 8, 1057
/// (2006), DOI 10.1039/b515623h).
enum class AuxBasis
{
    Def2JKFIT, ///< def2 universal JKFIT (Weigend 2002); spherical, ≤ g.
};

/// @brief Human-readable name for an AuxBasis (logs / error messages).
/// @param aux Auxiliary-basis identifier.
/// @return Name, e.g. "def2-universal-jkfit".
[[nodiscard]] const char* aux_basis_name(AuxBasis aux);

/// @brief Angular convention the basis set is defined with.
///
/// STO-3G / 6-31G / 6-31G* / 6-31+G* are Cartesian (6d by definition);
/// MINIX / def2-SVP / def2-mSVP / def2-mTZVP / def2-TZVP / def2-TZVPPD / aug-cc-pVDZ / cc-pVDZ are spherical (5d/7f).
/// Def2TZVPPDCartesian retains all Cartesian components (6d/10f/15g).
/// cc-pVDZ is tabulated for H and O. Throws on an
/// unknown enum value.
/// @param basis Basis-set identifier.
/// @return The defining convention (no fallback).
[[nodiscard]] basis_data::AngularConvention angular_convention(BasisSet basis);

} // namespace ATV::cpu::scf

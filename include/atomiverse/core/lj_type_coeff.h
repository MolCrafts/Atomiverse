/// @file core/lj_type_coeff.h
/// @brief Backend-neutral type-pair coefficient rows for typed nonbonded LJ.
///
/// Both backends (`cpu::PairLJCut`, `cpu::PairLJCutCoulLong`,
/// `cuda::PairLJCut`, `cuda::PairLJCutCoulLong`) take the same rows and
/// complete them with one table builder (`core/lj_type_table.h`), so a
/// coefficient list means the same Hamiltonian on either backend.
#pragma once

#include <optional>

namespace ATV
{

/// @brief Rule for unlisted 12-6 pairs. Mix σ and the two effective LJ cutoffs independently.
enum class LJCutMix : unsigned char
{
    arithmetic, ///< Lorentz–Berthelot, arithmetic lengths and geometric depth.
    geometric,  ///< Geometric lengths and depth.
    sixthpower  ///< Waldman–Hagler, sixth-power lengths and size-corrected depth.
};

/// @brief One Lennard-Jones type-pair coefficient row in public units.
///
/// A row given for `(i, i)` is a diagonal; a row for `(i, j)`, `i != j`, is an
/// explicit cross term that overrides mixing. Rows are symmetric in `(i, j)`.
struct LJTypeCoeff
{
    int type_i{};     ///< First atom type (Frame `kAtom_type` value).
    int type_j{};     ///< Second atom type.
    double epsilon{}; ///< Well depth [eV].
    double sigma{};   ///< Length scale [Å].
    /// Per-pair LJ cutoff [Å]. Unset on an explicit row means the style's
    /// global cutoff; a pair that has no row at all mixes its cutoff
    /// from the two diagonal cutoffs using the style's mixing rule.
    std::optional<double> cutoff = std::nullopt;
};

/// @brief One force-shifted r⁻⁴ attraction row in public units.
///
/// U(r) = −S [ (σ/r)⁴ − (σ/r_c)⁴ + 4 (σ/r_c)⁴ (r/r_c − 1) ] for r < r_c, else
/// 0, so U(r_c) = F(r_c) = 0. An ATV-native term, used for e.g. a
/// Li⁺–ether-oxygen solvation well in coarse-grained polymer electrolytes. Rows
/// are symmetric in `(i, j)`; a pair without a row has no r⁻⁴ term (no mixing).
struct R4TypeCoeff
{
    int type_i;      ///< First atom type (Frame `kAtom_type` value).
    int type_j;      ///< Second atom type.
    double strength; ///< Well strength S [eV]; S > 0 attracts.
    double sigma;    ///< Length scale σ [Å].
    double cutoff;   ///< Cutoff r_c [Å] of this term.
};

} // namespace ATV

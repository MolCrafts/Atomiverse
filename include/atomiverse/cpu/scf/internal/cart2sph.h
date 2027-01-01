/// @file cpu/scf/internal/cart2sph.h
/// @brief CartToSph — per-shell Cartesian→real-spherical AO transform matrices.
///
/// Two closely related matrices per angular momentum l ≤ kMaxL:
///
///   - `matrix(l)` — the coefficients of the common convention: s/p are
///     identities, d through h carry the real-Y_lm normalization. They are real solid
///     harmonics in the m = −l..+l ordering (Schlegel & Frisch, Int. J. Quantum
///     Chem. 54, 83 (1995), DOI 10.1002/qua.560540202; Helgaker–Jørgensen–Olsen
///     ch. 6) and are pinned to 1e-12 by tests/cpu/scf/internal/test_cart2sph.cpp.
///
///   - `block(l)` — the same transform expressed in THIS engine's Cartesian
///     convention (each Cartesian component unit-normalized by `ShellList`):
///     block(l) = D(l) · matrix(l), where the diagonal
///     D_i = √(4π (2lx−1)!!(2ly−1)!!(2lz−1)!! / (2l+1)!!) absorbs the
///     double-factorial normalization ratio between components (√3 between
///     d_xx and d_xy — the classic pitfall). Sandwiching the unit-normalized
///     Cartesian overlap with block(l) yields exactly the spherical overlap.
///
/// The h matrix reorders normalized solid harmonics to the same signed m
/// convention as the tabulated d, f and g matrices.
#pragma once

#include "atomiverse/cpu/scf/cart.h"

#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{

/// @brief Cartesian→spherical transform matrices for shells with l ≤ 5
///        (orbital and auxiliary bases).
class CartToSph
{
  public:
    /// @brief Build the transform tables (constructor computes block(l) from
    ///        matrix(l) by absorbing the double-factorial diagonal).
    CartToSph();

    /// @brief Coefficients of the common convention, (l+1)(l+2)/2 × (2l+1).
    /// @param l Angular momentum (0..5); throws std::out_of_range above.
    /// @return Coefficient matrix; s and p are identities [dimensionless].
    [[nodiscard]] const xt::xtensor<double, 2>& matrix(int l) const;

    /// @brief Engine-convention transform (unit-normalized Cartesian AOs),
    ///        (l+1)(l+2)/2 × (2l+1).
    /// @param l Angular momentum (0..5); throws std::out_of_range above.
    /// @return D(l)·matrix(l) — sandwiching the engine's Cartesian matrices
    ///         with this block yields the spherical-basis matrices
    ///         [dimensionless].
    [[nodiscard]] const xt::xtensor<double, 2>& block(int l) const;

  private:
    xt::xtensor<double, 2> matrix_[kMaxL + 1];
    xt::xtensor<double, 2> block_[kMaxL + 1];
};

} // namespace ATV::cpu::scf::internal

/// @file cpu/multiscale/internal/classical_nonbonded.h
/// @brief Classical LJ (+ optional Coulomb) for the ONIOM low level.
#pragma once

#include <span>
#include <unordered_map>
#include <vector>

#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Shifted 12-6 LJ of the whole system less that of its model region.
///
/// Used as ONIOM \(E_{\mathrm{low}}\). Walks the published half list; a pair
/// counts through its nearest image. Coulomb (if enabled) uses `kAtom_charge`
/// and the same pairs.
class ClassicalNonbonded
{
  public:
    /// @param lj Type-pair / diagonal LJ table (Lorentz–Berthelot fill).
    /// @param cutoff Nonbonded cutoff [Å].
    /// @param with_coulomb When true, add \(k q_i q_j / r\) among the same pairs.
    ClassicalNonbonded(const std::vector<LJTypeCoeff>& lj, double cutoff, bool with_coulomb = false);

    /// @brief Low-level energies [eV].
    struct Energies
    {
        double real = 0;  ///< All pairs.
        double model = 0; ///< Pairs with both atoms in the model region.
    };

    /// @brief Both energies, and the forces of `real - model` when requested.
    /// @param ctx Frame, run units and the published half list.
    /// @param in_model Binary membership per owned row, or empty for the full sum alone.
    /// @param forces_requested Accumulate forces [eV/Å].
    /// @throws std::runtime_error without a half list that covers the cutoff.
    Energies launch(const LaunchContext& ctx, std::span<const int> in_model, bool forces_requested) const;

    bool with_coulomb() const { return with_coulomb_; }
    double cutoff() const { return cutoff_; }

  private:
    struct PairParam
    {
        double eps = 0;
        double sigma = 0;
    };
    std::unordered_map<std::uint64_t, PairParam> table_;
    double cutoff_ = 0;
    double cutoff2_ = 0;
    bool with_coulomb_ = false;

    static std::uint64_t key_(int ti, int tj)
    {
        const int a = ti < tj ? ti : tj;
        const int b = ti < tj ? tj : ti;
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) | static_cast<std::uint32_t>(b);
    }
    PairParam lookup_(int ti, int tj) const;
};

} // namespace ATV::cpu::multiscale::internal

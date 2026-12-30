/// @file cpu/bias/harmonic_bias.h
/// @brief HarmonicBias — U = ½ k (ξ−ξ0)², F = −k(ξ−ξ0) ∇ξ.
#pragma once

#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "atomiverse/core/role.h"
#include "atomiverse/cpu/bias/collective_variable.h"
#include "atomiverse/cpu/bias/coordination_cv.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::bias
{

class RmsdCV;

/// @brief Harmonic restraint. Built-in distance, angle, dihedral, coordination and RMSD CVs also
/// contribute the requested virial. The signed torsion displacement is unwrapped.
class HarmonicBias : public cpu::Bias
{
  public:
    /// @param cv Owned CV (must outlive only via ownership here).
    /// @param k Force constant [run energy / CV-unit²].
    /// @param center Bias centre ξ0 [CV unit].
    HarmonicBias(std::unique_ptr<CollectiveVariable> cv, double k, double center);

    /// @brief Restrain the smooth number of contacts on a single rank.
    /// @param cv Coordination switch in run length units.
    /// @param k Positive stiffness [run energy].
    /// @param center Target contact count [dimensionless].
    HarmonicBias(CoordinationCV cv, double k, double center);

    /// @brief Inspect the coordinate owned by this window.
    /// @return A read-only pointer valid for the lifetime of the window.
    [[nodiscard]] std::variant<const CollectiveVariable*, const CoordinationCV*> cv() const noexcept
    {
        if (const auto* contacts = std::get_if<CoordinationCV>(&cv_))
            return contacts;
        return std::get<OwnedCV>(cv_).get();
    }
    /// @brief Window stiffness.
    /// @return Force constant [run energy / CV-unit²].
    [[nodiscard]] double k() const noexcept { return k_; }
    /// @brief Window center.
    /// @return Target coordinate [CV unit].
    [[nodiscard]] double center() const noexcept { return center_; }

    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override
    {
        return std::get_if<CoordinationCV>(&cv_);
    }
    [[nodiscard]] bool requires_full_frame() const override { return as_neighbor_consumer() != nullptr; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;

    [[nodiscard]] std::string name() const override { return "harmonic_bias"; }
    /* role via Potential/kind base */

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    [[nodiscard]] double last_cv() const { return last_cv_; }
    [[nodiscard]] double last_bias_energy() const { return last_u_; }

  private:
    using OwnedCV = std::unique_ptr<CollectiveVariable>;
    std::variant<OwnedCV, CoordinationCV> cv_;
    double k_;
    double center_;
    std::vector<double> grad_;
    template <class CV>
    void launch_impl(const LaunchContext& ctx);
    using Compact = void (HarmonicBias::*)(const LaunchContext&);
    Compact compact_ = nullptr;
    const RmsdCV* rmsd_ = nullptr;
    void invalidate_inputs(InputChange /*unused*/, const BuildContext& /*ctx*/) override;
    double last_cv_ = 0.0;
    double last_u_ = 0.0;
};

} // namespace ATV::cpu::bias

/// @file cpu/bias/harmonic_bias.h
/// @brief Harmonic restraints on a point, an interval or a single bound.
#pragma once

#include <concepts>
#include <memory>
#include <optional>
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
/// contribute the requested virial. Torsion differences are direct by default.
class HarmonicBias : public cpu::Bias
{
  public:
    /// @brief Restrain the CV to a point.
    /// @param cv Owned collective variable.
    /// @param k Positive force constant [run energy / CV-unit²].
    /// @param center Bias centre ξ0 [CV unit].
    /// @param periodic For DihedralCV only, use the nearest displacement in (−π, π] radians.
    template <std::same_as<bool> Periodic = bool>
    HarmonicBias(std::unique_ptr<CollectiveVariable> cv, double k, double center, Periodic periodic = false);

    /// @brief Restrain the CV to an interval with at least one finite endpoint.
    /// @param cv Owned collective variable.
    /// @param k Positive force constant [run energy / CV-unit²].
    /// @param lower Inclusive lower bound [CV unit], or std::nullopt.
    /// @param upper Inclusive upper bound [CV unit], greater than lower, or std::nullopt.
    HarmonicBias(std::unique_ptr<CollectiveVariable> cv, double k, std::optional<double> lower,
                 std::optional<double> upper);

    /// @brief Restrain the smooth number of contacts on a single rank.
    /// @param cv Coordination switch in run length units.
    /// @param k Positive stiffness [run energy].
    /// @param center Target contact count [dimensionless].
    HarmonicBias(CoordinationCV cv, double k, double center);

    /// @brief Inspect the coordinate owned by this window.
    /// @return A read-only pointer valid for the lifetime of the window.
    [[nodiscard]] std::variant<const CollectiveVariable*, const CoordinationCV*> cv() const
    {
        if (const auto* contacts = std::get_if<CoordinationCV>(&cv_))
            return contacts;
        return std::get<OwnedCV>(cv_).get();
    }
    /// @brief Window stiffness.
    /// @return Force constant [run energy / CV-unit²].
    [[nodiscard]] double k() const noexcept { return k_; }
    /// @brief Point target, reduced modulo 2π for a periodic torsion.
    /// @return Target coordinate [CV unit].
    /// @throws std::domain_error For an interval or a one-sided restraint.
    [[nodiscard]] double center() const;

    /// @return Lower bound or point center [CV unit], if present.
    [[nodiscard]] std::optional<double> lower() const { return lower_; }
    /// @return Upper bound or point center [CV unit], if present.
    [[nodiscard]] std::optional<double> upper() const { return upper_; }

    /// @brief Whether the bias wraps torsion differences. The measured CV stays signed.
    [[nodiscard]] bool periodic() const { return periodic_; }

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
    friend class HarmonicWindows;
    using OwnedCV = std::unique_ptr<CollectiveVariable>;
    std::variant<OwnedCV, CoordinationCV> cv_;
    double k_;
    std::optional<double> lower_;
    std::optional<double> upper_;
    bool periodic_ = false;
    std::vector<double> grad_;
    template <class CV>
    void launch_impl(const LaunchContext& ctx);
    using Compact = void (HarmonicBias::*)(const LaunchContext&);
    Compact compact_ = nullptr;
    const RmsdCV* rmsd_ = nullptr;
    void invalidate_inputs(InputChange /*unused*/, const BuildContext& /*ctx*/) override;
    double displacement(double value);
    double last_cv_ = 0.0;
    double last_u_ = 0.0;
};

/// @brief Sum tagged harmonic windows in one force stage, sharing tag resolution.
class HarmonicWindows final : public cpu::Bias
{
  public:
    /// @brief Retain each window and update its individual diagnostics on launch.
    /// @param windows Nonempty sequence of built-in distance, angle or dihedral restraints.
    /// @throws std::invalid_argument For empty input, null entries, derived biases or unsupported CVs.
    explicit HarmonicWindows(std::vector<std::shared_ptr<HarmonicBias>> windows);

    /// @brief Inspect the retained windows and their latest diagnostics.
    /// @return Original windows in evaluation order, including repeated entries.
    [[nodiscard]] const std::vector<std::shared_ptr<HarmonicBias>>& windows() const { return windows_; }

    [[nodiscard]] std::string name() const override { return "harmonic_windows"; }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

  private:
    void resolve(const Frame& frame);
    std::vector<std::shared_ptr<HarmonicBias>> windows_;
    struct Entry
    {
        HarmonicBias* window{};
        int count{};
        int rows[4]{};
    };
    std::vector<Entry> entries_;
    TagIndex rows_;
    std::uint64_t revision_ = 0;
};

} // namespace ATV::cpu::bias

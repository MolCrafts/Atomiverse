/// @file cpu/dynamics/fix_spring_self.h
#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::md
{

/// @brief Harmonic springs to individual initial unwrapped positions.
///
/// Selection and origins persist across continued Verlet runs. Each spring
/// contributes K |d|² / 2 to potential energy and no virial, where d is the
/// displacement projected onto the requested Cartesian axes.
class FixSpringSelf final : public cpu::Bias
{
  public:
    /// @brief Linear stiffness schedule on the absolute Verlet clock.
    struct Ramp
    {
        double stop;  ///< Final stiffness [run energy / length²].
        BigInt first; ///< First step of the ramp.
        BigInt last;  ///< Final step of the ramp.
    };

    /// @brief Define the springs for one live trajectory.
    /// @param K Positive stiffness [run energy / length²].
    /// @param direction Cartesian axes (xyz, xy, xz, yz, x, y or z).
    /// @param type_id Initial Frame atom type, or all atoms if omitted.
    explicit FixSpringSelf(double K, const std::string& direction = "xyz", std::optional<int> type_id = std::nullopt);

    /// @brief Ramp the stiffness linearly over an absolute Verlet step interval.
    /// The endpoint values hold outside the interval, including on force refresh.
    /// @param K Nonnegative initial stiffness [run energy / length²].
    /// @param K_stop Nonnegative final stiffness [run energy / length²].
    /// @param first First step of the ramp (at least zero).
    /// @param last Final step of the ramp (greater than first).
    /// @param direction Cartesian axes (xyz, xy, xz, yz, x, y or z).
    /// @param type_id Initial Frame atom type, or all atoms if omitted.
    FixSpringSelf(double K, double K_stop, BigInt first, BigInt last, const std::string& direction = "xyz",
                  std::optional<int> type_id = std::nullopt);

    /// @brief Identify the component.
    /// @return Diagnostic name.
    [[nodiscard]] std::string name() const override { return "fix_spring_self"; }
    /// @brief Schedule after physical forces.
    /// @return Verlet post-force binding.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, 100)};
    }
    /// @brief Request stable atom identity across spatial sorting.
    /// @return True for every selection.
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    /// @brief Snapshot selected unwrapped positions.
    /// @param ctx Initial Frame and runtime.
    void build(const BuildContext& ctx) override;
    /// @brief Include springs in the initial kick.
    /// @param ctx Force evaluation context.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    /// @brief Accumulate spring energy and requested forces.
    /// @param ctx Current Frame and force request.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release the trajectory's references.
    /// @param ctx Ending run.
    void destroy(const DestroyContext& ctx) override;
    /// @brief Read the configured stiffness schedule.
    /// @return Final stiffness and step interval, or nullopt for constant stiffness.
    [[nodiscard]] const std::optional<Ramp>& ramp() const noexcept { return ramp_; }
    /// @brief Read the latest spring contribution.
    /// @return Energy in run units.
    [[nodiscard]] double last_energy() const noexcept { return energy_; }

  private:
    const double k_;
    const std::optional<Ramp> ramp_;
    const std::optional<int> type_;
    const std::array<bool, 3> axes_;
    std::array<std::vector<double>, 3> origin_;
    std::vector<TagInt> tags_;
    std::vector<int> rows_;
    std::uint64_t revision_ = 0;
    bool contiguous_ = false;
    const Context* owner_ = nullptr;
    double energy_ = 0;
};
} // namespace ATV::cpu::md

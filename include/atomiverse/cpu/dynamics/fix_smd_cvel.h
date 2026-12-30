/// @file cpu/dynamics/fix_smd_cvel.h
#pragma once

#include "atomiverse/core/binding.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"
#include "atomiverse/cpu/component/timestep_protocol.h"
#include <array>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace ATV::cpu::md
{
/// @brief Constant-velocity spring from an unwrapped center of mass to an anchor or another group.
/// Setup and each Verlet step advance the target once. All quantities use run units.
class FixSmdCvel final : public cpu::Bias, public cpu::TimestepConsumer
{
  public:
    /// @brief Start a tether with target equal to the initial projected radius.
    /// @param K Positive stiffness [energy/length²].
    /// @param velocity Signed target speed [length/time].
    /// @param anchor Cartesian position [length], nullopt excludes an axis.
    /// @param r0 Nonnegative offset added to the target [length].
    /// @param type_id Select this initial atom type instead of a group mask.
    /// @param group_mask Select atoms sharing any of these positive bits. Supply kAtomGroupMask
    /// with one nonnegative ColDType::Int per atom and the kColMigrate flag.
    /// Omit both selectors for all atoms.
    /// @param mode Steering law, must be "cvel".
    FixSmdCvel(double K, double velocity, std::array<std::optional<double>, 3> anchor, double r0 = 0,
               std::optional<int> type_id = std::nullopt, std::optional<int> group_mask = std::nullopt,
               const std::string& mode = "cvel");
    /// @brief Omit a component or track the instantaneous group separation on it.
    enum class Axis
    {
        disabled,
        automatic
    };
    /// @brief Initial displacement components [length] or an Axis choice in x,y,z order.
    using Direction = std::array<std::variant<Axis, double>, 3>;

    /// @brief Couple two disjoint groups. The initial displacement norm sets the first target.
    /// @param K Positive stiffness [energy/length²].
    /// @param velocity Signed target speed [length/time].
    /// @param group_mask Positive membership bits of group A. Supply kAtomGroupMask
    /// with one nonnegative ColDType::Int per atom and the kColMigrate flag.
    /// @param couple_mask Positive membership bits of group B in the same column.
    /// @param direction Numeric components evolve with the target, automatic ones track B minus A.
    /// @param r0 Nonnegative equilibrium residual length [length].
    /// @param mode Steering law, must be "cvel".
    FixSmdCvel(double K, double velocity, int group_mask, int couple_mask, Direction direction, double r0 = 0,
               const std::string& mode = "cvel");
    /// @brief Identify the bias.
    /// @return Diagnostic name.
    [[nodiscard]] std::string name() const override { return "fix_smd_cvel"; }
    /// @brief Schedule after physical forces.
    /// @return Verlet post-force binding.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, 100)};
    }
    /// @brief Request identity tracking for sparse selections.
    /// @return True when selecting by type or group.
    [[nodiscard]] bool requires_tag_index() const override { return type_ || group_mask_; }
    /// @brief Participate in timestep negotiation.
    /// @return This consumer.
    TimestepConsumer* as_timestep_consumer() override { return this; }
    /// @brief Require the integrator clock.
    /// @return Always true.
    [[nodiscard]] bool supports_adaptive_timestep() const override { return false; }
    [[nodiscard]] bool timestep_required() const override { return true; }
    /// @brief Receive the Verlet step.
    /// @param dt Positive interval [time].
    void set_timestep(double dt) override;
    /// @brief Cache group membership and total mass.
    /// @param ctx Initial trajectory.
    void build(const BuildContext& ctx) override;
    /// @brief Apply the setup force before the first kick.
    /// @param ctx Initial or refreshed force request.
    void initialize_forces(const LaunchContext& ctx) override { evaluate(ctx, ctx.step); }
    /// @brief Add the spring contribution after drift.
    /// @param ctx Production force request.
    void launch(const LaunchContext& ctx) override { evaluate(ctx, ctx.step + 1); }
    /// @brief Release the trajectory.
    /// @param ctx Ending run.
    void destroy(const DestroyContext& ctx) override;
    /// @brief Unwrapped center of mass [length].
    /// @return Latest value in run units.
    [[nodiscard]] std::array<double, 3> com() const noexcept { return com_; }
    /// @brief Unwrapped center of mass of B [length].
    /// @return Latest center, or nullopt for a tether.
    [[nodiscard]] std::optional<std::array<double, 3>> com2() const noexcept { return com2_; }
    /// @brief Total force on the first group [energy/length].
    /// @return Latest value in run units.
    [[nodiscard]] std::array<double, 3> force() const noexcept { return force_; }
    /// @brief Applied force along the current coupling direction or initial tether direction [energy/length].
    /// @return Latest value in run units.
    [[nodiscard]] double projected_force() const noexcept { return projected_force_; }
    /// @brief Target R used for this force [length].
    /// @return Latest value in run units.
    [[nodiscard]] double current_target() const noexcept { return current_target_; }
    /// @brief Advanced target R [length].
    /// @return Latest value in run units.
    [[nodiscard]] double next_target() const noexcept { return next_target_; }
    /// @brief Full group separation or anchor distance with omitted anchor coordinates zero [length].
    /// @return Latest value in run units.
    [[nodiscard]] double distance() const noexcept { return distance_; }
    /// @brief Spring energy [energy].
    /// @return Latest value in run units.
    [[nodiscard]] double last_energy() const noexcept { return last_energy_; }
    /// @brief Signed work since setup [energy]. Coupling adds projected force times absolute speed times dt.
    /// @return Latest value in run units.
    [[nodiscard]] double accumulated_work() const noexcept { return accumulated_work_; }

  private:
    using Anchor = std::array<std::optional<double>, 3>;
    struct Couple
    {
        int mask;
        Direction axes;
    };
    struct Group
    {
        std::vector<TagInt> tags;
        std::vector<int> rows;
        double inv_mass = 0;
    };
    void validate(const std::string& mode) const;
    void couple_force(const Direction& axes, const std::array<double, 3>& second_center, bool advance);
    void tether_force(const Anchor& anchor, bool advance);
    void evaluate(const LaunchContext& /*ctx*/, BigInt /*step*/);
    double k_, velocity_, r0_;
    std::variant<Anchor, Couple> endpoint_;
    std::optional<int> type_, group_mask_;
    const Context* owner_ = nullptr;
    Group first_, second_;
    std::uint64_t revision_ = 0;
    double dt_ = 0;
    std::optional<BigInt> last_step_;
    std::optional<std::array<double, 3>> com2_;
    std::array<double, 3> incoming_{}, direction_{}, com_{}, force_{};
    double projected_force_ = 0, current_target_ = 0, next_target_ = 0, distance_ = 0, last_energy_ = 0,
           accumulated_work_ = 0;
};
} // namespace ATV::cpu::md

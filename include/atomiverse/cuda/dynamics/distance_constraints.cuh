/// @file cuda/dynamics/distance_constraints.cuh
/// @brief SHAKE, RATTLE and LINCS distance constraints on the GPU.
#pragma once

#include "atomiverse/cuda/component/constraint.cuh"
#include "atomiverse/cuda/component/constraint_protocol.cuh"
#include "atomiverse/cuda/component/timestep_protocol.cuh"

#include <limits>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "atomiverse/core/precision.h"
#include "atomiverse/core/shake_chain.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/types.cuh"

namespace ATV::cuda::md
{

namespace internal
{
// Device-resident P6 state shared by SHAKE and position propagation.
struct NhDrift
{
    double strain[3], step[3];
    Box next_box;
};
} // namespace internal

/// @brief Clustered force-level SHAKE and position/velocity RATTLE or LINCS.
///
/// The constraint table comes from the frame's bonded topology, exactly as
/// `cpu::md::DistanceConstraints` builds it: every bond whose type was passed to
/// `constrain_bond()`, every angle whose type was passed to
/// `constrain_angle()` (its 1–3 distance), in the CPU table order (per owner
/// atom: its bonds, then the angles it centres). Constraints that share an
/// atom form one cluster (an X–H₃ group is three bonds, plus three 1–3
/// distances when its H–X–H angles are rigid). LINCS and RATTLE use cooperative grids for large
/// clusters. RATTLE colors disjoint bonds above 32 constraints and uses one
/// thread per smaller cluster. SHAKE uses one thread per cluster.
///
/// SHAKE predicts constraint forces at post_force. Before the first step it
/// corrects residual drift from velocity changes. RATTLE also snapshots the
/// reference bonds before the drift, projects positions after it and removes
/// bond-direction velocities after the kick. A cluster that does not converge
/// within `max_iter` sweeps raises `ForceFault::kConstraint` (the CPU twin
/// throws): the run freezes at that step and its retrieve throws.
/// Graph-capturable.
class DistanceConstraints : public cuda::Constraint, public cuda::ConstraintProvider, public cuda::TimestepConsumer
{
  public:
    /// @brief Smallest relative tolerance the integration precision can
    ///        meet: 64 ulps of `mixed_t`.
    static constexpr double precision_tolerance_floor() noexcept
    {
        return 64.0 * std::numeric_limits<mixed_t>::epsilon();
    }

    /// @brief 1e-10, raised to the precision floor when that is coarser.
    static constexpr double default_tolerance() noexcept
    {
        return precision_tolerance_floor() > 1.0e-10 ? precision_tolerance_floor() : 1.0e-10;
    }

    /// @param dt Timestep (the position stage's velocity correction Δx/dt).
    /// @param tolerance Relative tolerance on |r² − d²|/d² and |r·v|/d².
    /// @param max_iter Sweeps per stage before the cluster faults.
    explicit DistanceConstraints(double dt, double tolerance, int max_iter, bool velocity_projection);
    ~DistanceConstraints() override;
    DistanceConstraints(const DistanceConstraints&) = delete;
    DistanceConstraints& operator=(const DistanceConstraints&) = delete;
    DistanceConstraints(DistanceConstraints&&) noexcept;
    DistanceConstraints& operator=(DistanceConstraints&&) noexcept;

    /// @brief Constrain every bond of `bond_type` to `length` [Å].
    void constrain_bond(int bond_type, double length);
    /// @brief Constrain the 1–3 distance of every angle of `angle_type`.
    void constrain_angle(int angle_type, double distance_13);

    [[nodiscard]] std::string name() const override
    {
        if (expansion_order_)
            return "lincs";
        return velocity_projection_ ? "rattle" : "shake";
    }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] KineticAccess kinetic_access() const override { return KineticAccess::none; }
    [[nodiscard]] std::uint64_t graph_epoch() const override { return row_epoch_; }

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        if (!velocity_projection_)
        {
            return {ATV::make_binding(ATV::md::Phase::initial_integrate, -500),
                    ATV::make_binding(ATV::md::Phase::post_force, 120)};
        }
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, -500),
                ATV::make_binding(ATV::md::Phase::post_integrate, 0),
                ATV::make_binding(ATV::md::Phase::post_force, 120),
                ATV::make_binding(ATV::md::Phase::final_integrate, 200)};
    }
    void initialize_forces(const LaunchContext& ctx) override;

    [[nodiscard]] const cuda::ConstraintProvider* as_constraint() const override { return this; }
    [[nodiscard]] BigInt n_constraints(const cpu::Frame& frame) const override;
    /// @brief One per held distance, on the owner row's type (bond owner,
    ///        angle centre).
    void count_constraints_by_type(const cpu::Frame& frame, std::vector<BigInt>& by_type) const override;

    cuda::TimestepConsumer* as_timestep_consumer() override { return this; }
    [[nodiscard]] bool timestep_required() const override { return false; }
    void set_timestep(double dt) override;

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;
    [[nodiscard]] std::size_t memory_bytes() const override;

    /// @brief Number of clusters solved per stage (after `build()`).
    [[nodiscard]] int n_clusters() const;

  private:
    friend class FixLincs;
    int expansion_order_ = 0; ///< Positive only for LINCS.

    friend class NoseHooverNH;
    using ShakeChain = ATV::md::internal::ShakeChain<DistanceConstraints>;
    friend ShakeChain;
    DistanceConstraints* next_shake_ = nullptr;
    using Velocity = ATV::md::internal::ShakeVelocity;
    using Prediction = std::variant<Velocity, const internal::NhDrift*>;
    void project_(const LaunchContext& ctx, double inv_dt);
    void solve_shake_(const LaunchContext& ctx, const Prediction& prediction);
    struct Rule
    {
        int type = 0;
        double distance = 0.0;
    };
    bool velocity_projection_;
    double dt_;
    double tol_;
    int max_iter_;
    std::vector<Rule> bond_rules_;
    std::vector<Rule> angle_rules_;
    [[nodiscard]] ProjectionRows projection_rows_() const override;
    std::uint64_t row_epoch_ = 0; // Invalidate captures when the device tables are replaced.
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda::md

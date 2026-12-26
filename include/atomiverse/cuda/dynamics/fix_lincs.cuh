/// @file cuda/dynamics/fix_lincs.cuh
/// @brief LINCS distance projections on a single GPU.
#pragma once

#include "atomiverse/cuda/dynamics/distance_constraints.cuh"
#include <stdexcept>

namespace ATV::cuda::md {
/// @brief LINCS projection for weakly coupled bonds and 1–3 distances.
/// Strong coupling can cause the expansion to diverge and fault the run.
class FixLincs : public cuda::Constraint,
                 public cuda::ConstraintProvider,
                 public cuda::TimestepConsumer {
  public:
    /// @brief Minimum relative tolerance for the integration precision.
    static constexpr double precision_tolerance_floor() noexcept {
        return DistanceConstraints::precision_tolerance_floor();
    }
    /// @brief Relative tolerance used when only the timestep is supplied.
    static constexpr double default_tolerance() noexcept {
        return DistanceConstraints::default_tolerance();
    }

    /// @brief Configure the truncated inverse and iterative refinement.
    /// @param dt Timestep in the run's time unit.
    /// @param tolerance Relative squared-length and tangency tolerance.
    /// @param max_iter Maximum correction sweeps per stage.
    /// @param order Highest matrix power retained (at least one).
    explicit FixLincs(double dt, double tolerance = default_tolerance(),
                      int max_iter = 500, int order = 4)
        : distances_(dt, tolerance, max_iter, true) {
        if (order < 1)
            throw std::invalid_argument(
                "cuda::md::FixLincs: order must be >= 1");
        distances_.expansion_order_ = order;
    }

    /// @brief Hold bonds of the given type at length [Å].
    void constrain_bond(int bond_type, double length) {
        distances_.constrain_bond(bond_type, length);
    }
    /// @brief Hold the endpoint distance [Å] of angles of the given type.
    void constrain_angle(int angle_type, double distance_13) {
        distances_.constrain_angle(angle_type, distance_13);
    }
    /// @brief Number of connected groups after setup.
    int n_clusters() const { return distances_.n_clusters(); }

    std::string name() const override { return distances_.name(); }
    bool graph_capturable() const override {
        return distances_.graph_capturable();
    }
    std::vector<DefaultBinding> default_bindings() const override {
        return distances_.default_bindings();
    }
    const cuda::ConstraintProvider* as_constraint() const override {
        return this;
    }
    BigInt n_constraints(const cpu::Frame& frame) const override {
        return distances_.n_constraints(frame);
    }
    void
    count_constraints_by_type(const cpu::Frame& frame,
                              std::vector<BigInt>& by_type) const override {
        distances_.count_constraints_by_type(frame, by_type);
    }
    cuda::TimestepConsumer* as_timestep_consumer() override { return this; }
    bool timestep_required() const override {
        return distances_.timestep_required();
    }
    void set_timestep(double dt) override { distances_.set_timestep(dt); }

    void build(const BuildContext& ctx) override { distances_.build(ctx); }
    void initialize_forces(const LaunchContext& ctx) override {
        distances_.initialize_forces(ctx);
    }
    void launch(const LaunchContext& ctx) override { distances_.launch(ctx); }
    void destroy(const DestroyContext& ctx) override {
        distances_.destroy(ctx);
    }
    std::size_t memory_bytes() const override {
        return distances_.memory_bytes();
    }

  private:
    DistanceConstraints distances_;
};
} // namespace ATV::cuda::md

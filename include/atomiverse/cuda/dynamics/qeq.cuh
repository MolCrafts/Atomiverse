/// @file cuda/dynamics/qeq.cuh
#pragma once

#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/neighbor_protocol.cuh"
#include <memory>

namespace ATV::cuda::md {

/// @brief Full-frame point-charge equilibration before pair forces.
/// Requires a geometric neighbor list covering cutoff and positive definite
/// hardness. Diagnostics become available after the driver retrieves the run.
class QEq : public Component, public NeighborConsumer {
  public:
    /// @brief Construct a constrained point-charge solver.
    /// @param cutoff Inclusive coupling radius [length].
    explicit QEq(double cutoff);
    ~QEq() override;
    QEq(QEq&&) noexcept;
    QEq& operator=(QEq&&) noexcept;

    /// @brief Register or replace parameters for a Frame type before build.
    /// @param type Force-field type index.
    /// @param chi Electronegativity [energy/charge].
    /// @param eta Positive hardness [energy/charge²].
    /// @return This solver.
    QEq& set_type(int type, double chi, double eta) &;
    /// @copydoc set_type
    QEq set_type(int type, double chi, double eta) &&;

    double cutoff;   ///< Coupling radius [length].
    double qtot = 0; ///< Constrained total [charge].

    /// @brief Read the final FP64 solution in Frame order.
    /// @return Equilibrated charges [charge].
    const std::vector<double>& charges() const { return charges_; }
    /// @brief Read the minimized objective separately from pair energy.
    /// @return Objective [energy].
    double qeq_energy() const { return energy_; }
    /// @brief Sum the retrieved solution.
    /// @return Total [charge].
    double net_charge() const;
    /// @brief Count equilibrated atoms.
    /// @return Size of the retrieved solution.
    int n_solved() const { return static_cast<int>(charges_.size()); }

    std::string name() const override { return "qeq"; }
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
    const NeighborConsumer* as_neighbor_consumer() const override {
        return this;
    }
    double neighbor_cutoff() const override { return cutoff; }
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::pre_force, -50)};
    }
    bool graph_capturable() const override { return true; }
    std::uint64_t graph_epoch() const override;
    void build(const BuildContext&) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext&) override;
    void on_retrieve(const BuildContext&) override;
    void destroy(const DestroyContext&) override;

  private:
    struct State;
    std::unique_ptr<State> state_;
    std::vector<double> charges_;
    double energy_ = 0;
};
} // namespace ATV::cuda::md

/// @file cuda/dynamics/qeq.cuh
#pragma once

#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/neighbor_protocol.cuh"
#include <array>
#include <memory>
#include <string_view>

namespace ATV::cpu
{
class Frame;
}

namespace ATV::cuda::md
{

/// @brief Full-frame point-charge equilibration before pair forces.
/// Requires a geometric neighbor list covering cutoff and positive definite
/// hardness. Diagnostics become available after the driver retrieves the run.
class QEq : public Component, public NeighborConsumer
{
  public:
    /// @brief Construct a constrained point-charge solver.
    /// @param cutoff Inclusive coupling radius [length].
    /// @param qtot Constrained total [charge].
    explicit QEq(double cutoff, double qtot = 0.);
#ifndef ATV_GPU_HIP
    /// @brief Equilibrate fixed sites on one GPU and replace only Frame charges.
    /// @param frame Full geometry and force-field types in Frame units.
    /// @param style Run units for parameters and diagnostics.
    void run(cpu::Frame& frame, std::string_view style);
#endif
    /// @brief Count paired PCG updates.
    /// @return Updates for -chi and -1, zero for a direct solve.
    [[nodiscard]] std::array<int, 2> pcg_iterations() const { return iterations_; }
    ~QEq() override;
    QEq(const QEq&) = delete;
    QEq& operator=(const QEq&) = delete;
    QEq(QEq&&) noexcept;
    QEq& operator=(QEq&&) noexcept;

    /// @brief Register or replace parameters for a Frame type before build.
    /// @param type Force-field type index.
    /// @param chi Electronegativity [energy/charge].
    /// @param eta Positive hardness [energy/charge²].
    void set_type(int type, double chi, double eta);

    /// @return Coupling cutoff [length].
    [[nodiscard]] double cutoff() const noexcept { return cutoff_; }

    /// @brief Replace the constrained total charge.
    /// @param qtot Finite target \(q_{\mathrm{tot}}\) [charge], nonzero for
    ///        a net-charged system.
    void set_total_charge(double qtot);
    /// @return Constrained total charge [charge].
    [[nodiscard]] double qtot() const noexcept { return qtot_; }

    /// @brief Read the final FP64 solution in Frame order.
    /// @return Equilibrated charges [charge].
    [[nodiscard]] const std::vector<double>& charges() const { return charges_; }
    /// @brief Read the minimized objective separately from pair energy.
    /// @return Objective [energy].
    [[nodiscard]] double qeq_energy() const { return energy_; }
    /// @brief Sum the retrieved solution.
    /// @return Total [charge].
    [[nodiscard]] double net_charge() const;
    /// @brief Count equilibrated atoms.
    /// @return Size of the retrieved solution.
    [[nodiscard]] int n_solved() const { return static_cast<int>(charges_.size()); }

    [[nodiscard]] std::string name() const override { return "qeq"; }
    [[nodiscard]] bool updates_owned_charges() const override { return true; }
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] double neighbor_cutoff() const override { return cutoff_; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::pre_force, -50)};
    }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] std::uint64_t graph_epoch() const override;
    void build(const BuildContext& /*ctx*/) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& /*ctx*/) override;
    void on_retrieve(const BuildContext& /*ctx*/) override;
    void destroy(const DestroyContext& /*ctx*/) override;

  private:
    double cutoff_;
    double qtot_;
    struct State;
    std::unique_ptr<State> state_;
    std::vector<double> charges_;
    std::array<int, 2> iterations_{};
    double energy_ = 0;
};
} // namespace ATV::cuda::md

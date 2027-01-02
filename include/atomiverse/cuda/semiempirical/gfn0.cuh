#pragma once

#include "atomiverse/cuda/component/neighbor_protocol.cuh"
#include "atomiverse/cuda/component/semiempirical.cuh"
#include <memory>

namespace ATV::cuda::semiempirical
{
/// @brief Closed-shell molecular GFN0-xTB for H/C/N/O.
/// Publishes energy and requested analytic forces in the run units and replaces
/// the Frame charges with Hamiltonian EEQ charges, including on energy-only calls.
/// On a driver, register a NeighborList covering the largest unwrapped
/// separation at every geometry, without counting the skin. Both charge
/// solves need every partner. Standalone calls register this list internally.
class GFN0 final : public Semiempirical, public NeighborConsumer
{
  public:
    /// @brief Construct a non-iterative GFN0 evaluator.
    /// @param charge Net molecular charge [e].
    explicit GFN0(int charge = 0);
    GFN0(GFN0&&) noexcept;
    GFN0(const GFN0&) = delete;
    GFN0& operator=(const GFN0&) = delete;
    ~GFN0() override;

    /// @brief Net molecular charge, the constraint of the charge equilibration.
    /// @return Charge [e].
    [[nodiscard]] int charge() const { return charge_; }

    /// @brief Require the driver's full cluster list. @return This consumer.
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    /// @brief EEQ has no fixed cutoff. @return Zero, coverage is checked per geometry.
    [[nodiscard]] double neighbor_cutoff() const override { return 0.; }
    [[nodiscard]] std::string name() const override { return "gfn0"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    void build(const BuildContext& /*ctx*/) override;
    void launch(const LaunchContext& /*ctx*/) override;
    void on_retrieve(const BuildContext& /*ctx*/) override;
    void destroy(const DestroyContext& /*ctx*/) override;

  private:
    struct Workspace;
    std::unique_ptr<Workspace> work_;
    int charge_;
};
} // namespace ATV::cuda::semiempirical

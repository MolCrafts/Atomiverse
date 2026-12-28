#pragma once

#include "atomiverse/cuda/component/semiempirical.cuh"
#include <memory>

namespace ATV::cuda::semiempirical
{
/// @brief Closed-shell molecular GFN0-xTB for H/C/N/O.
/// Publishes energy and requested analytic forces in the run units and replaces
/// the Frame charges with Hamiltonian EEQ charges, including on energy-only calls.
class GFN0 final : public Semiempirical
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

#pragma once

#include "atomiverse/cuda/component/component.cuh"
#include <memory>

namespace ATV::cuda::semiempirical {
/// @brief Closed-shell molecular GFN0-xTB for H/C/N/O.
/// Publishes energy and optional analytic forces in the run units and replaces
/// the Frame charges with Hamiltonian EEQ charges, including on energy-only calls.
class GFN0 final : public Component {
  public:
    /// @brief Construct a non-iterative GFN0 evaluator.
    /// @param charge Net molecular charge [e].
    explicit GFN0(int charge = 0);
    GFN0(GFN0&&) noexcept;
    ~GFN0() override;

    /// @brief Net molecular charge [e].
    const int charge;
    /// @brief Compute forces when the driver requests them.
    bool with_forces = false;
    /// @return Last retrieved GFN0 energy [eV].
    double last_energy() const { return energy_; }

    std::string name() const override { return "gfn0"; }
    bool provides_energy() const override { return true; }
    bool provides_force() const override { return with_forces; }
    bool graph_capturable() const override { return true; }
    void build(const BuildContext&) override;
    void launch(const LaunchContext&) override;
    void on_retrieve(const BuildContext&) override;
    void destroy(const DestroyContext&) override;

  private:
    struct Workspace;
    std::unique_ptr<Workspace> work_;
    double energy_ = 0;
};
} // namespace ATV::cuda::semiempirical

#pragma once
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/component/component.cuh"
#include <limits>
#include <memory>
#include <span>
#include <vector>

namespace ATV::cuda::semiempirical {
/// @brief Neutral, closed-shell non-SCC DFTB with mio-1-1 H/C/N/O parameters.
/// Standalone calls convert Frame units. Attached evaluations use metal units.
class DFTB0 final : public Component {
  public:
    /// @brief Construct an idle method.
    DFTB0();
    ~DFTB0() override;
    /// @brief Compute total and electronic energies and Mulliken charges.
    /// @param frame Input geometry and output in Frame units. Forces are preserved.
    void run(cpu::Frame& frame);
    /// @brief Evaluate without publishing.
    /// @param frame Input geometry in Frame units.
    void run(const cpu::Frame& frame);
    /// @brief Compute energy, charges and analytic forces.
    /// @param frame Input geometry and output in Frame units.
    void forces(cpu::Frame& frame);
    /// @brief Last successful energy.
    /// @return Band plus repulsive energy in eV.
    double last_energy() const { return energy_; }
    /// @brief Last retrieved Mulliken charges.
    /// @return Charges in e in atom order.
    std::span<const double> last_charges() const { return charges_; }
    std::string name() const override { return "dftb0"; }
    bool provides_energy() const override { return true; }
    bool provides_force() const override { return true; }
    void build(const BuildContext&) override;
    void launch(const LaunchContext&) override;
    void on_retrieve(const BuildContext&) override;
    void destroy(const DestroyContext&) override;

  private:
    struct Workspace;
    std::unique_ptr<Workspace> work_;
    double energy_ = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> charges_, standalone_forces_;
    void evaluate(cpu::Frame&, bool);
};
} // namespace ATV::cuda::semiempirical

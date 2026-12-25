#pragma once

#include "atomiverse/cpu/vibration/hessian_result.h"
#include "atomiverse/cuda/driver/driver.cuh"

namespace ATV::cuda {
template <>
struct PhaseTraits<ATV::vib::Phase> {
    static constexpr auto eval_phase = ATV::vib::Phase::force;
    static constexpr auto neighbor_phase = eval_phase;
    static constexpr auto end_phase = ATV::vib::Phase::end_of_step;
};

namespace vib {
/// @brief Central differences and projected molecular modes for fixed-cell classical forces.
/// Uses metal units. Thermochemistry fields are not computed.
class Hessian final : public Driver<ATV::vib::Phase> {
  public:
    /// @brief Bind displacement, accumulator clearing and central differences.
    Hessian();
    ~Hessian() override;
    /// @brief Evaluate all displacements and the equilibrium geometry.
    /// @param frame Molecular coordinates (Å in metal units), atomic numbers, charges and topology. Preserved.
    /// @return Cartesian curvature (eV/Å²), signed frequencies (cm⁻¹) and mass-weighted modes.
    cpu::vib::HessianResult run(cpu::Frame& frame);
    /// @brief Access the most recent successful run.
    /// @return Cached curvature and modes.
    const cpu::vib::HessianResult& last_result() const { return result_; }

  private:
    void validate_components() const override;
    struct Pass;
    std::unique_ptr<Pass> pass_;
    cpu::vib::HessianResult result_;
};
} // namespace vib
} // namespace ATV::cuda

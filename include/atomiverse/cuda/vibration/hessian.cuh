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
/// In metal units, displace Cartesian coordinates by ±0.001 Å with the cell
/// held fixed. The driver projects out molecular translations and rotations.
/// Use BondHarmonic, AngleHarmonic, PairLJCut, CoulLong or KSpaceEwald.
/// For PairLJCut or CoulLong, call set_neighbor with a cuda::NeighborList
/// whose cutoff covers the largest pair cutoff, excluding the skin.
/// Build rejects other evaluators, unsupported phase orders and missing or
/// undersized lists. RRHO corrections use zero electronic energy.
class Hessian final : public Driver<ATV::vib::Phase> {
  public:
    /// @brief Bind displacement, accumulator clearing and central differences.
    /// @param temperature Temperature in K.
    /// @param pressure Pressure in bar.
    /// @param multiplicity Spin multiplicity (2S+1).
    /// @param symmetry_number Rotational symmetry number.
    Hessian(double temperature = 298.15, double pressure = 1.01325,
            int multiplicity = 1, int symmetry_number = 1);
    ~Hessian() override;
    /// @brief Evaluate all displacements and the equilibrium geometry.
    /// @param frame Molecular coordinates (Å in metal units), atomic numbers, charges and topology. Preserved.
    /// @return Cartesian curvature (eV/Å²), signed frequencies (cm⁻¹), mass-weighted modes,
    /// RRHO energies (Eh) and entropies (Eh/K).
    cpu::vib::HessianResult run(cpu::Frame& frame);
    /// @brief Access the most recent successful run.
    /// @return Cached modes, curvature and RRHO corrections.
    const cpu::vib::HessianResult& last_result() const { return result_; }

  private:
    void validate_components() const override;
    double temperature_, pressure_;
    int multiplicity_, symmetry_number_;
    struct Pass;
    std::unique_ptr<Pass> pass_;
    cpu::vib::HessianResult result_;
};
} // namespace vib
} // namespace ATV::cuda

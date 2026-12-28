#pragma once
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/special_scale.h"
#include <array>
#include <complex>

namespace ATV::cpu {
/// @brief Complete conducting Coulomb interaction for fixed neutral periodic
/// orthorhombic cells on one rank. Do not add another Coulomb term.
class PeriodicFMM final : public Potential {
  public:
    /// @brief Select the harmonic truncation and explicit image region.
    /// @param order Maximum total harmonic degree (8 through 36).
    /// @param shells Number of explicit image layers per axis (2 through 6).
    /// @param special Dimensionless 1-2, 1-3 and 1-4 Coulomb scales.
    PeriodicFMM(int order = 32, int shells = 4,
                std::array<double, 3> special = {1, 1, 1});
    /// @brief Identify this interaction.
    /// @return Component name.
    std::string name() const override { return "periodic/fmm"; }
    /// @brief Cache the lattice translation and its cell derivatives.
    /// @param ctx Driver build context.
    void build(const BuildContext& ctx) override;
    /// @brief Accumulate potential energy, forces and extensive virial.
    /// @param ctx Driver launch context.
    void launch(const LaunchContext& ctx) override;

  private:
    using Complex = std::complex<double>;
    int p_, shells_, count_ = 0;
    std::array<double, 3> box_{};
    md::SpecialScaleTable special_;
    std::vector<TagInt> tags_;
    std::vector<std::array<Complex, 7>> lattice_;
    std::vector<Complex> moments_, local_, basis_;
    std::vector<std::array<double, 3>> positions_, forces_;
};
} // namespace ATV::cpu

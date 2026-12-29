#pragma once

#include "atomiverse/cpu/scf/dftd4.h"
#include <memory>

namespace ATV::cuda::scf
{

/// @brief Isolated FP64 D4 with EEQ charges and optional neutral ATM triples.
/// Uses one device workspace per instance. The Frame box is ignored.
class D4 : public cpu::scf::internal::D4Parameters
{
  public:
    /// @brief Start with the PBE parameters. The workspace is set up by the first evaluation.
    D4();
    /// @brief Release the device workspace.
    ~D4();

    /// @brief Evaluate molecular dispersion.
    /// @param frame Nuclear numbers and positions [Å].
    /// @return Energy [Ha].
    double calc_energy(const cpu::Frame& frame) const;

    /// @brief Differentiate dispersion including charge and coordination response.
    /// @param frame Nuclear numbers and positions [Å].
    /// @return Cartesian forces in atom order [Ha/Bohr].
    std::vector<std::array<double, 3>> calc_forces(const cpu::Frame& frame) const;

  private:
    struct Workspace;
    mutable std::unique_ptr<Workspace> workspace_;
    cpu::scf::D4Result evaluate(const cpu::Frame& /*frame*/, bool /*forces*/) const;
};
} // namespace ATV::cuda::scf

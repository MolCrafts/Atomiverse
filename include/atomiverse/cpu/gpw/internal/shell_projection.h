/// @file cpu/gpw/internal/shell_projection.h
/// @brief Symmetric Löwdin shell weights of Bloch orbitals.
#pragma once

#include <array>
#include <vector>

#include "atomiverse/cpu/gpw/internal/gpw_atom.h"

namespace ATV::cpu::gpw::internal
{

/// AO ordering, isolated norms and shell assignments shared by all k points.
class ShellProjection
{
  public:
    explicit ShellProjection(const std::vector<GpwAtom>& atoms);

    [[nodiscard]] const std::vector<std::array<int, 2>>& channels() const { return channels_; }

    /// One k point, all retained spin orbitals in columns. Returns [column][channel].
    [[nodiscard]] std::vector<std::vector<double>> weights(linalg::CplxMatrix metric, linalg::CplxMatrix panel) const;

  private:
    std::vector<std::array<int, 2>> channels_;
    std::vector<std::size_t> channel_;
    std::vector<double> norm_;
};

} // namespace ATV::cpu::gpw::internal

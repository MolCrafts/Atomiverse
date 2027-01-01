/// @file cpu/semiempirical/alpb.h
/// @brief Molecular ALPB solvent selection.
#pragma once

#include <string_view>

namespace ATV::cpu::semiempirical
{
/// @brief Analytical linearized Poisson-Boltzmann solvent, equal-volume standard state.
class ALPB
{
  public:
    /// @param solvent Name of a fitted solvent, such as "water" or "acetone".
    /// @throws std::invalid_argument if the solvent has no parameters.
    explicit ALPB(std::string_view solvent);
    /// @return Name of the solvent.
    [[nodiscard]] std::string_view solvent() const { return solvent_; }
    bool operator==(const ALPB&) const = default;

  private:
    std::string_view solvent_;
};
} // namespace ATV::cpu::semiempirical

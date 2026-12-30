/// @file cpu/semiempirical/internal/gfn0_filling.h
/// @brief Integer occupations on the common GFN0 orbital spectrum.
#pragma once

#include <cstdint>
#include <stdexcept>

#include "atomiverse/semiempirical/nddo_parameters.h"

namespace ATV::cpu::semiempirical::internal
{
class Gfn0Filling
{
  public:
    Gfn0Filling(std::int64_t electrons, int unpaired, int orbitals)
    {
        if (unpaired < 0)
            throw std::invalid_argument("GFN0: negative unpaired electron count");
        occupied_ = ATV::semiempirical::internal::nddo_alpha_count<std::runtime_error>(
            electrons, unpaired, orbitals, "GFN0: insufficient valence electron count for multiplicity",
            "GFN0: electron count minus unpaired count is odd", "GFN0: occupied orbital count exceeds basis size");
        pairs_ = occupied_ - unpaired;
    }

    [[nodiscard]] int occupied() const { return occupied_; }
    [[nodiscard]] int pairs() const { return pairs_; }
    [[nodiscard]] int occupation(int orbital) const
    {
        return static_cast<int>(orbital < pairs_) + static_cast<int>(orbital < occupied_);
    }

  private:
    int occupied_;
    int pairs_;
};
} // namespace ATV::cpu::semiempirical::internal

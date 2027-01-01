/// @file cpu/semiempirical/internal/dftb3_dispersion.h
#pragma once

#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

namespace ATV::cpu::semiempirical::internal
{
// Full image rows serve both boundaries. For an isolated molecule, several
// images of a neighbor represent just one partner at its open position.
class Dftb3Dispersion
{
  public:
    Dftb3Dispersion(const Frame& frame, DftbD3 d3, double to_angstrom);
    void reserve_images(const Frame& frame);
    const gpw::D3Result& evaluate(const LaunchContext& ctx, std::span<const int> species, bool gradients);

  private:
    void collect_owners(const LaunchContext& ctx);
    DftbD3 d3_;
    double scale_;
    gpw::D3PeriodicWorkspace sum_;
    gpw::AtmWorkspace atm_;
    Frame positions_;
    PairList owned_;
    std::vector<int> seen_;
};
} // namespace ATV::cpu::semiempirical::internal

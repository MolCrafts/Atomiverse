#pragma once

#include <array>
#include <utility>
#include <vector>

#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf::internal
{
class ExactJK;

/// Real spatial orbital Hessian in the union of the two spin rotation spaces.
class ROHFStabilityResponse
{
  public:
    ROHFStabilityResponse(const SlaterDeterminant& det, const xt::xtensor<double, 2>& core, const ExactJK& jk);
    [[nodiscard]] RealVector apply(const RealVector& trial) const;
    [[nodiscard]] double lowest() const;

  private:
    struct Channel
    {
        RealMatrix occupied;
        RealMatrix virtuals;
        RealMatrix fock;
        std::vector<std::size_t> indices; // row-major spin panel to shared amplitudes
    };
    const ExactJK& jk_;
    std::array<Channel, 2> spins_;
    std::vector<std::pair<std::size_t, std::size_t>> pairs_;
    RealMatrix gradient_;
    RealVector gaps_;
};
} // namespace ATV::cpu::scf::internal

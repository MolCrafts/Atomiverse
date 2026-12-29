#pragma once

#include <array>

#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf::internal
{
class ExactJK;

/// Matrix-free Seeger–Pople operators sharing one physical Fock build.
class UHFStabilityResponse
{
  public:
    enum class Mode
    {
        real,
        imaginary,
        spin_mixing
    };

    UHFStabilityResponse(const SlaterDeterminant& det, const xt::xtensor<double, 2>& core, const ExactJK& jk);
    [[nodiscard]] RealVector apply(Mode mode, const RealVector& trial) const;
    [[nodiscard]] double lowest(Mode mode) const;

  private:
    struct Subspace
    {
        RealMatrix coefficients;
        RealMatrix fock;
    };
    const ExactJK& jk_;
    std::array<Subspace, 2> occupied_;
    std::array<Subspace, 2> virtual_;
};
} // namespace ATV::cpu::scf::internal

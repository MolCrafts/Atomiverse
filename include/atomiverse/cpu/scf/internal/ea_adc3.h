#pragma once
#include "atomiverse/cpu/scf/internal/adc_integrals.h"
#include <vector>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{
/// Restricted 1p + ordered 2p1h intermediate states in Euclidean coordinates.
/// The integral blocks are borrowed for the lifetime of the action.
class EaAdc3
{
  public:
    using Matrix = xt::xtensor<double, 2>;
    using Tensor = xt::xtensor<double, 4>;
    using Vector = std::vector<double>;
    EaAdc3(const MoBlocks& eri, const Tensor& t, const xt::xtensor<double, 1>& eps);
    [[nodiscard]] Vector apply(const Vector& x);
    [[nodiscard]] Vector strengths(const std::vector<Vector>& roots) const;
    [[nodiscard]] const Vector& diagonal() const { return gaps_; }
    [[nodiscard]] const auto& singles_matrix() const { return a_; }
    [[nodiscard]] int singles() const { return v_; }

  private:
    const MoBlocks& g_;
    int o_, v_, n_;
    Matrix a_, coupling_, occupied_, virtual_;
    Vector gaps_, panel_, image_;
};
} // namespace ATV::cpu::scf::internal

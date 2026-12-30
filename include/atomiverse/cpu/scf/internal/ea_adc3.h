#pragma once
#include <vector>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{
/// Extract chemist MO blocks with virtual indices 0..nvir-1.
struct MoBlocks
{
    xt::xtensor<double, 4> oovv;     // (ij|ab)
    xt::xtensor<double, 4> ovvo;     // (ia|bj)
    xt::xtensor<double, 4> ovoo;     // (ia|jk)
    xt::xtensor<double, 4> ovvv;     // (ia|bc)
    xt::xtensor<double, 4> oooo;     // [IJ,ij] = (Ii|Jj)
    xt::xtensor<double, 4> vvvv;     // [ab,CD] = (aC|bD)
    xt::xtensor<double, 2> direct;   // [JD,ia] = (JD|ai)
    xt::xtensor<double, 2> exchange; // [JD,ia] = (iJ|Da)
};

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

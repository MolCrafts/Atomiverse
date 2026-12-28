#pragma once

#include "atomiverse/cpu/scf/selected_ci.h"
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{
class SelectedSpace
{
    using Mask = std::uint64_t;
    struct Single
    {
        int target, i, a, sign;
        double value;
    };
    struct Double
    {
        int target;
        double value;
    };
    struct Spin
    {
        std::vector<Mask> strings;
        std::vector<int> remap, first, second;
        std::vector<Single> singles;
        std::vector<Double> doubles;
        std::vector<double> energy;
    };
    const SelectedCI& options;
    const xt::xtensor<double, 2>& h;
    const xt::xtensor<double, 4>& g;
    int n, occ, capacity, width;
    Spin alpha, beta;
    std::vector<Mask> candidates;
    std::vector<double> maxima, diag, basis, images, projected, ritz, eigenvalues, work, residual;
    void select(Spin& spin, int stride, int count, int step);
    void connect(Spin& spin);

  public:
    SelectedSpace(const SelectedCI& method, const xt::xtensor<double, 2>& one, const xt::xtensor<double, 4>& two,
                  int electrons_per_spin);
    void enlarge();
    void apply(const double* x, double* y) const;
    [[nodiscard]] std::size_t workspace_bytes() const;
    void precondition(std::span<double> direction, double eigenvalue) const;
    void solve(double tolerance);
    void adapt(Frame& frame);
    std::vector<double> coefficients;
    [[nodiscard]] const auto& alphas() const { return alpha.strings; }
    [[nodiscard]] const auto& betas() const { return beta.strings; }
    double energy = 0, norm = 0;
    int matvecs = 0, cycles = 0;
};
} // namespace ATV::cpu::scf::internal

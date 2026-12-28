#pragma once

#include "atomiverse/cpu/scf/selected_ci.h"
#include <climits>
#include <cmath>
#include <stdexcept>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{
inline constexpr int selected_ci_max_orbitals = 56;
inline constexpr int selected_ci_cpu_width = 1024;

template <typename Method>
void validate_selected_ci(const Method& options, int max_width)
{
    // At most one adaptive solve per orbital plus the final solve share an int action counter.
    if (!(options.select_cutoff >= 0 && std::isfinite(options.select_cutoff) && options.ci_coeff_cutoff >= 0 &&
          options.ci_coeff_cutoff < 1 && options.tol > 0 && options.tol < 1 && options.start_tol > 0 &&
          std::isfinite(options.start_tol) && options.tol_decay_rate > 0 && options.tol_decay_rate <= 1 &&
          options.level_shift > 0 && std::isfinite(options.level_shift)) ||
        options.max_space < 2 || options.max_space > max_width || options.max_cycle < 1 ||
        options.max_cycle > INT_MAX / (selected_ci_max_orbitals + 1) || options.max_strings < 1 ||
        options.max_strings > 4096)
        throw std::invalid_argument("SelectedCI: invalid thresholds or workspace bounds");
}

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

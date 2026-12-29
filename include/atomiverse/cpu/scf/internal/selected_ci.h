#pragma once

#include "atomiverse/cpu/scf/selected_ci.h"
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{
/// @brief Strings, links and vectors of one adaptive CI state.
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
    /// @brief Solve in the current space and count one macrocycle.
    /// @return Change of the energy [Ha].
    double macrocycle(double tolerance);
    /// @brief CI vector with contiguous beta indices. The next `enlarge` selects from it.
    [[nodiscard]] std::vector<double>& coefficients() { return coefficients_; }
    [[nodiscard]] const auto& alphas() const { return alpha.strings; }
    [[nodiscard]] const auto& betas() const { return beta.strings; }
    /// @brief Electronic energy of the last solve [Ha].
    [[nodiscard]] double energy() const { return energy_; }
    /// @brief Residual norm of the last solve [Ha].
    [[nodiscard]] double residual_norm() const { return norm_; }
    /// @brief Hamiltonian applications so far.
    [[nodiscard]] int matvecs() const { return matvecs_; }
    /// @brief Macrocycles so far.
    [[nodiscard]] int cycles() const { return cycles_; }

  private:
    std::vector<double> coefficients_;
    double energy_ = 0, norm_ = 0;
    int matvecs_ = 0, cycles_ = 0;
};
} // namespace ATV::cpu::scf::internal

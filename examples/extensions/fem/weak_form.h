/// @file weak_form.h
/// @brief What is solved for: the unknowns at a node and the integrand of
///        the element matrix.
#pragma once

#include <span>
#include <stdexcept>

#include "mesh.h"

namespace fem_example {

/// @brief One scalar unknown per node and the `nodes` columns that carry it:
///        `X`, `X_load` and `X_held`.
struct Unknown {
    ATV::ColKey<Real> value; ///< input where held, solution elsewhere
    ATV::ColKey<Real> load;  ///< applied force or heat flow
    ATV::ColKey<int> held;   ///< 1 = keep `value`, 0 = solve for it
};

/// @brief A linear elliptic problem at one point of an element. It knows
///        nothing of elements or linear solvers.
class WeakForm {
  public:
    virtual ~WeakForm() = default;

    virtual std::span<const Unknown> unknowns() const = 0;

    /// @brief Add the contribution of one quadrature point to the element
    ///        matrix.
    /// @param gradient Shape-function gradient of each element node [1/m].
    /// @param volume   Volume the point stands for [m³].
    /// @param matrix   Row-major square matrix of size nodes × unknowns;
    ///                 unknown i of node a is row `a * unknowns + i`.
    virtual void add(std::span<const Vec> gradient, double volume,
                     std::span<double> matrix) const = 0;
};

inline double dot(const Vec& a, const Vec& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/// @brief Small-strain isotropic elasticity; the unknowns are displacements.
class Elasticity final : public WeakForm {
  public:
    static constexpr std::array<Unknown, 3> kUnknowns{
        {{node_column<Real>("ux"), node_column<Real>("ux_load"),
          node_column<int>("ux_held")},
         {node_column<Real>("uy"), node_column<Real>("uy_load"),
          node_column<int>("uy_held")},
         {node_column<Real>("uz"), node_column<Real>("uz_load"),
          node_column<int>("uz_held")}}};

    /// @param youngs_modulus Young's modulus [Pa].
    /// @param poisson_ratio  Poisson's ratio.
    Elasticity(double youngs_modulus, double poisson_ratio)
        : lambda_(youngs_modulus * poisson_ratio
                  / ((1 + poisson_ratio) * (1 - 2 * poisson_ratio))),
          mu_(youngs_modulus / (2 * (1 + poisson_ratio))) {
        if (!(youngs_modulus > 0)
            || !(poisson_ratio > -1 && poisson_ratio < 0.5))
            throw std::invalid_argument(
                "Elasticity needs E > 0 and -1 < nu < 0.5");
    }

    std::span<const Unknown> unknowns() const override { return kUnknowns; }

    /// K_(a i)(b j) = ∫ λ ∂iNa ∂jNb + μ ∂jNa ∂iNb + μ δij ∇Na·∇Nb
    void add(std::span<const Vec> gradient, double volume,
             std::span<double> matrix) const override {
        const std::size_t size = 3 * gradient.size();
        for (std::size_t a = 0; a < gradient.size(); ++a)
            for (std::size_t b = 0; b < gradient.size(); ++b) {
                const Vec& ga = gradient[a];
                const Vec& gb = gradient[b];
                const double diagonal = mu_ * dot(ga, gb);
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        matrix[(3 * a + i) * size + 3 * b + j] +=
                            volume
                            * (lambda_ * ga[i] * gb[j] + mu_ * ga[j] * gb[i]
                               + (i == j ? diagonal : 0));
            }
    }

  private:
    double lambda_, mu_;
};

/// @brief Steady heat conduction; the unknown is the temperature.
class Conduction final : public WeakForm {
  public:
    static constexpr std::array<Unknown, 1> kUnknowns{
        {{node_column<Real>("temperature"),
          node_column<Real>("temperature_load"),
          node_column<int>("temperature_held")}}};

    /// @param conductivity Thermal conductivity [W/(m K)].
    explicit Conduction(double conductivity) : conductivity_(conductivity) {
        if (!(conductivity > 0))
            throw std::invalid_argument(
                "Conduction needs a positive conductivity");
    }

    std::span<const Unknown> unknowns() const override { return kUnknowns; }

    /// K_ab = ∫ k ∇Na·∇Nb
    void add(std::span<const Vec> gradient, double volume,
             std::span<double> matrix) const override {
        for (std::size_t a = 0; a < gradient.size(); ++a)
            for (std::size_t b = 0; b < gradient.size(); ++b)
                matrix[a * gradient.size() + b] +=
                    volume * conductivity_ * dot(gradient[a], gradient[b]);
    }

  private:
    double conductivity_;
};

} // namespace fem_example

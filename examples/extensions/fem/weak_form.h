/// @file weak_form.h
/// @brief What is solved for: the unknowns at a node and the element matrix.
#pragma once

#include <span>

#include "mesh.h"

namespace fem_example {

/// @brief One scalar unknown per node and the `nodes` columns that carry it.
struct Unknown {
    ATV::ColKey<Real> value; ///< input where held, solution elsewhere
    ATV::ColKey<Real> load;  ///< applied force or heat flow
    ATV::ColKey<int> held;   ///< 1 = keep `value`, 0 = solve for it
};

/// @brief A linear elliptic problem. It knows nothing of assembly or solvers.
class WeakForm {
  public:
    virtual ~WeakForm() = default;

    virtual std::span<const Unknown> unknowns() const = 0;

    /// @brief Write the element matrix K_e.
    /// @param tet    Element.
    /// @param matrix Row-major square matrix of size 4 × unknowns; unknown i
    ///               of element node a is row `a * unknowns + i`.
    virtual void stiffness(const Tetrahedron& tet,
                           std::span<double> matrix) const = 0;
};

/// @brief Small-strain isotropic elasticity; the unknowns are displacements.
class LinearElasticity final : public WeakForm {
  public:
    static constexpr std::array<Unknown, 3> kUnknowns{
        {{node_column("ux"), node_column("fx"), node_flag("heldx")},
         {node_column("uy"), node_column("fy"), node_flag("heldy")},
         {node_column("uz"), node_column("fz"), node_flag("heldz")}}};

    /// @param youngs  Young's modulus [Pa].
    /// @param poisson Poisson's ratio.
    LinearElasticity(double youngs, double poisson)
        : lambda_(youngs * poisson / ((1 + poisson) * (1 - 2 * poisson))),
          mu_(youngs / (2 * (1 + poisson))) {
        if (!(youngs > 0) || !(poisson > -1 && poisson < 0.5))
            throw std::invalid_argument(
                "LinearElasticity needs E > 0 and -1 < nu < 0.5");
    }

    std::span<const Unknown> unknowns() const override { return kUnknowns; }

    /// K_(a i)(b j) = V (λ ∂iNa ∂jNb + μ ∂jNa ∂iNb + μ δij ∇Na·∇Nb)
    void stiffness(const Tetrahedron& tet,
                   std::span<double> matrix) const override {
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
                const Vec& ga = tet.gradient[a];
                const Vec& gb = tet.gradient[b];
                const double dot =
                    ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2];
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        matrix[(3 * a + i) * 12 + 3 * b + j] =
                            tet.volume
                            * (lambda_ * ga[i] * gb[j] + mu_ * ga[j] * gb[i]
                               + (i == j ? mu_ * dot : 0));
            }
    }

  private:
    double lambda_, mu_;
};

/// @brief Steady heat conduction; the unknown is the temperature [K].
class HeatConduction final : public WeakForm {
  public:
    static constexpr std::array<Unknown, 1> kUnknowns{
        {{node_column("temperature"), node_column("heat"),
          node_flag("heldt")}}};

    /// @param conductivity Thermal conductivity [W/(m K)].
    explicit HeatConduction(double conductivity) : k_(conductivity) {
        if (!(conductivity > 0))
            throw std::invalid_argument(
                "HeatConduction needs a positive conductivity");
    }

    std::span<const Unknown> unknowns() const override { return kUnknowns; }

    /// K_ab = V k ∇Na·∇Nb
    void stiffness(const Tetrahedron& tet,
                   std::span<double> matrix) const override {
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
                const Vec& ga = tet.gradient[a];
                const Vec& gb = tet.gradient[b];
                matrix[a * 4 + b] =
                    tet.volume * k_
                    * (ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2]);
            }
    }

  private:
    double k_;
};

} // namespace fem_example

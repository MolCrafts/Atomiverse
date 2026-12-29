/// @file cpu/finite_element/thin_shell.h
/// @brief Flat isotropic shell with discrete Kirchhoff bending.
#pragma once

#include "atomiverse/cpu/finite_element/weak_form.h"

namespace ATV::cpu::fem
{

/// @brief Small-strain membrane and bending on a LinearTriangle parallel to xy.
///        Displacements [m] take forces [N]. The slopes are the positive
///        derivatives of uz in x and y and take conjugate moments [N m].
///        StaticProblem requires at least one held node for each slope.
class ThinShell final : public WeakForm
{
  public:
    static constexpr std::array<Unknown, 5> kUnknowns{
        {Elasticity::kUnknowns[0],
         Elasticity::kUnknowns[1],
         Elasticity::kUnknowns[2],
         {node_column<AccReal>("slope_x"), node_column<AccReal>("slope_x_load"), node_column<int>("slope_x_held")},
         {node_column<AccReal>("slope_y"), node_column<AccReal>("slope_y_load"), node_column<int>("slope_y_held")}}};

    /// @brief Integrate the plane-stress law through a symmetric thickness.
    /// @param youngs_modulus Young's modulus [Pa], positive.
    /// @param poisson_ratio Poisson's ratio, strictly between -1 and 0.5.
    /// @param thickness Full thickness [m], positive.
    /// @throws std::invalid_argument for nonfinite or out-of-range parameters.
    ThinShell(double youngs_modulus, double poisson_ratio, double thickness);

    /// @brief Elastic modulus of the shell material.
    /// @return Young's modulus [Pa].
    [[nodiscard]] double youngs_modulus() const { return youngs_modulus_; }
    /// @brief Transverse contraction under uniaxial tension.
    /// @return Poisson's ratio [dimensionless].
    [[nodiscard]] double poisson_ratio() const { return poisson_ratio_; }
    /// @brief Distance between the two shell faces.
    /// @return Full thickness [m].
    [[nodiscard]] double thickness() const { return thickness_; }

    /// @return ux, uy, uz, slope_x and slope_y in node order.
    [[nodiscard]] std::span<const Unknown> unknowns() const override { return kUnknowns; }
    /// @brief Add the membrane and bending stiffness of the triangle.
    /// @param gradient Three barycentric gradients [1/m] in the xy plane.
    /// @param area Triangle area [m²].
    /// @param matrix Row-major 15 by 15 element matrix, node first.
    void add(std::span<const Vec3> gradient, double area, std::span<double> matrix) const override;

  private:
    double youngs_modulus_, poisson_ratio_, thickness_;
};

} // namespace ATV::cpu::fem

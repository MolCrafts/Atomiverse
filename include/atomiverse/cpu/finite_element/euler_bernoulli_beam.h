/// @file cpu/finite_element/euler_bernoulli_beam.h
/// @brief Planar beam with axial extension and shear-free bending.
#pragma once

#include "atomiverse/cpu/finite_element/weak_form.h"

namespace ATV::cpu::fem
{

/// @brief Static small-rotation beam on a LinearSegment parallel to xy.
///        Nodes share displacements [m] and a counterclockwise rotation about +z [rad].
///        Apply forces [N] and a moment [N m]. StaticProblem requires at least
///        one held value of each unknown, including rotation_z.
class EulerBernoulliBeam final : public WeakForm
{
  public:
    /// @brief Displacement and rotation columns with their loads and constraints.
    static constexpr std::array<Unknown, 3> kUnknowns{
        {Elasticity::kUnknowns[0],
         Elasticity::kUnknowns[1],
         {node_column<AccReal>("rotation_z"), node_column<AccReal>("rotation_z_load"),
          node_column<int>("rotation_z_held")}}};

    /// @brief Use a uniform section along the beam.
    /// @param axial_stiffness Young's modulus times area, EA [N].
    /// @param flexural_rigidity Young's modulus times second moment of area, EI [N m²].
    /// @throws std::invalid_argument if either parameter is nonpositive or nonfinite.
    EulerBernoulliBeam(double axial_stiffness, double flexural_rigidity);

    /// @brief Axial force per unit axial strain.
    /// @return EA [N].
    [[nodiscard]] double axial_stiffness() const { return axial_stiffness_; }
    /// @brief Bending moment per unit curvature.
    /// @return EI [N m²].
    [[nodiscard]] double flexural_rigidity() const { return flexural_rigidity_; }

    /// @brief Identify the three degrees of freedom per node.
    /// @return ux, uy and rotation_z in node order.
    [[nodiscard]] std::span<const Unknown> unknowns() const override { return kUnknowns; }
    /// @brief Add the exactly integrated axial and bending stiffness.
    /// @param gradient Opposite LinearSegment shape gradients [1/m] in the xy plane.
    /// @param length Segment length [m].
    /// @param matrix Row-major 6 by 6 element matrix, node first.
    void add(std::span<const Vec3> gradient, double length, std::span<double> matrix) const override;

  private:
    double axial_stiffness_, flexural_rigidity_;
};

} // namespace ATV::cpu::fem

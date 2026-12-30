/// @file cpu/finite_element/weak_form.h
/// @brief What is solved for: the unknowns at a node and the integrand of the
///        element matrix.
#pragma once

#include <array>
#include <span>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/finite_element/mesh.h"

namespace ATV::cpu::fem
{

/// @brief A linear elliptic problem at one point of an element. It knows
///        nothing of elements or linear solvers.
class WeakForm
{
  public:
    virtual ~WeakForm() = default;

    /// @return The unknowns at a node.
    [[nodiscard]] virtual std::span<const Unknown> unknowns() const = 0;

    /// @brief Add the contribution of one quadrature point to the element
    ///        matrix.
    /// @param gradient Shape-function gradient of each element node [1/m].
    /// @param volume   Measure at the point, a volume [m³], surface area [m²]
    ///                 or length [m].
    /// @param matrix   Row-major square matrix of size nodes × unknowns;
    ///                 unknown i of node a is row `a * unknowns + i`.
    virtual void add(std::span<const Vec3> gradient, double volume, std::span<double> matrix) const = 0;
};

/// @brief Where elasticity measures the volume change.
enum class VolumetricStrain
{
    Element, ///< Full integration at the element quadrature points.
    Nodal    ///< Volume-weighted vertex averages for LinearTetrahedron only.
};

/// @brief Small-strain isotropic elasticity. The unknowns are the
///        displacements `ux`, `uy`, `uz` [m]; their loads are forces [N].
class Elasticity final : public WeakForm
{
  public:
    static constexpr std::array<Unknown, 3> kUnknowns{
        {{node_column<AccReal>("ux"), node_column<AccReal>("ux_load"), node_column<int>("ux_held")},
         {node_column<AccReal>("uy"), node_column<AccReal>("uy_load"), node_column<int>("uy_held")},
         {node_column<AccReal>("uz"), node_column<AccReal>("uz_load"), node_column<int>("uz_held")}}};

    /// @brief Set the elastic constants and the treatment of volume change.
    /// @param youngs_modulus Young's modulus [Pa], positive.
    /// @param poisson_ratio  Poisson's ratio, between -1 and 0.5.
    /// @param volumetric_strain Integration rule for the bulk energy.
    /// @throws std::invalid_argument for invalid moduli or an unknown rule.
    Elasticity(double youngs_modulus, double poisson_ratio,
               VolumetricStrain volumetric_strain = VolumetricStrain::Element);

    /// @brief Read the integration rule for the bulk energy.
    /// @return The selected treatment of volume change.
    [[nodiscard]] VolumetricStrain volumetric_strain() const { return volumetric_strain_; }

    /// @brief Compute the isotropic bulk modulus.
    /// @return E / (3 (1 − 2ν)) [Pa].
    [[nodiscard]] double bulk_modulus() const { return youngs_modulus_ / (3 * (1 - 2 * poisson_ratio_)); }

    [[nodiscard]] std::span<const Unknown> unknowns() const override { return kUnknowns; }
    /// @brief Add the local integrand. Nodal uses −2μ/3 in place of λ
    ///        for the deviatoric part. stiffness() adds the projected bulk term.
    /// K_(a i)(b j) = ∫ λ ∂iNa ∂jNb + μ ∂jNa ∂iNb + μ δij ∇Na·∇Nb
    void add(std::span<const Vec3> gradient, double volume, std::span<double> matrix) const override;

  private:
    double youngs_modulus_, poisson_ratio_;
    VolumetricStrain volumetric_strain_;
};

/// @brief A straight bar along x that only stretches, for `LinearSegment`. The
///        unknown is the displacement `ux` [m]; its load is a force [N].
class AxialBar final : public WeakForm
{
  public:
    static constexpr std::array<Unknown, 1> kUnknowns{Elasticity::kUnknowns[0]};

    /// @param axial_stiffness Young's modulus times cross-section [N],
    ///                        positive.
    /// @throws std::invalid_argument if it is not positive.
    explicit AxialBar(double axial_stiffness);

    [[nodiscard]] std::span<const Unknown> unknowns() const override { return kUnknowns; }
    /// K_ab = ∫ EA ∂xNa ∂xNb
    void add(std::span<const Vec3> gradient, double volume, std::span<double> matrix) const override;

  private:
    double axial_stiffness_;
};

/// @brief Steady heat conduction. The unknown is the `temperature` [K]; its
///        load is a heat flow [W]. StaticProblem adds the optional heat_flux
///        block to temperature_load. Each row specifies an element and local
///        face (zero-based) and a uniform inward flux [W/m²]. Use distinct
///        exterior triangles or parallelograms with affine geometry.
class Conduction final : public WeakForm
{
  public:
    static constexpr std::array<Unknown, 1> kUnknowns{
        {{node_column<AccReal>("temperature"), node_column<AccReal>("temperature_load"),
          node_column<int>("temperature_held")}}};

    /// @param conductivity Thermal conductivity [W/(m K)], positive.
    /// @throws std::invalid_argument if it is not positive.
    explicit Conduction(double conductivity);

    [[nodiscard]] std::span<const Unknown> unknowns() const override { return kUnknowns; }
    /// K_ab = ∫ k ∇Na·∇Nb
    void add(std::span<const Vec3> gradient, double volume, std::span<double> matrix) const override;

  private:
    double conductivity_;
};

} // namespace ATV::cpu::fem

/// @file cpu/finite_element/element.h
/// @brief How a field varies inside an element: shape functions on a reference
///        element, quadrature points and faces.
#pragma once

#include <array>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::fem
{

namespace internal
{
struct PointLocation;
}

/// @brief A point of a quadrature rule on the reference element.
struct QuadraturePoint
{
    Vec3 at;         ///< reference position
    double weight{}; ///< the weights add up to the reference measure
};

/// @brief A node of a flat face and its share of a uniform flux.
struct FaceNode
{
    int node;     ///< index in `Element::nodes`
    double share; ///< the shares of a face add up to one
};

/// @brief The nodes on one boundary face.
using Face = std::vector<FaceNode>;

/// @brief One side of a convex reference element: a point is inside where
///        `normal · at + offset >= 0`.
struct Side
{
    Vec3 normal;
    double offset{};
};

/// @brief All that tells one element from another.
struct ElementTable
{
    int dimension;           ///< number of reference coordinates: 1, 2 or 3
    int order;               ///< degree up to which every polynomial is reproduced
    std::vector<Vec3> nodes; ///< reference positions; the corners come first
    /// The shape functions span these monomials x^i y^j z^k, one per node.
    std::vector<std::array<int, 3>> monomials;
    /// Points that integrate a product of two shape-function gradients exactly
    /// where the map from the reference element is affine.
    std::vector<QuadraturePoint> points;
    std::vector<Face> faces; ///< the boundary faces
    std::vector<Side> sides; ///< the reference element
};

/// @brief Shape functions on a reference element. It knows nothing of weak
///        forms or linear solvers.
///
/// The shape function of node a is the combination of the monomials that is
/// one at node a and zero at the others, so a new element is only a table:
///
/// @code
/// class LinearTriangularPrism final : public Element {
///   public:
///     LinearTriangularPrism() : Element(ElementTable{...}) {}
/// };
/// @endcode
class Element
{
  public:
    /// @throws std::invalid_argument if the monomials do not determine one
    ///         shape function per node, the points or sides are missing, or
    ///         the dimension is outside 1–3 or lacks enough nodes.
    explicit Element(ElementTable table);
    virtual ~Element() = default;

    /// @return Number of reference coordinates: 1 for a line, 2 for a surface, 3 for a solid.
    [[nodiscard]] int dimension() const { return table_.dimension; }
    /// @return Degree up to which every polynomial is reproduced.
    [[nodiscard]] int order() const { return table_.order; }
    /// @return Reference positions of the nodes; the corners come first.
    [[nodiscard]] std::span<const Vec3> nodes() const& { return table_.nodes; }
    void nodes() const&& = delete; ///< the span would outlive the element
    /// @return Points that integrate a product of two shape-function gradients
    ///         exactly where the map from the reference element is affine.
    [[nodiscard]] std::span<const QuadraturePoint> points() const& { return table_.points; }
    void points() const&& = delete; ///< the span would outlive the element
    /// @return The boundary faces.
    [[nodiscard]] std::span<const Face> faces() const& { return table_.faces; }
    void faces() const&& = delete; ///< the span would outlive the element
    /// @param at Reference position.
    /// @return Whether the point lies in the reference element or on its
    ///         boundary, up to rounding.
    [[nodiscard]] bool contains(const Vec3& at) const;
    /// @brief Write the value of every shape function.
    /// @param at  Reference position.
    /// @param out One value per node; they add up to one.
    void values(const Vec3& at, std::span<double> out) const;
    /// @brief Write the reference gradient of every shape function.
    /// @param at  Reference position.
    /// @param out One gradient per node.
    void gradients(const Vec3& at, std::span<Vec3> out) const;

  private:
    friend struct internal::PointLocation;
    ElementTable table_;
    /// Coefficient of monomial m in shape function a, at `m * nodes + a`.
    std::vector<double> coefficient_;
};

/// @brief Two nodes on a line; the gradient is constant. Its measure is a
///        length, so a weak form on it carries the cross-section.
class LinearSegment final : public Element
{
  public:
    LinearSegment();
};

/// @brief Three corners of a triangle with constant surface gradients.
///        The reference corners are (0,0), (1,0) and (0,1).
class LinearTriangle final : public Element
{
  public:
    LinearTriangle();
};

/// @brief Four nodes; the gradient is constant.
class LinearTetrahedron final : public Element
{
  public:
    LinearTetrahedron();
};

/// @brief Ten nodes: the corners, then the middles of the edges 01, 12, 02,
///        03, 13 and 23 (the order of VTK). The gradient is linear.
class QuadraticTetrahedron final : public Element
{
  public:
    QuadraticTetrahedron();
};

/// @brief Strain interpolation for an eight-node hexahedron.
enum class HexahedronStrain
{
    Standard, ///< Trilinear displacements, also suitable for conduction.
    Enhanced  ///< Nine local strain modes for bending with Elasticity.
};

/// @brief Eight nodes: around the bottom face, then around the top face (the
///        order of VTK). Linear along each edge. The shares of a face are
///        those of a parallelogram. Enhanced strain relieves shear locking
///        in bending without adding nodes.
class LinearHexahedron final : public Element
{
  public:
    /// @brief Choose the strain interpolation without changing the nodal basis.
    /// @param strain Standard by default. Enhanced requires Elasticity.
    explicit LinearHexahedron(HexahedronStrain strain = HexahedronStrain::Standard);

    /// @brief Inspect the strain interpolation.
    /// @return The formulation chosen at construction.
    [[nodiscard]] HexahedronStrain strain() const { return strain_; }

  private:
    HexahedronStrain strain_;
};

/// @brief Twenty nodes: those of a `LinearHexahedron`, then the edge middles
///        around the bottom, around the top and up the sides (the order of
///        VTK). Quadratic along each edge. The shares of a face are those of a
///        parallelogram; its corners have negative ones.
class QuadraticHexahedron final : public Element
{
  public:
    QuadraticHexahedron();
};

/// @brief Visit every quadrature point of an element placed in space.
/// @param element  The reference element.
/// @param position Position of each node [m].
/// @param visit    Called with the shape-function gradients in space [1/m]
///                 and the measure the point stands for: a volume [m³],
///                 surface area [m²] or length [m].
/// @return false, without visiting the point, for degenerate geometry
///         or an inverted solid.
[[nodiscard]] bool integrate(const Element& element, std::span<const Vec3> position,
                             const std::function<void(std::span<const Vec3>, double)>& visit);

/// @brief Find a point of space in an element placed there.
/// @param element  The reference element.
/// @param position Position of each node [m].
/// @param point    The point [m].
/// @return Its reference position, or nothing if it is outside the element.
[[nodiscard]] std::optional<Vec3> locate(const Element& element, std::span<const Vec3> position, const Vec3& point);

} // namespace ATV::cpu::fem

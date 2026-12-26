/// @file cpu/finite_element/element.h
/// @brief How a field varies inside an element: shape functions on a reference
///        element, quadrature points and faces.
#pragma once

#include <functional>
#include <span>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::fem {

/// @brief A point of a quadrature rule on the reference element.
struct QuadraturePoint {
    Vec3 at;       ///< reference position
    double weight; ///< the weights add up to the reference volume
};

/// @brief A node of a flat face and its share of a uniform flux.
struct FaceNode {
    int node;     ///< index in `Element::nodes`
    double share; ///< the shares of a face add up to one
};

/// @brief The nodes on one boundary face.
using Face = std::span<const FaceNode>;

/// @brief Shape functions on a reference element. It knows nothing of weak
///        forms or linear solvers.
class Element {
  public:
    virtual ~Element() = default;

    /// @return Degree of the shape functions.
    virtual int order() const = 0;
    /// @return Reference positions of the nodes; the corners come first.
    virtual std::span<const Vec3> nodes() const = 0;
    /// @return Points that integrate a product of two shape-function gradients
    ///         exactly on an element with straight edges.
    virtual std::span<const QuadraturePoint> points() const = 0;
    /// @return The boundary faces.
    virtual std::span<const Face> faces() const = 0;
    /// @brief Write the reference gradient of every shape function.
    /// @param at  Reference position.
    /// @param out One gradient per node.
    virtual void gradients(const Vec3& at, std::span<Vec3> out) const = 0;
};

/// @brief Four nodes; the gradient is constant.
class LinearTetrahedron final : public Element {
  public:
    int order() const override { return 1; }
    std::span<const Vec3> nodes() const override;
    std::span<const QuadraturePoint> points() const override;
    std::span<const Face> faces() const override;
    void gradients(const Vec3& at, std::span<Vec3> out) const override;
};

/// @brief Ten nodes: the corners, then the middles of the edges 01, 12, 02,
///        03, 13 and 23 (the order of VTK). The gradient is linear.
class QuadraticTetrahedron final : public Element {
  public:
    int order() const override { return 2; }
    std::span<const Vec3> nodes() const override;
    std::span<const QuadraturePoint> points() const override;
    std::span<const Face> faces() const override;
    void gradients(const Vec3& at, std::span<Vec3> out) const override;
};

/// @brief Visit every quadrature point of an element placed in space.
/// @param element  The reference element.
/// @param position Position of each node [m].
/// @param visit    Called with the shape-function gradients in space [1/m]
///                 and the volume the point stands for [m³].
/// @return false, without visiting the point, once the element is flat or
///         inverted there.
[[nodiscard]] bool
integrate(const Element& element, std::span<const Vec3> position,
          const std::function<void(std::span<const Vec3>, double)>& visit);

} // namespace ATV::cpu::fem

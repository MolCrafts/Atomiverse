/// @file cpu/finite_element/elastic_modes.h
/// @brief Small vibrations of a mesh with lumped nodal masses.
#pragma once

#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "atomiverse/cpu/finite_element/element.h"
#include "atomiverse/cpu/finite_element/weak_form.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::fem
{

/// @brief All constrained elastic modes, including any free rigid motions.
class ElasticModes
{
  public:
    /// @brief Set the uniform mass density.
    /// @param density Positive finite mass per length [kg/m] for a bar or per volume [kg/m³] for a solid.
    explicit ElasticModes(double density);

    /// @brief Read the material density.
    /// @return Mass per length [kg/m] or volume [kg/m³].
    [[nodiscard]] double density() const { return density_; }

    /// @brief Choose the shape functions.
    /// @param element LinearSegment along x for a bar or a volume element for a solid.
    void set_element(std::shared_ptr<const Element> element);

    /// @brief Choose the elastic material.
    /// @param weak_form AxialBar or Elasticity.
    void set_weak_form(std::shared_ptr<const WeakForm> weak_form);

    /// @brief Identify the required nodal columns.
    /// @return Displacement unknowns in component order.
    [[nodiscard]] std::span<const Unknown> unknowns() const;

    /// @brief Solve K φ = ω² M φ on the free components without modifying the mesh.
    ///
    /// With 32-bit integers, more than 32,766 free displacement components require a workspace
    /// length that the eigensolver cannot represent. The solve throws std::length_error in this case.
    ///
    /// @param frame Mesh with all displacement, load and hold columns. Only holds constrain increments.
    /// @return Ascending angular frequencies [rad/s] and a flat array of mass-normalized modes [kg⁻¹ᐟ²],
    ///         one node-major vector per frequency, with zeros on held components.
    /// @throws std::logic_error for missing parts.
    /// @throws std::invalid_argument for incompatible parts, an invalid mesh or no free components.
    /// @throws std::length_error if the total component count exceeds the index range or the eigensolver
    ///         workspace length exceeds the integer range.
    /// @throws std::runtime_error for solver failure or an invalid spectrum.
    [[nodiscard]] std::pair<std::vector<double>, std::vector<double>> run(const Frame& frame) const;

  private:
    double density_;
    std::shared_ptr<const Element> element_;
    std::shared_ptr<const WeakForm> weak_form_;
};

} // namespace ATV::cpu::fem

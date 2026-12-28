/// @file cpu/planewave/internal/radial_table.h
/// @brief Uniform-q interpolation tables for radial reciprocal transforms.
#pragma once

#include "atomiverse/core/precision.h"
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ATV::cpu::pw::internal
{

/// @brief Node spacing of every radial interpolation table [1/Bohr].
///
/// Spacing of the table, shared by the β, atomic-wavefunction, ρ_atom and
/// local-potential tables.
inline constexpr AccReal kRadialTableStep = static_cast<AccReal>(0.01);

/// @brief A radial transform tabulated on q = i·dq and interpolated with the
///        four-point forward Lagrange formula.
///
/// Every radial integral is tabulated once on a uniform q grid and evaluated
/// per vector by interpolation: with x = q/dq, i = ⌊x⌋, p = x − i,
///
///     f(q) ≈ f_i (1−p)(2−p)(3−p)/6 + f_{i+1} p(2−p)(3−p)/2
///          − f_{i+2} p(1−p)(3−p)/2 + f_{i+3} p(1−p)(2−p)/6.
///
/// Nodes are evaluated on first use, so a table costs one quadrature per
/// node actually reached (≤ q_max/dq + 4) instead of one per distinct |G|,
/// which in a low-symmetry cell is one per ±G pair. The transform must be
/// smooth in q on [0, q_max + 3 dq] (split off any singular analytic part
/// first, as LocalFourierTable does). The error is O(dq⁴ f⁽⁴⁾).
///
/// Scoped to one channel (species or projector); not thread-safe.
/// @tparam Transform Callable `Value(AccReal q)`; Value supports
///         `AccReal * Value` and `Value + Value`.
template <class Transform>
class RadialTable
{
  public:
    /// Tabulated value type.
    using Value = std::remove_cvref_t<std::invoke_result_t<Transform&, AccReal>>;

    /// @brief Wrap a radial transform.
    /// @param transform Callable taking q [1/Bohr].
    explicit RadialTable(Transform transform) : transform_(std::move(transform)) {}

    /// @brief Interpolated transform at @p q.
    /// @param q Reciprocal radius [1/Bohr], finite and ≥ 0.
    /// @return Four-point Lagrange interpolant of the tabulated nodes.
    /// @throws std::invalid_argument for a negative, nonfinite or huge q.
    Value operator()(AccReal q)
    {
        const AccReal x = q / kRadialTableStep;
        if (!(q >= 0) || !(x < static_cast<AccReal>(1e8)))
            throw std::invalid_argument("radial table: invalid momentum");
        const auto i = static_cast<std::size_t>(x);
        const AccReal p = x - AccReal(i);
        const AccReal u = 1 - p;
        const AccReal v = 2 - p;
        const AccReal w = 3 - p;
        reach(i + 3);
        return (u * v * w / 6) * *nodes_[i] + (p * v * w / 2) * *nodes_[i + 1] + (-p * u * w / 2) * *nodes_[i + 2] +
               (p * u * v / 6) * *nodes_[i + 3];
    }

    /// @brief q derivative of the same interpolant: the exact slope of what
    ///        `operator()` returns, so an energy built from interpolated values
    ///        and its strain derivative built from these slopes agree to
    ///        round-off.
    /// @param q Reciprocal radius [1/Bohr], finite and ≥ 0.
    /// @return d/dq of the four-point Lagrange interpolant [Value·Bohr].
    /// @throws std::invalid_argument for a negative, nonfinite or huge q.
    Value slope(AccReal q)
    {
        const AccReal x = q / kRadialTableStep;
        if (!(q >= 0) || !(x < static_cast<AccReal>(1e8)))
            throw std::invalid_argument("radial table: invalid momentum");
        const auto i = static_cast<std::size_t>(x);
        const AccReal p = x - AccReal(i);
        const AccReal u = 1 - p;
        const AccReal v = 2 - p;
        const AccReal w = 3 - p;
        reach(i + 3);
        const AccReal h = 1 / kRadialTableStep;
        return (-h * (u * v + v * w + u * w) / 6) * *nodes_[i] + (h * (v * w - p * w - p * v) / 2) * *nodes_[i + 1] +
               (-h * (u * w - p * w - p * u) / 2) * *nodes_[i + 2] + (h * (u * v - p * u - p * v) / 6) * *nodes_[i + 3];
    }

    /// @brief Number of nodes evaluated so far (quadrature count).
    /// @return Count of tabulated nodes.
    [[nodiscard]] std::size_t evaluated() const
    {
        std::size_t count = 0;
        for (const auto& node : nodes_)
            count += node.has_value();
        return count;
    }

  private:
    void reach(std::size_t last)
    {
        if (nodes_.size() <= last)
            nodes_.resize(last + 1);
        for (std::size_t i = last - 3; i <= last; ++i)
        {
            if (!nodes_[i])
                nodes_[i] = transform_(static_cast<AccReal>(i) * kRadialTableStep);
        }
    }

    Transform transform_;
    std::vector<std::optional<Value>> nodes_;
};

} // namespace ATV::cpu::pw::internal

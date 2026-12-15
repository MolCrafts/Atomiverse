/// @file cpu/planewave/internal/radial_shells.h
/// @brief Exact-radius memo for radial reciprocal transforms.
#pragma once

#include "atomiverse/core/precision.h"
#include <type_traits>
#include <unordered_map>

namespace ATV::cpu::pw::internal {

/// @brief Evaluate a radial transform once per distinct |G| (or |G+k|).
///
/// Many reciprocal vectors share a norm. Only bit-identical radii share a
/// value, so the result is exactly what calling the transform per vector
/// gives; phases, harmonics and directions stay per vector. For M vectors
/// with S distinct radii and an L-point radial quadrature this costs
/// O(M + S L) instead of O(M L), with O(S) host storage. Scoped to one
/// channel (species or projector); not thread-safe.
/// @tparam Transform Callable `Value(AccReal radius)`.
template <class Transform>
class RadialShells {
    using Value = std::invoke_result_t<Transform&, AccReal>;
    Transform transform_;
    std::unordered_map<AccReal, Value> values_;

  public:
    /// @brief Wrap a radial transform.
    /// @param transform Callable taking a radius [1/Bohr].
    explicit RadialShells(Transform transform) : transform_(transform) {}

    /// @brief The transform at @p radius, computed on first use.
    /// @param radius Reciprocal radius [1/Bohr].
    /// @return Cached transform value (valid for this object's lifetime).
    const Value& operator()(AccReal radius) {
        auto [shell, inserted] = values_.try_emplace(radius);
        if (inserted)
            shell->second = transform_(radius);
        return shell->second;
    }
};

} // namespace ATV::cpu::pw::internal

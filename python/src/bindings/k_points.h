/// @file python/src/bindings/k_points.h
/// @brief Python type of the Monkhorst–Pack mesh, which several periodic
///        methods take.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>

#include <array>
#include <nanobind/stl/vector.h>

#include "atomiverse/electronic/k_points.h"

namespace nb = nanobind;

/// @brief Register `MonkhorstPack` on the module, unless another domain did.
/// @param m Extension module.
inline void bind_monkhorst_pack(nb::module_& m)
{
    using ATV::electronic::MonkhorstPack;
    if (nb::type<MonkhorstPack>().is_valid())
        return;
    nb::class_<MonkhorstPack>(m, "MonkhorstPack", "Regular k-point mesh of a periodic calculation.")
        .def(
            "__init__",
            [](MonkhorstPack* self, const std::array<int, 3>& mesh, bool gamma_centered, bool time_reversal) {
                new (self) MonkhorstPack{mesh, gamma_centered, time_reversal};
            },
            nb::arg("mesh") = std::array<int, 3>{1, 1, 1}, nb::arg("gamma_centered") = false,
            nb::arg("time_reversal") = true)
        .def_ro("mesh", &MonkhorstPack::mesh, "Points along each reciprocal axis; (1, 1, 1) is Gamma alone.")
        .def_ro("gamma_centered", &MonkhorstPack::gamma_centered,
                "Shift the mesh so that it contains Gamma. An odd mesh always does.")
        .def_ro("time_reversal", &MonkhorstPack::time_reversal,
                "Keep one point of each pair (k, -k) with the weight of both.");
}

/// @brief Register explicit fractional points once across periodic domains.
/// @param m Extension module.
inline void bind_k_point_list(nb::module_& m)
{
    using ATV::electronic::KPointList;
    if (nb::type<KPointList>().is_valid())
        return;
    nb::class_<KPointList>(m, "KPointList", "Explicit k points of a periodic calculation.")
        .def(
            "__init__",
            [](KPointList* self, std::vector<std::array<double, 3>> points, std::vector<double> weights) {
                new (self) KPointList{std::move(points), std::move(weights)};
            },
            nb::arg("points"), nb::arg("weights"))
        .def_ro("points", &KPointList::points, "Fractional coordinates.")
        .def_ro("weights", &KPointList::weights, "Relative weights, one per point.");
}

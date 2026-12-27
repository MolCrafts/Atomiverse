#pragma once
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/units/frame.h"
#include "molpy_frame_bridge.h"
#include <nanobind/stl/vector.h>

namespace ATV::python {
template <class Method>
void bind_voronoi_volume(nb::module_& m, const char* name) {
    nb::class_<Method>(
        m, name,
        "Unweighted periodic Voronoi cells for all sites in a snapshot.")
        .def(nb::init<>())
        .def(
            "volumes",
            [](const Method& self, nb::object frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work =
                    units::convert(cpu::internal::materialize(
                                       *ref, cpu::internal::EmptyHost::allow),
                                   "metal");
                nb::gil_scoped_release release;
                return self.volumes(work);
            },
            nb::arg("frame"),
            "Return a list of volumes in Å³ in molpy.Frame row order. "
            "Nonfinite coordinates raise ValueError with the zero-based row "
            "index. "
            "The input is unchanged. Supply physical units and a zero-origin, "
            "fully periodic orthorhombic box. Empty frames and missing or "
            "triclinic boxes raise ValueError. Missing coordinates, nonzero "
            "origins and partial periodicity raise RuntimeError. Sites closer "
            "than 1e-6 Å under periodic images raise RuntimeError with their "
            "row indices.");
}
} // namespace ATV::python

#pragma once
#include "atomiverse/cpu/dynamics/virtual_sites.h"
#include <nanobind/nanobind.h>

namespace ATV::python {
template <class Sites>
void bind_virtual_sites(nanobind::module_& m, const char* name) {
    namespace nb = nanobind;
    nb::class_<Sites>(
        m, name,
        "Massless sites defined by Frame tags. Register one table per MD.")
        .def(nb::init<>())
        .def_static("tip4p_alpha", &cpu::md::VirtualSites::tip4p_alpha,
                    nb::arg("qdist"), nb::arg("r_oh"), nb::arg("theta_hoh"),
                    "Return the TIP4P weight for two lengths and the HOH angle "
                    "in radians.")
        .def("add_weighted3", &Sites::add_weighted3, nb::arg("site_tag"),
             nb::arg("p0"), nb::arg("p1"), nb::arg("p2"), nb::arg("alpha"),
             "Weight p0 by 1-alpha and p1 and p2 by alpha/2 each.")
        .def("add_out_of_plane3", &Sites::add_out_of_plane3,
             nb::arg("site_tag"), nb::arg("p0"), nb::arg("p1"), nb::arg("p2"),
             nb::arg("a"), nb::arg("b"), nb::arg("c"),
             "Place at p0+a*d1+b*d2+c*(d1 cross d2), with di=pi-p0 and c in "
             "inverse length.");
}
} // namespace ATV::python

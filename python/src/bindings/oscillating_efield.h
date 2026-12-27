#pragma once

#include <nanobind/nanobind.h>

namespace ATV::python {
template <class Wave>
void bind_oscillating_efield(nanobind::module_& m, const char* name,
                             const char* device) {
    namespace nb = nanobind;
    nb::class_<Wave>(
        m, name,
        "Uniform cosine field on charged atoms in an orthorhombic box. "
        "Edit amplitudes (run field units), period (run time) or phase "
        "(radians) between local MD runs. The integrator supplies dt.")
        .def(nb::init<double, double, double, double, double, double>(),
             nb::arg("Ex0"), nb::arg("Ey0"), nb::arg("Ez0"), nb::arg("period"),
             nb::arg("dt"), nb::arg("phase") = 0.)
        .def_prop_ro("device", [device](const Wave&) { return device; })
        .def_rw("Ex0", &Wave::Ex0)
        .def_rw("Ey0", &Wave::Ey0)
        .def_rw("Ez0", &Wave::Ez0)
        .def_rw("period", &Wave::period)
        .def_rw("phase", &Wave::phase)
        .def_ro("dt", &Wave::dt, "Effective timestep in run time units.")
        .def("set_timestep", &Wave::set_timestep, nb::arg("dt"),
             "Set a positive timestep when no integrator publishes one.");
}
} // namespace ATV::python

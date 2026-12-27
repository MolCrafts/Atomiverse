#pragma once

#include <nanobind/nanobind.h>

namespace ATV::python {
template <class Field>
void bind_dfield(nanobind::module_& m, const char* name, const char* device) {
    namespace nb = nanobind;
    nb::class_<Field>(m, name, "Uniform displacement field on point charges.")
        .def(nb::init<double, double, double>(), nb::arg("Dx"), nb::arg("Dy"),
             nb::arg("Dz"))
        .def_prop_ro("device", [device](const Field&) { return device; })
        .def_rw("Dx", &Field::Dx)
        .def_rw("Dy", &Field::Dy)
        .def_rw("Dz", &Field::Dz)
        .def_rw("polarization_feedback", &Field::polarization_feedback)
        .def_prop_ro("last_energy", &Field::last_energy,
                     "Field energy in run units.")
        .def_prop_ro("last_Pz", &Field::last_Pz,
                     "Itinerant polarization in charge per area.")
        .def_prop_ro("last_Ez", &Field::last_Ez,
                     "Maxwell field in run field units.");
}
} // namespace ATV::python

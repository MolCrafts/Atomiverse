#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

namespace ATV::python {
template <class Work>
void bind_charging_work(nanobind::module_& m, const char* name,
                        const char* device) {
    namespace nb = nanobind;
    nb::class_<Work>(
        m, name,
        "Add -sum(Psi * Q) to Evaluate or MD energy without changing forces or "
        "solving charges. Supply unique electrode_types (atoms.type_id) and "
        "matching potential_V in volts. Unlisted types contribute zero. "
        "Requires "
        "atoms.charge in e, metal units and a local run.")
        .def(nb::init<std::vector<int>, std::vector<double>>(),
             nb::arg("electrode_types"), nb::arg("potential_V"))
        .def_prop_ro("device", [device](const Work&) { return device; })
        .def_prop_ro("last_work", &Work::last_work,
                     "Charging work at the last evaluation [eV].");
}
} // namespace ATV::python

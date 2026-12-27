#pragma once
#include <nanobind/nanobind.h>

template <class Method, class Component>
void bind_gfn0_method(nanobind::module_& m, const char* name,
                      const char* device) {
    namespace nb = nanobind;
    nb::class_<Method, Component>(
        m, name,
        "Non-SCC GFN0-xTB for isolated closed-shell H/C/N/O molecules with "
        "integer occupations. Pass the net charge in e. Evaluate in metal "
        "units writes energy (eV) and replaces atom charges with Hamiltonian "
        "EEQ charges (e) on every call.")
        .def(nb::init<int>(), nb::arg("charge") = 0)
        .def_prop_ro("device", [device](const Method&) { return device; })
        .def_ro("charge", &Method::charge, "Net molecular charge (e).")
        .def_rw("with_forces", &Method::with_forces,
                "Include analytic forces (eV/Å). Default is False.")
        .def("last_energy", &Method::last_energy, "Last total energy (eV).");
}

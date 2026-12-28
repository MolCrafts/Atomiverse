/// @brief Shared Python interface for concrete native CPU/CUDA NDDO methods.
#pragma once
#include "method_entry.h"
#include <nanobind/nanobind.h>

// Only Python marshaling is shared: every operation invokes the concrete
// method's public Frame boundary. No solver, parameters or runtime are copied.
// DriverNode is a nonzero-offset base of these multiply inherited methods.
// The binding cannot adjust that cast; mount them through concrete typed setters.
template <class Method>
void bind_nddo_method(nb::module_& m, const char* name, const char* device,
                      bool local_forces_in_launcher = false,
                      void (*run)(Method&, nb::object) = &run_method<Method>) {
    nb::class_<Method> cls(m, name);
    if constexpr (requires { &Method::sto6g; }) {
        cls.def(nb::init<int, int, int, double, double, bool>(),
                nb::arg("charge"), nb::arg("multiplicity"), nb::arg("max_iter"),
                nb::arg("density_tol"), nb::arg("energy_tol"), nb::arg("sto6g"))
            .def_ro("sto6g", &Method::sto6g);
    }
    cls.def(nb::init<int, int, int, double, double>(), nb::arg("charge") = 0,
            nb::arg("multiplicity") = 1, nb::arg("max_iter") = 200,
            nb::arg("density_tol") = 1e-8, nb::arg("energy_tol") = 1e-10)
        .def_ro("charge", &Method::charge)
        .def_ro("multiplicity", &Method::multiplicity)
        .def_rw("max_iter", &Method::max_iter)
        .def_rw("density_tol", &Method::density_tol)
        .def_rw("energy_tol", &Method::energy_tol)
        .def_prop_ro("device", [device](const Method&) { return device; });
    cls.def("run", run, nb::arg("frame"),
            "Write energy and charges; keep existing forces.");
    // AM1/RM1 keep their local CPU force entry under the MPI launcher. The
    // other methods and CUDA have no MPI force payload.
    cls.def("forces",
            local_forces_in_launcher ? &method_forces<Method>
                                     : &local_forces<Method>,
            nb::arg("frame"),
            "Write energy, charges and analytic forces; return the (N, 3) "
            "forces in Frame units.");
    if constexpr (requires { &Method::last_heat_of_formation; }) {
        bind_last_results(cls);
        bind_last_scc(cls);
        cls.def("last_heat_of_formation", &Method::last_heat_of_formation,
                "Heat of formation in the units of last_energy(): the energy "
                "of forming the molecule from its elements in their standard "
                "states, which these methods are fitted to.");
    } else {
        cls.def("last_result", &Method::last_result,
                nb::rv_policy::reference_internal,
                "Current method results, downloaded from the device here.");
    }
    cls.def("has_density", &Method::has_density)
        .def("shutdown", &Method::shutdown);
}

/// @brief Shared Python interface for concrete native CPU/CUDA NDDO methods.
#pragma once
#include "atomiverse/semiempirical/nddo_result.h"
#include "method_entry.h"
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <string_view>

// Only Python marshaling is shared: every operation invokes the concrete
// method's public Frame boundary. No solver, parameters or runtime are copied.
// DriverNode is a nonzero-offset base of these multiply inherited methods.
// The binding cannot adjust that cast; mount them through concrete typed setters.
template <class Method>
void bind_nddo_method(nb::module_& m, const char* name, const char* device, bool local_forces_in_launcher = false,
                      ATV::semiempirical::NDDOResult (*energy)(Method&, const nb::object&) = &method_energy<Method>)
{
    nb::class_<Method> cls(m, name);
    if constexpr (requires { &Method::sto6g; })
    {
        cls.def(nb::init<int, int, bool>(), nb::arg("charge") = 0, nb::arg("multiplicity") = 1,
                nb::arg("sto6g") = false)
            .def_prop_ro("sto6g", &Method::sto6g, "Whether the overlaps are STO-6G.");
    }
    else
    {
        cls.def(nb::init<int, int>(), nb::arg("charge") = 0, nb::arg("multiplicity") = 1);
    }
    cls.def_prop_ro("charge", &Method::charge, "Total molecular charge [e].")
        .def_prop_ro("multiplicity", &Method::multiplicity, "Spin multiplicity 2S+1.")
        .def("set_convergence", &Method::set_convergence, nb::arg("density_tol"), nb::arg("energy_tol") = nb::none(),
             "Set the largest accepted change of a density matrix element and of "
             "the energy [eV]; both must pass. Without energy_tol it is "
             "density_tol / 100, but not below 1e-10 eV.")
        .def("set_max_iter", &Method::set_max_iter, nb::arg("max_iter"),
             "Set the iteration cap. A solve that reaches it raises RuntimeError.")
        .def_prop_ro("density_tol", &Method::density_tol,
                     "Density tolerance of the solve (dimensionless); at most 1e-13 for an open shell.")
        .def_prop_ro("energy_tol", &Method::energy_tol, "Energy tolerance of the solve [eV].")
        .def_prop_ro("max_iter", &Method::max_iter, "Iteration cap.")
        .def_prop_ro("device", [device](const Method&) { return device; });
    cls.def("calc_energy", energy, nb::arg("frame"),
            "Write energy and charges, keep existing forces, and return the result of the solve.");
    // AM1/RM1 keep their local CPU force entry under the MPI launcher. The
    // other methods and CUDA have no MPI force payload.
    cls.def("calc_forces", local_forces_in_launcher ? &method_forces<Method> : &local_forces<Method>, nb::arg("frame"),
            "Write energy, charges and analytic forces; return the (N, 3) "
            "forces in Frame units.");
    if (std::string_view(device) == "cpu")
    {
        cls.def("last_result", &Method::last_result, nb::rv_policy::copy,
                "Snapshot of the latest evaluation, including a force or nested call. "
                "If Python Frame conversion fails before evaluation, the previous snapshot stays intact. "
                "A failed native solve sets converged to False and clears the dipole.");
    }
    bind_last_results(cls);
    bind_last_scc(cls);
    cls.def("last_heat_of_formation", &Method::last_heat_of_formation,
            "Heat of formation in the units of last_energy(): the energy of "
            "forming the molecule from its elements in their standard states, "
            "which these methods are fitted to.");
    cls.def("has_density", &Method::has_density).def("shutdown", &Method::shutdown);
}

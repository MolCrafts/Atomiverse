/// @brief Python face of the convergence settings of a coupled-cluster method.
#pragma once

#include <nanobind/nanobind.h>

namespace nb = nanobind;

/// @brief Bind the setters and read-only properties of `AmplitudeIteration`.
/// @tparam Method `ReferenceRun` around a coupled-cluster solver.
/// @param cls Class that receives them.
template <class Method, class... Extra>
void bind_amplitude_iteration(nb::class_<Method, Extra...>& cls)
{
    cls.def(
           "set_convergence", [](Method& self, double tol) { self.solver.set_convergence(tol); }, nb::arg("tol"),
           "Set the tolerance on the amplitude increment (> 0, dimensionless, "
           "1e-10): max|dt| of a closed shell, the packed Euclidean norm of UCCSD.")
        .def(
            "set_max_iter", [](Method& self, int max_iter) { self.solver.set_max_iter(max_iter); }, nb::arg("max_iter"),
            "Set the cap on amplitude updates (>= 1, 100).")
        .def(
            "set_diis", [](Method& self, int history) { self.solver.set_diis(history); }, nb::arg("history"),
            "Set how many amplitude vectors DIIS keeps (0 to 8, 8). 0 keeps the plain Jacobi updates.")
        .def_prop_ro("tol", [](const Method& self) { return self.solver.tol(); })
        .def_prop_ro("max_iter", [](const Method& self) { return self.solver.max_iter(); })
        .def_prop_ro("diis_history", [](const Method& self) { return self.solver.diis_history(); });
}

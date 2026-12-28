#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "molpy_frame_bridge.h"
#include "units_binding.h"
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace ATV::python {
template <class QEq>
void bind_qeq(nb::module_& m, const char* class_name) {
    nb::class_<QEq>(m, class_name,
                    "Fixed-geometry point charges with an inclusive cutoff "
                    "[length] and constrained qtot [charge].")
        .def(nb::init<double, double>(), nb::arg("cutoff"),
             nb::arg("qtot") = 0.)
        .def(
            "set_type",
            [](QEq& self, int type, double chi, double eta) -> QEq& {
                return self.set_type(type, chi, eta);
            },
            nb::arg("type"), nb::arg("chi"), nb::arg("eta"),
            nb::rv_policy::reference_internal,
            "Register type_id, electronegativity [energy/charge] and positive "
            "hardness [energy/charge²]. Return self.")
        .def(
            "run",
            [](QEq& self, nb::object frame,
               const std::optional<std::string>& style) {
                auto ref = borrow_molpy_frame(frame);
                auto work = cpu::internal::materialize(
                    *ref, cpu::internal::EmptyHost::allow);
                const auto name = python::resolve_units(style);
                {
                    nb::gil_scoped_release release;
                    self.run(work, name);
                }
                // Full MD write-back would also add velocities, forces and images.
                const auto* charge = work.span(kAtom_charge).data();
                const std::vector<double> values(charge,
                                                 charge + work.nlocal());
                molrs::frame_set_column_f64(
                    *ref, "atoms", "charge",
                    ::rust::Slice<const double>(values.data(), values.size()));
            },
            nb::arg("frame"), nb::arg("units") = nb::none(),
            "Solve a positive-definite hardness matrix in run units (default "
            "units_style()). Write only atoms.charge in Frame units.")
        .def_prop_ro("pcg_iterations", &QEq::pcg_iterations,
                     "PCG updates for -chi and -1 (both zero for Cholesky).")
        .def_prop_ro("charges", &QEq::charges,
                     "Charges in row order [run charge].")
        .def_prop_ro("net_charge", &QEq::net_charge,
                     "Sum of charges [run charge].")
        .def_prop_ro("qeq_energy", &QEq::qeq_energy,
                     "Minimized full QEq objective [run energy].");
}
} // namespace ATV::python

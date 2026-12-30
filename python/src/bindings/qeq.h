#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "molpy_frame_bridge.h"
#include "units_binding.h"
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace ATV::python
{
template <class QEq>
void bind_qeq(nb::module_& m, const char* class_name)
{
    nb::class_<QEq> cls(m, class_name, "Charge equilibration within a cutoff [length] at fixed qtot [charge].");
    cls.def(nb::init<double, double>(), nb::arg("cutoff"), nb::arg("qtot") = 0.);
    if constexpr (requires(QEq& model) { model.set_type(1, 0., 1., 1.); })
    {
        cls.def("set_type", &QEq::set_type, nb::arg("type"), nb::arg("chi"), nb::arg("eta"),
                nb::arg("gamma") = nb::none(),
                "Register chi [energy/charge], full hardness [energy/charge²] and optional gamma [1/length]. "
                "Positive gamma on every type selects neutral shielded charges.");
    }
    else
    {
        cls.def("set_type", &QEq::set_type, nb::arg("type"), nb::arg("chi"), nb::arg("eta"),
                "Register electronegativity [energy/charge] and hardness [energy/charge²].");
    }
    cls.def("set_total_charge", &QEq::set_total_charge, nb::arg("qtot"), "Set the constrained total charge [charge].")
        .def_prop_ro("cutoff", &QEq::cutoff, "Inclusive cutoff [length].")
        .def_prop_ro("qtot", &QEq::qtot, "Constrained total charge [charge].")
        .def(
            "run",
            [](QEq& self, const nb::object& frame, const std::optional<std::string>& style) {
                auto ref = borrow_molpy_frame(frame);
                auto work = cpu::internal::materialize(*ref, cpu::internal::EmptyHost::allow);
                const auto name = python::resolve_units(style);
                {
                    nb::gil_scoped_release release;
                    self.run(work, name);
                }
                // Full MD write-back would also add velocities, forces and images.
                const auto* charge = work.span(kAtom_charge).data();
                const std::vector<double> values(charge, charge + work.nlocal());
                molrs::frame_set_column_f64(*ref, "atoms", "charge",
                                            ::rust::Slice<const double>(values.data(), values.size()));
            },
            nb::arg("frame"), nb::arg("units") = nb::none(),
            "Solve a positive-definite hardness matrix in run units (default "
            "units_style()). Write only atoms.charge in Frame units.")
        .def_prop_ro("pcg_iterations", &QEq::pcg_iterations, "PCG updates for -chi and -1 (both zero for Cholesky).")
        .def_prop_ro("charges", &QEq::charges, "Charges in row order [run charge].")
        .def_prop_ro("net_charge", &QEq::net_charge, "Sum of charges [run charge].")
        .def_prop_ro("qeq_energy", &QEq::qeq_energy, "Minimized full QEq objective [run energy].");
}
} // namespace ATV::python

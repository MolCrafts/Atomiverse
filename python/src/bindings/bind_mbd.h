#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/scf/mbd.h"
#include "molpy_frame_bridge.h"
#include "result_array.h"

inline void bind_mbd(nb::module_& m)
{
    using ATV::cpu::scf::MBD;
    nb::class_<MBD>(m, "MBD", "Isolated energy-only MBD@rsSCS at fixed Hirshfeld volume ratios. PBE damping defaults.")
        .def(nb::init<double, double>(), nb::arg("beta") = 0.83, nb::arg("damping") = 6.0)
        .def_prop_ro("beta", &MBD::beta, "Dimensionless range scale.")
        .def_prop_ro("damping", &MBD::damping, "Dimensionless Fermi steepness.")
        .def(
            "calc_energy",
            [](MBD& self, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy_for_run(*ref, "electronic");
                nb::gil_scoped_release release;
                return self.calc_energy(work);
            },
            nb::arg("frame"),
            "Dispersion only [Ha]. Supply an unboxed Frame with atomic numbers, positions [Å] "
            "and positive float64 atoms.hirshfeld_ratio in the same order.")
        .def_prop_ro(
            "screened_alpha", [](const MBD& self) { return to_vector_array(self.screened_alpha()); },
            nb::rv_policy::move,
            "Copy of static screened polarizabilities [Bohr³] in Frame order from the "
            "last successful call, initially empty.");
}

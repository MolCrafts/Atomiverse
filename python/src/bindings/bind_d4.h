#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/scf/dftd4.h"
#include "molpy_frame_bridge.h"
#include "result_array.h"
#include <optional>
#include <type_traits>
#include <vector>

// Only CPU calls release the GIL. CUDA reuses mutable workspace per instance.
template <class D4>
void bind_d4(nb::module_& m, const char* name) {
    constexpr ATV::cpu::scf::D4 defaults{};
    nb::class_<D4>(
        m, name,
        "Isolated D4 with BJ damping. Charge is in e, a2 in Bohr. "
        "Requires distinct atomic positions. PBE defaults with ATM off "
        "(s9=1 enables ATM).")
        .def(nb::init<double, double, double, double, double, double, double,
                      double, double>(),
             nb::kw_only(), nb::arg("s6") = defaults.s6,
             nb::arg("s8") = defaults.s8, nb::arg("a1") = defaults.a1,
             nb::arg("a2") = defaults.a2, nb::arg("ga") = defaults.ga,
             nb::arg("gc") = defaults.gc, nb::arg("wf") = defaults.wf,
             nb::arg("charge") = defaults.charge, nb::arg("s9") = defaults.s9)
        .def_ro("s6", &D4::s6)
        .def_ro("s8", &D4::s8)
        .def_ro("a1", &D4::a1)
        .def_ro("a2", &D4::a2)
        .def_ro("ga", &D4::ga)
        .def_ro("gc", &D4::gc)
        .def_ro("wf", &D4::wf)
        .def_ro("charge", &D4::charge)
        .def_ro("s9", &D4::s9)
        .def(
            "energy",
            [](const D4& d4, nb::object frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy_for_run(*ref, "electronic");
                std::optional<nb::gil_scoped_release> release;
                if constexpr (std::is_same_v<D4, ATV::cpu::scf::D4>)
                    release.emplace();
                return d4.energy(work);
            },
            nb::arg("frame"),
            "Dispersion energy [Ha] for atomic numbers and Å coordinates. "
            "Ignores the box.")
        .def(
            "forces",
            [](const D4& d4, nb::object frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy_for_run(*ref, "electronic");
                std::vector<double> values;
                {
                    std::optional<nb::gil_scoped_release> release;
                    if constexpr (std::is_same_v<D4, ATV::cpu::scf::D4>)
                        release.emplace();
                    const auto forces = d4.forces(work);
                    values.reserve(3 * forces.size());
                    for (const auto& row : forces)
                        values.insert(values.end(), row.begin(), row.end());
                }
                return to_matrix_array(values, work.nlocal(), 3);
            },
            nb::arg("frame"),
            "Analytic forces [Ha/Bohr] in Frame order as a new (N, 3) array. "
            "Leaves the Frame unchanged.");
}

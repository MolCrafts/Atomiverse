/// @brief Common grid and supplied-sample interface for molecular ESP fits.
#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "molpy_frame_bridge.h"
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>

template <class Model, void (*Check)() = nullptr>
void bind_esp_potential(nb::class_<Model>& cls) {
    cls.def(nb::init<>())
        .def(
            "grid",
            [](const Model& model, nb::object frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                nb::gil_scoped_release release;
                return model.grid(work);
            },
            nb::arg("frame"),
            "Return ordered probe triples in Frame length units. "
            "Nonfinite coordinates or missing Bondi radii raise ValueError.")
        .def(
            "fit_potential",
            [](const Model& model, const std::vector<double>& values,
               const std::vector<std::array<double, 3>>& grid, nb::object frame,
               double q_tot) {
                if constexpr (Check != nullptr)
                    Check();
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                nb::gil_scoped_release release;
                return model.fit_potential(values, grid, work, q_tot);
            },
            nb::arg("values"), nb::arg("grid"), nb::arg("frame"),
            nb::arg("q_tot"),
            "Fit charges in atom order with total q_tot, without RHF. Use "
            "Frame units for potentials, probe positions and charges "
            "(eV/e, angstrom and e for electronic, Hartree/e, angstrom "
            "and e when unannotated).");
}

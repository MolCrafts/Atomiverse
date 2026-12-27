#pragma once

#include "atomiverse/cpu/scf/internal/selected_ci.h"
#include "reference_run.h"

template <class Solver, class Reference, int MaxWidth,
          void (*Check)() = nullptr>
void bind_selected_ci(nb::module_& m, const char* name) {
    using SelectedCI = ReferenceRun<Solver, Reference, Check>;
    nb::class_<SelectedCI>(
        m, name,
        "One variational ground state on molecular RHF. Selection, tolerances "
        "and shift in Hartree. Pruning uses spin marginal norms.")
        .def(
            "__init__",
            [](SelectedCI* self, Reference& rhf, double select_cutoff,
               double ci_coeff_cutoff, double tol, double start_tol,
               double tol_decay_rate, double level_shift, int max_space,
               int max_cycle, int max_strings) {
                SelectedCI handle(rhf);
                auto& ci = handle.solver;
                ci.select_cutoff = select_cutoff;
                ci.ci_coeff_cutoff = ci_coeff_cutoff;
                ci.tol = tol;
                ci.start_tol = start_tol;
                ci.tol_decay_rate = tol_decay_rate;
                ci.level_shift = level_shift;
                ci.max_space = max_space;
                ci.max_cycle = max_cycle;
                ci.max_strings = max_strings;
                ATV::cpu::scf::internal::validate_selected_ci(ci, MaxWidth);
                new (self) SelectedCI(handle);
            },
            nb::arg("rhf"), nb::kw_only(), nb::arg("select_cutoff") = 1e-3,
            nb::arg("ci_coeff_cutoff") = 1e-4, nb::arg("tol") = 1e-12,
            nb::arg("start_tol") = 3e-4, nb::arg("tol_decay_rate") = 0.3,
            nb::arg("level_shift") = 1e-3, nb::arg("max_space") = 12,
            nb::arg("max_cycle") = 100, nb::arg("max_strings") = 512,
            nb::keep_alive<1, 2>())
        .def_prop_ro(
            "select_cutoff",
            [](const SelectedCI& self) { return self.solver.select_cutoff; })
        .def_prop_ro(
            "ci_coeff_cutoff",
            [](const SelectedCI& self) { return self.solver.ci_coeff_cutoff; })
        .def_prop_ro("tol",
                     [](const SelectedCI& self) { return self.solver.tol; })
        .def_prop_ro(
            "start_tol",
            [](const SelectedCI& self) { return self.solver.start_tol; })
        .def_prop_ro(
            "tol_decay_rate",
            [](const SelectedCI& self) { return self.solver.tol_decay_rate; })
        .def_prop_ro(
            "level_shift",
            [](const SelectedCI& self) { return self.solver.level_shift; })
        .def_prop_ro(
            "max_space",
            [](const SelectedCI& self) { return self.solver.max_space; })
        .def_prop_ro(
            "max_cycle",
            [](const SelectedCI& self) { return self.solver.max_cycle; })
        .def_prop_ro(
            "max_strings",
            [](const SelectedCI& self) { return self.solver.max_strings; })
        .def("run", &SelectedCI::template run<>, nb::arg("frame"),
             "Run fresh RHF and adaptive CI. Return a SelectedCIResult and "
             "publish the total in Frame units.");
}

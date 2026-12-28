/// @brief Local torsion parameters and setters shared by Evaluate and CUDA MD.
#pragma once

#include "atomiverse/core/periodic_torsion.h"
#include "atomiverse/cpu/task/task_spec.h"
#include <nanobind/nanobind.h>
#include <vector>

namespace ATV::python {

struct ImproperUmbrellaParams {
    std::vector<double> K, w0;
};

// Fourier has no MPI task payload. Each backend validates the rows through
// TorsionTable when the driver takes ownership of the potential.
struct DihedralFourierParams {
    std::vector<std::vector<TorsionTerm>> terms;
};

template <class Charmm, class Fourier, class Cvff, class Harmonic, class Handle,
          class Install>
void bind_torsions(nanobind::class_<Handle>& cls, Install install) {
    cls.def(
        "set_evaluator",
        [install](Handle& self, const cpu::task::DihedralCharmmParams& p) {
            install(self, p.weights.empty() && p.lj14.empty()
                              ? Charmm{p.K, p.n, p.delta}
                              : Charmm{p.K, p.n, p.delta, p.weights, p.lj14});
            self.requires_charge |= p.weighted();
        },
        nanobind::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [install](Handle& self, const DihedralFourierParams& p) {
            install(self, Fourier{p.terms});
        },
        nanobind::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [install](Handle& self, const cpu::task::ImproperCvffParams& p) {
            install(self, Cvff{p.K, p.d, p.n});
        },
        nanobind::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [install](Handle& self, const cpu::task::ImproperHarmonicParams& p) {
            install(self, Harmonic{p.K, p.chi0});
        },
        nanobind::arg("evaluator"));
}
} // namespace ATV::python

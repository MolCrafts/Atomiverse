/// @brief Parameter mirrors shared by the local Evaluate and MD bindings.
#pragma once

#include "atomiverse/cpu/task/task_spec.h"
#include <nanobind/nanobind.h>
#include <utility>

namespace ATV::python {

// Soft-core terms have no MPI task payload. Snapshot the coupling with
// the other coefficients when the driver takes ownership of the evaluator.
struct LJSoftParams {
    double epsilon, sigma, cutoff, alpha, power, coupling;
};
struct CoulSoftParams {
    double cutoff, sigma_c, alpha, power, coupling;
};

template <class LJ, class Coul, class Handle, class Install>
void bind_soft_pairs(nanobind::class_<Handle>& cls, Install install) {
    cls.def(
        "set_evaluator",
        [install](Handle& self, const LJSoftParams& p) {
            LJ pair{p.epsilon, p.sigma, p.cutoff, p.alpha, p.power};
            pair.lambda = p.coupling;
            install(self, std::move(pair));
        },
        nanobind::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [install](Handle& self, const CoulSoftParams& p) {
            Coul pair{p.cutoff, p.sigma_c, p.alpha, p.power};
            pair.lambda = p.coupling;
            install(self, std::move(pair));
        },
        nanobind::arg("evaluator"));
}

// CPU MD has its own mirrored setters for launcher replay. Local drivers
// instead accept these same mirrors through overloaded set_evaluator.
template <class WCA, class Yukawa, class Buck, class Morse, class Dpd,
          class Handle, class Install>
void bind_radial_pairs(nanobind::class_<Handle>& cls, Install install) {
    cls.def(
        "set_evaluator",
        [install](Handle& self, const cpu::task::PairWcaParams& p) {
            install(self, WCA{p.epsilon, p.sigma});
        },
        nanobind::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [install](Handle& self, const cpu::task::PairYukawaParams& p) {
            install(self, Yukawa{p.A, p.kappa, p.cutoff});
        },
        nanobind::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [install](Handle& self, const cpu::task::PairBuckParams& p) {
            install(self, Buck{p.A, p.rho, p.C, p.cutoff});
        },
        nanobind::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [install](Handle& self, const cpu::task::PairMorseParams& p) {
            install(self, Morse{p.D, p.alpha, p.r0, p.cutoff});
        },
        nanobind::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [install](Handle& self, const cpu::task::PairDpdParams& p) {
            install(self,
                    Dpd{p.a, p.gamma, p.temperature, p.cutoff, p.dt, p.seed});
        },
        nanobind::arg("evaluator"));
}
} // namespace ATV::python

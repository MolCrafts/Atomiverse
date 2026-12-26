#pragma once

#include "atomiverse/cpu/potentials/pair_damped_coulomb.h"
#include <nanobind/nanobind.h>
#include <optional>

namespace ATV::python {

// Separate overloads, with no driver scratch or MPI task payload.
template <class Pair>
struct DampedParams {
    double alpha, cutoff, s12, s13, s14;
    std::optional<double> coulomb;

    DampedParams(double a, double r, double w12, double w13, double w14,
                 std::optional<double> k)
        : alpha(a), cutoff(r), s12(w12), s13(w13), s14(w14), coulomb(k) {
        Pair check(alpha, cutoff);
        configure(check);
    }

    template <class Evaluator>
    void configure(Evaluator& pair) const {
        pair.set_special_bonds(s12, s13, s14);
        if (coulomb)
            pair.set_coulomb_constant(*coulomb);
    }
};

template <class Handle, class Install>
void bind_damped_pairs(nanobind::class_<Handle>& cls, bool direct,
                       Install install) {
    auto bind = [&]<class Pair>(const char* setter, const char* name) {
        cls.def(
            direct ? "set_evaluator" : setter,
            [install, name](Handle& self, const DampedParams<Pair>& p) {
                Pair pair(p.alpha, p.cutoff);
                p.configure(pair);
                install(self, std::move(pair), name);
            },
            nanobind::arg(direct ? "evaluator" : "comp"));
    };
    bind.template operator()<cpu::PairCoulDSF>("set_evaluator_pair_coul_dsf",
                                               "PairCoulDSF");
    bind.template operator()<cpu::PairCoulWolf>("set_evaluator_pair_coul_wolf",
                                                "PairCoulWolf");
}
} // namespace ATV::python

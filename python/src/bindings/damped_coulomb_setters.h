#pragma once

#include "atomiverse/cpu/potentials/pair_coul_slater_cut.h"
#include "atomiverse/cpu/potentials/pair_damped_coulomb.h"
#include <nanobind/nanobind.h>
#include <optional>
#include <utility>

namespace ATV::python
{

// Separate overloads, with no driver scratch or MPI task payload.
template <class Pair>
struct DampedParams
{
    double alpha, cutoff, s12, s13, s14;
    std::optional<double> coulomb;

    DampedParams(double a, double r, double w12, double w13, double w14, std::optional<double> k)
        : alpha(a), cutoff(r), s12(w12), s13(w13), s14(w14), coulomb(k)
    {
        Pair check(alpha, cutoff);
        configure(check);
    }

    void configure(auto& pair) const
    {
        pair.set_special_bonds(s12, s13, s14);
        if (coulomb)
            pair.set_coulomb_constant(*coulomb);
    }
};

template <bool Direct, class Handle>
void bind_damped_pairs(nanobind::class_<Handle>& cls)
{
    auto bind = [&]<class Pair>(const char* method, [[maybe_unused]] const char* name) {
        cls.def(
            Direct ? "set_evaluator" : method,
            [=](Handle& self, const DampedParams<Pair>& p) {
                Pair pair(p.alpha, p.cutoff);
                p.configure(pair);
                if constexpr (Direct)
                {
                    self.driver.set_evaluator(std::move(pair));
                    self.requires_charge = true;
                }
                else
                {
                    self.set_unmirrored_evaluator(std::move(pair), name, true);
                }
            },
            nanobind::arg(Direct ? "evaluator" : "comp"));
    };
    bind.template operator()<cpu::PairCoulDSF>("set_evaluator_pair_coul_dsf", "PairCoulDSF");
    bind.template operator()<cpu::PairCoulSlaterCut>("set_evaluator_pair_coul_slater_cut", "PairCoulSlaterCut");
    bind.template operator()<cpu::PairCoulWolf>("set_evaluator_pair_coul_wolf", "PairCoulWolf");
}
} // namespace ATV::python

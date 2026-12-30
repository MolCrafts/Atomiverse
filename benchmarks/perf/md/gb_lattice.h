#pragma once
#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include <numbers>
#include <random>

namespace atv_perf
{
// Optional displacements break lattice symmetries that cancel force components.
// Scale one 32-bit draw per axis so the coordinates are reproducible across libraries.
template <class Solvent>
void gb_lattice(Session& s, int side, double displacement = 0)
{
    using namespace ATV;
    if (side < 8 || side > 1290)
        throw UsageError("choose a lattice side in [8,1290]");
    const int n = side * side * side;
    std::mt19937 rng(42);
    auto jitter = [&] { return displacement * (rng() * 0x1p-31 - 1); };
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(3 * side);
    for (int i = 0; i < n; ++i)
    {
        const int layer = i / side / side;
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = i % 2;
        f.span(kAtom_mass)[i] = 12;
        f.span(kAtom_charge)[i] = i % 2 ? 0.4 : -0.4;
        f.span(kAtom_x)[i] = 1 + 3 * (i % side) + 0.03 * (i % 5) + jitter();
        f.span(kAtom_y)[i] = 1 + 3 * (i / side % side) + jitter();
        f.span(kAtom_z)[i] = 1 + 3 * layer + jitter();
    }
    cpu::Evaluate eval;
    eval.set_units("real");
    eval.set_neighbor(cpu::NeighborList<>{10, 0.5});
    Solvent solvent{{1.5, 1.7}, {0.8, 0.9}, Solvent::Mode::CutoffPeriodic, 10};
    if constexpr (requires { solvent.kappa(); })
    {
        if (s.variant() == "salt")
        {
            eval.set_evaluator(Solvent{{1.5, 1.7},
                                       {0.8, 0.9},
                                       Solvent::Mode::CutoffPeriodic,
                                       10,
                                       1.7,
                                       13.5,
                                       28.3919551 / (4 * std::numbers::pi),
                                       0.125});
        }
        else
        {
            eval.set_evaluator(std::move(solvent));
        }
    }
    else
    {
        eval.set_evaluator(std::move(solvent));
    }
    eval.build();
    Timer timer(s, eval, f, 1);
    timer.warmup();
    timer.measure();
    s.metric("potential", f.meta.get(kEnergy), "kcal/mol");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += f.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "kcal/mol/angstrom", "Newton pair forces sum to zero per atom");
    }
}
} // namespace atv_perf

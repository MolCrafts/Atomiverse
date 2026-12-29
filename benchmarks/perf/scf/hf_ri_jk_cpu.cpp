/// @file benchmarks/perf/scf/hf_ri_jk_cpu.cpp
/// @brief Fresh RI-JK def2-SVP force calls on a chain of waters 4 Å apart.
/// The UHF chain ends with OH in place of the last water.
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/scf/methods.h"
#include "water_chain.h"

namespace
{
using namespace ATV::cpu::scf;
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.hf-ri-jk-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "RI-JK def2-SVP analytic forces on water chains",
                  {"rhf", "uhf"},
                  0.03,
                  1e-4})
{
    const int count = s.size(4);
    if (count < 1)
        throw UsageError("--size must be positive");
    const bool radical = s.variant() == "uhf";
    auto frame = water_chain::make(count);
    if (radical)
    {
        frame.set_nlocal(frame.nlocal() - 1);
        const int h = frame.nlocal() - 1;
        frame.span(ATV::kAtom_x)[h] -= 0.96;
        frame.span(ATV::kAtom_y)[h] = 0.0;
        frame.span(ATV::kAtom_z)[h] = frame.span(ATV::kAtom_z)[h - 1];
    }
    double energy = 0;
    auto solve = [&](auto&& method) {
        method.set_init_guess(InitGuess::MINAO);
        method.set_damping(0.0);
        method.set_diis(8, 1);
        method.set_density_fitting(RI::JK);
        method.set_convergence(1e-11, 1e-8);
        method.set_max_iter(200);
        if (s.threads() > 0)
            method.set_threads(s.threads());
        const auto result = method.calc_forces(frame);
        energy = method.energy();
        if (!method.converged() || !std::isfinite(energy) ||
            !std::ranges::all_of(result.forces, [](double f) { return std::isfinite(f); }))
            throw std::runtime_error("Invalid RI-JK force calculation");
    };
    auto call = [&] {
        if (radical)
        {
            solve(UHF{BasisSet::Def2SVP, 5 * count, 5 * count - 1});
        }
        else
        {
            solve(RHF{BasisSet::Def2SVP});
        }
    };
    s.warmup(call);
    s.measure(1, "call", call);
    s.metric("energy", energy, "Ha");
}
} // namespace

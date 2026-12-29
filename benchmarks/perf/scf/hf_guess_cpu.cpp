/// @file benchmarks/perf/scf/hf_guess_cpu.cpp
/// @brief Fresh molecular RHF on Cl⁻(H₂O)n, with six staggered sites per shell.
/// --size counts waters. --param guess=hcore selects the one-electron start.
#include <array>
#include <cmath>
#include <string>
#include <utility>

#include "../core/perf.h"
#include "atomiverse/cpu/scf/rhf.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.hf-guess-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Hydrated chloride RHF cold start",
                  {"seed-def2svp", "seed-631gs", "energy-def2svp", "energy-631gs"}})
{
    const bool spherical = s.variant().ends_with("def2svp");
    const bool seed = s.variant().starts_with("seed");
    const auto basis = spherical ? BasisSet::Def2SVP : BasisSet::Pople631Gs;
    const auto guess = s.param("guess", "minao");
    const int waters = s.size(seed ? 120 : 20);
    if (waters < 1 || (guess != "minao" && guess != "hcore"))
        throw UsageError("expected a positive water count and guess=minao or hcore");

    cpu::Frame frame(1 + 3 * waters);
    frame.box = cpu::Box::cubic(1000);
    frame.span(kAtom_atomic_number)[0] = 17;
    const std::array axes{kAtom_x, kAtom_y, kAtom_z};
    for (const auto axis : axes)
        frame.span(axis)[0] = 0;
    for (int i = 0; i < waters; ++i)
    {
        const double t = 2.399963229728653 * i;
        const double z = 1 - 2 * (i % 6 + 0.5) / 6;
        const double a = std::sqrt(1 - z * z);
        const std::array radial{a * std::cos(t), a * std::sin(t), z};
        const std::array tangent{-std::sin(t), std::cos(t), 0.};
        const int shell = i / 6;
        const int o = 3 * i + 1;
        frame.span(kAtom_atomic_number)[o] = 8;
        frame.span(kAtom_atomic_number)[o + 1] = frame.span(kAtom_atomic_number)[o + 2] = 1;
        for (int d = 0; d < 3; ++d)
        {
            auto x = frame.span(axes[d]);
            x[o] = (3.15 + 3.2 * shell + 0.03 * (i % 6)) * radial[d];
            x[o + 1] = x[o] - 0.957 * radial[d];
            x[o + 2] = x[o] + 0.24 * radial[d] + 0.927 * tangent[d];
        }
    }

    RealMatrix density;
    double energy = 0;
    int cycles = 0;
    auto call = [&] {
        RHF mf{basis, -1, 1e-11, 200};
        mf.set_init_guess(guess == "minao" ? InitGuess::MINAO : InitGuess::Hcore);
        mf.set_convergence(1e-11, 1e-8);
        mf.set_diis(8, 1);
        mf.set_max_memory_mb(4000);
        if (s.threads() > 0)
            mf.set_threads(s.threads());
        if (seed)
        {
            density = mf.initial_density(frame);
        }
        else
        {
            mf.calc_energy(frame);
            if (!mf.converged())
                throw std::runtime_error("RHF did not converge");
            energy = mf.energy();
            cycles = mf.iterations();
        }
    };
    s.warmup(call);
    s.measure(1, "call", call);
    if (seed)
    {
        s.metric("ao_count", static_cast<double>(density.shape(0)), "count");
        s.metric("chloride_1s", density(0, 0), "e");
        s.check_invariant("symmetry", xt::amax(xt::abs(density - xt::transpose(density)))(), 1e-14, "e",
                          "The starting AO density is symmetric");
        if (waters == 120 && spherical && guess == "minao")
        {
            s.check_oracle("chloride_1s", density(0, 0), 2.187211565342868, 1e-9, 0, "e",
                           "PySCF 2.15.1 RHF def2-SVP Cl⁻(H₂O)120 get_init_guess(key='minao')");
        }
    }
    else
    {
        s.metric("energy", energy, "Ha");
        s.metric("cycles", cycles, "count");

        // Repeat outside the timed region with (x, y, z) mapped to (z, x, y).
        const double measured = energy;
        auto x = frame.span(kAtom_x);
        auto y = frame.span(kAtom_y);
        auto z = frame.span(kAtom_z);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            std::swap(x[i], z[i]);
            std::swap(y[i], z[i]);
        }
        call();
        s.check_invariant("energy", energy - measured, 1e-8, "Ha",
                          "A cyclic permutation of the axes preserves the converged RHF energy");
    }
}
} // namespace

/// @file benchmarks/perf/scf/open_casscf_cpu.cpp
/// @brief Fresh triplet O2 and a chain of parallel waters 6 Å away.
/// atv_perf run --case scf.open-casscf --size 10 --threads 1
/// Triplet O2 (1.8 Å) + 10 waters, 32 atoms, 80 STO-3G AOs. Fresh Python calls
/// through the spin-summed density, one warm-up then best of five alternating
/// on one AMD EPYC 9655 thread. Atomiverse 0.9713 s, PySCF 2.15.1 3.7606 s.
#include "atomiverse/cpu/scf/rohf.h"
#include "water_chain.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.open-casscf",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "ROHF and single-root CASSCF for O2 beside a water chain in STO-3G",
                  {"cold"},
                  0.03,
                  1e-4})
{
    const int count = s.size(10);
    if (count < 1 || count > 32)
        throw UsageError("--size must be in [1, 32]");
    const auto chain = water_chain::make(count);
    CASSCFResult last;
    auto run = [&] {
        cpu::Frame frame(2 + chain.nlocal());
        frame.box = chain.box;
        for (int i = 0; i < 2; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = 8;
            frame.span(kAtom_mass)[i] = 15.999;
            frame.span(kAtom_x)[i] = -6;
            frame.span(kAtom_y)[i] = 0;
            frame.span(kAtom_z)[i] = i * 1.8;
        }
        for (int i = 0; i < chain.nlocal(); ++i)
        {
            frame.span(kAtom_atomic_number)[i + 2] = chain.span(kAtom_atomic_number)[i];
            frame.span(kAtom_mass)[i + 2] = chain.span(kAtom_mass)[i];
            for (const auto& key : {kAtom_x, kAtom_y, kAtom_z})
                frame.span(key)[i + 2] = chain.span(key)[i];
        }
        ROHF ref{BasisSet::STO3G, 5 * count + 9, 5 * count + 7};
        ref.set_init_guess(InitGuess::MINAO);
        ref.set_diis(12, 1);
        ref.set_damping(0);
        ref.set_convergence(1e-12, 1e-8);
        ref.set_max_iter(200);
        CASSCF method{ref, 6, 8};
        method.set_convergence(1e-8);
        method.set_max_iter(200);
        last = method.calc_energy(frame);
    };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", last.e_casscf, "Ha");
    s.metric("macroiterations", last.iterations, "count");
    s.metric("orbital_gradient_norm", last.orbital_gradient_norm, "Ha");
    if (count == 8 || count == 10)
    {
        const double expected = count == 8 ? -747.3306431933122 : -897.253945323729;
        s.check_oracle("total", last.e_casscf, expected, 1e-8, 0., "Ha",
                       "PySCF 2.15.1 ROHF CASSCF(8,6), triplet O2 at 1.8 Å with water chain, STO-3G, gradient 1e-8");
    }
}
} // namespace

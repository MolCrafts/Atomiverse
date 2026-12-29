/// @file benchmarks/perf/scf/hf_hessian_cpu.cpp
/// @brief Fresh def2-SVP SCF and analytic nuclear response.
/// --size counts parallel waters 4 Å apart. UHF adds an asymmetric OH radical.
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/scf/response.h"
#include "water_chain.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.hf-hessian-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "fresh def2-SVP HF nuclear Hessian",
                  {"rhf-water", "uhf-oh-water"},
                  0.03,
                  1e-4})
{
    const int waters = s.size(2);
    if (waters < 1)
        throw UsageError("--size must be positive");
    const bool radical = s.variant() == "uhf-oh-water";
    auto prototype = water_chain::make(waters);
    if (radical)
    {
        const int o = 3 * waters;
        prototype.grow(o + 2);
        prototype.set_nlocal(o + 2);
        prototype.span(kAtom_atomic_number)[o] = 8;
        prototype.span(kAtom_atomic_number)[o + 1] = 1;
        prototype.span(kAtom_x)[o] = -2.77;
        prototype.span(kAtom_y)[o] = .23;
        prototype.span(kAtom_z)[o] = .39;
        prototype.span(kAtom_x)[o + 1] = -1.81;
        prototype.span(kAtom_y)[o + 1] = .16;
        prototype.span(kAtom_z)[o + 1] = .26;
        prototype.span(kAtom_mass)[o] = 15.999;
        prototype.span(kAtom_mass)[o + 1] = 1.008;
    }
    const auto solve = [&]<typename Method>(Method&& mf) {
        auto frame = prototype;
        mf.set_convergence(1e-11, 1e-8);
        mf.set_init_guess(InitGuess::MINAO);
        mf.set_threads(s.threads());
        mf.set_diis(8, 1);
        mf.set_damping(0.);
        return cpu::scf::Hessian<Method>{mf}.run(frame).hessian;
    };
    xt::xtensor<double, 2> h;
    auto call = [&] {
        if (radical)
            h = solve(UHF{BasisSet::Def2SVP, 5 * waters + 5, 5 * waters + 4, 0, 1e-11, 200});
        else
            h = solve(RHF{BasisSet::Def2SVP, 0, 1e-11, 200});
    };
    s.warmup(call);
    s.measure(1, "call", call);
    for (double value : h)
        if (!std::isfinite(value))
            throw std::runtime_error("nonfinite HF Hessian");
    s.metric("atoms", prototype.nlocal(), "count");
    s.metric("hxx", h(0, 0), "eV/Å²");
}
} // namespace

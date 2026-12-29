/// @file benchmarks/perf/scf/rhf_cdiis_cpu.cpp
/// @brief Cold RHF/STO-3G solves with eight CDIIS slots on parallel water chains.
#include <cmath>
#include <stdexcept>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "water_chain.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.rhf-cdiis-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "cold RHF/STO-3G water chain with eight CDIIS slots",
                  {"plus", "intact", "minus"},
                  0.03,
                  1e-4})
{
    const int waters = s.size(12);
    if (waters < 2)
        throw UsageError("--size must be at least 2 waters");
    const double shift = s.variant() == "intact" ? 0.0 : (s.variant() == "plus" ? 1.e-4 : -1.e-4);
    constexpr double residual = 1.e-8;
    double energy = 0;
    double error = 0;
    int iterations = 0;
    auto solve = [&] {
        auto frame = water_chain::make(waters);
        frame.span(kAtom_z)[3] += shift * units::kBohrInAngstrom;
        cpu::scf::RHF method{cpu::scf::BasisSet::STO3G, 0, 1.e-11, water_chain::kMaxIterations};
        method.set_init_guess(cpu::scf::InitGuess::MINAO);
        method.set_diis(8, 1);
        method.set_damping(0);
        method.set_level_shift(0);
        method.set_convergence(method.tol(), residual);
        if (s.threads() > 0)
            method.set_threads(s.threads());
        const auto result = method.calc_energy(frame);
        if (!result.converged || !std::isfinite(result.energy_ha))
            throw std::runtime_error("RHF water chain did not converge");
        energy = result.energy_ha;
        iterations = result.iterations;
        error = method.diis_error();
    };
    s.warmup(solve);
    s.measure(1, "call", solve);
    s.metric("scf_iterations", iterations, "count");
    s.metric("energy", energy, "Ha");
    s.metric("diis_error", error, "Ha");
    s.check_invariant("commutator", error, residual, "Ha", "RHF residual at the accepted iteration");
    if (waters == 88 && s.variant() == "plus")
    {
        s.check_oracle("energy", energy, -6596.62656420259, 1.e-8, 0, "Ha",
                       "PySCF 2.15.1 RHF.kernel(), 88 waters, atom 3 z +1e-4 Bohr, Cartesian STO-3G, MINAO, "
                       "CDIIS(8) from 1 with EVD, energy 1e-11, gradient 1e-8");
    }
}

} // namespace

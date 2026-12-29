#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "water_chain.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

// Fresh MINAO RHF, exact ERIs, energy 1e-11 Ha and gradient 1e-10,
// two IP roots with residuals <= 1e-9 Ha, unrelaxed spatial densities.
ATV_PERF_CASE(s, {"scf.ip-adc2-density-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "RHF + two IP-ADC(2) state densities on parallel STO-3G waters",
                  {"cold"}})
{
    const int waters = s.size(18);
    if (waters < 1)
        throw UsageError("--size must be a positive number of waters");
    const auto prototype = water_chain::make(waters);
    IPADC2DensityResult result;
    auto sample = [&] {
        auto frame = prototype;
        RHF mf{BasisSet::STO3G, 0, 1e-11, 200};
        mf.set_init_guess(InitGuess::MINAO);
        mf.set_convergence(1e-11, 1e-10);
        mf.calc_energy(frame);
        result = ADC{mf}.ip_adc2_density(2);
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    for (int k = 0; k < 2; ++k)
    {
        double trace = 0;
        for (std::size_t i = 0; i < result.density_mo.shape(1); ++i)
            trace += result.density_mo(k, i, i);
        s.check_invariant("trace_" + std::to_string(k), std::abs(trace - (10. * waters - 1)), 1e-10, "e",
                          "N-1 electrons");
        s.metric("ip_" + std::to_string(k), result.spectrum.energy_ev.at(k), "eV");
    }
}
} // namespace

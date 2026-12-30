/// Fresh UHF + three CVS-IP-ADC(2) roots, aligned water cation, STO-3G.
/// atv_perf run --case scf.uadc-cvs-ip-cpu --size 23 --threads 1 --warmup 0 --repeats 1
/// PySCF 2.15.1 UHF + UADC.kernel(nroots=3), MINAO, one core per water.
/// No transition properties, approximate transition moments enabled.
/// UHF thresholds 1e-11 Ha and 1e-10, ADC residual threshold 1e-11 Ha.
/// Best of five alternating runs after warm-up on AMD EPYC 9655 (69 atoms, one thread).
/// Native 11.6942 s, public Python 10.8898 s, PySCF 97.9641 s.
#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "water_chain.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(
    s, {"scf.uadc-cvs-ip-cpu", Backend::cpu, Scope::warm_e2e, "UHF and three core ionizations of (H2O)n+", {"cold"}})
{
    const int waters = s.size(23);
    if (waters < 1 || waters > 32)
        throw UsageError("choose 1 to 32 waters for the in-core benchmark");
    const auto prototype = water_chain::aligned(waters);
    IPADC2Result result;
    const auto sample = [&] {
        auto frame = prototype;
        UHF mf(BasisSet::STO3G, 5 * waters, 5 * waters - 1, 1, 1e-11, 300);
        mf.set_init_guess(InitGuess::MINAO);
        mf.set_convergence(1e-11, 1e-10);
        mf.calc_energy(frame);
        result = ADC<UHF>{mf}.cvs_ip_adc2(waters, 3);
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    const auto& e = result.energy_ev;
    const bool valid = e.size() == 3 && e[0] > 0 && e[0] <= e[1] && e[1] <= e[2] && std::isfinite(e[2]) &&
                       std::isfinite(result.e_corr_mp2_ha) && result.e_corr_mp2_ha < 0;
    s.check_invariant("spectrum", valid ? 0. : 1., 0., "1", "Ordered positive roots and finite MP2 correlation");
    s.metric("first_ip", e.at(0), "eV");
    s.metric("second_ip", e.at(1), "eV");
    s.metric("third_ip", e.at(2), "eV");
    s.metric("mp2", result.e_corr_mp2_ha, "Ha");
    if (waters == 22)
    {
        s.check_oracle("ip_1", e.at(0), 542.6364862554486, 1e-5, 0., "eV", "PySCF 2.15.1, (H2O)22+");
        s.check_oracle("ip_2", e.at(1), 542.6364862554506, 1e-5, 0., "eV", "PySCF 2.15.1, (H2O)22+");
        s.check_oracle("ip_3", e.at(2), 542.638482385007, 1e-5, 0., "eV", "PySCF 2.15.1, (H2O)22+");
    }
    if (waters == 23)
    {
        s.check_oracle("ip_1", e.at(0), 542.6244729940394, 1e-5, 0., "eV", "PySCF 2.15.1, (H2O)23+");
        s.check_oracle("ip_2", e.at(1), 542.6244729952018, 1e-5, 0., "eV", "PySCF 2.15.1, (H2O)23+");
        s.check_oracle("ip_3", e.at(2), 542.6268628743253, 1e-5, 0., "eV", "PySCF 2.15.1, (H2O)23+");
    }
}
} // namespace

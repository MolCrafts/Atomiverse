#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "water_chain.h"

namespace {
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(s, {"scf.ip-adc2-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "RHF and lowest IP-ADC(2) root on STO-3G water",
                  {"ordinary", "cvs"},
                  0.03,
                  1e-4}) {
    const auto frame = water_chain::make(1);
    const bool cvs = s.variant() == "cvs";
    RHF hf{BasisSet::STO3G, 0, 1e-12, 200};
    ADC adc{hf};
    IPADC2Result result;
    auto run = [&] {
        hf.reset_history();
        hf.run(frame);
        result = cvs ? adc.cvs_ip_adc2(1) : adc.ip_adc2();
    };
    s.warmup(run);
    s.measure(1, "call", run);
    s.check_oracle(
        "ip", result.energy_ev.at(0),
        cvs ? 542.5514639411591 : 8.277183500342145, 1e-4, 0., "eV",
        "PySCF 2.15.1 water STO-3G, regressions/scf/adc/REFERENCE.md");
}
} // namespace

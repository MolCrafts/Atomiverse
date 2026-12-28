#include "atomiverse/cpu/scf/npa.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "npa.h"

namespace
{
using namespace ATV::cpu::scf;
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.npa-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "RHF natural populations and matched SCF baseline, STO-3G water chain",
                  {"npa", "scf"},
                  0.03,
                  1e-4})
{
    npa::measure(s, [](ATV::cpu::Frame& frame, bool baseline) {
        RHF hf{BasisSet::STO3G, 0, 1e-12, water_chain::kMaxIterations};
        hf.conv_tol_grad = 1e-8;
        hf.conv_tol_dm = hf.tol;
        if (baseline)
        {
            hf.calc_energy(frame);
        }
        else
        {
            NPA{hf}.run(frame);
        }
        if (!hf.has_result())
            throw std::runtime_error("RHF did not converge");
    });
}
} // namespace

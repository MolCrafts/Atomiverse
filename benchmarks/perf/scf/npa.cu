#include "atomiverse/cuda/scf/npa.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "npa.h"

namespace
{
using namespace ATV::cuda::scf;
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.npa-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "RHF natural populations and matched SCF baseline, STO-3G water chain",
                  {"npa", "scf"},
                  0.03,
                  1e-4})
{
    npa::measure(s, [](ATV::cpu::Frame& frame, bool baseline) {
        RHF hf{ATV::cpu::scf::BasisSet::STO3G, 0, 1e-12, water_chain::kMaxIterations, 0., false};
        if (baseline)
        {
            hf.calc_energy(frame);
        }
        else
        {
            NPA{hf}.run(frame);
        }
    });
}
} // namespace

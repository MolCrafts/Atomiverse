#include "atomiverse/cpu/scf/tkatchenko_scheffler.h"
#include "ts.h"
namespace
{
using namespace ATV;
using namespace atv_perf;
ATV_PERF_CASE(s, {"scf.ts-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "RHF and relaxed TS forces on an isolated STO-3G water chain",
                  {"warm"},
                  0.03,
                  1e-4})
{
    water_chain::measure_ts<cpu::scf::RHF, cpu::scf::TkatchenkoScheffler>(s,
                                                                          [](auto& hf, auto&) { hf.reset_history(); });
}
} // namespace

/// @file benchmarks/perf/scf/rks_provider.cpp
/// @brief Time the public Python callback, including its array conversions.
#include "python_workload.h"

namespace
{
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.rks-provider-forces-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Python RKS.calc_forces, rho_sigma exchange on 18 STO-3G waters",
                  {"default"}})
{
    const auto [energy, norm] = scf::measure_forces(s, "rks_provider.py", nullptr);
    s.metric("atoms", 54, "count");
    constexpr auto source = "PySCF 2.15.1 define_xc_, 18 waters 4 Å apart, STO-3G, level 3, "
                            "0.8 LDA_X + gradient terms in rks_provider.py, grid_response=True";
    s.check_oracle("energy", energy, -1303.1990021229442, 1e-8, 0, "Ha", source);
    s.check_oracle("force_norm", norm, 1.0708154836813544, 1e-6, 0, "Ha/Bohr", source);
}
} // namespace

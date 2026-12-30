/// @file benchmarks/perf/scf/ks_d4.cpp
/// @brief Fresh Python molecular PBE-D4 solves and analytic gradients.
#include "perf.h"
#include "python_workload.h"

#include <cmath>
#include <stdexcept>

namespace
{
using namespace atv_perf;

void measure_forces(Session& s, bool radical)
{
    const int default_waters = radical ? 11 : 18;
    const int waters = s.size(default_waters);
    if (waters < 1)
        throw UsageError("--size must be a positive number of waters");
    const auto [energy, norm] = scf::measure_forces(s, "ks_d4.py", "ii", waters, static_cast<int>(radical));
    if (!std::isfinite(energy) || !std::isfinite(norm) || norm == 0)
        throw std::runtime_error("Invalid PBE-D4 energy or forces");
    s.metric("atoms", 3.0 * waters + (radical ? 4 : 0), "count");
    s.metric("energy", energy, "Ha");
    s.metric("force_norm", norm, "Ha/Bohr");
    if (waters == default_waters)
    {
        constexpr auto source = "PySCF 2.15.1 PBE/STO-3G level 3, moving grid, dftd4 4.3.1 BJ + ATM, "
                                "18 waters or 11 waters with methyl doublet as in ks_d4.py";
        s.check_oracle("energy", energy, radical ? -866.7488464181368 : -1354.0463292315615, 1e-8, 0, "Ha", source);
        s.check_oracle("force_norm", norm, radical ? 0.5484795131708722 : 0.7011727118731823, 1e-6, 0, "Ha/Bohr",
                       source);
    }
}

// atv_perf run --case scf.rks-d4-forces-cpu --threads 1 --size 18 --warmup 0 --repeats 1
// AMD EPYC 9655, 54 atoms, load 118–188. One warm-up then five alternating calls.
// Best times on one thread: 16.0956 s here, 84.5842 s for PySCF 2.15.1 + dftd4 4.3.1.
ATV_PERF_CASE(s, {"scf.rks-d4-forces-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Python PBE-D4-ATM RKS.calc_forces on parallel STO-3G waters",
                  {"default"}})
{
    measure_forces(s, false);
}

// atv_perf run --case scf.uks-d4-forces-cpu --threads 1 --size 11 --warmup 0 --repeats 1
// AMD EPYC 9655, 37 atoms, load 114–211. One warm-up then five alternating calls.
// Best times on one thread: 6.86512 s here, 39.3799 s for PySCF 2.15.1 + dftd4 4.3.1.
ATV_PERF_CASE(s, {"scf.uks-d4-forces-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Python PBE-D4-ATM UKS.calc_forces on a methyl radical with waters in STO-3G",
                  {"default"}})
{
    measure_forces(s, true);
}
} // namespace

#include "../scf/python_workload.h"

namespace
{
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.dftb3-nve-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Python DFTB3, four 0.1 fs NVE steps on a 3ob water cluster",
                  {"default"}})
{
    const int waters = s.size(256);
    const auto [charge, force] = scf::measure_forces(s, "../semiempirical/dftb3_nve.py", "i", waters);
    s.metric("atoms", 3 * waters, "count");
    s.check_invariant("net_charge", charge, 1e-7, "e", "Neutral cluster with doubly occupied orbitals");
    s.check_invariant("net_force", force, 1e-8, "eV/A", "Translation invariance of the isolated cluster");
}
} // namespace

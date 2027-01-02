/// @file benchmarks/perf/semiempirical/gfn0_python.cpp
/// @brief Python GFN0 force evaluations on a neutral formamide cluster.
#include "../scf/python_workload.h"
#include <cmath>

namespace
{
using namespace atv_perf;

// --size 4: 64 formamides (384 atoms), one CPU thread, 0 K. Warm each
// driver once, then alternate xtb 6.8.0 --gfn 0 --grad --etemp 0 --acc 1
// --norestart --json, CPU and CUDA twice. Best wall times on AMD EPYC
// 9655 were 1.058 s for xtb and 0.337 s for Python Evaluate.run. With
// GeForce RTX 5090, Evaluate.run took 0.109 s including Frame exchange.
// Compare energy, each EEQ charge and every signed force after each call.
void formamides(Session& s, const char* device)
{
    const int width = s.size(4);
    if (width < 1)
        throw UsageError("--size must be a positive number of molecules per edge");
    const auto [energy, norm] = scf::measure_forces(s, "../semiempirical/gfn0_python.py", "is", width, device);
    if (!std::isfinite(energy) || !std::isfinite(norm) || norm == 0)
        throw std::runtime_error("Invalid GFN0 energy or forces");
    s.metric("atoms", 6. * width * width * width, "count");
    s.metric("force_norm", norm, "eV/A");
    if (width == 4)
    {
        s.check_oracle("energy", energy, -17389.612596007042, 1.e-3, 0., "eV",
                       "xtb 6.8.0, GFN0, 64 formamides at 0 K, TOTAL ENERGY");
    }
}

ATV_PERF_CASE(
    s,
    {"semiempirical.gfn0-python-cpu", Backend::cpu, Scope::warm_e2e, "GFN0 Python Evaluate on formamide", {"forces"}})
{
    formamides(s, "cpu");
}
#ifdef ATV_HAS_CUDA
ATV_PERF_CASE(
    s,
    {"semiempirical.gfn0-python-cuda", Backend::cuda, Scope::warm_e2e, "GFN0 Python Evaluate on formamide", {"forces"}})
{
    formamides(s, "cuda");
}
#endif
} // namespace

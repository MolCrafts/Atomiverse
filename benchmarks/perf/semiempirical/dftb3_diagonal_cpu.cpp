/// @file benchmarks/perf/semiempirical/dftb3_diagonal_cpu.cpp
/// @brief Diagonal 3ob SCC forces on hydrogen-bonded formamide stacks.
#include "../scf/python_workload.h"
#include <cmath>

namespace
{
using namespace atv_perf;

// --size counts formamides along each edge. Neutral start, 0 K, DampXH 4,
// explicit 3ob-3-1 Hubbard derivatives and a charge tolerance of 1e-10 e.
// AMD EPYC 9754, one active thread per program, one-minute load 35-74.
// At width 5 (125 formamides, 750 atoms), warm up each Python call once
// and alternate five pairs on the same coordinates. Best calc_forces with
// energy and charges took 22.509 s. DFTB+ 26.1 set_geometry, get_energy,
// get_gross_charges and get_gradients took 34.533 s. Exclude imports and
// input setup. Check all signed components and charges after each pair.
// At width 6 the reference exceeded the 120 s limit.
ATV_PERF_CASE(s, {"semiempirical.dftb3-diagonal-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Python DFTB3.calc_forces with diagonal third order on formamide",
                  {"forces"}})
{
    const int width = s.size(5);
    if (width < 1)
        throw UsageError("--size must be a positive number of molecules per edge");
    const auto [energy, norm] = scf::measure_forces(s, "../semiempirical/dftb3_diagonal.py", "i", width);
    if (!std::isfinite(energy) || !std::isfinite(norm) || norm == 0)
        throw std::runtime_error("Invalid formamide energy or forces");
    s.metric("atoms", 6. * width * width * width, "count");
    s.metric("energy", energy, "eV");
    s.metric("force_norm", norm, "eV/Å");
    if (width == 5)
    {
        constexpr auto source = "DFTB+ 26.1, ThirdOrder=Yes, ThirdOrderFull=No, 125 formamides, 3ob-3-1";
        s.check_oracle("energy", energy, -29088.17298466637, 1e-5, 0., "eV", source);
        s.check_oracle("force_norm", norm, 41.449672823595364, 1e-4, 0., "eV/Å", source);
    }
}
} // namespace

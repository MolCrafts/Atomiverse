/// @brief Python DFTB3 forces on phosphorothioate oligomers.
#include "../scf/python_workload.h"
#include <cmath>

namespace
{
using namespace atv_perf;

// --size counts P(=S)(OH)-O units. See 3OB.md for the parameter sources.
// Full third order, DampXH 4, neutral atomic start, 0 K, mixing 0.65,
// SCC 1e-10 e. For DFTB+ 26.1 use Bohr (1.8897261245650618 per Angstrom),
// H(s), O(p), P/S(d), PrintForces and WriteResultsTag.
//
// AMD EPYC 9754, GCC 15.2.0 Release FP64. The series in steps of eight
// reached 80 units (403 atoms, 2166 orbitals). DFTB+ 26.1 exceeded the
// 120 s limit at 88 units. Pin both programs to the same logical CPU,
// one active thread each (CPU time above 99% of wall time). One-minute
// load samples during the five pairs ranged from 26 to 61.
//
// Warm up both once, then alternate Python calc_forces on a prepared Frame
// and DFTB+ 26.1 on the same coordinates, starting a fresh process for
// each reference call. Best times were 43.652 s and 85.155 s. Check
// energy, gross charges and every signed force after each pair against
// results.tag within 1e-5 eV, 1e-5 e and 1e-4 eV/Angstrom. The registered
// case includes Python Frame setup and checks energy and force norm.
ATV_PERF_CASE(s, {"semiempirical.dftb3-3ob-elements-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "3ob DFTB3 forces on phosphorothioate chains",
                  {"forces"}})
{
    const int repeats = s.size(80);
    if (repeats < 1)
        throw UsageError("--size must be a positive number of phosphorothioate units");
    const auto [energy, norm] = scf::measure_forces(s, "../semiempirical/dftb3_ps.py", "i", repeats);
    if (!std::isfinite(energy) || !std::isfinite(norm) || norm == 0)
        throw std::runtime_error("Invalid phosphorothioate energy or forces");
    s.metric("atoms", 5. * repeats + 3., "count");
    s.metric("energy", energy, "eV");
    s.metric("force_norm", norm, "eV/Å");
    if (repeats == 80)
    {
        constexpr auto source = "DFTB+ 26.1, 3ob-3-1, ThirdOrderFull, 80 phosphorothioate units";
        s.check_oracle("energy", energy, -24580.868224741258, 1e-5, 0., "eV", source);
        s.check_oracle("force_norm", norm, 46.17533943566727, 1e-4, 0., "eV/Å", source);
    }
}
} // namespace

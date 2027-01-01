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
ATV_PERF_CASE(s, {"semiempirical.dftb3-3ob-elements-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "3ob DFTB3 forces on phosphorothioate chains",
                  {"forces"}})
{
    const int repeats = s.size(72);
    if (repeats < 1)
        throw UsageError("--size must be a positive number of phosphorothioate units");
    const auto [energy, norm] = scf::measure_forces(s, "../semiempirical/dftb3_ps.py", "i", repeats);
    if (!std::isfinite(energy) || !std::isfinite(norm) || norm == 0)
        throw std::runtime_error("Invalid phosphorothioate energy or forces");
    s.metric("atoms", 5. * repeats + 3., "count");
    s.metric("energy", energy, "eV");
    s.metric("force_norm", norm, "eV/Å");
    if (repeats == 72)
    {
        constexpr auto source = "DFTB+ 26.1, 3ob-3-1, ThirdOrderFull, 72 phosphorothioate units";
        s.check_oracle("energy", energy, -22134.032838388983, 1e-5, 0., "eV", source);
        s.check_oracle("force_norm", norm, 43.81381252844117, 1e-4, 0., "eV/Å", source);
    }
}
} // namespace

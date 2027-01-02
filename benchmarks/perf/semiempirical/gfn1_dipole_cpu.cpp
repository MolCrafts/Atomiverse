#include "../polyglycine_geometry.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"

#include <array>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn1-dipole-cpu --size 16 --threads 1
// H-(Gly)16-OH, 115 atoms, neutral singlet, 300 K, at most 250 iterations.
// One AMD EPYC 9965 thread, best of two alternating rounds after warm-up.
// Python calc_forces and last_dipole at 2e-9 e shell tolerance took 0.1990 s.
// At accuracy 1e-4, tblite 0.8.0 GFN1-xTB singlepoint and dipole took 0.2783 s
// and xtb 6.8.0 --gfn 1 --grad --json --norestart took 0.5363 s including startup.
// Each component agreed with both reference dipoles within 3e-8 e Bohr.
ATV_PERF_CASE(s, {"semiempirical.gfn1-dipole-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN1 molecular dipole and analytic forces on polyglycine, size in residues",
                  {"peptide"}})
{
    const int residues = s.size(16);
    auto frame = polyglycine::geometry(residues, false);
    std::array<double, 3> dipole{};
    cpu::semiempirical::GFN1 method{0, 1, 300};
    method.set_convergence(2e-9);
    auto run = [&] {
        method.calc_forces(frame);
        dipole = method.last_dipole();
    };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.check_invariant("shell_residual", method.last_scc_residual(), method.tol(), "e", "Maximum shell SCC residual");
    if (residues == 16)
    {
        constexpr std::array reference{8.649599457154, 0.980963465825, 0.};
        constexpr std::array names{"dipole_x", "dipole_y", "dipole_z"};
        for (int k = 0; k < 3; ++k)
        {
            s.check_oracle(names[k], dipole[k], reference[k], 1e-5, 0., "e Bohr",
                           "tblite 0.8.0 GFN1-xTB H-(Gly)16-OH, 300 K, accuracy 1e-4");
        }
    }
}
} // namespace

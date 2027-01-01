#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "water_crystal.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn1-stress-cpu --threads 1 --size 5
// Distorted Gamma water crystal, 0 K, 250 iterations, mixing 0.4,
// SCC threshold 1e-9 e (tblite 0.8.0 GFN1-xTB accuracy 5e-5).
ATV_PERF_CASE(s, {"semiempirical.gfn1-stress-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Periodic GFN1 stress on distorted water supercells",
                  {"water"},
                  0.03,
                  1e-5})
{
    const int n = s.size(5);
    cpu::Frame frame(6 * n * n * n);
    water_crystal(frame, n);
    std::array<double, 6> stress{};
    double residual = 0.;
    auto run = [&] {
        cpu::semiempirical::GFN1 method(0, 1, 0., cpu::semiempirical::DftbBoundary::lattice);
        method.set_convergence(1e-9);
        stress = method.calc_stress(frame);
        residual = method.last_scc_residual();
    };
    s.warmup(run);
    s.measure(1, "call", run);
    constexpr std::array reference{-.003005096895, -.003832157144, -.001398304755,
                                   .001905714483,  -.001275985767, .001156154179};
    constexpr std::array names{"xx", "yy", "zz", "xy", "xz", "yz"};
    const auto& virial = frame.meta.get(kStress);
    for (std::size_t i = 0; i < stress.size(); ++i)
    {
        if (n == 5)
        {
            s.check_oracle(names[i], stress[i], reference[i], 1e-5, 0., "eV/A^3", "tblite 0.8.0, -virial per volume");
        }
        else
        {
            s.check_invariant(names[i], stress[i] * frame.box.volume() - virial[i],
                              1e-12 * std::max(1., std::abs(virial[i])), "eV",
                              "Stress times cell volume equals the extensive virial");
        }
    }
    s.check_invariant("scc", residual, 1e-9, "e", "Largest shell residual");
}
} // namespace

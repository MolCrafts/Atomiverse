#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "water_crystal.h"
#include <cmath>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn2-stress-cpu --threads 1 --size 5
// 750 atoms, distorted 5 x 5 x 5 water supercell, fresh Gamma stress, one thread.
// AMD EPYC 9655, best of five alternating calls: native 20.689217 s, Python 21.118306 s, tblite 0.8.0 65.722306 s.
// Zero temperature, mixing 0.4, 250 iterations, residual 1e-9, reference accuracy 5e-5.
ATV_PERF_CASE(s, {"semiempirical.gfn2-stress-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Periodic GFN2 stress on distorted water supercells",
                  {"water"},
                  0.03,
                  1e-5})
{
    const int n = s.size(4);
    cpu::Frame frame(6 * n * n * n);
    water_crystal(frame, n);
    std::array<double, 6> stress{};
    double residual = 0;
    auto run = [&] {
        cpu::semiempirical::GFN2 method(0, 1, cpu::semiempirical::DftbBoundary::lattice);
        method.set_max_iter(250);
        method.set_convergence(1e-9);
        stress = method.calc_stress(frame);
        residual = method.last_scc_residual();
    };
    s.warmup(run);
    s.measure(1, "call", run);
    // tblite 0.8.0, GFN2-xTB, the 750-atom cell above, -virial / volume.
    constexpr std::array reference{-0.0019221445070860895, -0.0027891329063506752, -0.0008207002090223933,
                                   0.0019453134625858892,  -0.0009794706464737993, 0.0010231240591492376};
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
    s.check_invariant("scc", residual, 1e-9, "e", "Largest shell or multipole residual");
}
} // namespace

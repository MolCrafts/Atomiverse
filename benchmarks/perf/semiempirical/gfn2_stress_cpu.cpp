#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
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
    Mat3 h;
    h(0, 0) = 5.31;
    h(0, 1) = 0.83;
    h(0, 2) = -0.47;
    h(1, 0) = h(2, 0) = h(2, 1) = 0;
    h(1, 1) = 5.68;
    h(1, 2) = 0.64;
    h(2, 2) = 6.11;
    frame.box = cpu::Box(h * n);
    constexpr double xyz[][3] = {{1.31, 1.57, 1.84}, {2.234, 1.729, 2.068}, {0.958, 2.412, 1.531},
                                 {3.72, 3.91, 4.24}, {4.518, 3.492, 4.589}, {3.859, 4.841, 4.041}};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int cell = i / 6;
        const int molecule = 1 + i / 3;
        const int layer = cell / n / n;
        const auto t =
            h * Vec3{static_cast<double>(layer), static_cast<double>(cell / n % n), static_cast<double>(cell % n)};
        const auto& r = xyz[i % 6];
        const auto& center = xyz[i % 6 - i % 3];
        const double angle = .06 * std::sin(1.3 * molecule);
        const double x = r[0] - center[0];
        const double y = r[1] - center[1];
        frame.span(kAtom_x)[i] =
            center[0] + x * std::cos(angle) - y * std::sin(angle) + t[0] + .05 * std::sin(.3 * molecule);
        frame.span(kAtom_y)[i] =
            center[1] + x * std::sin(angle) + y * std::cos(angle) + t[1] + .05 * std::sin(.7 * molecule);
        frame.span(kAtom_z)[i] = r[2] + t[2] + .05 * std::sin(1.1 * molecule);
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = i % 3 == 0 ? 8 : 1;
    }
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

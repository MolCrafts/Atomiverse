/// @file benchmarks/perf/semiempirical/dftb2_hubbard_cpu.cpp
/// @brief Equal-filling +U stress in a sheared polar crystal.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <array>
#include <numeric>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_perf;

void water_stress(Session& s, int n, bool mesh)
{
    auto cell = Mat3::diagonal(mesh ? 3.35 : 5.1, 5.45, 5.8);
    cell(0, 1) = .77;
    cell(0, 2) = -.36;
    cell(1, 2) = .53;
    constexpr double water[][3] = {{1.64, 1.71, 1.5}, {2.41, 1.77, 2.07}, {.90, 1.62, 2.11}};
    cpu::Frame frame(3 * n * n * n);
    frame.box.set_cell(cell * n);
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const int copy = a / 3;
        const int i = copy / (n * n);
        const int j = copy / n % n;
        const int k = copy % n;
        const auto& [x, y, z] = water[a % 3];
        frame.span(kAtom_atomic_number)[a] = a % 3 == 0 ? 8 : 1;
        frame.span(kAtom_tag)[a] = a + 1;
        frame.span(kAtom_x)[a] = x + cell(0, 0) * i + cell(0, 1) * j + cell(0, 2) * k;
        frame.span(kAtom_y)[a] = y + cell(1, 1) * j + cell(1, 2) * k;
        frame.span(kAtom_z)[a] = z + cell(2, 2) * k;
    }

    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::lattice);
    method.set_convergence(1e-11);
    method.set_max_iter(200);
    method.set_ewald(10., 1e-11);
    std::array<double, 96> u{};
    u[1] = 1.;
    u[8] = 4.;
    method.set_spin({}, false, u);
    if (mesh)
        method.set_k_points({.mesh = {3, 1, 1}});
    auto call = [&] { method.calc_stress(frame); };
    s.warmup(call);
    const auto calls = s.steps(1);
    s.measure(calls, "call", [&] {
        for (BigInt i = 0; i < calls; ++i)
            call();
    });
    if (!mesh && n == 5)
    {
        s.check_oracle("xy", method.last_stress()[3], 3.3709340933e-4, 1e-5, 0., "eV/A^3",
                       "DFTB+ 26.1 mio-1-1, 375 atoms, symmetric xy strains +/-5e-5, equal-filling U");
    }
    if (mesh && n == 3)
    {
        s.check_oracle("zz", method.last_stress()[2], -3.27605358770e-3, 1e-5, 0., "eV/A^3",
                       "DFTB+ 26.1 mio-1-1, 81 atoms, axial z strain +/-5e-5, equal-filling U");
    }
    const auto q = method.last_charges();
    s.check_invariant("net_charge", std::accumulate(q.begin(), q.end(), 0.), 1e-7, "e", "Neutral water crystal");
}

// AMD EPYC 9754, 375 atoms (5x5x5), one thread each, mio-1-1.
// Best of five alternating pairs after warm-up, SCC and Ewald 1e-11.
// Python calc_stress took 3.63186 s (99.7% of one CPU). DFTB+ 26.1 took
// 39.25684 s (97.4%) for twelve energies at symmetric strains +/-5e-5
// with the equal-filling term from each set of converged Mulliken charges.
// atv_perf run --case semiempirical.dftb2-hubbard-cpu --size 5 --threads 1 --steps 1
ATV_PERF_CASE(s, {"semiempirical.dftb2-hubbard-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Gamma +U stress of aligned water molecules, --size cells per edge",
                  {"stress"}})
{
    water_stress(s, s.size(5), false);
}

// AMD EPYC 9965, one thread per program, 81 atoms (3x3x3), mio-1-1, 0 K.
// Folded 3x1x1 mesh, SCC and Ewald 1e-11. Best of five alternating warm calls:
// Python calc_stress 0.22873 s, DFTB+ 26.1 library 1.35237 s for twelve energies
// at symmetric strains +/-5e-5 with equal filling from each set of gross charges.
// All six stresses agree within 6e-10 eV/A^3.
// atv_perf run --case semiempirical.dftb2-u-kmesh-stress-cpu --size 3 --threads 1
ATV_PERF_CASE(s, {"semiempirical.dftb2-u-kmesh-stress-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Equal-filling +U stress of polar water on a folded 3x1x1 mesh",
                  {"stress"}})
{
    water_stress(s, s.size(3), true);
}
} // namespace

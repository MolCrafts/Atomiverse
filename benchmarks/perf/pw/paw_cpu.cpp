#include "si_supercell.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case pw.paw-cpu --size 2 --threads 1 --warmup 0 --repeats 1
// Alternate five calls after warming both solvers. For pw.x 7.6 use Gamma,
// nosym, noinv, 32 fixed bands, both grids 64³ and conv_thr=1e-14 Ry.
// 16 Si on AMD EPYC 9655, one thread each, load 104–155 on 176 CPUs.
// Minima in results.csv measure calc_energy and the complete pw.x command.
ATV_PERF_CASE(s, {"pw.paw-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Restricted PBE PAW on displaced diamond silicon",
                  {"pbe-paw"},
                  0.03,
                  1e-3})
{
    const int n = pw_si::size_of(s);
    // n³ primitive cells. Break inversion with two independent displacements [Å].
    cpu::Frame frame(2 * n * n * n);
    Mat3 cell;
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            cell(i, j) = i == j ? 0 : pw_si::kA * n / 2;
    }
    frame.box.set_cell(cell);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 14;
        frame.span(kAtom_mass)[i] = 28.0855;
        const int ix = i / 2 / (n * n);
        const int iy = i / 2 / n % n;
        const int iz = i / 2 % n;
        const double shift = i % 2 * pw_si::kA / 4;
        frame.span(kAtom_x)[i] = (iy + iz) * pw_si::kA / 2 + shift;
        frame.span(kAtom_y)[i] = (ix + iz) * pw_si::kA / 2 + shift;
        frame.span(kAtom_z)[i] = (ix + iy) * pw_si::kA / 2 + shift;
    }
    frame.span(kAtom_x)[0] += .04;
    frame.span(kAtom_y)[0] += .02;
    frame.span(kAtom_z)[0] += .01;
    frame.span(kAtom_x)[1] -= .03;
    frame.span(kAtom_y)[1] += .01;
    frame.span(kAtom_z)[1] -= .02;
    auto si = std::make_shared<cpu::pw::PawPseudopotential>(source_path("tests/data/pw/Si.paw.UPF"));
    cpu::pw::PW method({si}, 20, true, 180.);
    method.set_grid({32 * n, 32 * n, 32 * n});
    method.set_max_iter(250);
    method.set_mixing(.25, 8);
    method.set_convergence(1e-7);
    method.build(frame);
    s.set_timed("driver", method.plan().node_name(), "");
    auto solve = [&] {
        if (!method.calc_energy(frame).converged)
            throw std::runtime_error("PAW SCF did not converge");
    };
    s.warmup(solve);
    s.measure(1, "call", solve);
    s.metric("energy_ha", method.last_result().energy_ha, "Ha");
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("scf_iterations", method.last_result().iterations, "count");
}
} // namespace

#include "si_supercell.h"
#include <cmath>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case pw.paw-cpu --size 2 --threads 1 --warmup 0 --repeats 1
// Alternate five calls after warming both solvers. For pw.x 7.6 use Gamma,
// nosym, noinv, 32 fixed bands, both grids 64³ and conv_thr=1e-14 Ry.
// 16 Si on AMD EPYC 9655, one thread each, load 102–160 on 176 CPUs.
// Best of five for 16 Si was 12.6504 s for native calc_energy and 17.2795 s for pw.x.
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
        const auto& sample = method.calc_energy(frame);
        if (!sample.converged || !std::isfinite(sample.energy_ha))
            throw std::runtime_error("PAW SCF failed to produce a finite converged energy");
    };
    s.warmup(solve);
    s.measure(1, "call", solve);
    const auto& result = method.last_result();
    s.check_invariant("population", result.n_elec_occ - 4 * frame.nlocal(), 1e-8, "electrons",
                      "Four valence electrons per Si atom");
    s.check_invariant("paw_residual", result.paw_residual, 1e-11, "", "Fixed-grid on-site density threshold");
    // QE 7.6, Si.paw.UPF, same displacements, grids and cutoffs. The
    // ! total energy is in Ry. The primitive cell used conv_thr=1e-12 Ry.
    if (n == 1)
        s.check_oracle("energy", result.energy_ha, -92.11316434 / 2, 1e-5, 0, "Ha", "QE 7.6");
    if (n == 2)
        s.check_oracle("energy", result.energy_ha, -745.89134610 / 2, 1e-5, 0, "Ha", "QE 7.6");
    s.metric("energy_ha", result.energy_ha, "Ha");
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("scf_iterations", result.iterations, "count");
}
} // namespace

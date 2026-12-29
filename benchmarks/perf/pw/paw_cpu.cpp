#include "../core/perf.h"
#include "atomiverse/cpu/planewave/pw.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"pw.paw-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Restricted PBE PAW on a simple cubic helium supercell",
                  {"pbe-paw"},
                  0.03,
                  1e-3})
{
    const int n = s.size(3);
    if (n < 1 || n > 64)
        throw UsageError("--size is a positive replication count up to 64");
    constexpr double spacing = 4.5 / 1.8897261245650618;
    cpu::Frame frame(n * n * n);
    frame.box.set_cell(Mat3::cubic(spacing * n));
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 2;
        frame.span(kAtom_mass)[i] = 4.002602;
        const int ix = i / (n * n);
        frame.span(kAtom_x)[i] = ix * spacing;
        frame.span(kAtom_y)[i] = (i / n % n) * spacing;
        frame.span(kAtom_z)[i] = (i % n) * spacing;
    }
    auto he = std::make_shared<cpu::pw::PawPseudopotential>(source_path("tests/data/pw/He.paw.UPF"));
    cpu::pw::PW method({he}, 50, true, 400.);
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
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("scf_iterations", method.last_result().iterations, "count");
}
} // namespace

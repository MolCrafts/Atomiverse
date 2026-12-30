/// @brief NVE steps of a displaced ionic lattice with an absolute RMS force target.
// atv_perf run --case md.pppm-cpu --size 36 --steps 100 --threads 1 --warmup 1 --repeats 1
// Best of five alternating trials on AMD EPYC 9655, one thread, 46,656 ions, 64³ mesh.
// Native 4.37071 s, Python MD.run 4.34656 s, LAMMPS 22 Jul 2025 Update 4 14.57949 s
// (one rank, coul/long 10, table 0, ik order 5 force 0.001, double KISS FFT).
#include "../core/timer.h"
#include "atomiverse/core/pppm_accuracy.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/longrange/pppm.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/coul_long.h"

#include <cmath>

namespace atv_perf
{
namespace
{
using namespace ATV;

ATV_PERF_CASE(s, {"md.pppm-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "NVE with analytic screened pairs and ik PPPM at 0.001 eV/Å",
                  {"absolute"}})
{
    const int side = s.size(36);
    if (side < 10 || side > 1290 || side % 2 != 0)
        throw UsageError("PPPM needs an even side in [10,1290]");
    const int n = side * side * side;
    const double spacing = std::cbrt(1.0 / .04);
    const double length = side * spacing;
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(length);
    for (int i = 0; i < n; ++i)
    {
        const int x = i % side;
        const int y = i / side % side;
        const int z = i / side / side;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_mass)[i] = 40;
        frame.span(kAtom_charge)[i] = (x + y + z) % 2 ? -1 : 1;
        frame.span(kAtom_x)[i] = (x + .5) * spacing + .01 * (i % 11 - 5);
        frame.span(kAtom_y)[i] = (y + .5) * spacing + .01 * (i % 7 - 3);
        frame.span(kAtom_z)[i] = (z + .5) * spacing + .01 * (i % 13 - 6);
        frame.span(kAtom_vx)[i] = frame.span(kAtom_vy)[i] = frame.span(kAtom_vz)[i] = 0;
    }

    longrange::PppmAccuracyRequest req;
    req.unit_system = units::from_style("metal");
    req.kind = longrange::PppmAccuracyKind::absolute;
    req.accuracy = .001;
    req.cutoff = 10.;
    req.order = 5;
    req.cell[0] = req.cell[4] = req.cell[8] = length;
    req.natoms = n;
    req.qsqsum = n;
    const auto p = longrange::pppm_from_accuracy(req);
    cpu::md::MD md;
    md.set_units("metal");
    if (s.threads() > 0)
        md.set_threads(s.threads());
    md.set_neighbor(cpu::NeighborList<>{req.cutoff, 2.});
    md.set_integrator(cpu::md::VelocityVerlet{.00001});
    md.set_evaluator(cpu::CoulLong{p.alpha, req.cutoff});
    md.set_evaluator(cpu::KSpacePPPM{p.alpha, {p.mesh[0], p.mesh[1], p.mesh[2]}, p.order});
    md.set_thermo(1, {"pe", "press"});
    md.build();
    md.run(frame, 0);
    s.metric("alpha", p.alpha, "1/Å");
    s.metric("cubic_mesh_side", p.mesh[0], "points");
    s.metric("initial_energy", frame.meta.get(kEnergy), "eV");
    Timer timer(s, md, frame, s.steps(100));
    timer.warmup();
    timer.measure();
    s.metric("atoms", n, "count");
    s.metric("potential", frame.meta.get(kEnergy), "eV");
    double residual = 0;
    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
    {
        double sum = 0;
        const auto v = frame.span(key);
        for (int i = 0; i < n; ++i)
            sum += v[i];
        residual += sum * sum;
    }
    s.check_invariant("mean_velocity", std::sqrt(residual) / n, 1e-10, "Å/ps",
                      "Equal masses at rest initially, internal forces only");
}
} // namespace
} // namespace atv_perf

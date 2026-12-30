/// @brief Constant load and its virial on alternate atoms of a sheared LJ liquid.
/// atv_perf run --case md.addforce-cpu --size 37 --steps 100 --threads 1 --warmup 1 --repeats 5
/// AMD EPYC 9655, one busy thread, 50,653 atoms, type 1 load (0.001, -0.0005, 0.00025) eV/Å.
/// Best of five alternating 100-step runs after 100 warm-up steps with the exported input,
/// shifted lj/cut and energy and virial every step. Native 0.483912 s, Python MD.run 0.546539 s,
/// LAMMPS 22 Jul 2025 Update 4 (nve, addforce, fix_modify energy yes virial yes) 1.785133 s.
/// Python and reference used common reduced units (Å, amu, eV) for a 1 fs step.
#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/fix_addforce.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "lj_liquid.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <utility>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.addforce-cpu", Backend::cpu, Scope::steady_loop, "Constant load in a tilted LJ liquid", {"lj"}})
{
    const int side = s.size(37);
    if (side < 6 || side > 1290)
        throw UsageError("Addforce needs a side in [6,1290]");
    auto frame = liquid::make_liquid(side, 0.0177, false);
    const double length = frame.box.length(0);
    Mat3 cell = Mat3::diagonal(length, length, length);
    cell(0, 1) = 0.1 * length;
    cell(0, 2) = -0.05 * length;
    cell(1, 2) = 0.075 * length;
    frame.box = cpu::Box(cell);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_type)[i] = 1 + i % 2;
        frame.span(kAtom_x)[i] += 0.1 * frame.span(kAtom_y)[i] - 0.05 * frame.span(kAtom_z)[i];
        frame.span(kAtom_y)[i] += 0.075 * frame.span(kAtom_z)[i];
    }
    s.artifact("initial.csv", [&](std::ostream& out) {
        out << std::setprecision(17) << "type,x,y,z,vx,vy,vz\n";
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            out << frame.span(kAtom_type)[i];
            for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
                out << ',' << frame.span(key)[i];
            out << '\n';
        }
    });
    cpu::md::FixAddForce pull(0.001, -0.0005, 0.00025, 1, true);
    cpu::md::MD sim;
    sim.set_units("metal");
    if (s.threads() > 0)
        sim.set_threads(s.threads());
    sim.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, 1.0});
    sim.set_integrator(cpu::md::VelocityVerlet{0.001});
    sim.set_evaluator(cpu::PairLJCut{liquid::kEps, liquid::kSigma, liquid::kCutoff});
    sim.on(md::Phase::post_force).add_ref(pull, pull.default_bindings().front().order);
    sim.build();
    sim.run(frame, 0);
    Timer timer(s, sim, frame, s.steps(100));
    timer.warmup();
    timer.measure();

    // Check the reduced bias against the sum of individual potential energies.
    const ImageInt* image = std::as_const(frame).span(kAtom_image);
    long double energy = 0;
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (frame.span(kAtom_type)[i] != pull.type_id())
            continue;
        const auto shift = cpu::internal::image_offset(frame.box, image, i);
        energy -= pull.Fx() * (frame.span(kAtom_x)[i] + shift[0]) + pull.Fy() * (frame.span(kAtom_y)[i] + shift[1]) +
                  pull.Fz() * (frame.span(kAtom_z)[i] + shift[2]);
    }
    s.check_invariant("bias_error", std::abs(pull.last_energy() - static_cast<double>(energy)),
                      1e-10 * std::max(1.0, std::abs(pull.last_energy())), "eV", "Sum of individual bias energies");
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("energy", frame.meta.get(kEnergy), "eV");
    s.metric("bias", pull.last_energy(), "eV");
}
} // namespace
